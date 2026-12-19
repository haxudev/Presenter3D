"""Tests ensuring the optional Azure TTS test-fixture helper is strictly isolated and off by default."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import presenter3d
from presenter3d import FixtureConfigError
from presenter3d.fixtures.azure_tts import (
    AzureFixtureConfig,
    VisemeEvent,
    generate_test_fixture,
    viseme_events_to_sample_clock,
)


def test_azure_fixture_not_imported_by_core_package():
    # Importing top-level presenter3d must NOT pull in Azure SDKs or cloud dependencies
    assert "azure.cognitiveservices.speech" not in sys.modules
    assert not hasattr(presenter3d, "generate_test_fixture")


def test_azure_fixture_disabled_by_default_and_refuses_uninjected_calls(tmp_path: Path):
    out_wav = tmp_path / "fixture.wav"
    with pytest.raises(FixtureConfigError, match="disabled by default"):
        generate_test_fixture("测试句子", out_wav)

    # Enabled but without approved injection -> refused without probing files/network
    with pytest.raises(FixtureConfigError, match="No approved synthesizer provider"):
        generate_test_fixture("测试句子", out_wav, config=AzureFixtureConfig(enabled=True))


def test_azure_fixture_with_injected_provider_and_viseme_sample_clock(tmp_path: Path):
    called = 0

    def fake_provider(text: str, wav_path: Path, cfg: AzureFixtureConfig):
        nonlocal called
        called += 1
        sr = cfg.sample_rate
        sf.write(str(wav_path), np.zeros(sr // 2, dtype=np.float32), sr, subtype="PCM_16")
        return [VisemeEvent(offset_ms=0.0, viseme_id=0), VisemeEvent(offset_ms=100.0, viseme_id=21), VisemeEvent(offset_ms=250.0, viseme_id=2)]

    out_wav = tmp_path / "synth.wav"
    out_vis = tmp_path / "synth_visemes.json"
    res = generate_test_fixture(
        "朋友们，把白板放平。",
        out_wav,
        config=AzureFixtureConfig(enabled=True, sample_rate=24000),
        provider=fake_provider,
        output_viseme_json=out_vis,
    )
    assert called == 1
    assert out_wav.exists()
    assert out_vis.exists()
    assert res["synthetic_fixture"] is True

    vis_data = json.loads(out_vis.read_text(encoding="utf-8"))
    assert vis_data["events"][1]["sample"] == 2400
    assert vis_data["events"][1]["articulatory_class"] == "bilabial"
    assert vis_data["events"][2]["sample"] == 6000
    assert vis_data["events"][2]["articulatory_class"] == "open"

    # Direct conversion check
    mapped = viseme_events_to_sample_clock([{"offset_ms": 500.0, "viseme_id": 18}], sample_rate=48000)
    assert mapped[0]["sample"] == 24000
    assert mapped[0]["articulatory_class"] == "labiodental"

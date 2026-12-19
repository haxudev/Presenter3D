"""Standalone headless Blender 4.x render adapter and FFmpeg transparent/preview encoder."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..errors import RenderAdapterError
from ..rig import verify_avatar_pack
from ..schema import Performance, RigSpec


@dataclass(frozen=True)
class RenderResult:
    frames_dir: Path
    total_frames: int
    rendered_frames: int
    fps: int
    resolution: tuple[int, int]
    engine: str
    camera: str
    prores_mov: Path | None = None
    preview_mp4: Path | None = None
    verification: dict[str, Any] | None = None


def find_blender_executable(explicit: str | Path | None = None) -> Path:
    """Locate Blender CLI without hardcoding private user directories."""
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise RenderAdapterError(f"Specified Blender executable does not exist: {p}")

    env_val = os.environ.get("PRESENTER3D_BLENDER_EXE") or os.environ.get("BLENDER_EXE")
    if env_val and Path(env_val).exists():
        return Path(env_val)

    which_val = shutil.which("blender")
    if which_val:
        return Path(which_val)

    # Standard OS install probe (Windows Program Files / LocalAppData)
    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        bf = Path(local_app) / "Programs" / "Blender Foundation"
        if bf.exists():
            candidates.extend(sorted(bf.glob("blender-*/blender.exe"), reverse=True))
    prog_files = os.environ.get("ProgramFiles")
    if prog_files:
        bf = Path(prog_files) / "Blender Foundation"
        if bf.exists():
            candidates.extend(sorted(bf.glob("Blender */blender.exe"), reverse=True))
    for c in candidates:
        if c.exists():
            return c
    raise RenderAdapterError(
        "Blender CLI executable not found. Pass --blender <path> or set PRESENTER3D_BLENDER_EXE."
    )


def verify_video_file(
    video_path: str | Path,
    *,
    expected_audio: str | Path | None = None,
    frames_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run FFprobe metadata inspection, FFmpeg strict decode check, A/V drift check, and alpha check."""
    vp = Path(video_path)
    if not vp.exists():
        raise RenderAdapterError(f"Video file not found for verification: {vp}")
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise RenderAdapterError("Both ffprobe and ffmpeg must be in PATH for video verification.")

    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames,duration,sample_rate,channels:format=duration,size",
            "-of",
            "json",
            str(vp),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    if probe.returncode != 0:
        raise RenderAdapterError(f"ffprobe failed on {vp.name}: {probe.stderr.strip()}")
    meta = json.loads(probe.stdout or "{}")

    decode = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(vp), "-f", "null", "NUL" if os.name == "nt" else "/dev/null"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    decode_ok = decode.returncode == 0 and not decode.stderr.strip()

    streams = meta.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    fps = 30.0
    if v_stream and v_stream.get("r_frame_rate"):
        num, den = v_stream["r_frame_rate"].split("/")
        fps = float(num) / max(1.0, float(den))
    v_dur = float(v_stream["duration"]) if (v_stream and v_stream.get("duration")) else float(meta.get("format", {}).get("duration", 0.0))
    a_dur = float(a_stream["duration"]) if (a_stream and a_stream.get("duration")) else None
    av_diff_s = abs(v_dur - a_dur) if a_dur is not None else None
    av_diff_frames = (av_diff_s * fps) if av_diff_s is not None else None

    expected_audio_dur = None
    if expected_audio is not None:
        ep = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(expected_audio)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        if ep.returncode == 0:
            expected_audio_dur = float(json.loads(ep.stdout).get("format", {}).get("duration", 0.0))

    alpha_check: dict[str, Any] | None = None
    if frames_dir is not None:
        fdir = Path(frames_dir)
        pngs = sorted(fdir.glob("frame_*.png"))
        if pngs:
            try:
                from PIL import Image
                import numpy as np

                sample_idxs = sorted({0, len(pngs) // 2, len(pngs) - 1})
                checked = []
                for si in sample_idxs:
                    arr = np.array(Image.open(pngs[si]))
                    a = arr[..., 3] if arr.ndim == 3 and arr.shape[2] == 4 else None
                    checked.append({
                        "file": pngs[si].name,
                        "shape": list(arr.shape),
                        "has_alpha": a is not None,
                        "transparent_px": int((a < 10).sum()) if a is not None else 0,
                        "opaque_px": int((a > 240).sum()) if a is not None else 0,
                        "edge_semi_px": int(((a >= 10) & (a <= 240)).sum()) if a is not None else 0,
                    })
                alpha_check = {"png_count": len(pngs), "samples": checked}
            except ImportError:
                alpha_check = {"png_count": len(pngs), "note": "Install presenter3d[render] (Pillow) for pixel alpha inspection."}

    return {
        "file": str(vp),
        "decode_ok": decode_ok,
        "decode_stderr": decode.stderr.strip(),
        "video": v_stream,
        "audio": a_stream,
        "format": meta.get("format", {}),
        "fps": round(fps, 3),
        "av_duration_diff_s": round(av_diff_s, 5) if av_diff_s is not None else None,
        "av_duration_diff_frames": round(av_diff_frames, 3) if av_diff_frames is not None else None,
        "within_1_frame_target": (av_diff_frames <= 1.0) if av_diff_frames is not None else None,
        "expected_audio_duration_s": round(expected_audio_dur, 5) if expected_audio_dur is not None else None,
        "alpha_check": alpha_check,
    }


def _encode_prores_4444(
    frames_dir: Path,
    out_mov: Path,
    *,
    fps: int,
    audio_path: Path | None,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RenderAdapterError("FFmpeg not found in PATH for ProRes 4444 encoding.")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%04d.png"),
    ]
    if audio_path is not None:
        cmd.extend(["-i", str(audio_path)])
    cmd.extend([
        "-c:v",
        "prores_ks",
        "-profile:v",
        "4444",
        "-vendor",
        "apl0",
        "-bits_per_mb",
        "8000",
        "-pix_fmt",
        "yuva444p10le",
    ])
    if audio_path is not None:
        cmd.extend(["-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1", "-shortest"])
    cmd.append(str(out_mov))
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, check=False)
    if proc.returncode != 0:
        raise RenderAdapterError(f"FFmpeg ProRes 4444 encoding failed: {proc.stderr.strip()}")
    return out_mov


def _encode_preview_mp4(
    frames_dir: Path,
    out_mp4: Path,
    *,
    fps: int,
    width: int,
    height: int,
    audio_path: Path | None,
    bg_hex: str = "0x181c24",
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RenderAdapterError("FFmpeg not found in PATH for MP4 preview encoding.")
    # Composite RGBA PNG frames over a clean solid slate studio backdrop so preview is playable everywhere
    filter_complex = (
        f"color=c={bg_hex}:s={width}x{height}:r={fps}[bg];"
        f"[bg][0:v]overlay=shortest=1:format=auto,format=yuv420p[vout]"
    )
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%04d.png"),
    ]
    if audio_path is not None:
        cmd.extend(["-i", str(audio_path)])
    cmd.extend([
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
    ])
    if audio_path is not None:
        cmd.extend(["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "1", "-shortest"])
    cmd.extend([
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ])
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, check=False)
    if proc.returncode != 0:
        raise RenderAdapterError(f"FFmpeg MP4 preview encoding failed: {proc.stderr.strip()}")
    return out_mp4


def render_performance(
    *,
    avatar_pack: str | Path,
    performance: str | Path | Performance,
    output_dir: str | Path,
    audio_path: str | Path | None = None,
    blend_master: str | Path | None = None,
    blender_exe: str | Path | None = None,
    camera: str = "half",
    engine: str = "eevee",
    fps: int = 30,
    resolution: tuple[int, int] = (1080, 1080),
    samples: int = 16,
    frame_indices: Sequence[int] | None = None,
    encode_prores: bool = False,
    encode_mp4: bool = True,
    output_stem: str = "render",
    threads: int = 6,
) -> RenderResult:
    """Render a performance offline via headless Blender CLI into RGBA PNGs + optional MOV/MP4."""
    rig: RigSpec = verify_avatar_pack(avatar_pack)
    pack_dir = Path(avatar_pack) if Path(avatar_pack).is_dir() else Path(avatar_pack).parent
    rig_json_path = pack_dir / "rig.json"
    avatar_glb_path = pack_dir / rig.avatar_glb

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / f"{output_stem}_frames"

    if isinstance(performance, Performance):
        performance.validate(rig=rig)
        perf_json_path = out_dir / f"{output_stem}_performance.json"
        performance.save(perf_json_path)
    else:
        perf_json_path = Path(performance)
        Performance.load(perf_json_path, rig=rig)

    if camera not in rig.cameras:
        raise RenderAdapterError(f"Unknown camera {camera!r}; available in rig.json: {sorted(rig.cameras)}")

    b_exe = find_blender_executable(blender_exe)
    worker_py = Path(__file__).with_name("blender_worker.py")

    job_payload = {
        "rig_json": str(rig_json_path.resolve()),
        "performance_json": str(perf_json_path.resolve()),
        "avatar_glb": str(avatar_glb_path.resolve()),
        "blend_master": str(Path(blend_master).resolve()) if blend_master else None,
        "camera": camera,
        "engine": engine,
        "samples": int(samples),
        "resolution": [int(resolution[0]), int(resolution[1])],
        "fps": int(fps),
        "frames_dir": str(frames_dir.resolve()),
        "frame_indices": list(frame_indices) if frame_indices is not None else None,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(job_payload, tf, indent=2)
        job_path = Path(tf.name)

    cmd = [str(b_exe), "-b"]
    if blend_master:
        b_master = Path(blend_master)
        if not b_master.exists():
            job_path.unlink(missing_ok=True)
            raise RenderAdapterError(f"Blender master not found: {b_master}")
        cmd.append(str(b_master))
    cmd.extend([
        "-t",
        str(int(threads)),
        "--python",
        str(worker_py),
        "--python-exit-code",
        "1",
        "--",
        "--job",
        str(job_path),
    ])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
            check=False,
        )
    finally:
        job_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        raise RenderAdapterError(
            f"Blender headless render failed (exit {proc.returncode}):\n{proc.stderr[-1200:]}\n{proc.stdout[-800:]}"
        )

    begin = proc.stdout.find("PRESENTER3D_RENDER_SUMMARY_BEGIN")
    end = proc.stdout.find("PRESENTER3D_RENDER_SUMMARY_END")
    if begin == -1 or end == -1:
        raise RenderAdapterError("Blender worker exited 0 but did not produce render summary.")
    summary = json.loads(proc.stdout[begin + len("PRESENTER3D_RENDER_SUMMARY_BEGIN") : end].strip())

    prores_path: Path | None = None
    mp4_path: Path | None = None
    verification: dict[str, Any] | None = None
    audio_p = Path(audio_path) if audio_path else None

    if frame_indices is None:
        if encode_prores:
            prores_path = _encode_prores_4444(
                frames_dir,
                out_dir / f"{output_stem}_alpha.mov",
                fps=fps,
                audio_path=audio_p,
            )
        if encode_mp4:
            mp4_path = _encode_preview_mp4(
                frames_dir,
                out_dir / f"{output_stem}.mp4",
                fps=fps,
                width=int(resolution[0]),
                height=int(resolution[1]),
                audio_path=audio_p,
            )
        target_verify = mp4_path or prores_path
        if target_verify is not None:
            verification = verify_video_file(
                target_verify,
                expected_audio=audio_p,
                frames_dir=frames_dir,
            )

    return RenderResult(
        frames_dir=frames_dir,
        total_frames=int(summary["total_frames"]),
        rendered_frames=int(summary["rendered_frames"]),
        fps=int(summary["fps"]),
        resolution=(int(summary["resolution"][0]), int(summary["resolution"][1])),
        engine=str(summary["engine"]),
        camera=str(summary["camera"]),
        prores_mov=prores_path,
        preview_mp4=mp4_path,
        verification=verification,
    )

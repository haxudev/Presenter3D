"""Unified Presenter3D CLI sharing the exact same implementation as the Python SDK."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Sequence

from .audio import load_audio
from .engine import drive, edit_cues, load_cues
from .errors import PresenterError
from .render.blender_adapter import render_performance, verify_video_file
from .rig import build_avatar_pack, load_rig, verify_avatar_pack
from .schema import Performance
from .streaming import StreamSession


def _load_transcript_arg(val: str | None) -> str | None:
    if val is None:
        return None
    if val.startswith("@"):
        return Path(val[1:]).read_text(encoding="utf-8").strip()
    return val


def _cmd_pack(args: argparse.Namespace) -> int:
    rig, out_dir = build_avatar_pack(
        args.glb,
        args.out,
        blend_path=args.blend,
        blender_exe=args.blender,
        avatar_id=args.avatar_id,
        avatar_version=args.avatar_version,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "status": "ok",
        "pack_dir": str(out_dir),
        "avatar_id": rig.avatar_id,
        "avatar_version": rig.avatar_version,
        "avatar_glb_sha256": rig.avatar_glb_sha256,
        "bones": len(rig.bones),
        "morph_channels": len(rig.morph_channels),
        "poses": sorted(rig.poses),
        "cameras": sorted(rig.cameras),
    }, indent=2, ensure_ascii=False))
    return 0


def _cmd_drive(args: argparse.Namespace) -> int:
    perf = drive(
        args.audio,
        transcript=_load_transcript_arg(args.transcript),
        cues=args.cues,
        seed=args.seed,
        rig=args.rig,
        camera=args.camera,
        asr_model_dir=args.asr_model_dir,
        speech_backend=args.backend,
    )
    out_path = perf.save(args.out)
    print(json.dumps({
        "status": "ok",
        "performance_path": str(out_path),
        "avatar_id": perf.avatar_id,
        "avatar_version": perf.avatar_version,
        "sample_rate": perf.sample_rate,
        "total_samples": perf.total_samples,
        "duration_seconds": round(perf.duration_seconds, 4),
        "speech_backend": perf.analysis.backend,
        "words": len(perf.analysis.words),
        "segments": len(perf.analysis.segments),
        "review_spans": len(perf.analysis.review_spans),
        "cues": len(perf.cues),
    }, indent=2, ensure_ascii=False))
    return 0


def _cmd_edit_cues(args: argparse.Namespace) -> int:
    updated = edit_cues(
        args.performance,
        args.cues,
        rig=args.rig,
        seed=args.seed,
        camera=args.camera,
    )
    out_path = updated.save(args.out)
    print(json.dumps({
        "status": "ok",
        "performance_path": str(out_path),
        "cues": len(updated.cues),
        "pose_waypoints": len(updated.pose_timeline),
    }, indent=2, ensure_ascii=False))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    rig_p = Path(args.rig)
    if rig_p.is_dir() or (rig_p.parent / "avatar.glb").exists():
        rig = verify_avatar_pack(rig_p)
        glb_verified = True
    else:
        rig = load_rig(rig_p)
        glb_verified = False
    info: dict = {
        "status": "ok",
        "rig_valid": True,
        "glb_verified": glb_verified,
        "avatar_id": rig.avatar_id,
        "avatar_version": rig.avatar_version,
    }
    if args.performance:
        perf = Performance.load(args.performance, rig=rig)
        info["performance_valid"] = True
        info["total_samples"] = perf.total_samples
        info["sample_rate"] = perf.sample_rate
        info["review_spans"] = len(perf.analysis.review_spans)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    rig = load_rig(args.rig) if args.rig else None
    perf = Performance.load(args.performance, rig=rig)
    if args.sample is not None:
        frame = perf.evaluate(args.sample, rig=rig)
        print(json.dumps(frame.to_dict(), indent=2, ensure_ascii=False))
    elif args.time is not None:
        frame = perf.evaluate_time(args.time, rig=rig)
        print(json.dumps(frame.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps({
            "schema_version": perf.schema_version,
            "avatar_id": perf.avatar_id,
            "avatar_version": perf.avatar_version,
            "sample_rate": perf.sample_rate,
            "total_samples": perf.total_samples,
            "duration_seconds": round(perf.duration_seconds, 4),
            "leading_silence_samples": perf.analysis.leading_silence_samples,
            "trailing_silence_samples": perf.analysis.trailing_silence_samples,
            "backend": perf.analysis.backend,
            "recognized_text": perf.analysis.recognized_text,
            "word_count": len(perf.analysis.words),
            "segment_count": len(perf.analysis.segments),
            "review_spans": [r.to_dict() for r in perf.analysis.review_spans],
            "cues": [c.to_dict() for c in perf.cues],
        }, indent=2, ensure_ascii=False))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    frame_indices = None
    if args.frames:
        frame_indices = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
    res = render_performance(
        avatar_pack=args.rig,
        performance=args.performance,
        output_dir=args.out_dir,
        audio_path=args.audio,
        blend_master=args.blend_master,
        blender_exe=args.blender,
        camera=args.camera,
        engine=args.engine,
        fps=args.fps,
        resolution=(args.width, args.height),
        samples=args.samples,
        frame_indices=frame_indices,
        encode_prores=args.prores,
        encode_mp4=not args.no_mp4,
        output_stem=args.stem,
        threads=args.threads,
    )
    print(json.dumps({
        "status": "ok",
        "frames_dir": str(res.frames_dir),
        "total_frames": res.total_frames,
        "rendered_frames": res.rendered_frames,
        "fps": res.fps,
        "resolution": list(res.resolution),
        "engine": res.engine,
        "camera": res.camera,
        "prores_mov": str(res.prores_mov) if res.prores_mov else None,
        "preview_mp4": str(res.preview_mp4) if res.preview_mp4 else None,
        "verification": res.verification,
    }, indent=2, ensure_ascii=False))
    return 0


def _cmd_verify_video(args: argparse.Namespace) -> int:
    report = verify_video_file(
        args.video,
        expected_audio=args.expected_audio,
        frames_dir=args.frames_dir,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("decode_ok") else 1


def _cmd_stream_sim(args: argparse.Namespace) -> int:
    decoded = load_audio(args.audio)
    session = StreamSession(
        rig=args.rig,
        sample_rate=decoded.sample_rate,
        seed=args.seed,
        camera=args.camera,
        max_pending_ms=args.max_pending_ms,
    )
    cues = load_cues(args.cues)
    for c in cues:
        session.push_cue(c)

    chunk_samples = max(1, int(round(decoded.sample_rate * args.chunk_ms / 1000.0)))
    all_frames = []
    for off in range(0, decoded.total_samples, chunk_samples):
        chunk = decoded.samples[off : off + chunk_samples]
        all_frames.extend(session.push_pcm(chunk))
    all_frames.extend(session.flush())

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            for pf in all_frames:
                fh.write(json.dumps(pf.to_dict(), ensure_ascii=False) + "\n")

    viseme_counts: dict[str, int] = {}
    for pf in all_frames:
        viseme_counts[pf.viseme] = viseme_counts.get(pf.viseme, 0) + 1
    print(json.dumps({
        "status": "ok",
        "sample_rate": decoded.sample_rate,
        "chunk_ms": args.chunk_ms,
        "chunks_received": session.stats.chunks_received,
        "frames_emitted": session.stats.frames_emitted,
        "overload_events": session.stats.overload_events,
        "dropped_samples": session.stats.dropped_samples,
        "viseme_counts": viseme_counts,
        "output_ndjson": str(args.out) if args.out else None,
    }, indent=2, ensure_ascii=False))
    return 0


def _cmd_stream_pipe(args: argparse.Namespace) -> int:
    """Stateless stdio NDJSON bridge for external real-time consumers (e.g. WPF/WebView2 overlay)."""
    session = StreamSession(
        rig=args.rig,
        sample_rate=args.sample_rate,
        seed=args.seed,
        camera=args.camera,
        max_pending_ms=args.max_pending_ms,
    )
    sys.stdout.write(json.dumps({"event": "ready", "sample_rate": session.sample_rate, "avatar_id": session.rig.avatar_id}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            cmd = msg.get("cmd")
            if cmd == "pcm":
                raw = base64.b64decode(msg["pcm_b64"])
                sr = msg.get("sample_rate")
                frames = session.push_pcm(raw, sample_rate=sr)
                for pf in frames:
                    sys.stdout.write(json.dumps({"event": "pose", "frame": pf.to_dict()}) + "\n")
            elif cmd == "cue":
                resolved = session.push_cue(msg["cue"])
                sys.stdout.write(json.dumps({"event": "cue_ack", "cue": resolved.to_dict()}) + "\n")
            elif cmd == "flush":
                frames = session.flush()
                for pf in frames:
                    sys.stdout.write(json.dumps({"event": "pose", "frame": pf.to_dict()}) + "\n")
                sys.stdout.write(json.dumps({"event": "flushed"}) + "\n")
            elif cmd == "reset":
                session.reset()
                sys.stdout.write(json.dumps({"event": "reset_ok"}) + "\n")
            elif cmd == "quit":
                break
            else:
                sys.stdout.write(json.dumps({"event": "error", "message": f"Unknown cmd: {cmd!r}"}) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"event": "error", "message": str(exc)}) + "\n")
        sys.stdout.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="presenter3d",
        description="Presenter3D audio-driven 3D upper-body presenter SDK & CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Build and verify a local runtime avatar pack (avatar.glb + rig.json).")
    p_pack.add_argument("--glb", required=True, help="Source runtime avatar .glb path")
    p_pack.add_argument("--out", required=True, help="Output avatar pack directory")
    p_pack.add_argument("--blend", default=None, help="Optional Blender .blend master to extract StudioPoses/cameras/lights")
    p_pack.add_argument("--blender", default=None, help="Path to Blender CLI executable")
    p_pack.add_argument("--avatar-id", default="performer-v01")
    p_pack.add_argument("--avatar-version", default="1.0.0")
    p_pack.add_argument("--overwrite", action="store_true")
    p_pack.set_defaults(func=_cmd_pack)

    p_drv = sub.add_parser("drive", help="Analyze audio and synthesize a sample-clocked performance.json.")
    p_drv.add_argument("audio", help="Input audio file (WAV, MP3, or M4A)")
    p_drv.add_argument("--out", required=True, help="Output performance.json path")
    p_drv.add_argument("--rig", default=None, help="Avatar pack directory or rig.json path")
    p_drv.add_argument("--transcript", default=None, help="Optional transcript string or @path/to/file.txt")
    p_drv.add_argument("--cues", default=None, help="Optional cues JSON file")
    p_drv.add_argument("--seed", type=int, default=0)
    p_drv.add_argument("--camera", default="half")
    p_drv.add_argument("--asr-model-dir", default=None, help="Optional local sherpa-onnx bilingual model directory")
    p_drv.add_argument("--backend", choices=("auto", "acoustic", "sherpa"), default="auto")
    p_drv.set_defaults(func=_cmd_drive)

    p_edit = sub.add_parser("edit-cues", help="Update gestures/expressions on an existing performance.json without re-running ASR.")
    p_edit.add_argument("performance", help="Existing performance.json path")
    p_edit.add_argument("--cues", required=True, help="New cues JSON file")
    p_edit.add_argument("--out", required=True, help="Output edited performance.json path")
    p_edit.add_argument("--rig", default=None, help="Avatar pack directory or rig.json path")
    p_edit.add_argument("--seed", type=int, default=None)
    p_edit.add_argument("--camera", default=None)
    p_edit.set_defaults(func=_cmd_edit_cues)

    p_val = sub.add_parser("validate", help="Validate an avatar pack (rig.json + avatar.glb) and optional performance.json.")
    p_val.add_argument("--rig", required=True, help="Avatar pack directory or rig.json")
    p_val.add_argument("--performance", default=None, help="Optional performance.json to validate against rig")
    p_val.set_defaults(func=_cmd_validate)

    p_ins = sub.add_parser("inspect", help="Inspect performance.json summary or evaluate a PoseFrame at sample/time.")
    p_ins.add_argument("performance", help="performance.json path")
    p_ins.add_argument("--rig", default=None, help="Optional rig.json / pack dir to also emit glTF rotations")
    p_ins.add_argument("--sample", type=int, default=None, help="Evaluate PoseFrame at exact sample index")
    p_ins.add_argument("--time", type=float, default=None, help="Evaluate PoseFrame at time in seconds")
    p_ins.set_defaults(func=_cmd_inspect)

    p_ren = sub.add_parser("render", help="Headless Blender offline renderer for transparent frames, ProRes 4444 MOV, and MP4 preview.")
    p_ren.add_argument("--rig", required=True, help="Avatar pack directory")
    p_ren.add_argument("--performance", required=True, help="performance.json path")
    p_ren.add_argument("--out-dir", required=True, help="Output directory")
    p_ren.add_argument("--audio", default=None, help="Optional audio file to mux into MOV/MP4")
    p_ren.add_argument("--blend-master", default=None, help="Optional Blender .blend studio master")
    p_ren.add_argument("--blender", default=None, help="Blender CLI executable path")
    p_ren.add_argument("--camera", default="half")
    p_ren.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    p_ren.add_argument("--fps", type=int, default=30)
    p_ren.add_argument("--width", type=int, default=1080)
    p_ren.add_argument("--height", type=int, default=1080)
    p_ren.add_argument("--samples", type=int, default=16)
    p_ren.add_argument("--frames", default=None, help="Optional comma-separated 0-based frame indices for spot checks")
    p_ren.add_argument("--prores", action="store_true", help="Encode transparent ProRes 4444 MOV")
    p_ren.add_argument("--no-mp4", action="store_true", help="Skip H.264/AAC MP4 preview encoding")
    p_ren.add_argument("--stem", default="render")
    p_ren.add_argument("--threads", type=int, default=6)
    p_ren.set_defaults(func=_cmd_render)

    p_ver = sub.add_parser("verify-video", help="Verify video decode integrity, A/V sync offset, and PNG alpha.")
    p_ver.add_argument("video", help="Video file (.mp4 or .mov)")
    p_ver.add_argument("--expected-audio", default=None)
    p_ver.add_argument("--frames-dir", default=None)
    p_ver.set_defaults(func=_cmd_verify_video)

    p_sim = sub.add_parser("stream-sim", help="Simulate real-time chunked PCM streaming from a recording.")
    p_sim.add_argument("audio", help="Input recording to stream in chunks")
    p_sim.add_argument("--rig", default=None)
    p_sim.add_argument("--chunk-ms", type=float, default=20.0)
    p_sim.add_argument("--cues", default=None)
    p_sim.add_argument("--seed", type=int, default=0)
    p_sim.add_argument("--camera", default="half")
    p_sim.add_argument("--max-pending-ms", type=float, default=250.0)
    p_sim.add_argument("--out", default=None, help="Optional output NDJSON file of PoseFrames")
    p_sim.set_defaults(func=_cmd_stream_sim)

    p_pipe = sub.add_parser("stream-pipe", help="Run stateless stdio NDJSON PCM->PoseFrame streaming bridge.")
    p_pipe.add_argument("--rig", default=None)
    p_pipe.add_argument("--sample-rate", type=int, default=16000)
    p_pipe.add_argument("--seed", type=int, default=0)
    p_pipe.add_argument("--camera", default="half")
    p_pipe.add_argument("--max-pending-ms", type=float, default=250.0)
    p_pipe.set_defaults(func=_cmd_stream_pipe)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except PresenterError as exc:
        sys.stderr.write(json.dumps({"error": exc.code, "message": exc.message, "details": exc.details}, ensure_ascii=False) + "\n")
        return exc.exit_code
    except Exception as exc:
        sys.stderr.write(json.dumps({"error": "UNEXPECTED_ERROR", "message": str(exc)}, ensure_ascii=False) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

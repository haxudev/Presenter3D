"""Optional headless Blender rendering adapter (external CLI subprocess; core never imports bpy)."""

from .blender_adapter import RenderResult, find_blender_executable, render_performance, verify_video_file

__all__ = [
    "RenderResult",
    "find_blender_executable",
    "render_performance",
    "verify_video_file",
]

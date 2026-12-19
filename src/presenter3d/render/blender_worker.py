"""Headless Blender ``bpy`` worker script invoked in a child process by ``blender_adapter.py``.

Never imported by Presenter3D core modules; runs exclusively inside Blender 4.x's bundled Python.
Reads only the public contract files (``rig.json``, ``performance.json``, and ``avatar.glb``
or an optional studio ``.blend`` master) and renders transparent RGBA PNG frames.
"""

from __future__ import annotations

import bisect
import json
import math
import sys
from pathlib import Path


def _quat_norm(q):
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def _quat_slerp(q0, q1, t):
    t = max(0.0, min(1.0, float(t)))
    a = _quat_norm(q0)
    b = _quat_norm(q1)
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    if dot > 0.9995:
        return _quat_norm((
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
            a[3] + t * (b[3] - a[3]),
        ))
    th0 = math.acos(min(1.0, dot))
    s0 = math.sin(th0 * (1.0 - t)) / math.sin(th0)
    s1 = math.sin(th0 * t) / math.sin(th0)
    return _quat_norm((
        s0 * a[0] + s1 * b[0],
        s0 * a[1] + s1 * b[1],
        s0 * a[2] + s1 * b[2],
        s0 * a[3] + s1 * b[3],
    ))


def _eval_scalar(track, sample):
    kfs = track["keyframes"]
    if not kfs:
        return 0.0
    if sample <= kfs[0][0]:
        return float(kfs[0][1])
    if sample >= kfs[-1][0]:
        return float(kfs[-1][1])
    idx = bisect.bisect_right(kfs, [sample, float("inf")]) - 1
    s0, v0 = kfs[idx]
    s1, v1 = kfs[idx + 1]
    if track.get("interpolation") == "step" or s1 <= s0:
        return float(v0)
    a = (sample - s0) / float(s1 - s0)
    return float(v0) + a * (float(v1) - float(v0))


def _eval_quat(track, sample):
    kfs = track["keyframes"]
    if not kfs:
        return (0.0, 0.0, 0.0, 1.0)
    if sample <= kfs[0][0]:
        return _quat_norm(kfs[0][1])
    if sample >= kfs[-1][0]:
        return _quat_norm(kfs[-1][1])
    idx = bisect.bisect_right(kfs, [sample, [2.0, 2.0, 2.0, 2.0]]) - 1
    s0, q0 = kfs[idx]
    s1, q1 = kfs[idx + 1]
    if track.get("interpolation") == "step" or s1 <= s0:
        return _quat_norm(q0)
    a = (sample - s0) / float(s1 - s0)
    return _quat_slerp(q0, q1, a)


def _setup_scene_from_glb(bpy, glb_path: str, rig: dict, camera_name: str):
    """Build a clean Blender scene exclusively from public avatar.glb + rig.json."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path, bone_heuristic="BLENDER")

    scene = bpy.context.scene
    # Reconstruct studio cameras from rig.json (including ORTHO projection & ortho_scale)
    cam_presets = rig.get("cameras", {})
    for cname, cdata in cam_presets.items():
        cam_data = bpy.data.cameras.new(cname)
        cam_data.type = str(cdata.get("projection", "ORTHO"))
        cam_data.ortho_scale = float(cdata.get("ortho_scale", 0.8636))
        cam_data.lens = float(cdata.get("blender_lens_mm", 50.0))
        cam_data.sensor_width = float(cdata.get("blender_sensor_mm", 36.0))
        cam_data.clip_start = float(cdata.get("near", 0.1))
        cam_data.clip_end = float(cdata.get("far", 100.0))
        cam_obj = bpy.data.objects.new(cname, cam_data)
        scene.collection.objects.link(cam_obj)
        if "blender_location" in cdata and "blender_euler_xyz" in cdata:
            cam_obj.location = tuple(cdata["blender_location"])
            cam_obj.rotation_mode = "XYZ"
            cam_obj.rotation_euler = tuple(cdata["blender_euler_xyz"])
        else:
            px, py, pz = cdata["position_gltf"]
            cam_obj.location = (px, -pz, py)
            cam_obj.rotation_mode = "XYZ"
            cam_obj.rotation_euler = (math.pi * 0.5, 0.0, -0.05236)

    # Reconstruct studio ambient world lighting from rig.json
    rdef = rig.get("render_defaults", {})
    if "world_bg_color" in rdef:
        world = bpy.data.worlds.new("StudioWorld")
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = tuple(rdef["world_bg_color"])
            bg.inputs[1].default_value = float(rdef.get("world_bg_strength", 0.39))
        scene.world = world

    # Reconstruct studio lights from rig.json
    light_presets = rig.get("lights", {})
    if light_presets:
        for lname, ldata in light_presets.items():
            lt = ldata.get("light_type", "AREA")
            ld = bpy.data.lights.new(lname, type=lt)
            ld.energy = float(ldata.get("energy", 30.0))
            ld.color = tuple(ldata.get("color_rgb", [1.0, 1.0, 1.0]))
            if lt == "AREA":
                ld.shape = str(ldata.get("shape", "DISK"))
                ld.size = float(ldata.get("size", 1.0))
            lo = bpy.data.objects.new(lname, ld)
            scene.collection.objects.link(lo)
            if "blender_location" in ldata and "blender_euler_xyz" in ldata:
                lo.location = tuple(ldata["blender_location"])
                lo.rotation_mode = "XYZ"
                lo.rotation_euler = tuple(ldata["blender_euler_xyz"])
            else:
                px, py, pz = ldata["position_gltf"]
                lo.location = (px, -pz, py)
    else:
        # Sensible 3-point fallback if rig.json has no custom lights
        for lname, loc, eul, energy, col in [
            ("Key", (0.73, -0.87, 1.15), (1.05, 0.0, 0.70), 56.0, (1.0, 0.94, 0.91)),
            ("Fill", (-0.78, -0.71, 0.72), (1.38, 0.0, -0.83), 26.0, (0.88, 0.92, 1.0)),
            ("Rim", (-0.38, 0.75, 0.95), (1.09, 0.0, -2.68), 37.0, (1.0, 0.86, 0.75)),
        ]:
            ld = bpy.data.lights.new(lname, type="AREA")
            ld.energy = energy
            ld.color = col
            ld.size = 0.85
            lo = bpy.data.objects.new(lname, ld)
            lo.location = loc
            lo.rotation_mode = "XYZ"
            lo.rotation_euler = eul
            scene.collection.objects.link(lo)

    if camera_name in bpy.data.objects:
        scene.camera = bpy.data.objects[camera_name]


def _find_armature(bpy, preferred_name: str):
    if preferred_name in bpy.data.objects and bpy.data.objects[preferred_name].type == "ARMATURE":
        return bpy.data.objects[preferred_name]
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            return obj
    raise RuntimeError(f"No armature found in Blender scene (expected {preferred_name!r}).")


def _build_mesh_lookup(bpy):
    lookup = {}
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            lookup[obj.name] = obj
            base = obj.name.split(".")[0] if obj.name.endswith(tuple(f".{i:03d}" for i in range(1, 20))) else obj.name
            lookup.setdefault(base, obj)
    return lookup


def _apply_pose_frame(bpy, arm, mesh_lookup, rig, perf, sample: float, glb_imported: bool):
    from mathutils import Quaternion  # type: ignore[import-not-found]

    bone_tracks = perf["tracks"]["bones"]
    morph_tracks = perf["tracks"]["morphs"]

    for bname, track in bone_tracks.items():
        if bname not in arm.pose.bones:
            continue
        pb = arm.pose.bones[bname]
        pb.rotation_mode = "QUATERNION"
        dx, dy, dz, dw = _eval_quat(track, sample)
        if not glb_imported:
            # In the Blender master, bone local basis matches StudioPoses local delta directly
            pb.rotation_quaternion = Quaternion((dw, dx, dy, dz))
        else:
            # In glTF-imported armature with bone_heuristic='BLENDER', check rest matrix alignment
            pb.rotation_quaternion = Quaternion((dw, dx, dy, dz))

    # Apply every morph channel across ALL bound meshes (including all 10 eye meshes for gaze!)
    morph_channels = rig.get("morph_channels", {})
    for ch_name, ch_spec in morph_channels.items():
        track = morph_tracks.get(ch_name)
        val = max(0.0, min(1.0, _eval_scalar(track, sample))) if track else float(ch_spec.get("default", 0.0))
        for binding in ch_spec.get("targets", []):
            m_obj = mesh_lookup.get(binding["mesh"])
            if m_obj is None or m_obj.data.shape_keys is None:
                continue
            kb = m_obj.data.shape_keys.key_blocks.get(binding["target"])
            if kb is not None:
                kb.value = val

    bpy.context.view_layer.update()


def main():
    import bpy  # type: ignore[import-not-found]

    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Usage: blender -b [master.blend] --python blender_worker.py -- --job <job.json>")
    user_args = argv[argv.index("--") + 1 :]
    if "--job" not in user_args:
        raise SystemExit("Missing --job <job.json> argument")
    job_path = Path(user_args[user_args.index("--job") + 1])
    job = json.loads(job_path.read_text(encoding="utf-8"))

    rig = json.loads(Path(job["rig_json"]).read_text(encoding="utf-8"))
    perf = json.loads(Path(job["performance_json"]).read_text(encoding="utf-8"))
    camera_name = str(job.get("camera", "half"))
    engine = str(job.get("engine", "eevee")).lower()
    samples = int(job.get("samples", 16))
    width, height = int(job["resolution"][0]), int(job["resolution"][1])
    fps = int(job.get("fps", 30))
    frames_dir = Path(job["frames_dir"])
    frames_dir.mkdir(parents=True, exist_ok=True)
    glb_imported = not bool(job.get("blend_master"))

    if glb_imported:
        _setup_scene_from_glb(bpy, job["avatar_glb"], rig, camera_name)

    scene = bpy.context.scene
    if camera_name in bpy.data.objects and bpy.data.objects[camera_name].type == "CAMERA":
        scene.camera = bpy.data.objects[camera_name]
    elif scene.camera is None:
        raise RuntimeError(f"Camera {camera_name!r} not found in scene.")

    # Apply studio render & color defaults
    rdef = rig.get("render_defaults", {})
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = str(rdef.get("view_transform", "Standard"))
    look_val = str(rdef.get("look", "None"))
    try:
        scene.view_settings.look = look_val
    except Exception:
        pass
    scene.view_settings.exposure = float(rdef.get("exposure", -2.05))

    if engine == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = samples

    arm = _find_armature(bpy, rig.get("armature_name", "Performer"))
    mesh_lookup = _build_mesh_lookup(bpy)

    clock = perf["clock"]
    sample_rate = int(clock["sample_rate"])
    total_samples = int(clock["total_samples"])
    duration_s = total_samples / float(sample_rate) if sample_rate > 0 else 0.0
    total_frames = max(1, int(round(duration_s * fps)))

    frame_indices = job.get("frame_indices")
    if frame_indices is None:
        indices = list(range(total_frames))
    else:
        indices = [int(i) for i in frame_indices if 0 <= int(i) < total_frames]

    rendered = 0
    for idx in indices:
        sample_pos = min(float(total_samples), ((idx + 0.5) / float(fps)) * sample_rate)
        _apply_pose_frame(bpy, arm, mesh_lookup, rig, perf, sample_pos, glb_imported)
        scene.frame_set(idx + 1)
        out_png = frames_dir / f"frame_{idx + 1:04d}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered += 1

    summary = {
        "rendered_frames": rendered,
        "total_frames": total_frames,
        "fps": fps,
        "resolution": [width, height],
        "engine": scene.render.engine,
        "camera": scene.camera.name if scene.camera else camera_name,
        "glb_imported": glb_imported,
    }
    print("PRESENTER3D_RENDER_SUMMARY_BEGIN")
    print(json.dumps(summary))
    print("PRESENTER3D_RENDER_SUMMARY_END")


if __name__ == "__main__":
    main()

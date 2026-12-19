"""Avatar pack loader, verifier, and builder from Blender master + runtime GLB."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pygltflib

from .errors import RigValidationError
from .math3d import (
    IDENTITY_XYZW,
    QuatXYZW,
    blender_object_euler_to_gltf_quat,
    blender_point_to_gltf,
    quat_angle_rad,
    quat_normalize,
    wxyz_to_xyzw,
)
from .schema import (
    BoneSpec,
    CameraPreset,
    EXPRESSION_CHANNEL_NAMES,
    GAZE_CHANNEL_NAMES,
    LightPreset,
    MOUTH_CHANNEL_NAMES,
    MorphChannelSpec,
    MorphTargetBinding,
    RIG_SCHEMA_VERSION,
    RigSpec,
)

DEFAULT_POSE_GRAPH: dict[str, list[str]] = {
    "fold": ["release"],
    "release": ["fold", "talk"],
    "talk": ["release", "unfurl", "beat"],
    "unfurl": ["talk", "openPalm.R"],
    "openPalm.R": ["unfurl"],
    "beat": ["talk"],
}

DEFAULT_EULER_LIMITS_RAD: dict[str, dict[str, tuple[float, float]]] = {
    "root": {"x": (-0.08, 0.08), "y": (-0.12, 0.12), "z": (-0.06, 0.06)},
    "chest": {"x": (-0.12, 0.12), "y": (-0.24, 0.24), "z": (-0.10, 0.10)},
    "neck": {"x": (-0.20, 0.22), "y": (-0.30, 0.30), "z": (-0.14, 0.14)},
    "head": {"x": (-0.26, 0.28), "y": (-0.42, 0.42), "z": (-0.18, 0.18)},
}

MOUTH_CLOSURE_RULES: dict[str, Any] = {
    "description": (
        "When mouthClose is engaged for bilabial seal (/b, p, m/ or silence), "
        "jawOpen, mouthFunnel, and mouthPucker must retract so upper and lower lips close cleanly. "
        "Manual smile overrides are attenuated during active bilabial closure."
    ),
    "close_channel": "mouthClose",
    "retract_channels": ["jawOpen", "mouthFunnel", "mouthPucker"],
    "max_residual_open_at_full_close": 0.03,
    "smile_attenuation_during_bilabial": 0.45,
}

COORDINATE_SYSTEM_V1: dict[str, Any] = {
    "up": "+Y",
    "forward": "+Z",
    "character_left": "+X",
    "viewer_right": "+X",
    "handedness": "right",
    "units": "meters",
    "quaternion_order": "xyzw",
    "bone_rotation_space": "bone_local_delta_over_gltf_rest",
    "gltf_composition": "q_gltf_local = q_gltf_rest * q_bone_local_delta_xyzw",
    "blender_composition": "pose_bone.rotation_quaternion = (w, x, y, z) from q_bone_local_delta_xyzw",
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _classify_morph_group(name: str) -> str:
    if name in ("eyeBlinkLeft", "eyeBlinkRight"):
        return "blink"
    if name in GAZE_CHANNEL_NAMES:
        return "gaze"
    if name in MOUTH_CHANNEL_NAMES and name != "mouthSmile":
        return "mouth"
    if name in EXPRESSION_CHANNEL_NAMES:
        return "expression"
    return "expression"


def inspect_glb_rig(glb_path: str | Path) -> tuple[dict[str, BoneSpec], dict[str, MorphChannelSpec], str]:
    """Read bones, rest glTF transforms, and morph target bindings from a GLB file."""
    p = Path(glb_path)
    if not p.exists():
        raise RigValidationError(f"GLB file not found: {p}")
    try:
        gltf = pygltflib.GLTF2().load(str(p))
    except Exception as exc:
        raise RigValidationError(f"Failed to parse GLB {p}: {exc}") from exc

    if not gltf.skins:
        raise RigValidationError(f"GLB {p} contains no skins/armature joints.")

    skin = gltf.skins[0]
    armature_name = skin.name or "Performer"
    joint_set = set(skin.joints or [])

    parent_by_node: dict[int, int] = {}
    for idx, node in enumerate(gltf.nodes):
        for child in node.children or []:
            parent_by_node[child] = idx

    bones: dict[str, BoneSpec] = {}
    for j_idx in skin.joints or []:
        node = gltf.nodes[j_idx]
        bname = node.name or f"joint_{j_idx}"
        p_idx = parent_by_node.get(j_idx)
        parent_name = gltf.nodes[p_idx].name if (p_idx is not None and p_idx in joint_set) else None
        t = tuple(float(x) for x in (node.translation or [0.0, 0.0, 0.0]))
        r = quat_normalize(node.rotation or IDENTITY_XYZW, canonical_w=False)
        s = tuple(float(x) for x in (node.scale or [1.0, 1.0, 1.0]))
        bones[bname] = BoneSpec(
            name=bname,
            parent=parent_name,
            rest_translation_gltf=(t[0], t[1], t[2]),
            rest_rotation_gltf_xyzw=r,
            rest_scale_gltf=(s[0], s[1], s[2]),
            euler_limits_rad=dict(DEFAULT_EULER_LIMITS_RAD.get(bname, {})),
        )

    channel_targets: dict[str, list[MorphTargetBinding]] = {}
    mesh_to_nodes: dict[int, list[str]] = {}
    for node in gltf.nodes:
        if node.mesh is not None:
            mesh_to_nodes.setdefault(node.mesh, []).append(node.name or f"mesh_{node.mesh}")

    for m_idx, mesh in enumerate(gltf.meshes):
        extras = mesh.extras if isinstance(mesh.extras, dict) else {}
        target_names = extras.get("targetNames")
        if not target_names:
            continue
        node_names = mesh_to_nodes.get(m_idx, [mesh.name or f"mesh_{m_idx}"])
        for n_name in node_names:
            for t_name in target_names:
                channel_targets.setdefault(str(t_name), []).append(
                    MorphTargetBinding(mesh=n_name, target=str(t_name))
                )

    morph_channels: dict[str, MorphChannelSpec] = {}
    for ch_name, bindings in sorted(channel_targets.items()):
        bindings_sorted = tuple(sorted(bindings, key=lambda b: (b.mesh, b.target)))
        morph_channels[ch_name] = MorphChannelSpec(
            name=ch_name,
            group=_classify_morph_group(ch_name),  # type: ignore[arg-type]
            targets=bindings_sorted,
            min_value=0.0,
            max_value=1.0,
            default_value=0.0,
            unit="weight",
        )

    if not morph_channels:
        raise RigValidationError(f"GLB {p} contains no named morph targets (extras.targetNames).")

    return bones, morph_channels, armature_name


def extract_blend_metadata(blend_path: str | Path, blender_exe: str | Path) -> dict[str, Any]:
    """Read StudioPoses.json, cameras, lights, and scene render defaults from a Blender master."""
    b_path = Path(blend_path)
    b_exe = Path(blender_exe)
    if not b_path.exists():
        raise RigValidationError(f"Blender master not found: {b_path}")
    if not b_exe.exists():
        raise RigValidationError(f"Blender executable not found: {b_exe}")

    probe_code = """
import bpy, json
scene = bpy.context.scene
data = {
    "poses_text": None,
    "cameras": {},
    "lights": {},
    "render_defaults": {
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "fps": scene.render.fps,
        "film_transparent": bool(scene.render.film_transparent),
        "view_transform": str(scene.view_settings.view_transform),
        "look": str(scene.view_settings.look),
        "exposure": float(scene.view_settings.exposure),
    },
}
if "StudioPoses.json" in bpy.data.texts:
    data["poses_text"] = bpy.data.texts["StudioPoses.json"].as_string()
if scene.world and scene.world.use_nodes:
    for node in scene.world.node_tree.nodes:
        if node.type == "BACKGROUND":
            data["render_defaults"]["world_bg_color"] = [float(x) for x in node.inputs[0].default_value]
            data["render_defaults"]["world_bg_strength"] = float(node.inputs[1].default_value)
            break
for obj in bpy.data.objects:
    if obj.type == "CAMERA":
        data["cameras"][obj.name] = {
            "projection": str(obj.data.type),
            "ortho_scale": float(obj.data.ortho_scale),
            "location": [float(x) for x in obj.location],
            "euler_xyz": [float(x) for x in obj.rotation_euler],
            "lens_mm": float(obj.data.lens),
            "sensor_mm": float(obj.data.sensor_width),
            "clip_start": float(obj.data.clip_start),
            "clip_end": float(obj.data.clip_end),
        }
    elif obj.type == "LIGHT":
        data["lights"][obj.name] = {
            "light_type": str(obj.data.type),
            "location": [float(x) for x in obj.location],
            "euler_xyz": [float(x) for x in obj.rotation_euler],
            "color_rgb": [float(x) for x in obj.data.color],
            "energy": float(obj.data.energy),
            "size": float(getattr(obj.data, "size", 1.0)),
            "shape": str(getattr(obj.data, "shape", "DISK")),
        }
print("PRESENTER3D_BLEND_META_BEGIN")
print(json.dumps(data, ensure_ascii=False))
print("PRESENTER3D_BLEND_META_END")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(probe_code)
        tmp_script = Path(tf.name)
    try:
        proc = subprocess.run(
            [str(b_exe), "-b", str(b_path), "--python", str(tmp_script), "--python-exit-code", "1"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    finally:
        tmp_script.unlink(missing_ok=True)

    if proc.returncode != 0:
        raise RigValidationError(
            f"Blender metadata extraction failed (exit {proc.returncode}): {proc.stderr[-600:]}"
        )

    out = proc.stdout
    begin = out.find("PRESENTER3D_BLEND_META_BEGIN")
    end = out.find("PRESENTER3D_BLEND_META_END")
    if begin == -1 or end == -1:
        raise RigValidationError("Blender metadata probe did not emit expected JSON markers.")
    payload = out[begin + len("PRESENTER3D_BLEND_META_BEGIN") : end].strip()
    return json.loads(payload)


def build_avatar_pack(
    glb_path: str | Path,
    output_dir: str | Path,
    *,
    blend_path: str | Path | None = None,
    blender_exe: str | Path | None = None,
    studio_poses: dict[str, Any] | None = None,
    avatar_id: str = "performer-v01",
    avatar_version: str = "1.0.0",
    overwrite: bool = False,
) -> tuple[RigSpec, Path]:
    """Build a self-contained runtime avatar pack (``avatar.glb`` + ``rig.json``)."""
    src_glb = Path(glb_path)
    out_dir = Path(output_dir)
    if not src_glb.exists():
        raise RigValidationError(f"Source GLB not found: {src_glb}")

    out_glb = out_dir / "avatar.glb"
    out_rig = out_dir / "rig.json"
    if not overwrite and (out_glb.exists() or out_rig.exists()):
        raise RigValidationError(
            f"Output avatar pack already exists in {out_dir}; pass overwrite=True or use a new directory."
        )

    bones, morph_channels, armature_name = inspect_glb_rig(src_glb)

    poses_raw: dict[str, dict[str, list[float]]] = {}
    cameras: dict[str, CameraPreset] = {}
    lights: dict[str, LightPreset] = {}
    render_defaults: dict[str, Any] = {
        "resolution": [1080, 1080],
        "fps": 30,
        "film_transparent": True,
        "view_transform": "Standard",
        "look": "None",
        "exposure": -2.05,
    }

    if blend_path is not None and blender_exe is not None:
        meta = extract_blend_metadata(blend_path, blender_exe)
        render_defaults = meta.get("render_defaults", render_defaults)
        if meta.get("poses_text"):
            parsed_poses = json.loads(meta["poses_text"])
            poses_raw = parsed_poses.get("poses", {})
        for cname, cdata in meta.get("cameras", {}).items():
            loc_b = tuple(float(x) for x in cdata["location"])
            eul_b = tuple(float(x) for x in cdata["euler_xyz"])
            lens_mm = float(cdata.get("lens_mm", 50.0))
            sensor_mm = float(cdata.get("sensor_mm", 36.0))
            fov_y_deg = 2.0 * math.degrees(math.atan(sensor_mm / (2.0 * lens_mm)))
            cameras[cname] = CameraPreset(
                name=cname,
                position_gltf=blender_point_to_gltf(loc_b),
                rotation_gltf_xyzw=blender_object_euler_to_gltf_quat(eul_b),
                fov_y_deg=fov_y_deg,
                projection=str(cdata.get("projection", "ORTHO")),
                ortho_scale=float(cdata.get("ortho_scale", 0.8636)),
                near=float(cdata.get("clip_start", 0.1)),
                far=float(cdata.get("clip_end", 100.0)),
                suppress_large_gestures=(cname == "close"),
                blender_location=(loc_b[0], loc_b[1], loc_b[2]),
                blender_euler_xyz=(eul_b[0], eul_b[1], eul_b[2]),
                blender_lens_mm=lens_mm,
                blender_sensor_mm=sensor_mm,
            )
        for lname, ldata in meta.get("lights", {}).items():
            loc_b = tuple(float(x) for x in ldata["location"])
            eul_b = tuple(float(x) for x in ldata["euler_xyz"])
            col = tuple(float(x) for x in ldata["color_rgb"])
            lights[lname] = LightPreset(
                name=lname,
                light_type=str(ldata.get("light_type", "AREA")),
                position_gltf=blender_point_to_gltf(loc_b),
                rotation_gltf_xyzw=blender_object_euler_to_gltf_quat(eul_b),
                color_rgb=(col[0], col[1], col[2]),
                energy=float(ldata.get("energy", 10.0)),
                size=float(ldata.get("size", 1.0)),
                shape=str(ldata.get("shape", "DISK")),
                blender_location=(loc_b[0], loc_b[1], loc_b[2]),
                blender_euler_xyz=(eul_b[0], eul_b[1], eul_b[2]),
            )

    if studio_poses is not None:
        poses_raw = studio_poses.get("poses", studio_poses)

    poses: dict[str, dict[str, QuatXYZW]] = {}
    if poses_raw:
        for pname, bmap in poses_raw.items():
            poses[pname] = {}
            for bname, q_wxyz in bmap.items():
                if bname not in bones:
                    raise RigValidationError(f"StudioPoses references bone {bname!r} absent from GLB.")
                poses[pname][bname] = wxyz_to_xyzw(q_wxyz, canonical_w=True)
    else:
        poses["fold"] = {
            b: IDENTITY_XYZW
            for b in ("upper_arm.L", "forearm.L", "hand.L", "upper_arm.R", "forearm.R", "hand.R")
            if b in bones
        }

    pose_graph = {
        k: [nb for nb in v if nb in poses]
        for k, v in DEFAULT_POSE_GRAPH.items()
        if k in poses
    }
    for pname in poses:
        pose_graph.setdefault(pname, [])

    if not cameras:
        cameras["half"] = CameraPreset(
            name="half",
            position_gltf=(-0.167, 0.408, 3.236),
            rotation_gltf_xyzw=quat_normalize((0.0, -0.026177, 0.0, 0.999657)),
            fov_y_deg=39.5978,
            near=0.1,
            far=100.0,
            suppress_large_gestures=False,
        )
        cameras["close"] = CameraPreset(
            name="close",
            position_gltf=(-0.167, 0.540, 3.239),
            rotation_gltf_xyzw=quat_normalize((0.0, -0.026177, 0.0, 0.999657)),
            fov_y_deg=39.5978,
            near=0.1,
            far=100.0,
            suppress_large_gestures=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if src_glb.resolve() != out_glb.resolve():
        shutil.copy2(src_glb, out_glb)
    glb_hash = sha256_file(out_glb)

    rig = RigSpec(
        schema_version=RIG_SCHEMA_VERSION,
        avatar_id=avatar_id,
        avatar_version=avatar_version,
        avatar_glb="avatar.glb",
        avatar_glb_sha256=glb_hash,
        armature_name=armature_name,
        default_pose="fold" if "fold" in poses else next(iter(poses)),
        coordinate_system=dict(COORDINATE_SYSTEM_V1),
        morph_channels=morph_channels,
        bones=bones,
        poses=poses,
        pose_graph=pose_graph,
        cameras=cameras,
        lights=lights,
        mouth_closure_rules=dict(MOUTH_CLOSURE_RULES),
        render_defaults=render_defaults,
    )
    rig.save(out_rig)
    verify_avatar_pack(out_dir)
    return rig, out_dir


def verify_avatar_pack(pack_dir: str | Path) -> RigSpec:
    """Verify that ``rig.json`` and ``avatar.glb`` inside an avatar pack match completely."""
    p = Path(pack_dir)
    rig_path = p if p.is_file() else (p / "rig.json")
    rig = RigSpec.load(rig_path)
    base_dir = rig_path.parent
    glb_path = base_dir / rig.avatar_glb
    if not glb_path.exists():
        raise RigValidationError(f"Avatar pack missing GLB file: {glb_path}")
    actual_hash = sha256_file(glb_path)
    if rig.avatar_glb_sha256 and actual_hash != rig.avatar_glb_sha256:
        raise RigValidationError(
            f"avatar.glb SHA-256 mismatch: expected {rig.avatar_glb_sha256[:12]}..., got {actual_hash[:12]}..."
        )
    glb_bones, glb_morphs, _ = inspect_glb_rig(glb_path)
    for bname, bspec in rig.bones.items():
        if bname not in glb_bones:
            raise RigValidationError(f"rig.json bone {bname!r} missing from avatar.glb.")
        angle = quat_angle_rad(bspec.rest_rotation_gltf_xyzw, glb_bones[bname].rest_rotation_gltf_xyzw)
        if angle > 1e-2:
            raise RigValidationError(
                f"rig.json rest rotation for bone {bname!r} diverges from avatar.glb by {math.degrees(angle):.3f} deg."
            )
    for ch_name, ch_spec in rig.morph_channels.items():
        if ch_name not in glb_morphs:
            raise RigValidationError(f"rig.json morph channel {ch_name!r} missing from avatar.glb.")
        glb_set = {(b.mesh, b.target) for b in glb_morphs[ch_name].targets}
        for binding in ch_spec.targets:
            if (binding.mesh, binding.target) not in glb_set:
                raise RigValidationError(
                    f"rig.json morph target ({binding.mesh}, {binding.target}) missing from avatar.glb."
                )
    return rig


def load_rig(path: str | Path | RigSpec | None = None) -> RigSpec:
    """Load a ``RigSpec`` from a path, avatar-pack directory, existing instance, or generic default."""
    if path is None:
        return default_rig()
    if isinstance(path, RigSpec):
        path.validate()
        return path
    p = Path(path)
    rig_file = p / "rig.json" if p.is_dir() else p
    return RigSpec.load(rig_file)


def default_rig() -> RigSpec:
    """Return a generic, asset-free Performer-compatible ``RigSpec`` for offline SDK calls & tests.

    Contains no private model paths, binary assets, or studio-calibrated pose overrides;
    pass a local avatar pack directory to ``drive(..., rig=pack_dir)`` for production character playback.
    """
    face_channels = (
        "jawOpen",
        "mouthClose",
        "mouthFunnel",
        "mouthPucker",
        "mouthStretch",
        "mouthSmile",
        "mouthLowerIn",
        "mouthUpperUp",
        "browInnerUp",
        "browDown",
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "cheekRaise",
    )
    eye_meshes = (
        "Bright reflex.L",
        "Bright reflex.R",
        "Iris border.L",
        "Iris border.R",
        "Iris.L",
        "Iris.R",
        "Pupil.L",
        "Pupil.R",
        "Soft reflex.L",
        "Soft reflex.R",
    )
    morphs: dict[str, MorphChannelSpec] = {}
    for ch in face_channels:
        morphs[ch] = MorphChannelSpec(
            name=ch,
            group=_classify_morph_group(ch),  # type: ignore[arg-type]
            targets=(MorphTargetBinding(mesh="Face", target=ch),),
        )
    for ch in GAZE_CHANNEL_NAMES:
        morphs[ch] = MorphChannelSpec(
            name=ch,
            group="gaze",
            targets=tuple(MorphTargetBinding(mesh=m, target=ch) for m in eye_meshes),
        )

    bone_parents: list[tuple[str, str | None]] = [
        ("root", None),
        ("chest", "root"),
        ("neck", "chest"),
        ("head", "neck"),
        ("upper_arm.L", "chest"),
        ("forearm.L", "upper_arm.L"),
        ("hand.L", "forearm.L"),
        ("upper_arm.R", "chest"),
        ("forearm.R", "upper_arm.R"),
        ("hand.R", "forearm.R"),
    ]
    bones = {
        b: BoneSpec(
            name=b,
            parent=parent,
            rest_translation_gltf=(0.0, 0.0, 0.0),
            rest_rotation_gltf_xyzw=IDENTITY_XYZW,
            euler_limits_rad=dict(DEFAULT_EULER_LIMITS_RAD.get(b, {})),
        )
        for b, parent in bone_parents
    }

    arm_bones = ("upper_arm.L", "forearm.L", "hand.L", "upper_arm.R", "forearm.R", "hand.R")
    # Generic placeholder pose deltas for asset-free dry runs (distinct per named pose)
    poses: dict[str, dict[str, QuatXYZW]] = {
        "fold": {b: IDENTITY_XYZW for b in arm_bones},
        "release": {
            **{b: IDENTITY_XYZW for b in arm_bones},
            "forearm.R": quat_normalize((0.0, 0.0, -0.14, 0.99)),
            "forearm.L": quat_normalize((0.0, 0.0, 0.14, 0.99)),
        },
        "talk": {
            **{b: IDENTITY_XYZW for b in arm_bones},
            "forearm.R": quat_normalize((-0.15, 0.0, -0.28, 0.948)),
            "forearm.L": quat_normalize((-0.10, 0.0, 0.28, 0.955)),
        },
        "unfurl": {
            **{b: IDENTITY_XYZW for b in arm_bones},
            "forearm.R": quat_normalize((-0.10, 0.0, -0.45, 0.887)),
            "hand.R": quat_normalize((0.20, 0.15, -0.30, 0.92)),
            "forearm.L": quat_normalize((-0.10, 0.0, 0.28, 0.955)),
        },
        "openPalm.R": {
            **{b: IDENTITY_XYZW for b in arm_bones},
            "forearm.R": quat_normalize((0.25, 0.0, -0.58, 0.775)),
            "hand.R": quat_normalize((0.18, -0.06, -0.45, 0.873)),
            "forearm.L": quat_normalize((-0.10, 0.0, 0.28, 0.955)),
        },
        "beat": {
            **{b: IDENTITY_XYZW for b in arm_bones},
            "forearm.R": quat_normalize((0.02, -0.03, -0.48, 0.876)),
            "hand.R": quat_normalize((-0.20, 0.10, -0.05, 0.973)),
            "forearm.L": quat_normalize((-0.10, 0.0, 0.28, 0.955)),
        },
    }

    cameras = {
        "half": CameraPreset(
            name="half",
            position_gltf=(-0.167, 0.408, 3.236),
            rotation_gltf_xyzw=quat_normalize((0.0, -0.026177, 0.0, 0.999657)),
            fov_y_deg=39.5978,
            suppress_large_gestures=False,
        ),
        "close": CameraPreset(
            name="close",
            position_gltf=(-0.167, 0.540, 3.239),
            rotation_gltf_xyzw=quat_normalize((0.0, -0.026177, 0.0, 0.999657)),
            fov_y_deg=39.5978,
            projection="ORTHO",
            ortho_scale=0.578,
            suppress_large_gestures=True,
        ),
    }

    return RigSpec(
        schema_version=RIG_SCHEMA_VERSION,
        avatar_id="presenter3d-generic",
        avatar_version="1.0.0",
        avatar_glb="avatar.glb",
        avatar_glb_sha256="",
        armature_name="Performer",
        default_pose="fold",
        coordinate_system=dict(COORDINATE_SYSTEM_V1),
        morph_channels=morphs,
        bones=bones,
        poses=poses,
        pose_graph={k: list(v) for k, v in DEFAULT_POSE_GRAPH.items()},
        cameras=cameras,
        lights={},
        mouth_closure_rules=dict(MOUTH_CLOSURE_RULES),
    )

"""Versioned data contracts for ``rig.json`` and ``performance.json`` plus sample-clock evaluation."""

from __future__ import annotations

import bisect
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .errors import CueValidationError, RigValidationError, VersionCompatibilityError
from .math3d import (
    IDENTITY_XYZW,
    QuatXYZW,
    blender_delta_to_gltf_local,
    clamp,
    is_unit_quat,
    quat_normalize,
    quat_slerp,
)

RIG_SCHEMA_VERSION = "1.0.0"
PERFORMANCE_SCHEMA_VERSION = "1.0.0"

SUPPORTED_RIG_MAJOR = 1
SUPPORTED_PERFORMANCE_MAJOR = 1

MOUTH_CHANNEL_NAMES = (
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthStretch",
    "mouthSmile",
    "mouthLowerIn",
    "mouthUpperUp",
)

EXPRESSION_CHANNEL_NAMES = (
    "mouthSmile",
    "browInnerUp",
    "browDown",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "cheekRaise",
)

GAZE_CHANNEL_NAMES = (
    "lookLeft",
    "lookRight",
    "lookUp",
    "lookDown",
)

SPEECH_LIP_CHANNELS = (
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthStretch",
    "mouthLowerIn",
    "mouthUpperUp",
)


def _major_version(ver: str) -> int:
    try:
        return int(str(ver).split(".", 1)[0])
    except (ValueError, IndexError) as exc:
        raise VersionCompatibilityError(f"Malformed semantic version: {ver!r}") from exc


@dataclass(frozen=True)
class MorphTargetBinding:
    mesh: str
    target: str


@dataclass(frozen=True)
class MorphChannelSpec:
    name: str
    group: Literal["mouth", "expression", "gaze", "blink"]
    targets: tuple[MorphTargetBinding, ...]
    min_value: float = 0.0
    max_value: float = 1.0
    default_value: float = 0.0
    unit: str = "weight"

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "min": self.min_value,
            "max": self.max_value,
            "default": self.default_value,
            "unit": self.unit,
            "targets": [{"mesh": t.mesh, "target": t.target} for t in self.targets],
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "MorphChannelSpec":
        targets = tuple(
            MorphTargetBinding(mesh=str(t["mesh"]), target=str(t["target"]))
            for t in data.get("targets", [])
        )
        if not targets:
            raise RigValidationError(f"Morph channel {name!r} has no mesh target bindings.")
        return cls(
            name=name,
            group=data.get("group", "expression"),
            targets=targets,
            min_value=float(data.get("min", 0.0)),
            max_value=float(data.get("max", 1.0)),
            default_value=float(data.get("default", 0.0)),
            unit=str(data.get("unit", "weight")),
        )


@dataclass(frozen=True)
class BoneSpec:
    name: str
    parent: str | None
    rest_translation_gltf: tuple[float, float, float]
    rest_rotation_gltf_xyzw: QuatXYZW
    rest_scale_gltf: tuple[float, float, float] = (1.0, 1.0, 1.0)
    euler_limits_rad: dict[str, tuple[float, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent": self.parent,
            "rest_translation_gltf": [round(v, 6) for v in self.rest_translation_gltf],
            "rest_rotation_gltf_xyzw": [round(v, 6) for v in self.rest_rotation_gltf_xyzw],
            "rest_scale_gltf": [round(v, 6) for v in self.rest_scale_gltf],
            "euler_limits_rad": {k: [round(v[0], 5), round(v[1], 5)] for k, v in self.euler_limits_rad.items()},
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "BoneSpec":
        rot = tuple(float(v) for v in data.get("rest_rotation_gltf_xyzw", IDENTITY_XYZW))
        if not is_unit_quat(rot):
            raise RigValidationError(f"Bone {name!r} has non-unit rest_rotation_gltf_xyzw: {rot}")
        trans = tuple(float(v) for v in data.get("rest_translation_gltf", (0.0, 0.0, 0.0)))
        scale = tuple(float(v) for v in data.get("rest_scale_gltf", (1.0, 1.0, 1.0)))
        limits = {
            k: (float(v[0]), float(v[1]))
            for k, v in data.get("euler_limits_rad", {}).items()
        }
        return cls(
            name=name,
            parent=data.get("parent"),
            rest_translation_gltf=(trans[0], trans[1], trans[2]),
            rest_rotation_gltf_xyzw=quat_normalize(rot),
            rest_scale_gltf=(scale[0], scale[1], scale[2]),
            euler_limits_rad=limits,
        )


@dataclass(frozen=True)
class CameraPreset:
    name: str
    position_gltf: tuple[float, float, float]
    rotation_gltf_xyzw: QuatXYZW
    fov_y_deg: float
    projection: str = "ORTHO"
    ortho_scale: float = 0.8636
    near: float = 0.1
    far: float = 100.0
    suppress_large_gestures: bool = False
    blender_location: tuple[float, float, float] | None = None
    blender_euler_xyz: tuple[float, float, float] | None = None
    blender_lens_mm: float = 50.0
    blender_sensor_mm: float = 36.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "projection": self.projection,
            "ortho_scale": round(self.ortho_scale, 6),
            "position_gltf": [round(v, 6) for v in self.position_gltf],
            "rotation_gltf_xyzw": [round(v, 6) for v in self.rotation_gltf_xyzw],
            "fov_y_deg": round(self.fov_y_deg, 4),
            "near": self.near,
            "far": self.far,
            "suppress_large_gestures": self.suppress_large_gestures,
            "blender_lens_mm": self.blender_lens_mm,
            "blender_sensor_mm": self.blender_sensor_mm,
        }
        if self.blender_location is not None:
            d["blender_location"] = [round(v, 6) for v in self.blender_location]
        if self.blender_euler_xyz is not None:
            d["blender_euler_xyz"] = [round(v, 6) for v in self.blender_euler_xyz]
        return d

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "CameraPreset":
        pos = tuple(float(v) for v in data["position_gltf"])
        rot = quat_normalize(tuple(float(v) for v in data["rotation_gltf_xyzw"]))
        bl_loc = tuple(float(v) for v in data["blender_location"]) if "blender_location" in data else None
        bl_eul = tuple(float(v) for v in data["blender_euler_xyz"]) if "blender_euler_xyz" in data else None
        return cls(
            name=name,
            position_gltf=(pos[0], pos[1], pos[2]),
            rotation_gltf_xyzw=rot,
            fov_y_deg=float(data["fov_y_deg"]),
            projection=str(data.get("projection", "ORTHO")),
            ortho_scale=float(data.get("ortho_scale", 0.8636)),
            near=float(data.get("near", 0.1)),
            far=float(data.get("far", 100.0)),
            suppress_large_gestures=bool(data.get("suppress_large_gestures", False)),
            blender_location=(bl_loc[0], bl_loc[1], bl_loc[2]) if bl_loc else None,
            blender_euler_xyz=(bl_eul[0], bl_eul[1], bl_eul[2]) if bl_eul else None,
            blender_lens_mm=float(data.get("blender_lens_mm", 50.0)),
            blender_sensor_mm=float(data.get("blender_sensor_mm", 36.0)),
        )


@dataclass(frozen=True)
class LightPreset:
    name: str
    light_type: str
    position_gltf: tuple[float, float, float]
    rotation_gltf_xyzw: QuatXYZW
    color_rgb: tuple[float, float, float]
    energy: float
    size: float = 1.0
    shape: str = "DISK"
    blender_location: tuple[float, float, float] | None = None
    blender_euler_xyz: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "light_type": self.light_type,
            "position_gltf": [round(v, 6) for v in self.position_gltf],
            "rotation_gltf_xyzw": [round(v, 6) for v in self.rotation_gltf_xyzw],
            "color_rgb": [round(v, 4) for v in self.color_rgb],
            "energy": round(self.energy, 3),
            "size": round(self.size, 4),
            "shape": self.shape,
        }
        if self.blender_location is not None:
            d["blender_location"] = [round(v, 6) for v in self.blender_location]
        if self.blender_euler_xyz is not None:
            d["blender_euler_xyz"] = [round(v, 6) for v in self.blender_euler_xyz]
        return d

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "LightPreset":
        pos = tuple(float(v) for v in data["position_gltf"])
        rot = quat_normalize(tuple(float(v) for v in data["rotation_gltf_xyzw"]))
        col = tuple(float(v) for v in data["color_rgb"])
        bl_loc = tuple(float(v) for v in data["blender_location"]) if "blender_location" in data else None
        bl_eul = tuple(float(v) for v in data["blender_euler_xyz"]) if "blender_euler_xyz" in data else None
        return cls(
            name=name,
            light_type=str(data.get("light_type", "AREA")),
            position_gltf=(pos[0], pos[1], pos[2]),
            rotation_gltf_xyzw=rot,
            color_rgb=(col[0], col[1], col[2]),
            energy=float(data.get("energy", 10.0)),
            size=float(data.get("size", 1.0)),
            shape=str(data.get("shape", "DISK")),
            blender_location=(bl_loc[0], bl_loc[1], bl_loc[2]) if bl_loc else None,
            blender_euler_xyz=(bl_eul[0], bl_eul[1], bl_eul[2]) if bl_eul else None,
        )


@dataclass
class RigSpec:
    """Normalized, versioned character rig descriptor (``rig.json``)."""

    schema_version: str
    avatar_id: str
    avatar_version: str
    avatar_glb: str
    avatar_glb_sha256: str
    armature_name: str
    default_pose: str
    coordinate_system: dict[str, Any]
    morph_channels: dict[str, MorphChannelSpec]
    bones: dict[str, BoneSpec]
    poses: dict[str, dict[str, QuatXYZW]]
    pose_graph: dict[str, list[str]]
    cameras: dict[str, CameraPreset]
    lights: dict[str, LightPreset] = field(default_factory=dict)
    mouth_closure_rules: dict[str, Any] = field(default_factory=dict)
    render_defaults: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if _major_version(self.schema_version) != SUPPORTED_RIG_MAJOR:
            raise VersionCompatibilityError(
                f"Unsupported rig.json schema_version {self.schema_version!r}; expected major {SUPPORTED_RIG_MAJOR}."
            )
        if not self.avatar_id or not self.avatar_version:
            raise RigValidationError("rig.json must define non-empty avatar_id and avatar_version.")
        if Path(self.avatar_glb).is_absolute():
            raise RigValidationError(
                f"rig.json avatar_glb must be a relative filename, not an absolute path: {self.avatar_glb!r}"
            )
        if self.default_pose not in self.poses:
            raise RigValidationError(f"default_pose {self.default_pose!r} not found in poses.")
        for pose_name, bone_map in self.poses.items():
            for bname, q in bone_map.items():
                if bname not in self.bones:
                    raise RigValidationError(f"Pose {pose_name!r} references unknown bone {bname!r}.")
                if not is_unit_quat(q):
                    raise RigValidationError(f"Pose {pose_name!r} bone {bname!r} quaternion is not unit length.")
        for pose_name, neighbors in self.pose_graph.items():
            if pose_name not in self.poses:
                raise RigValidationError(f"pose_graph key {pose_name!r} not found in poses.")
            for nb in neighbors:
                if nb not in self.poses:
                    raise RigValidationError(f"pose_graph edge {pose_name!r}->{nb!r} points to unknown pose.")

    def shortest_pose_path(self, start_pose: str, target_pose: str) -> list[str]:
        """Compute safe intermediate pose sequence via BFS on ``pose_graph``."""
        if start_pose not in self.poses:
            raise CueValidationError(f"Unknown pose: {start_pose!r}. Available: {sorted(self.poses)}")
        if target_pose not in self.poses:
            raise CueValidationError(f"Unknown pose: {target_pose!r}. Available: {sorted(self.poses)}")
        if start_pose == target_pose:
            return [start_pose]
        visited = {start_pose}
        queue: list[list[str]] = [[start_pose]]
        while queue:
            path = queue.pop(0)
            node = path[-1]
            for nb in self.pose_graph.get(node, []):
                if nb == target_pose:
                    return path + [nb]
                if nb not in visited:
                    visited.add(nb)
                    queue.append(path + [nb])
        return [start_pose, target_pose]

    def gltf_bone_rotation(self, bone_name: str, delta_xyzw: QuatXYZW) -> QuatXYZW:
        """Convert a bone-local delta quaternion to final glTF joint node local rotation."""
        if bone_name not in self.bones:
            raise RigValidationError(f"Unknown bone {bone_name!r}")
        return blender_delta_to_gltf_local(self.bones[bone_name].rest_rotation_gltf_xyzw, delta_xyzw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "avatar_id": self.avatar_id,
            "avatar_version": self.avatar_version,
            "avatar_glb": self.avatar_glb,
            "avatar_glb_sha256": self.avatar_glb_sha256,
            "armature_name": self.armature_name,
            "default_pose": self.default_pose,
            "coordinate_system": self.coordinate_system,
            "morph_channels": {k: v.to_dict() for k, v in self.morph_channels.items()},
            "bones": {k: v.to_dict() for k, v in self.bones.items()},
            "poses": {
                pname: {
                    bname: {
                        "delta_rotation_xyzw": [round(v, 6) for v in q],
                        "gltf_rotation_xyzw": [round(v, 6) for v in self.gltf_bone_rotation(bname, q)],
                    }
                    for bname, q in bmap.items()
                }
                for pname, bmap in self.poses.items()
            },
            "pose_graph": self.pose_graph,
            "cameras": {k: v.to_dict() for k, v in self.cameras.items()},
            "lights": {k: v.to_dict() for k, v in self.lights.items()},
            "mouth_closure_rules": self.mouth_closure_rules,
            "render_defaults": self.render_defaults,
        }

    def save(self, path: str | Path) -> Path:
        self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RigSpec":
        try:
            schema_version = str(data["schema_version"])
            morphs = {k: MorphChannelSpec.from_dict(k, v) for k, v in data["morph_channels"].items()}
            bones = {k: BoneSpec.from_dict(k, v) for k, v in data["bones"].items()}
            poses: dict[str, dict[str, QuatXYZW]] = {}
            for pname, bmap in data["poses"].items():
                poses[pname] = {}
                for bname, entry in bmap.items():
                    q_raw = entry["delta_rotation_xyzw"] if isinstance(entry, dict) else entry
                    poses[pname][bname] = quat_normalize(tuple(float(x) for x in q_raw))
            cameras = {k: CameraPreset.from_dict(k, v) for k, v in data.get("cameras", {}).items()}
            lights = {k: LightPreset.from_dict(k, v) for k, v in data.get("lights", {}).items()}
            spec = cls(
                schema_version=schema_version,
                avatar_id=str(data["avatar_id"]),
                avatar_version=str(data["avatar_version"]),
                avatar_glb=str(data["avatar_glb"]),
                avatar_glb_sha256=str(data.get("avatar_glb_sha256", "")),
                armature_name=str(data.get("armature_name", "Performer")),
                default_pose=str(data.get("default_pose", "fold")),
                coordinate_system=dict(data.get("coordinate_system", {})),
                morph_channels=morphs,
                bones=bones,
                poses=poses,
                pose_graph={k: [str(x) for x in v] for k, v in data.get("pose_graph", {}).items()},
                cameras=cameras,
                lights=lights,
                mouth_closure_rules=dict(data.get("mouth_closure_rules", {})),
                render_defaults=dict(data.get("render_defaults", {})),
            )
        except KeyError as exc:
            raise RigValidationError(f"Missing required field in rig.json: {exc}") from exc
        spec.validate()
        return spec

    @classmethod
    def load(cls, path: str | Path) -> "RigSpec":
        p = Path(path)
        if not p.exists():
            raise RigValidationError(f"rig.json not found: {p}")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RigValidationError(f"Invalid JSON in {p}: {exc}") from exc
        return cls.from_dict(raw)


@dataclass(frozen=True)
class WordToken:
    index: int
    text: str
    start_sample: int
    end_sample: int
    confidence: float
    source: str = "asr"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WordToken":
        return cls(
            index=int(data["index"]),
            text=str(data["text"]),
            start_sample=int(data["start_sample"]),
            end_sample=int(data["end_sample"]),
            confidence=float(data["confidence"]),
            source=str(data.get("source", "asr")),
        )


@dataclass(frozen=True)
class ArticulatorySegment:
    start_sample: int
    end_sample: int
    viseme: str
    label: str
    confidence: float
    energy: float = 0.0
    source: str = "acoustic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "viseme": self.viseme,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "energy": round(self.energy, 4),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArticulatorySegment":
        return cls(
            start_sample=int(data["start_sample"]),
            end_sample=int(data["end_sample"]),
            viseme=str(data["viseme"]),
            label=str(data["label"]),
            confidence=float(data["confidence"]),
            energy=float(data.get("energy", 0.0)),
            source=str(data.get("source", "acoustic")),
        )


@dataclass(frozen=True)
class ProsodyBeat:
    sample: int
    strength: float
    kind: str = "stress"

    def to_dict(self) -> dict[str, Any]:
        return {"sample": self.sample, "strength": round(self.strength, 4), "kind": self.kind}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProsodyBeat":
        return cls(
            sample=int(data["sample"]),
            strength=float(data["strength"]),
            kind=str(data.get("kind", "stress")),
        )


@dataclass(frozen=True)
class ReviewSpan:
    start_sample: int
    end_sample: int
    reason: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "reason": self.reason,
            "confidence": round(self.confidence, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewSpan":
        return cls(
            start_sample=int(data["start_sample"]),
            end_sample=int(data["end_sample"]),
            reason=str(data["reason"]),
            confidence=float(data["confidence"]),
        )


@dataclass
class Cue:
    """Declarative performance directive anchored by sample position or aligned word.

    Supported ``kind`` values:
      - ``pose`` / ``gesture``: target named pose (e.g. ``fold``, ``talk``, ``openPalm.R``, ``beat``)
      - ``expression``: expression preset or morph channel (e.g. ``smile``, ``browInnerUp``, ``browDown``, ``cheekRaise``, ``blink``)
      - ``gaze``: target direction (``center``, ``left``, ``right``, ``up``, ``down`` or ``[yaw, pitch]``)
      - ``nod``: emphasis head nod
      - ``turn``: head/chest yaw turn (``left``, ``right``, ``center``)
      - ``emphasis``: combined stress nod + brow lift + optional beat gesture
      - ``camera``: advisory framing hint (``half``, ``close``, ``turn``)
    """

    kind: str
    target: str | None = None
    start_sample: int | None = None
    end_sample: int | None = None
    at_word: str | None = None
    word_occurrence: int = 0
    word_offset_samples: int = 0
    duration_samples: int | None = None
    intensity: float = 1.0
    direction: str | None = None
    blend_in_samples: int | None = None
    blend_out_samples: int | None = None
    resolved_start_sample: int | None = None
    resolved_end_sample: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "intensity": round(float(self.intensity), 4)}
        for k in (
            "target",
            "start_sample",
            "end_sample",
            "at_word",
            "duration_samples",
            "direction",
            "blend_in_samples",
            "blend_out_samples",
            "resolved_start_sample",
            "resolved_end_sample",
        ):
            val = getattr(self, k)
            if val is not None:
                d[k] = val
        if self.at_word is not None:
            d["word_occurrence"] = self.word_occurrence
            if self.word_offset_samples:
                d["word_offset_samples"] = self.word_offset_samples
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any] | "Cue") -> "Cue":
        if isinstance(data, Cue):
            return data
        if not isinstance(data, dict):
            raise CueValidationError(f"Cue must be a dict or Cue instance, got {type(data).__name__}")
        if "kind" not in data:
            raise CueValidationError("Cue is missing required field 'kind'.")
        return cls(
            kind=str(data["kind"]),
            target=str(data["target"]) if data.get("target") is not None else None,
            start_sample=int(data["start_sample"]) if data.get("start_sample") is not None else None,
            end_sample=int(data["end_sample"]) if data.get("end_sample") is not None else None,
            at_word=str(data["at_word"]) if data.get("at_word") is not None else None,
            word_occurrence=int(data.get("word_occurrence", 0)),
            word_offset_samples=int(data.get("word_offset_samples", 0)),
            duration_samples=int(data["duration_samples"]) if data.get("duration_samples") is not None else None,
            intensity=float(data.get("intensity", 1.0)),
            direction=str(data["direction"]) if data.get("direction") is not None else None,
            blend_in_samples=int(data["blend_in_samples"]) if data.get("blend_in_samples") is not None else None,
            blend_out_samples=int(data["blend_out_samples"]) if data.get("blend_out_samples") is not None else None,
            resolved_start_sample=int(data["resolved_start_sample"]) if data.get("resolved_start_sample") is not None else None,
            resolved_end_sample=int(data["resolved_end_sample"]) if data.get("resolved_end_sample") is not None else None,
        )


@dataclass
class ScalarTrack:
    """Sample-clocked scalar animation track."""

    keyframes: list[tuple[int, float]]
    interpolation: Literal["linear", "step"] = "linear"
    unit: str = "weight"

    def evaluate(self, sample: float) -> float:
        if not self.keyframes:
            return 0.0
        if sample <= self.keyframes[0][0]:
            return self.keyframes[0][1]
        if sample >= self.keyframes[-1][0]:
            return self.keyframes[-1][1]
        idx = bisect.bisect_right(self.keyframes, (sample, float("inf"))) - 1
        s0, v0 = self.keyframes[idx]
        s1, v1 = self.keyframes[idx + 1]
        if self.interpolation == "step" or s1 <= s0:
            return v0
        alpha = (sample - s0) / (s1 - s0)
        return v0 + alpha * (v1 - v0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "interpolation": self.interpolation,
            "unit": self.unit,
            "keyframes": [[int(s), round(float(v), 5)] for s, v in self.keyframes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScalarTrack":
        kfs = [(int(pair[0]), float(pair[1])) for pair in data.get("keyframes", [])]
        return cls(
            keyframes=kfs,
            interpolation=data.get("interpolation", "linear"),
            unit=str(data.get("unit", "weight")),
        )


@dataclass
class QuaternionTrack:
    """Sample-clocked unit quaternion (``xyzw`` bone-local delta) track with SLERP."""

    keyframes: list[tuple[int, QuatXYZW]]
    interpolation: Literal["slerp", "step"] = "slerp"
    unit: str = "quaternion_xyzw_bone_local_delta"

    def evaluate(self, sample: float) -> QuatXYZW:
        if not self.keyframes:
            return IDENTITY_XYZW
        if sample <= self.keyframes[0][0]:
            return self.keyframes[0][1]
        if sample >= self.keyframes[-1][0]:
            return self.keyframes[-1][1]
        idx = bisect.bisect_right(self.keyframes, (sample, (2.0, 2.0, 2.0, 2.0))) - 1
        s0, q0 = self.keyframes[idx]
        s1, q1 = self.keyframes[idx + 1]
        if self.interpolation == "step" or s1 <= s0:
            return q0
        alpha = (sample - s0) / (s1 - s0)
        return quat_slerp(q0, q1, alpha)

    def to_dict(self) -> dict[str, Any]:
        return {
            "interpolation": self.interpolation,
            "unit": self.unit,
            "keyframes": [
                [int(s), [round(float(c), 6) for c in q]]
                for s, q in self.keyframes
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuaternionTrack":
        kfs: list[tuple[int, QuatXYZW]] = []
        for pair in data.get("keyframes", []):
            q = tuple(float(c) for c in pair[1])
            if not is_unit_quat(q):
                raise RigValidationError(f"Non-unit quaternion in track at sample {pair[0]}: {q}")
            norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) ** 0.5
            q_out = (q[0], q[1], q[2], q[3]) if abs(norm - 1.0) <= 1e-4 else quat_normalize(q)
            kfs.append((int(pair[0]), q_out))
        return cls(
            keyframes=kfs,
            interpolation=data.get("interpolation", "slerp"),
            unit=str(data.get("unit", "quaternion_xyzw_bone_local_delta")),
        )


@dataclass(frozen=True)
class PoseFrame:
    """Single evaluated animation frame shared identically by offline playback and real-time streaming."""

    sample: int
    sample_rate: int
    morphs: dict[str, float]
    bone_deltas_xyzw: dict[str, QuatXYZW]
    bone_gltf_xyzw: dict[str, QuatXYZW] = field(default_factory=dict)
    active_pose: str = "fold"
    viseme: str = "silence"
    confidence: float = 1.0
    is_speech: bool = False
    overload_dropped_samples: int = 0

    @property
    def time_seconds(self) -> float:
        return self.sample / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample": int(self.sample),
            "sample_rate": int(self.sample_rate),
            "time_seconds": round(self.time_seconds, 6),
            "morphs": {k: round(float(v), 5) for k, v in self.morphs.items()},
            "bone_deltas_xyzw": {
                k: [round(float(c), 6) for c in q] for k, q in self.bone_deltas_xyzw.items()
            },
            "bone_gltf_xyzw": {
                k: [round(float(c), 6) for c in q] for k, q in self.bone_gltf_xyzw.items()
            },
            "active_pose": self.active_pose,
            "viseme": self.viseme,
            "confidence": round(float(self.confidence), 4),
            "is_speech": bool(self.is_speech),
            "overload_dropped_samples": int(self.overload_dropped_samples),
        }


@dataclass
class SpeechAnalysis:
    backend: str
    model_info: dict[str, Any] | None
    transcript_provided: bool
    recognized_text: str | None
    words: list[WordToken]
    segments: list[ArticulatorySegment]
    prosody_beats: list[ProsodyBeat]
    review_spans: list[ReviewSpan]
    leading_silence_samples: int
    trailing_silence_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model_info": self.model_info,
            "transcript_provided": self.transcript_provided,
            "recognized_text": self.recognized_text,
            "leading_silence_samples": self.leading_silence_samples,
            "trailing_silence_samples": self.trailing_silence_samples,
            "words": [w.to_dict() for w in self.words],
            "segments": [s.to_dict() for s in self.segments],
            "prosody_beats": [b.to_dict() for b in self.prosody_beats],
            "review_spans": [r.to_dict() for r in self.review_spans],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpeechAnalysis":
        return cls(
            backend=str(data.get("backend", "acoustic_formant_v1")),
            model_info=data.get("model_info"),
            transcript_provided=bool(data.get("transcript_provided", False)),
            recognized_text=data.get("recognized_text"),
            words=[WordToken.from_dict(w) for w in data.get("words", [])],
            segments=[ArticulatorySegment.from_dict(s) for s in data.get("segments", [])],
            prosody_beats=[ProsodyBeat.from_dict(b) for b in data.get("prosody_beats", [])],
            review_spans=[ReviewSpan.from_dict(r) for r in data.get("review_spans", [])],
            leading_silence_samples=int(data.get("leading_silence_samples", 0)),
            trailing_silence_samples=int(data.get("trailing_silence_samples", 0)),
        )


@dataclass
class Performance:
    """Versioned, sample-clocked, editable & replayable performance track (``performance.json``)."""

    schema_version: str
    avatar_id: str
    avatar_version: str
    rig_schema_version: str
    sample_rate: int
    total_samples: int
    seed: int
    camera_hint: str
    source_audio: dict[str, Any]
    analysis: SpeechAnalysis
    cues: list[Cue]
    morph_tracks: dict[str, ScalarTrack]
    bone_tracks: dict[str, QuaternionTrack]
    pose_timeline: list[tuple[int, str]] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        return self.total_samples / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    def validate(self, rig: RigSpec | None = None) -> None:
        if _major_version(self.schema_version) != SUPPORTED_PERFORMANCE_MAJOR:
            raise VersionCompatibilityError(
                f"Unsupported performance.json schema_version {self.schema_version!r}; "
                f"expected major {SUPPORTED_PERFORMANCE_MAJOR}."
            )
        if self.sample_rate <= 0 or self.total_samples < 0:
            raise RigValidationError(
                f"Invalid clock: sample_rate={self.sample_rate}, total_samples={self.total_samples}"
            )
        for ch_name, track in self.morph_tracks.items():
            prev_s = -1
            for s, v in track.keyframes:
                if s < prev_s:
                    raise RigValidationError(f"Morph track {ch_name!r} keyframes not sorted at sample {s}.")
                prev_s = s
                if rig is not None and ch_name in rig.morph_channels:
                    spec = rig.morph_channels[ch_name]
                    if v < spec.min_value - 1e-3 or v > spec.max_value + 1e-3:
                        raise RigValidationError(
                            f"Morph {ch_name!r} value {v} out of [{spec.min_value}, {spec.max_value}] at sample {s}."
                        )
        for bname, track in self.bone_tracks.items():
            prev_s = -1
            for s, q in track.keyframes:
                if s < prev_s:
                    raise RigValidationError(f"Bone track {bname!r} keyframes not sorted at sample {s}.")
                prev_s = s
                if not is_unit_quat(q):
                    raise RigValidationError(f"Bone {bname!r} non-unit quaternion at sample {s}.")
        if rig is not None:
            if self.avatar_id != rig.avatar_id or self.avatar_version != rig.avatar_version:
                raise VersionCompatibilityError(
                    f"Performance avatar ({self.avatar_id}@{self.avatar_version}) does not match "
                    f"rig ({rig.avatar_id}@{rig.avatar_version})."
                )
            unknown_morphs = set(self.morph_tracks) - set(rig.morph_channels)
            if unknown_morphs:
                raise RigValidationError(f"Performance references unknown morph channels: {sorted(unknown_morphs)}")
            unknown_bones = set(self.bone_tracks) - set(rig.bones)
            if unknown_bones:
                raise RigValidationError(f"Performance references unknown bones: {sorted(unknown_bones)}")

    def evaluate(self, sample: int | float, rig: RigSpec | None = None) -> PoseFrame:
        """Evaluate morphs and bone rotations at an exact sample position."""
        s = clamp(float(sample), 0.0, float(self.total_samples))
        s_int = int(round(s))
        morphs = {
            name: clamp(track.evaluate(s), 0.0, 1.0)
            for name, track in self.morph_tracks.items()
        }
        bone_deltas = {
            name: track.evaluate(s)
            for name, track in self.bone_tracks.items()
        }
        bone_gltf: dict[str, QuatXYZW] = {}
        if rig is not None:
            for bname, spec in rig.bones.items():
                delta = bone_deltas.get(bname, IDENTITY_XYZW)
                bone_gltf[bname] = blender_delta_to_gltf_local(spec.rest_rotation_gltf_xyzw, delta)
        active_pose = "fold"
        if self.pose_timeline:
            idx = bisect.bisect_right(self.pose_timeline, (s_int, "\uffff")) - 1
            active_pose = self.pose_timeline[max(0, idx)][1]
        viseme = "silence"
        confidence = 1.0
        is_speech = False
        for seg in self.analysis.segments:
            if seg.start_sample <= s_int <= seg.end_sample:
                viseme = seg.viseme
                confidence = seg.confidence
                is_speech = seg.viseme != "silence"
                break
        return PoseFrame(
            sample=s_int,
            sample_rate=self.sample_rate,
            morphs=morphs,
            bone_deltas_xyzw=bone_deltas,
            bone_gltf_xyzw=bone_gltf,
            active_pose=active_pose,
            viseme=viseme,
            confidence=confidence,
            is_speech=is_speech,
        )

    def evaluate_time(self, seconds: float, rig: RigSpec | None = None) -> PoseFrame:
        """Evaluate at a time offset in seconds by converting to the sample clock."""
        return self.evaluate(seconds * self.sample_rate, rig=rig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "avatar_id": self.avatar_id,
            "avatar_version": self.avatar_version,
            "rig_schema_version": self.rig_schema_version,
            "clock": {
                "unit": "samples",
                "sample_rate": self.sample_rate,
                "total_samples": self.total_samples,
                "duration_seconds": round(self.duration_seconds, 6),
                "leading_silence_samples": self.analysis.leading_silence_samples,
                "trailing_silence_samples": self.analysis.trailing_silence_samples,
            },
            "seed": self.seed,
            "camera_hint": self.camera_hint,
            "source_audio": self.source_audio,
            "analysis": self.analysis.to_dict(),
            "cues": [c.to_dict() for c in self.cues],
            "pose_timeline": [[int(s), p] for s, p in self.pose_timeline],
            "tracks": {
                "morphs": {k: v.to_dict() for k, v in self.morph_tracks.items()},
                "bones": {k: v.to_dict() for k, v in self.bone_tracks.items()},
            },
        }

    def save(self, path: str | Path) -> Path:
        self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, rig: RigSpec | None = None) -> "Performance":
        try:
            clock = data["clock"]
            tracks = data["tracks"]
            perf = cls(
                schema_version=str(data["schema_version"]),
                avatar_id=str(data["avatar_id"]),
                avatar_version=str(data["avatar_version"]),
                rig_schema_version=str(data.get("rig_schema_version", RIG_SCHEMA_VERSION)),
                sample_rate=int(clock["sample_rate"]),
                total_samples=int(clock["total_samples"]),
                seed=int(data.get("seed", 0)),
                camera_hint=str(data.get("camera_hint", "half")),
                source_audio=dict(data.get("source_audio", {})),
                analysis=SpeechAnalysis.from_dict(data.get("analysis", {})),
                cues=[Cue.from_dict(c) for c in data.get("cues", [])],
                morph_tracks={k: ScalarTrack.from_dict(v) for k, v in tracks.get("morphs", {}).items()},
                bone_tracks={k: QuaternionTrack.from_dict(v) for k, v in tracks.get("bones", {}).items()},
                pose_timeline=[(int(pair[0]), str(pair[1])) for pair in data.get("pose_timeline", [])],
            )
        except KeyError as exc:
            raise RigValidationError(f"Missing required field in performance.json: {exc}") from exc
        perf.validate(rig=rig)
        return perf

    @classmethod
    def load(cls, path: str | Path, *, rig: RigSpec | None = None) -> "Performance":
        p = Path(path)
        if not p.exists():
            raise RigValidationError(f"performance.json not found: {p}")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RigValidationError(f"Invalid JSON in {p}: {exc}") from exc
        return cls.from_dict(raw, rig=rig)

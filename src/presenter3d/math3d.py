"""Quaternion and coordinate-system math for Blender <-> glTF/Three.js rig fidelity.

Canonical Presenter3D quaternions use glTF/Three.js ``xyzw`` order: ``(x, y, z, w)``.
Blender pose bone quaternions use ``wxyz`` order: ``(w, x, y, z)``.

Verified against Blender 4.5.17 Khronos glTF exporter across all 10 armature bones:
    q_gltf_local = q_gltf_rest * q_bone_local_delta_xyzw
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

QuatXYZW = tuple[float, float, float, float]
QuatWXYZ = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]

IDENTITY_XYZW: QuatXYZW = (0.0, 0.0, 0.0, 1.0)
IDENTITY_WXYZ: QuatWXYZ = (1.0, 0.0, 0.0, 0.0)


def quat_normalize(q: Sequence[float], *, canonical_w: bool = False) -> QuatXYZW:
    """Normalize an ``xyzw`` quaternion; falls back to identity if degenerate."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12 or not math.isfinite(norm):
        return IDENTITY_XYZW
    inv = 1.0 / norm
    x, y, z, w = x * inv, y * inv, z * inv, w * inv
    if canonical_w and w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    return (x, y, z, w)


def wxyz_to_xyzw(q: Sequence[float], *, canonical_w: bool = True) -> QuatXYZW:
    """Convert a Blender ``(w, x, y, z)`` quaternion to normalized ``(x, y, z, w)``."""
    return quat_normalize((q[1], q[2], q[3], q[0]), canonical_w=canonical_w)


def xyzw_to_wxyz(q: Sequence[float]) -> QuatWXYZ:
    """Convert a glTF ``(x, y, z, w)`` quaternion to normalized Blender ``(w, x, y, z)``."""
    x, y, z, w = quat_normalize(q)
    return (w, x, y, z)


def quat_mul(q1: Sequence[float], q2: Sequence[float]) -> QuatXYZW:
    """Hamilton product ``q1 * q2`` in ``xyzw`` order."""
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return quat_normalize((
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ))


def quat_conjugate(q: Sequence[float]) -> QuatXYZW:
    """Conjugate/inverse of a unit ``xyzw`` quaternion."""
    x, y, z, w = quat_normalize(q)
    return (-x, -y, -z, w)


def quat_dot(q1: Sequence[float], q2: Sequence[float]) -> float:
    return (
        float(q1[0]) * float(q2[0])
        + float(q1[1]) * float(q2[1])
        + float(q1[2]) * float(q2[2])
        + float(q1[3]) * float(q2[3])
    )


def quat_angle_rad(q1: Sequence[float], q2: Sequence[float]) -> float:
    """Shortest angular distance in radians between two ``xyzw`` unit quaternions."""
    a = quat_normalize(q1)
    b = quat_normalize(q2)
    d = min(1.0, abs(quat_dot(a, b)))
    return 2.0 * math.acos(d)


def quat_slerp(q0: Sequence[float], q1: Sequence[float], t: float) -> QuatXYZW:
    """Shortest-arc spherical linear interpolation between ``q0`` and ``q1`` (``xyzw``)."""
    t = max(0.0, min(1.0, float(t)))
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    dot = quat_dot(a, b)
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
            a[3] + t * (b[3] - a[3]),
        ))
    theta_0 = math.acos(min(1.0, dot))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return quat_normalize((
        s0 * a[0] + s1 * b[0],
        s0 * a[1] + s1 * b[1],
        s0 * a[2] + s1 * b[2],
        s0 * a[3] + s1 * b[3],
    ))


def quat_from_axis_angle(axis: Vec3, angle_rad: float) -> QuatXYZW:
    """Build an ``xyzw`` quaternion rotating by ``angle_rad`` around ``axis``."""
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return IDENTITY_XYZW
    half = 0.5 * float(angle_rad)
    s = math.sin(half) / n
    return quat_normalize((ax * s, ay * s, az * s, math.cos(half)))


def quat_from_euler_xyz(rx: float, ry: float, rz: float) -> QuatXYZW:
    """Convert XYZ Euler angles (radians, ``R = Rz @ Ry @ Rx``) to ``xyzw`` quaternion."""
    qx = quat_from_axis_angle((1.0, 0.0, 0.0), rx)
    qy = quat_from_axis_angle((0.0, 1.0, 0.0), ry)
    qz = quat_from_axis_angle((0.0, 0.0, 1.0), rz)
    return quat_mul(qz, quat_mul(qy, qx))


def blender_delta_to_gltf_local(
    rest_gltf_xyzw: Sequence[float],
    delta_xyzw: Sequence[float],
) -> QuatXYZW:
    """Compute glTF joint node local rotation from rest quaternion and bone-local delta."""
    return quat_mul(rest_gltf_xyzw, delta_xyzw)


def gltf_local_to_blender_delta_wxyz(
    rest_gltf_xyzw: Sequence[float],
    gltf_local_xyzw: Sequence[float],
) -> QuatWXYZ:
    """Recover Blender pose bone ``wxyz`` local rotation delta from glTF joint rotation."""
    delta_xyzw = quat_mul(quat_conjugate(rest_gltf_xyzw), gltf_local_xyzw)
    return xyzw_to_wxyz(delta_xyzw)


def blender_point_to_gltf(xyz: Sequence[float]) -> Vec3:
    """Convert Blender Z-up world coordinates ``(x, y, z)`` to glTF Y-up ``(x, z, -y)``."""
    return (float(xyz[0]), float(xyz[2]), -float(xyz[1]))


def gltf_point_to_blender(xyz: Sequence[float]) -> Vec3:
    """Convert glTF Y-up world coordinates ``(x, y, z)`` to Blender Z-up ``(x, -z, y)``."""
    return (float(xyz[0]), -float(xyz[2]), float(xyz[1]))


def blender_object_euler_to_gltf_quat(euler_xyz: Sequence[float]) -> QuatXYZW:
    """Convert a Blender XYZ Euler object rotation to glTF Y-up ``xyzw`` quaternion.

    Applies the Blender->glTF world basis change ``C = Rx(-pi/2)`` on the left:
    ``q_gltf = q_Rx(-pi/2) * q_blend``.
    """
    q_c = quat_from_axis_angle((1.0, 0.0, 0.0), -0.5 * math.pi)
    q_blend = quat_from_euler_xyz(float(euler_xyz[0]), float(euler_xyz[1]), float(euler_xyz[2]))
    return quat_normalize(quat_mul(q_c, q_blend), canonical_w=True)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """C1 smoothstep easing in ``[0, 1]``."""
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def is_unit_quat(q: Iterable[float], tol: float = 1e-2) -> bool:
    vals = [float(v) for v in q]
    if len(vals) != 4 or not all(math.isfinite(v) for v in vals):
        return False
    norm = math.sqrt(sum(v * v for v in vals))
    return abs(norm - 1.0) <= tol

"""Pure orbit maths for production views (numpy only, no bpy).

The measuring harness and the renderer both need the exact same poses, so the
geometry lives here as plain functions on numpy arrays. Everything works in the
world frame with the OpenCV camera convention (x right, y down, z forward):
``cam_to_world`` is the 4x4 that maps a camera-space point to world space, and
the camera's optical axis in world space is the third column.

Blender world is Z-up, so "orbit about the vertical axis" means rotating around
the world +Z axis that passes through the pivot.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "camera_position",
    "camera_forward",
    "pivot_from_depth",
    "look_at",
    "orbit_pose",
    "pull_in",
    "catmull_rom_walk",
]

_UP = np.array([0.0, 0.0, 1.0])  # Blender world up (Z up)


def _as4x4(m) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    if m.shape != (4, 4):
        raise ValueError(f"expected a 4x4 matrix, got shape {m.shape}")
    return m


def camera_position(cam_to_world) -> np.ndarray:
    """World-space camera centre (translation column of cam_to_world)."""
    return _as4x4(cam_to_world)[:3, 3].copy()


def camera_forward(cam_to_world) -> np.ndarray:
    """Unit world-space viewing direction (OpenCV camera looks down +Z)."""
    f = _as4x4(cam_to_world)[:3, 2]
    n = np.linalg.norm(f)
    if n == 0:
        raise ValueError("degenerate camera forward axis")
    return f / n


def pivot_from_depth(cam_to_world, depth: float) -> np.ndarray:
    """Point on the central ray at ``depth`` metres in front of the camera."""
    return camera_position(cam_to_world) + float(depth) * camera_forward(cam_to_world)


def look_at(eye, target, up=_UP) -> np.ndarray:
    """A 4x4 OpenCV cam_to_world placing the camera at ``eye`` looking at ``target``.

    OpenCV camera axes in world space: +Z forward (toward target), +X right,
    +Y down. ``up`` is the world up hint used to resolve roll.
    """
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    forward = target - eye
    n = np.linalg.norm(forward)
    if n < 1e-12:
        raise ValueError("eye and target coincide")
    forward = forward / n

    # Right = forward x up_hint. If forward is parallel to up, pick another hint.
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:
        up = np.array([0.0, 1.0, 0.0]) if abs(forward[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    # OpenCV y is down: down = forward x right.
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)

    m = np.eye(4)
    m[:3, 0] = right
    m[:3, 1] = down
    m[:3, 2] = forward
    m[:3, 3] = eye
    return m


def orbit_pose(cam_to_world, yaw_deg, pivot=None, median_depth=None):
    """Return a 4x4 OpenCV cam_to_world for the camera orbited by ``yaw_deg``.

    The camera moves along a circle about the world vertical (Z) axis through
    the pivot and is turned so the pivot stays at the same place in the image.
    Positive yaw rotates counter-clockwise looking down from +Z.

    Provide either ``pivot`` (world xyz) or ``median_depth`` (metres along the
    central ray). ``yaw_deg == 0`` reproduces the original pose.
    """
    cam_to_world = _as4x4(cam_to_world)
    if pivot is None:
        if median_depth is None:
            raise ValueError("orbit_pose needs either pivot or median_depth")
        pivot = pivot_from_depth(cam_to_world, median_depth)
    pivot = np.asarray(pivot, dtype=np.float64)
    a = np.radians(float(yaw_deg))
    turn = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    out = np.eye(4)   # the whole pose turns, so the pivot keeps its image place and roll is kept
    out[:3, :3] = turn @ cam_to_world[:3, :3]
    out[:3, 3] = turn @ (cam_to_world[:3, 3] - pivot) + pivot
    return out


def pull_in(eye, pivot, hit_distance, fraction=0.95):
    """Eye moved onto the pivot side of a blocking wall.

    ``hit_distance`` is measured FROM THE PIVOT towards the eye, to the first wall.
    """
    eye, pivot = np.asarray(eye, dtype=np.float64), np.asarray(pivot, dtype=np.float64)
    d = eye - pivot
    dist = np.linalg.norm(d)
    if dist < 1e-12 or hit_distance >= dist:
        return eye.copy()
    return pivot + d / dist * (float(hit_distance) * float(fraction))


def _catmull_rom_segment(p0, p1, p2, p3, t):
    """Centripetal-uniform Catmull-Rom point for t in [0,1] on segment p1->p2."""
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _unwrap_deg(angles):
    """Make a sequence of degree angles continuous (no +-180 jumps)."""
    out = np.array(angles, dtype=np.float64)
    for i in range(1, len(out)):
        d = out[i] - out[i - 1]
        out[i] -= 360.0 * np.round(d / 360.0)
    return out


def catmull_rom_walk(keys, n_frames):
    """Smooth, constant-speed camera walk through key poses.

    ``keys`` is an array-like of ``[x, y, z, yaw_deg, pitch_deg]`` rows. Position
    (x,y,z) is interpolated with a Catmull-Rom spline; yaw and pitch are unwrapped
    and interpolated the same way. The spline is then resampled by arc length so
    the camera advances at constant speed, producing ``n_frames`` poses.

    Returns an (n_frames, 5) array of ``[x, y, z, yaw_deg, pitch_deg]``.
    """
    keys = np.asarray(keys, dtype=np.float64)
    if keys.ndim != 2 or keys.shape[1] != 5:
        raise ValueError("keys must be shaped (K, 5): x,y,z,yaw,pitch")
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    K = len(keys)
    if K == 1:
        return np.repeat(keys, n_frames, axis=0)

    pos = keys[:, :3]
    yaw = _unwrap_deg(keys[:, 3])
    pitch = _unwrap_deg(keys[:, 4])
    full = np.column_stack([pos, yaw, pitch])  # (K,5), angles unwrapped

    # Duplicate endpoints so every real segment has 4 control points.
    ctrl = np.vstack([full[0], full, full[-1]])

    # Dense sampling of the spline for arc-length reparameterisation.
    per_seg = 64
    samples = []
    for i in range(K - 1):
        p0, p1, p2, p3 = ctrl[i], ctrl[i + 1], ctrl[i + 2], ctrl[i + 3]
        ts = np.linspace(0.0, 1.0, per_seg, endpoint=False) if i < K - 2 else np.linspace(0.0, 1.0, per_seg + 1)
        for t in ts:
            samples.append(_catmull_rom_segment(p0, p1, p2, p3, t))
    samples = np.array(samples)  # (S,5)

    # Arc length along position only -> constant linear speed.
    seg_len = np.linalg.norm(np.diff(samples[:, :3], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = arc[-1]
    if total < 1e-12:
        return np.repeat(full[:1], n_frames, axis=0) if K else full

    targets = np.linspace(0.0, total, n_frames)
    out = np.empty((n_frames, 5))
    for c in range(5):
        out[:, c] = np.interp(targets, arc, samples[:, c])
    return out

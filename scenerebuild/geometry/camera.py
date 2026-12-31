"""Pinhole camera maths.

Conventions used everywhere in SceneRebuild
-------------------------------------------
* Image: u right, v down, the centre of the top-left pixel is (0.5, 0.5).
* Camera (OpenCV): +x right, +y down, +z forward. `depth` is z, not ray length.
* World (Blender): right-handed, +Z up, arbitrary "metres" (one image has no true scale).
* `cam_to_world` maps OpenCV camera points to world points.
"""
from __future__ import annotations

import numpy as np

CV_TO_BLENDER_CAM = np.diag([1.0, -1.0, -1.0, 1.0])


def intrinsics(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def intrinsics_from_fov_x(fov_x, width, height):
    f = 0.5 * width / np.tan(0.5 * fov_x)
    return intrinsics(f, f, width / 2, height / 2)


def resize_intrinsics(K, old_wh, new_wh):
    sx, sy = new_wh[0] / old_wh[0], new_wh[1] / old_wh[1]
    return np.diag([sx, sy, 1.0]) @ K


def pixel_grid(width, height):
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    return np.stack([u, v], -1)


def rays(K, width, height):
    """Camera-space directions with z == 1, shape (H, W, 3)."""
    uv = pixel_grid(width, height)
    return np.stack([(uv[..., 0] - K[0, 2]) / K[0, 0],
                     (uv[..., 1] - K[1, 2]) / K[1, 1],
                     np.ones((height, width))], -1)


def backproject(depth, K):
    h, w = depth.shape
    return rays(K, w, h) * depth[..., None]


def project(points_cam, K):
    p = np.asarray(points_cam, dtype=np.float64)
    z = p[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([K[0, 0] * p[..., 0] / z + K[0, 2],
                       K[1, 1] * p[..., 1] / z + K[1, 2]], -1)
    return uv, z


def transform(T, points):
    p = np.asarray(points, dtype=np.float64)
    return p @ T[:3, :3].T + T[:3, 3]


def invert_rigid(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def world_from_ground(normal_cam, offset, forward_cam=(0.0, 0.0, 1.0)):
    """cam_to_world so that the plane n.x + d = 0 becomes Z = 0 and n becomes +Z.

    The view direction, flattened onto the ground, becomes world +Y.
    """
    n = np.asarray(normal_cam, float)
    s = np.linalg.norm(n)
    n, d = n / s, offset / s
    if d < 0:  # the camera (origin) must be above the ground
        n, d = -n, -d
    f = np.asarray(forward_cam, float)
    y = f - n * (f @ n)
    if np.linalg.norm(y) < 1e-6:
        y = np.array([0.0, -1.0, 0.0]) - n * (-n[1])
    y /= np.linalg.norm(y)
    x = np.cross(y, n)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, n])
    T[2, 3] = d
    return T

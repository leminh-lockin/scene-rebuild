"""Fill what objects hid: background texture and sky."""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry.camera import invert_rigid


def inpaint(rgb, mask, backend="telea"):
    if not mask.any():
        return rgb.copy()
    if backend == "telea":
        out = cv2.inpaint(rgb, mask.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    elif backend == "lama":
        from .lama import inpaint as lama
        out = lama(rgb, mask)
    else:
        raise ValueError(f"unknown inpaint backend: {backend}")
    return np.where(mask[..., None], out, rgb)


def sky_environment(rgb, sky, K, cam_to_world, width=1024):
    """Equirectangular sky: observed pixels where the camera saw sky, else that elevation's mean."""
    h, w = width // 2, width
    lon = (np.arange(w) + .5) / w * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(h) + .5) / h * np.pi
    lon, lat = np.meshgrid(lon, lat)
    # centre column = world +Y (the camera's heading); build_scene.py rotates Blender's mapping to match
    d = np.stack([np.sin(lon) * np.cos(lat), np.cos(lon) * np.cos(lat), np.sin(lat)], -1)
    c = d @ invert_rigid(cam_to_world)[:3, :3].T
    z = np.where(c[..., 2] > 1e-3, c[..., 2], np.nan)
    u = (K[0, 0] * c[..., 0] / z + K[0, 2] - .5).astype(np.float32)
    v = (K[1, 1] * c[..., 1] / z + K[1, 2] - .5).astype(np.float32)
    ok = cv2.erode(sky.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2)
    if not ok.any():
        ok = sky.astype(np.uint8)
    seen = cv2.remap(ok, u, v, cv2.INTER_NEAREST, borderValue=0).astype(bool) & np.isfinite(z)
    col = cv2.remap(rgb, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    row = np.full((h, 3), np.nan)
    for y in np.flatnonzero(seen.any(1)):
        row[y] = col[y][seen[y]].mean(0)
    good = np.flatnonzero(np.isfinite(row[:, 0]))
    if len(good) == 0:
        return np.broadcast_to(np.median(rgb[sky], 0), (h, w, 3)).astype(np.uint8).copy()
    for k in range(3):
        row[:, k] = np.interp(np.arange(h), good, row[good, k])
    fill = np.repeat(row[:, None], w, 1)
    a = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 6)[..., None] * seen[..., None]
    return np.clip(col * a + fill * (1 - a), 0, 255).astype(np.uint8)

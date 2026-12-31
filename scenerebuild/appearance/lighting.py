"""Rough light and albedo from one image.

Model: linear colour = albedo * (ambient + sun * max(0, n.d)), albedo constant inside a segment.
Cast shadows, highlights and coloured light are not separated: they stay in the albedo.
The split between light colour and surface colour is not observable, so light is assumed white.
"""
from __future__ import annotations

import numpy as np


def to_linear(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb8(l):
    l = np.clip(l, 0, 1)
    return np.round(255 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * l ** (1 / 2.4) - 0.055)).astype(np.uint8)


def _directions(n=400):
    i = np.arange(n) + 0.5
    z = 1 - i / n * 1.05                 # upper hemisphere and slightly below the horizon
    a = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(np.maximum(0, 1 - z * z))
    return np.stack([r * np.cos(a), r * np.sin(a), z], -1)


def estimate(rgb, normals_world, segments, valid, max_pixels=20000, seed=0):
    """Returns dict(direction (towards the sun), ambient, sun, emissive mask, residual, confident)."""
    lum = to_linear(rgb) @ np.array([0.2126, 0.7152, 0.0722])
    emissive = lum > 0.9
    use = np.flatnonzero((valid & (segments >= 0) & ~emissive & (lum > 0.004)).ravel())
    fallback = dict(direction=np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]), ambient=0.6, sun=0.5,
                    emissive=emissive, residual=None, confident=False)
    if len(use) < 500:
        return fallback
    use = np.random.default_rng(seed).choice(use, min(max_pixels, len(use)), replace=False)
    y = np.log(lum.ravel()[use])
    n = normals_world.reshape(-1, 3)[use]
    _, s = np.unique(segments.ravel()[use], return_inverse=True)
    cnt = np.bincount(s)
    yc = y - (np.bincount(s, y) / cnt)[s]
    base = np.abs(yc).mean()
    best = (np.inf, None, None)
    for d in _directions():
        c = np.maximum(0, n @ d)
        for ratio in (0.25, 0.5, 1.0, 2.0, 4.0):         # sun / ambient
            m = np.log(1 + ratio * c)
            r = yc - (m - (np.bincount(s, m) / cnt)[s])
            e = np.minimum(np.abs(r), 0.5).mean()
            if e < best[0]:
                best = (e, d, ratio)
    e, d, ratio = best
    if e > 0.97 * base:                                   # shading explains nothing
        return fallback | {"residual": float(e)}
    amb = 1 / np.median(1 + ratio * np.maximum(0, n @ d))  # median surface keeps its brightness
    return dict(direction=d, ambient=float(amb), sun=float(ratio * amb), emissive=emissive,
                residual=float(e), unexplained_fraction=float(e / base), confident=True)


def albedo(rgb, normals_world, light):
    sh = light["ambient"] + light["sun"] * np.maximum(0, normals_world @ light["direction"])
    return to_srgb8(np.minimum(to_linear(rgb) / np.maximum(sh, 0.15)[..., None], 0.95))

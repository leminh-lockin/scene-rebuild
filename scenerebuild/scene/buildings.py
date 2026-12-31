"""Cut a street wall into building nodes: observed facade in front of an inferred volume."""
from __future__ import annotations

import numpy as np

from ..geometry.camera import backproject, invert_rigid, project, transform
from ..geometry.mesh import Mesh
from .facade import extract_buildings, to_meshes


def _merge(meshes):
    n = np.cumsum([0] + [len(m.vertices) for m in meshes])
    return Mesh(np.concatenate([m.vertices for m in meshes]),
                np.concatenate([m.faces + k for m, k in zip(meshes, n)]), None,
                np.concatenate([m.colors for m in meshes]))


def _fit_to_photo(b, frame, depth, sky, K, T, limit=0.01):
    """Shrink a guessed volume until almost none of it covers sky or farther visible surfaces."""
    cam = invert_rigid(T)
    h, w = depth.shape
    a, v = np.meshgrid(np.linspace(b.x0, b.x1, 25), np.linspace(0, 1, 40))
    a, v = a.ravel(), v.ravel()

    def bad(height, deep):
        pts = []
        for back in (0.03, 0.5, 1.0):                       # slices through the volume
            pts.append(frame.origin + a[:, None] * frame.along - back * deep * frame.normal
                       + (v * height)[:, None] * np.array([0, 0, 1.0]))
        uv, z = project(transform(cam, np.concatenate(pts)), K)
        x, y = np.floor(uv).astype(int).T if np.isfinite(uv).all() else np.nan_to_num(np.floor(uv), nan=-1).astype(int).T
        ok = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        s, d = sky[y[ok], x[ok]], depth[y[ok], x[ok]]
        return (s | (~s & (d > 1.08 * z[ok]))).mean() if ok.any() else 0.0

    for deep in (b.depth_guess, 0.5 * b.depth_guess, 0.2 * b.depth_guess):
        for f in np.linspace(1, 0.3, 36):
            if bad(f * b.height, deep) <= limit:
                b.height, b.depth_guess = float(f * b.height), float(deep)
                b.windows = [q for q in b.windows if q.z1 < b.height]
                return True
    return False


def _setback(b, frame, depth, sky, K, T):
    """Distance behind the plane at which the volume clears the relief measured in its footprint."""
    h, w = depth.shape
    p = transform(T, backproject(depth, K)[::3, ::3].reshape(-1, 3)) - frame.origin
    x, behind = p @ frame.along, -(p @ frame.normal)
    m = (~sky[::3, ::3]).ravel() & (x > b.x0) & (x < b.x1) & (p[:, 2] < b.height) & (p[:, 2] > 0) & \
        (np.abs(behind) < 0.5 * b.depth_guess)
    base = 0.02 * b.depth_guess
    return base if m.sum() < 20 else base + max(0.0, float(np.percentile(behind[m], 98)))


def split_buildings(parts, rgb, depth, own, plane, K, T, sky, min_width_ratio=0.15, seen=None, trim=False):
    """parts: [(world Mesh, material, provenance, confidence)] of one wall.

    Returns (what stays with the wall, [(parts, building, pivot)]).
    """
    blds, frame = extract_buildings(rgb, depth, own, plane.normal, plane.offset, K, T, sky)
    blds = [b for b in blds if b.x1 - b.x0 > min_width_ratio * b.height]
    if len(blds) < 2:                   # a lone slab is just a wall
        return parts, []
    if seen is not None:                # style source for extend.street
        seen.append((blds, frame))
    left = [np.ones(len(m.faces), bool) for m, *_ in parts]
    where = []
    for m, *_ in parts:
        c = m.vertices[m.faces].mean(1) if len(m.faces) else np.zeros((0, 3))
        where.append(((c - frame.origin) @ frame.along, c[:, 2]))
    out = []
    tall = [b.height for b in blds]
    fits = [_fit_to_photo(b, frame, depth, sky, K, T) for b in blds]
    for b, top, fit, (body, windows) in zip(blds, tall, fits, to_meshes(blds, frame)):
        mine = []
        for (m, mat, prov, conf), (x, zc), rest in zip(parts, where, left):
            f = rest & (x >= b.x0) & (x < b.x1) & (zc < top * 1.05)
            rest &= ~f
            if f.any():
                mine.append((Mesh(m.vertices, m.faces[f], m.uvs, m.colors).compact(), mat, prov, conf))
        if not mine:
            continue
        mid = frame.origin + (b.x0 + b.x1) / 2 * frame.along - b.depth_guess / 2 * frame.normal
        pivot = np.array([mid[0], mid[1], 0.0])
        if not fit:                     # no volume agrees with the photo: keep the facade alone
            out.append((mine, b, pivot))
            continue
        vol = _merge([body, *windows])
        # The photo wins: the guessed volume starts just behind the observed facade.
        vol.vertices = vol.vertices - frame.normal * _setback(b, frame, depth, sky, K, T)
        mine.append((vol, "generated_color", "inferred", float(min(b.confidence, 0.4))))
        out.append((mine, b, pivot))
    if trim:                            # sheets reaching past the frame above every roof
        left = [r & (zc < 1.05 * max(tall)) for r, (_, zc) in zip(left, where)]
    keep = [(Mesh(m.vertices, m.faces[r], m.uvs, m.colors).compact() if r.any() else
             Mesh(np.zeros((0, 3)), np.zeros((0, 3), int)), mat, prov, conf)
            for (m, mat, prov, conf), r in zip(parts, left)]
    return keep, out

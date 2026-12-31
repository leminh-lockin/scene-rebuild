"""Continue a street behind the camera in the style of the facades seen in the photo (M5, first step).

Nothing here is reconstructed: every node is `generated`. What is measured is the style guide
(storey height, widths, palette, window proportions, share of lit windows, ground cross-section).
"""
from __future__ import annotations

import numpy as np

from ..geometry.mesh import Mesh
from .facade import Building, Window, to_meshes


def style_guide(buildings):
    """Weighted by how well each facade was seen."""
    good = [b for b in buildings if b.storeys >= 2 and len(b.windows) >= 3] or buildings
    win = [(q, b) for b in good for q in b.windows]
    storey = [b.height / b.storeys for b in good if not b.height_cut] or [b.height / b.storeys for b in good]
    s = float(np.median(storey))
    med = lambda v, d: float(np.median(v)) if len(v) else d
    return {"storey": s,
            "width": [float(x) for x in np.clip(np.percentile([b.x1 - b.x0 for b in good], (25, 75)), 1.5 * s, 6 * s)],
            "storeys": [int(min(b.storeys for b in good)), int(max(b.storeys for b in good))],
            "window_w": float(np.clip(med([q.u1 - q.u0 for q, _ in win], 0.35 * s), 0.2 * s, 0.6 * s)),
            "window_h": float(np.clip(med([q.z1 - q.z0 for q, _ in win], 0.5 * s), 0.3 * s, 0.7 * s)),
            "lit": float(np.mean([q.lit for q, _ in win])) if win else 0.0,
            "palette": [[float(c) for c in b.wall_color] for b in good]}


def facing_pair(walls):
    """The two walls (buildings, frame) that look at each other across the widest seen street."""
    best = None
    for i, (bi, fi) in enumerate(walls):
        for bj, fj in walls[:i]:
            gap = (fj.origin - fi.origin) @ fi.normal
            if fi.normal @ fj.normal < -0.95 and gap > 0 and min(len(bi), len(bj)) >= 2:
                n = len(bi) + len(bj)
                if best is None or n > best[0]:
                    best = n, (bi, fi), (bj, fj), float(gap)
    return best and best[1:]


def _building(rng, st, x0, width):
    n = int(rng.integers(st["storeys"][0], st["storeys"][1] + 1))
    h = st["storey"]
    color = np.clip(np.array(st["palette"][rng.integers(len(st["palette"]))]) * rng.uniform(0.92, 1.08), 0, 1)
    ww, wh = st["window_w"], st["window_h"]
    cols = max(1, int(width / (1.9 * ww)))
    pitch = width / cols
    wins = [Window(x0 + (c + .5) * pitch - ww / 2, x0 + (c + .5) * pitch + ww / 2,
                   (r + .5) * h - wh / 2, (r + .5) * h + wh / 2, bool(rng.random() < st["lit"]), True)
            for r in range(n) for c in range(cols)]
    height = n * h + 0.12 * h
    return Building(x0, x0 + width, height, min(width, height), n, wins, tuple(color), 0.1)


def _box(f, x0, x1, z0, z1, out, color):
    """Trim standing proud of the facade by `out`."""
    p = np.array([f.origin + x * f.along + [0, 0, z] + d * f.normal
                  for d in (0.0, out) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))])
    q = [(4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)]
    return Mesh(p, np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))]), None, np.tile(color, (8, 1)))


def _trim(b, f, storey):
    """Cornice and window sills, slightly lighter than the wall."""
    light = np.clip(np.array(b.wall_color) * 1.18 + 0.02, 0, 1)
    d = 0.05 * storey
    return [_box(f, b.x0, b.x1, b.height - 0.1 * storey, b.height, 2 * d, light)] + \
        [_box(f, q.u0 - 0.6 * d, q.u1 + 0.6 * d, q.z0 - d, q.z0, 1.4 * d, light) for q in b.windows]


def street(walls, camera_xy, ground_points, ground_rgb, length=6.0, seed=0):
    """Returns None if the photo shows no two-sided street, else (buildings, ground mesh, style guide).

    buildings: [(Mesh, Building, pivot)]; length is measured in street widths behind the camera.
    """
    pair = facing_pair(walls)
    if pair is None:
        return None
    *sides, width = pair
    st = style_guide([b for bl, _ in sides for b in bl])
    rng = np.random.default_rng(seed)
    ahead = sides[0][1].along * np.sign(sides[0][1].along[1] or 1.0)       # the camera looks along +Y
    cam = np.array([*camera_xy, 0.0])
    stop = cam @ ahead - length * width                                    # position along the street
    out = []
    for blds, f in sides:
        sgn = np.sign(f.along @ ahead)
        at = lambda x: (f.origin + x * f.along) @ ahead
        edge = min((b.x0 if sgn > 0 else b.x1 for b in blds), key=at)
        new = []
        while at(edge) > stop:
            w = float(rng.uniform(*st["width"]))
            x0 = edge - w if sgn > 0 else edge
            new.append(_building(rng, st, x0, w))
            edge -= sgn * w
        for b, (body, windows) in zip(new, to_meshes(new, f)):
            ms = [body, *windows, *_trim(b, f, st["storey"])]
            k = np.cumsum([0] + [len(m.vertices) for m in ms])
            mesh = Mesh(np.concatenate([m.vertices for m in ms]), np.concatenate([m.faces + o for m, o in zip(ms, k)]),
                        None, np.concatenate([m.colors for m in ms]))
            mid = f.origin + (b.x0 + b.x1) / 2 * f.along - b.depth_guess / 2 * f.normal
            out.append((mesh, b, np.array([mid[0], mid[1], 0.0])))
    # ground: the colour cross-section seen between the walls, swept backwards
    f = sides[0][1]
    across = (ground_points - f.origin) @ f.normal
    s = ground_points @ ahead
    near = (across > 0) & (across < width) & (s < np.percentile(s, 60))
    bins = np.linspace(0, width, 49)
    edges = bins + np.r_[-0.01 * width, np.zeros(47), 0.01 * width]     # tuck under the facades
    which = np.digitize(across[near], bins) - 1
    col, seen = np.zeros((48, 3)), np.zeros(48, bool)
    for i in range(48):
        if (which == i).sum() >= 5:
            col[i], seen[i] = np.median(ground_rgb[near][which == i], axis=0) / 255, True
    if not seen.any():
        return None
    fill = np.where(seen)[0]
    col = col[fill[np.abs(np.arange(48)[:, None] - fill).argmin(1)]]
    start = float(np.percentile(s, 1)) + 0.1 * width
    base = f.origin - (f.origin @ ahead) * ahead
    v, c, t = [], [], []
    for i in range(48):
        k = len(v)
        for a, p in ((edges[i], stop), (edges[i + 1], stop), (edges[i + 1], start), (edges[i], start)):
            v.append(base + a * f.normal + p * ahead - [0, 0, 0.004 * width])
            c.append(col[i])
        t += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    v, t = np.array(v), np.array(t)
    if np.cross(v[1] - v[0], v[2] - v[0])[2] < 0:
        t = t[:, ::-1]
    st.update(street_width=width, seed=seed, length_in_widths=length)
    return out, Mesh(v, t, None, np.array(c)), st

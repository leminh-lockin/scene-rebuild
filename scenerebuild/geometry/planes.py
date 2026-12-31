"""Sequential RANSAC plane extraction on organised point maps."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Plane:
    normal: np.ndarray   # unit, pointing to the camera side
    offset: float        # n.x + d = 0, d > 0 because the camera is at the origin
    inliers: np.ndarray  # (H,W) bool
    kind: str = "unknown"

    def depth(self, rays):
        """Depth where each z=1 ray meets the plane; inf if it never does."""
        den = rays @ self.normal
        with np.errstate(divide="ignore", invalid="ignore"):
            z = -self.offset / den
        return np.where((den < -1e-6) & (z > 0), z, np.inf)


def _refine(p, w=None):
    c = np.average(p, axis=0, weights=w)
    q = p - c if w is None else (p - c) * np.sqrt(w)[:, None]
    n = np.linalg.svd(q.T @ q)[0][:, 2]
    d = -n @ c
    return (n, d) if d >= 0 else (-n, -d)


def extract_planes(points, normals, valid, max_planes=8, min_frac=0.03,
                   rel_tol=0.012, angle_deg=20, iters=400, seed=0):
    """Tolerance grows with depth because monocular/stereo depth error does too."""
    rng = np.random.default_rng(seed)
    free = valid.copy()
    total = valid.sum()
    cos = np.cos(np.radians(angle_deg))
    z = points[..., 2]
    planes = []
    P, N, Z = points.reshape(-1, 3), normals.reshape(-1, 3), z.reshape(-1)
    for _ in range(max_planes):
        idx = np.flatnonzero(free)
        if len(idx) < min_frac * total:
            break
        s = rng.choice(idx, min(6000, len(idx)), replace=False)
        ps, ns, zs = P[s], N[s], Z[s]
        cand = rng.choice(len(s), iters)
        cn = ns[cand]
        cd = -(cn * ps[cand]).sum(1)
        score = ((np.abs(ps @ cn.T + cd) < rel_tol * zs[:, None]) & (ns @ cn.T > cos)).sum(0)
        b = int(score.argmax())
        n, d = cn[b], cd[b]
        for _ in range(4):
            r = (np.abs(ps @ n + d) < rel_tol * zs) & (ns @ n > cos)
            if r.sum() < 50:
                break
            n, d = _refine(ps[r], 1 / zs[r] ** 2)
        inl = free & (np.abs(points @ n + d) < rel_tol * z) & (normals @ n > cos)
        if inl.sum() < min_frac * total:
            break
        planes.append(Plane(n, float(d), inl))
        free &= ~inl
    return planes

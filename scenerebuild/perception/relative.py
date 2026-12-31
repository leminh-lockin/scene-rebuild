"""Turn affine-invariant inverse depth (Depth Anything V2 Small, Apache-2.0) into geometry.

z = 1 / (d + b), up to one global scale. Any b maps planes to planes, so planarity says nothing
about b; what changes is the angle between planes. We assume a field of view, then choose b so
that the large planes of the scene meet at right angles. Without two such planes b stays a default.
This is an assumption, not a check: planes that truly meet at 27 degrees, or a wrong field of view,
give an equally good fit and a wrong shape (audit 02).
"""
from __future__ import annotations

import numpy as np

from ..geometry.camera import backproject, intrinsics_from_fov_x, rays
from ..geometry.mesh import normals_from_points
from ..geometry.planes import extract_planes

DEFAULT_FOV_DEG = 55.0


def _inverse_depth_planes(d, K, valid):
    """Fit d ~ g . ray on planar regions found with a provisional shift."""
    h, w = d.shape
    z = 1 / (d + 0.15)
    p = backproject(np.where(valid, z, 0), K)
    r = rays(K, w, h)
    out = []
    for q in extract_planes(p, normals_from_points(p), valid, max_planes=5, min_frac=0.05, rel_tol=0.02):
        A, y = r[q.inliers], d[q.inliers]
        g = np.linalg.lstsq(A, y, rcond=None)[0]      # plane: n.X = c  <=>  1/z = (n/c).ray
        out.append((g, q.inliers.sum()))
    return out


def solve(disparity, sky=None, fov_deg=DEFAULT_FOV_DEG):
    """disparity: larger = nearer. Returns depth, valid, K, info."""
    h, w = disparity.shape
    lo, hi = np.percentile(disparity, (0.5, 99.5))
    d = np.clip((disparity - lo) / max(hi - lo, 1e-9), 0, None)
    valid = d > 0.004 if sky is None else ~sky
    K = intrinsics_from_fov_x(np.radians(fov_deg), w, h)
    planes = _inverse_depth_planes(d, K, valid)
    shift, resolved = 0.12, False
    best = np.inf
    e = np.array([0, 0, 1.0])                          # a shift b adds b * (0,0,1) to every g
    for b in np.geomspace(0.01, 1.5, 200):
        n = [(g + b * e, a) for g, a in planes]
        n = [(v / np.linalg.norm(v), a) for v, a in n]
        cost = weight = 0.0
        for i in range(len(n)):
            for j in range(i):
                c = abs(n[i][0] @ n[j][0])
                if c < 0.75:                          # clearly different planes
                    k = min(n[i][1], n[j][1])
                    cost, weight = cost + k * c, weight + k
        if weight and cost / weight < best - 1e-9:
            best, shift, resolved = cost / weight, b, True
    z = 1 / (d + shift)
    return np.where(valid, z, 0), valid, K, {"assumed_fov_deg": fov_deg, "shift": float(shift),
                                             "shift_source": "right-angle assumption" if resolved and best < 0.1 else "default",
                                             "mean_abs_cos": None if not np.isfinite(best) else float(best)}

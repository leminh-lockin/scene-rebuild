"""Continue an object behind whatever nearer thing cuts into its outline."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def hidden_part(mask, others, depth, min_frac=0.01):
    """Pixels of nearer objects that fall inside this object's convex hull and touch it."""
    h, w = mask.shape
    z0 = np.median(depth[mask])
    near = np.zeros((h, w), bool)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=5).astype(bool) & ~mask
    for o in others:
        touch = ring & o
        if touch.sum() < 8:
            continue
        # compare depths where the two meet, not their centres: a long table reaches far back
        idx = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        mine = depth[tuple(i[touch] for i in idx)]
        if np.median(depth[touch] / mine) < 0.985:
            near |= o
    if not near.any():
        return near
    hull = cv2.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32))
    inside = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull, 1).astype(bool)
    a = inside & near & ~mask
    a = ndimage.binary_opening(a, np.ones((3, 3)))
    cc, n = ndimage.label(a | mask)
    keep = np.unique(cc[mask])
    a &= np.isin(cc, keep[keep > 0])
    return a if a.sum() >= min_frac * mask.sum() and np.isfinite(z0) else np.zeros((h, w), bool)


def complete(rgb, depth, mask, extra, neighbours=400):
    """Colour and depth for `extra`, extrapolated from the object's own pixels only.

    Inverse depth is linear on planes, so a distance-weighted local linear fit continues
    flat faces exactly and stays bounded by the object's own depth range.
    """
    m8 = mask.astype(np.uint8)
    core = cv2.erode(m8, np.ones((3, 3), np.uint8), iterations=3).astype(bool)
    core = core if core.sum() > 50 else mask
    src = np.argwhere(core)
    if len(src) > 6000:
        src = src[np.random.default_rng(0).choice(len(src), 6000, replace=False)]
    inv = 1.0 / depth[src[:, 0], src[:, 1]]
    dst = np.argwhere(extra)
    coarse = dst[(dst % 4 == 0).all(1)]
    if len(coarse) < 4:
        coarse = dst
    d, i = cKDTree(src).query(coarse, k=min(neighbours, len(src)))
    w = np.exp(-((d - d[:, :1]) / 25.0) ** 2)
    X = np.concatenate([src[i] - coarse[:, None], np.ones((*i.shape, 1))], -1)
    A = np.einsum("nki,nk,nkj->nij", X, w, X) + np.eye(3) * np.array([30.0, 30.0, 1e-6])
    b = np.einsum("nki,nk,nk->ni", X, w, inv[i])
    lo, hi = np.percentile(inv, (0.5, 99.5))
    span = hi - lo
    val = np.linalg.solve(A, b[..., None])[:, 2, 0].clip(lo - 0.1 * span, hi + 0.1 * span)
    near = cKDTree(coarse).query(dst, k=min(4, len(coarse)))
    wd = 1 / np.maximum(near[0].reshape(len(dst), -1), 1e-3) ** 2
    est = (val[near[1].reshape(len(dst), -1)] * wd).sum(1) / wd.sum(1)
    z = depth.copy()
    z[extra] = 1 / est
    # paint from the object only: everything else is masked out first
    ys, xs = np.nonzero(mask | extra)
    sl = slice(max(0, ys.min() - 8), ys.max() + 9), slice(max(0, xs.min() - 8), xs.max() + 9)
    ix = ndimage.distance_transform_edt(~core[sl], return_distances=False, return_indices=True)
    own = np.where(core[sl][..., None], rgb[sl], rgb[sl][tuple(ix)])
    fill = cv2.inpaint(own.astype(np.uint8), (extra[sl] | (mask[sl] & ~core[sl])).astype(np.uint8), 7, cv2.INPAINT_NS)
    out = rgb.copy()
    out[sl][extra[sl]] = fill[extra[sl]]
    return out, z

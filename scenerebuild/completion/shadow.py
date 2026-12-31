"""Separate the shadow an object casts on nearby structure, so it can move with the object.

A learned inpainter predicts the surface without the object and its surroundings. The smooth
ratio source / prediction in linear light is the shadow. Then
    clean = source / ratio      goes to the background, keeping the real texture
    ratio                       becomes a dark transparent decal owned by the object
and clean * ratio reproduces the photo exactly.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from ..appearance.lighting import to_linear, to_srgb8

K3 = np.ones((3, 3), np.uint8)
LUM = np.array([0.2126, 0.7152, 0.0722])


def separate(rgb, objects, hidden, structure, inpaint, threshold=0.87, reach=0.35, max_residual=0.10):
    """objects: list of masks. Returns (deshadowed rgb, [ratio map or None per object], [extra mask]).

    extra: nearly black regions touching the object (tyres), better treated as the object itself."""
    h, w = hidden.shape
    rings = []
    lum = cv2.GaussianBlur((to_linear(rgb) @ LUM).astype(np.float32), (0, 0), max(2.0, 0.004 * max(h, w)))
    ab = cv2.cvtColor((cv2.GaussianBlur(rgb, (0, 0), 2) / 255).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 1:]
    for m in objects:
        ys, xs = np.nonzero(m)
        r = int(np.clip(reach * max(np.ptp(ys), np.ptp(xs)), 8, 0.09 * max(h, w)))
        d = ndimage.distance_transform_edt(~m)
        ring = (d < r) & (structure >= 0) & ~hidden
        # Long shadows leave the ring. Follow the dark region touching the object, judged against
        # the same surface further out, so the inpainter never sees its remaining end.
        far = np.zeros((h, w), bool)
        for j in np.unique(structure[ring]) if ring.any() else ():
            on = (structure == j) & ~hidden
            ref = on & (d >= r) & (d < 4 * r)
            if ref.sum() > 50:
                same = np.linalg.norm(ab - np.median(ab[ref], axis=0), axis=-1) < 10   # a dark tile changes hue
                far |= on & (d < 4 * r) & (lum < 0.8 * np.median(lum[ref])) & same
        cc, _ = ndimage.label(ndimage.binary_opening(far, K3, iterations=2))
        t = np.unique(cc[ring & (d < 12) & (cc > 0)])
        far = np.isin(cc, t) & (cc > 0)
        if 0 < far.sum() < 1.5 * m.sum():
            ring |= cv2.dilate(far.astype(np.uint8), K3, iterations=6).astype(bool) & (structure >= 0) & ~hidden
        rings.append(ring)
    if not rings:
        return rgb, [], []
    ask = hidden | np.any(rings, axis=0)
    guess = inpaint(rgb, ask)
    src, prd = to_linear(rgb) @ LUM, to_linear(guess) @ LUM
    sig = max(2.0, 0.004 * max(h, w))
    ok = (ask & ~hidden).astype(np.float32)
    num = cv2.GaussianBlur((np.log(src + 0.01) - np.log(prd + 0.01)).astype(np.float32) * ok, (0, 0), sig)
    den = cv2.GaussianBlur(ok, (0, 0), sig)
    ratio = np.exp(num / np.maximum(den, 1e-3))
    dark = ndimage.binary_opening((ratio < threshold) & ask & ~hidden, K3, iterations=2)
    # A shadow keeps the colour; a different material does not.
    lab = [cv2.cvtColor((c / 255).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 1:] for c in (rgb, guess)]
    chroma = cv2.GaussianBlur(np.linalg.norm(lab[0] - lab[1], axis=-1).astype(np.float32), (0, 0), sig)
    dark &= chroma < 14
    black = ndimage.binary_opening((src < 0.3 * prd) & (src < 0.02) & ask & ~hidden, K3)
    out, extra, total = [], [], np.ones((h, w))
    free = dark.copy()
    for m, ring in zip(objects, rings):
        near = cv2.dilate(m.astype(np.uint8), K3, iterations=9).astype(bool)
        cc, n = ndimage.label(black & ring)
        t = np.unique(cc[near & (cc > 0)])
        e = np.isin(cc, t) & (cc > 0)
        extra.append(e if e.sum() < 0.3 * m.sum() else np.zeros((h, w), bool))
        cc, n = ndimage.label(free & ring)
        touching = np.unique(cc[near & (cc > 0)])
        s = np.isin(cc, touching) & (cc > 0)
        if s.sum() < 0.01 * m.sum() + 30:
            out.append(None)
            continue
        # The prediction must reproduce the texture once the shadow is applied; otherwise the
        # ratio is texture error, not shade (typical on checkers and planks).
        rest = np.log(src[s] + 0.01) - np.log(prd[s] + 0.01) - np.log(ratio[s])
        if np.median(np.abs(rest)) > max_residual:
            out.append(None)
            continue
        free &= ~s
        # carry the shadow a little way under the object so no bright rim shows around it
        idx = ndimage.distance_transform_edt(~s, return_indices=True)
        under = s | (hidden & (idx[0] < 12))
        full = np.where(under, ratio[tuple(idx[1])], ratio)
        soft = np.clip(1.4 * cv2.GaussianBlur(under.astype(np.float32), (0, 0), sig), 0, 1)
        a = 1 - (1 - np.clip(full, 0.15, 1)) * soft
        out.append(a)
        total = np.minimum(total, a)
    # share overlaps in log space: smooth borders, and the product stays exactly `total`
    logs = sum((np.log(a) for a in out if a is not None), np.zeros((h, w)))
    share = np.where(logs < -1e-9, np.log(total) / np.minimum(logs, -1e-9), 1.0)
    out = [None if a is None else np.exp(np.log(a) * share) for a in out]
    clean = to_srgb8(to_linear(rgb) / total[..., None])
    return np.where((total < 0.999)[..., None], clean, rgb).astype(np.uint8), out, extra

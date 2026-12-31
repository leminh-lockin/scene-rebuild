"""Solve lamp strengths (never colours) so the summed renders match the photo: per object median colour, dark and bright ends.

solve_lights.py SCENE_DIR LIGHTS_DIR"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

d, L = Path(sys.argv[1]), Path(sys.argv[2])
s = json.loads((d / "scene.json").read_text())
names = sorted(p.stem for p in L.glob("*.npy") if p.stem != "glow")
R = np.stack([np.load(L / f"{n}.npy") for n in names])
G = np.load(L / "glow.npy")
h, w = G.shape[:2]
P = cv2.GaussianBlur(cv2.resize(cv2.imread(str(d / s["photo"]))[..., ::-1], (w, h), interpolation=cv2.INTER_AREA), (0, 0), 1).astype(float)
R = np.stack([cv2.GaussianBlur(r, (0, 0), 1) for r in R])
obj = []
for o in s["objects"]:
    m = cv2.erode(cv2.resize(cv2.imread(str(d / o["mask"]), 0), (w, h), interpolation=cv2.INTER_AREA), np.ones((3, 3))) > 200
    if m.sum() < 60:
        continue
    r, g, p = R[:, m], G[m], P[m]
    k = np.random.default_rng(0).permutation(m.sum())[:1500]
    lum = p[k].mean(1)
    obj.append((r[:, k], g[k], np.median(p[k], 0), np.percentile(lum, [10, 90]), m.sum() ** .5))


def srgb(x):
    x = np.clip(x, 0, 1)
    return 255 * np.where(x < .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)


def cost(q):
    k, e, W = np.exp(q), 0, 0
    for r, g, med, ends, a in obj:
        c = srgb(np.tensordot(k, r, 1) + g)
        e += a * (np.abs(np.median(c, 0) - med).mean() + .5 * np.abs(np.percentile(c.mean(1), [10, 90]) - ends).sum())
        W += a
    return e / W + .05 * np.abs(q).mean()


rng = np.random.default_rng(1)
starts = [np.zeros(len(names)), *rng.uniform(-2, 1, (3, len(names)))]
best = min((minimize(cost, q0, method="Powell", bounds=[(-4, 2)] * len(names),
                     options={"maxiter": 14, "ftol": 1e-4}) for q0 in starts), key=lambda b: b.fun)
print("cost before", round(cost(np.zeros(len(names))), 2), "after", round(best.fun, 2))
for n, q in zip(names, best.x):
    print(f"{n:22s} x {np.exp(q):.3f}")

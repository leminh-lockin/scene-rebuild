"""tone.py SCENE_DIR RENDER.png [REPORT.json]: per object, colour and contrast of a render against the photo.

Median sRGB and 10th/90th percentile brightness under the eroded mask. The last line is the mean contrast error:
|p10 photo - p10 render| + |p90 photo - p90 render|, weighted by area; lower is better."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

d = Path(sys.argv[1])
s = json.loads((d / "scene.json").read_text())
P = cv2.imread(str(d / s["photo"]))[..., ::-1]
R = cv2.resize(cv2.imread(sys.argv[2])[..., ::-1], P.shape[1::-1], interpolation=cv2.INTER_AREA)
P = cv2.GaussianBlur(P, (0, 0), 2)      # ignore film grain and sharpening
R = cv2.GaussianBlur(R, (0, 0), 2)
rows, err, col, area = [], 0, 0, 0
for o in s["objects"]:
    m = cv2.erode((cv2.imread(str(d / o["mask"]), 0) > 127).astype(np.uint8), np.ones((7, 7))) > 0
    if m.sum() < 150:
        continue
    a, b = np.median(P[m], 0), np.median(R[m], 0)
    pa, pb = (np.percentile(x[m].mean(1), [10, 90]) for x in (P, R))
    e, w = float(np.abs(pa - pb).sum()), float(m.sum())
    c = float(np.abs(a - b).mean())
    err, col, area = err + e * w, col + c * w, area + w
    rows.append((e * w ** .5, o["id"], a, b, pa, pb))
for _, n, a, b, pa, pb in sorted(rows, key=lambda r: -r[0])[:16]:
    print(f"{n:16s} median {a.astype(int)} -> {b.astype(int)}  p10/p90 {pa.astype(int)} -> {pb.astype(int)}")
print(f"TONE contrast {err / area:.2f}  median colour {col / area:.2f}")
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps({"contrast": err / area, "median": col / area}))

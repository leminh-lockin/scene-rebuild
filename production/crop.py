"""Cut one listed object out of its photo: python -m production.crop SCENE_DIR ID [ID ...] -o OUTDIR

Writes ID.png (photo, everything outside the mask light grey), ID_context.png (plain photo crop) and ID_mask.png,
square, at least 768 px, with a margin."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def crop(scene_dir, oid, out, margin=0.12, size=1024, grey=235):
    scene_dir, out = Path(scene_dir), Path(out)
    s = json.loads((scene_dir / "scene.json").read_text())
    o = next(x for x in s["objects"] if x["id"] == oid)
    rgb = cv2.imread(str(scene_dir / s["photo"]))
    m = cv2.imread(str(scene_dir / o["mask"]), 0) > 127
    if o["kind"] == "furniture":   # something small lying on it must not become a hole in the mesh
        n, lb, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
        m |= np.isin(lb, [i for i in range(1, n) if st[i, 4] < 0.04 * m.sum()])
    ys, xs = np.nonzero(m)
    side = int(max(np.ptp(xs), np.ptp(ys)) * (1 + 2 * margin)) + 2
    x0, y0 = (xs.min() + xs.max() - side) // 2, (ys.min() + ys.max() - side) // 2
    pad = side
    P = lambda a, v: cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=v)
    cut = lambda a: a[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    img, mask = cut(P(rgb, (grey,) * 3)), cut(P(m.astype(np.uint8) * 255, 0))
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC if side < size else cv2.INTER_AREA)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(mask, (0, 0), 1.2)[..., None] / 255.0
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{oid}_context.png"), img)
    cv2.imwrite(str(out / f"{oid}_mask.png"), (mask > 127).astype(np.uint8) * 255)
    cv2.imwrite(str(out / f"{oid}.png"), (img * a + grey * (1 - a)).astype(np.uint8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir"); ap.add_argument("ids", nargs="+"); ap.add_argument("-o", required=True)
    a = ap.parse_args()
    for i in a.ids:
        crop(a.scene_dir, i, a.o)

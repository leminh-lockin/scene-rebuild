"""photo -> camera.json, depth.npz, planes.json in a scene folder (metres, Z up, walls along X/Y).

python -m production.perceive PHOTO SCENE_DIR --scale METRES_PER_UNIT [--scale-from x0,y0,x1,y1,HEIGHT]
Perception itself (MoGe + SAM, GPU, locked) runs only when it is not cached yet.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from scenerebuild.geometry.camera import transform
from scenerebuild.perception.run import load
from scenerebuild.scene.layout import analyse

ROOT = Path(__file__).resolve().parents[1]


def perception(photo):
    key = hashlib.sha256(Path(photo).read_bytes()).hexdigest()[:20]
    out = ROOT / "runs/production_cache" / f"{key}.npz"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "scenerebuild.perception.run", str(Path(photo).resolve()), str(out)],
                       cwd=ROOT, check=True)
    return load(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("scene_dir")
    ap.add_argument("--scale", type=float, default=1.0, help="metres per perception unit")
    a = ap.parse_args()
    p = perception(a.photo)
    lay = analyse(p)
    T, s = lay.cam_to_world.copy(), a.scale
    walls = []
    for pl in lay.planes:
        n = T[:3, :3] @ pl.normal
        walls.append((int(pl.inliers.sum()), pl.kind, n, pl))
    side = [w for w in walls if abs(w[2][2]) < 0.25]
    if side:  # turn the world so that the largest wall runs along an axis
        n = max(side, key=lambda w: w[0])[2]
        turn = np.arctan2(n[1], n[0])
        turn = -(turn - np.round(turn / (np.pi / 2)) * np.pi / 2)
        c, q = np.cos(turn), np.sin(turn)
        T[:3] = np.array([[c, -q, 0], [q, c, 0], [0, 0, 1]]) @ T[:3]
    T[:3, 3] *= s
    pts = lay.points * s
    h, w = pts.shape[:2]
    out = Path(a.scene_dir); out.mkdir(parents=True, exist_ok=True)
    planes = []
    for size, kind, _, pl in sorted(walls, key=lambda x: -x[0]):
        q = transform(T, pts[pl.inliers])
        planes.append({"kind": kind, "share": round(size / (h * w), 4),
                       "normal": np.round(T[:3, :3] @ pl.normal, 4).tolist(),
                       "centre": np.round(np.median(q, 0), 3).tolist(),
                       "min": np.round(np.percentile(q, 1, 0), 3).tolist(),
                       "max": np.round(np.percentile(q, 99, 0), 3).tolist()})
    (out / "camera.json").write_text(json.dumps(
        {"width": w, "height": h, "K": np.round(p["K"], 4).tolist(), "cam_to_world": T.tolist(),
         "metres_per_unit": s, "median_depth": float(np.median(pts[lay.valid][:, 2]))}, indent=1))
    (out / "planes.json").write_text(json.dumps(planes, indent=1))
    np.savez_compressed(out / "depth.npz", points=pts.astype(np.float32), valid=lay.valid)
    print("PERCEIVE_OK camera height %.2f m, has_ground %s" % (T[2, 3], lay.has_ground))
    for q in planes:
        print(q)


if __name__ == "__main__":
    main()

"""Score finished scenes against a scene whose truth is known. Run by the lead only; builders never see the truth path.

python -m production.truth TRUTH.blend -o report.json name=scene.blend [name=scene.blend ...]

One picture has no scale, so each scene orbits about its own median depth and depths are divided by it (one number per
scene, taken at the input view). Orbit radii are cut to stay inside the room of the TRUTH, equally for everybody."""
import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from production import orbit
from production.measure import _cpu_lpips, _image, _worker, psnr, ssim
from production.run import blender_path

YAWS = (0, -15, 15, -30, 30, -45, 45)
ROOT = Path(__file__).resolve().parents[1]


def camera_of(blend, out, yaws=()):
    r = subprocess.run([blender_path(), "-b", str(Path(blend).resolve()), "--python-exit-code", "1", "-P", str(ROOT / "production/camera_of.py"),
                        "--", str(out), *map(str, yaws)], capture_output=True, text=True, timeout=300)
    if "CAMERA_OK" not in r.stdout:
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
    return json.loads(Path(out).read_text())


def poses(cam, free):
    T, m = np.array(cam["cam_to_world"]), cam["median_depth"]
    pivot, out = orbit.pivot_from_depth(T, m), []
    for y in YAWS:
        P = orbit.orbit_pose(T, y, pivot=pivot)
        P[:3, 3] = pivot + (P[:3, 3] - pivot) * free.get(str(y), 1.0)
        out.append({"name": f"yaw_{y:+03d}", "cam_to_world": P.tolist()})
        if y and "clip_start" in cam:   # only the input view looks through a wall; the others stand inside the room
            out[-1]["clip_start"] = .01
    return out


def shoot(blend, cam, free, d):
    """Views of one scene. With --keep the truth is rendered once and reused while file and poses are unchanged."""
    stamp = d.with_suffix(".stamp")
    key = json.dumps([str(Path(blend).resolve()), Path(blend).stat().st_mtime_ns, cam, poses(cam, free)], default=float)
    if stamp.exists() and stamp.read_text() == key and (d / "worker.json").exists():
        return d
    if d.exists():
        shutil.rmtree(d)
    _worker(blend, d, mode="truth", camera=cam, median_depth=cam["median_depth"], width=cam["width"], height=cam["height"],
            poses=poses(cam, free))
    stamp.write_text(key)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truth"); ap.add_argument("scenes", nargs="+"); ap.add_argument("-o", required=True)
    ap.add_argument("--keep", help="folder for the rendered views")
    a = ap.parse_args()
    lp, rep = _cpu_lpips(), {}
    with TemporaryDirectory(prefix="scene-truth-") as tmp:
        tmp = Path(a.keep or tmp); tmp.mkdir(parents=True, exist_ok=True)
        jobs = [("truth", a.truth), *(s.split("=", 1) for s in a.scenes)]
        cams = {n: camera_of(b, tmp / f"{n}.json", [y for y in YAWS if y] if n == "truth" else ()) for n, b in jobs}
        free = cams["truth"]["free"]
        want = cams["truth"]["width"] / cams["truth"]["height"]
        for n, c in cams.items():
            if abs(c["width"] / c["height"] / want - 1) > .01:
                raise SystemExit(f"{n}: picture shape {c['width']}x{c['height']} differs from the truth; not the same photo")
        with ThreadPoolExecutor(2) as ex:
            dirs = dict(zip([n for n, _ in jobs], ex.map(lambda j: shoot(j[1], cams[j[0]], free, tmp / j[0]), jobs)))
        for n, _ in jobs[1:]:
            rep[n] = []
            for i, y in enumerate(YAWS):
                e, c = [_image(dirs[k] / f"view_{i:02d}.png") for k in ("truth", n)]
                te, tc = [np.load(dirs[k] / f"view_{i:02d}.npz")["depth"] / cams[k]["median_depth"] for k in ("truth", n)]
                ok = np.isfinite(te)
                err = np.where(np.isfinite(tc[ok]), np.abs(tc[ok] - te[ok]) / te[ok], np.inf)
                rep[n].append({"yaw": y, "lpips": float(lp(c, e)) if lp else None, "ssim": ssim(c, e), "psnr": psnr(c, e),
                               "depth_error": float(np.median(err)), "depth_within_10pct": float((err < .1).mean())})
                print(n, {k: round(v, 3) for k, v in rep[n][-1].items()})
    Path(a.o).write_text(json.dumps({"free_radius": free, "scenes": rep}, indent=1))


if __name__ == "__main__":
    main()

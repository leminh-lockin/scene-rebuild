"""Score a finished run against benchmark truth. Reads truth only after reconstruction is done.

    python -m scenerebuild.evaluation.benchmark OUT.json SCENE=RUN_DIR [SCENE=RUN_DIR ...]
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..export import blend
from . import metrics as M

ROOT = Path(__file__).resolve().parents[2]
TRUTH = ROOT / "benchmarks/truth"
STRUCTURE = ("ground", "wall", "rug", "sidewalk", "building", "picture")   # not movable objects


def img(p):
    a = cv2.imread(str(p))
    if a is None:
        raise FileNotFoundError(p)
    return a[..., ::-1] / 255.0


def movable(name):
    return not name.startswith(STRUCTURE)


def surface_scores(pred, truth, visible_from, size):
    """Chamfer parts and F-score at 5 % of object size; hidden = truth side facing away."""
    tau = 0.05 * size
    d_pt = cKDTree(truth).query(pred)[0]
    d_tp = cKDTree(pred).query(truth)[0]
    out = {"accuracy": d_pt.mean() / size, "completeness": d_tp.mean() / size}
    p, r = (d_pt < tau).mean(), (d_tp < tau).mean()
    out["fscore"] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    out["recall_visible"] = float((d_tp[visible_from] < tau).mean()) if visible_from.any() else None
    out["recall_hidden"] = float((d_tp[~visible_from] < tau).mean()) if (~visible_from).any() else None
    return out


def score(scene, run_dir):
    run_dir = Path(run_dir).resolve()
    tdir = TRUTH / scene
    meta = json.loads((tdir / "meta.json").read_text())
    src = np.load(tdir / "source.npz")
    scn = json.loads((run_dir / "scene.json").read_text())
    names = np.array(meta["objects"])
    lab = np.load(run_dir / "labels.npz")
    td = src["depth"]
    ev = run_dir / "eval"

    blend.build(run_dir, run_dir / "scene.blend")
    # one scale per scene, from the source view only
    blend.views(run_dir / "scene.blend", ev / "src", [{"name": "source"}], geometry=True, render=False)
    ps = np.load(ev / "src/source.npz")
    s2 = lambda a: a[2::4, 2::4]   # ray casts sample every 4th pixel
    scale = M.median_depth_scale(ps["depth"], s2(td))

    # one one-to-one assignment, shared by edit and surface scores
    targets = [n for i, n in enumerate(names) if movable(n) and (src["ids"] == i).sum() >= 400]
    iou = np.array([[M.mask_iou(lab["ids"] == k, src["ids"] == list(names).index(n)) or 0 for k in range(len(lab["names"]))]
                    for n in targets]).reshape(len(targets), len(lab["names"]))
    r_, c_ = linear_sum_assignment(iou, maximize=True)
    paired = {targets[a]: (str(lab["names"][b]), float(iou[a, b])) for a, b in zip(r_, c_) if iou[a, b] >= 0.5}
    match = {n: paired[n][0] for n in meta["removable"] if n in paired}
    jobs = [{"name": "source"}] + [{"name": f"view_{v}", "translate": [x / scale for x in t]}
                                   for v, t in meta["views"].items()]
    jobs += [{"name": f"remove_{n}", "hide": [q]} for n, q in match.items()]
    with ThreadPoolExecutor(3) as ex:
        fr = ex.submit(blend.views, run_dir / "scene.blend", ev, jobs)
        fg = ex.submit(blend.views, run_dir / "scene.blend", ev, jobs, True, False)
        fp = ex.submit(blend.points, run_dir / "scene.blend", ev / "points.npz")
        report = fr.result()
        fg.result(), fp.result()

    row = {"run": str(run_dir.relative_to(ROOT)), "completion": scn["provenance"].get("completion"), "scale": scale}
    truth_src = img(ROOT / f"benchmarks/rgb/{scene}.png")
    for j in jobs:
        v = j["name"]
        if v.startswith("remove_"):
            continue
        t_img = truth_src if v == "source" else img(tdir / f"{v}.png")
        t, p = np.load(tdir / f"{v}.npz"), np.load(ev / f"{v}.npz")
        pi = img(ev / f"{v}.png")
        d = s2(t["depth"])
        have = np.isfinite(p["depth"])
        row[v] = {"psnr": M.psnr(pi, t_img), "ssim": M.ssim(pi, t_img),
                  "hole_fraction": M.hole_fraction(p["depth"], d),
                  "absrel_covered": M.absrel(p["depth"], d, have, scale=scale),
                  "delta1": M.delta1(p["depth"], d, scale=scale)}
    ignore = [i for i, n in enumerate(names) if not movable(n)] + [-1]
    remap = np.where(np.isin(src["ids"], ignore), -1, src["ids"])
    row["objects"] = M.object_scores(lab["ids"].astype(int), remap.astype(int), ignored_ids=(-1,))
    row["edits"] = {}
    for n in meta["removable"]:
        if n not in match:
            row["edits"][n] = None
            continue
        r = f"remove_{n}"
        exposed = src["ids"] == list(names).index(n)
        e = M.edit_score(img(ev / f"{r}.png"), img(tdir / f"{r}.png"), truth_src, exposed)
        t, p = s2(np.load(tdir / f"{r}.npz")["depth"]), np.load(ev / f"{r}.npz")["depth"]
        x = s2(exposed)
        e["exposed_hole_fraction"] = M.hole_fraction(p, t, x)
        e["exposed_absrel_covered"] = M.absrel(p, t, x & np.isfinite(p), scale=scale)
        row["edits"][n] = e

    # object surfaces in the truth world frame, hidden side included
    pts = np.load(ev / "points.npz")
    tp = np.load(tdir / "points.npz")
    A = np.array(scn["camera"]["cam_to_world"])
    B = src["cam_to_world"]
    row["surfaces"] = {}
    for i, n in enumerate(names):
        if n not in targets:
            continue
        if n not in paired or paired[n][0] not in pts:
            row["surfaces"][n] = None
            continue
        q, q_iou = paired[n]
        cam = (pts[q] - A[:3, 3]) @ A[:3, :3] * scale
        pred = cam @ B[:3, :3].T + B[:3, 3]
        c = (tp[n] - B[:3, 3]) @ B[:3, :3]
        u = np.floor(src["K"][0, 0] * c[:, 0] / c[:, 2] + src["K"][0, 2]).astype(int)
        w = np.floor(src["K"][1, 1] * c[:, 1] / c[:, 2] + src["K"][1, 2]).astype(int)
        inside = (u >= 0) & (u < td.shape[1]) & (w >= 0) & (w < td.shape[0])
        vis = np.zeros(len(c), bool)
        vis[inside] = (c[inside, 2] > 0) & (np.abs(c[inside, 2] / td[w[inside], u[inside]] - 1) < 0.01) & (src["ids"][w[inside], u[inside]] == i)
        row["surfaces"][n] = {"iou": q_iou, **surface_scores(pred, tp[n], vis, np.ptp(tp[n], axis=0).max())}
    row["blend"] = {k: report[k] for k in ("triangles", "mesh_objects", "images", "packed_images", "blender", "device")}
    row["blend"]["file_mb"] = round((run_dir / "scene.blend").stat().st_size / 1e6, 2)
    return row


def main(out, *pairs):
    pairs = [p.split("=", 1) for p in pairs]
    for s in {s for s, _ in pairs}:
        if not (TRUTH / s / "points.npz").exists():
            blend.points(TRUTH / s / "truth.blend", TRUTH / s / "points.npz")
    acc = M.MetricsAccumulator()
    with ThreadPoolExecutor(4) as ex:
        for (s, r), row in zip(pairs, ex.map(lambda a: score(*a), pairs)):
            acc.add(f"{s}:{Path(r).name}", row)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    acc.write_json(out)
    for r in json.loads(Path(out).read_text())["scenes"]:
        f = lambda x: " -- " if x is None else x if isinstance(x, str) else f"{x:.3f}"
        nov = [r[v] for v in r if v.startswith("view_")]
        sf = [x for x in r["surfaces"].values() if x]
        ed = [x for x in r["edits"].values() if x]
        mean = lambda l, k: f(np.mean([x[k] for x in l if x[k] is not None])) if l else " -- "
        print(f"{r['scene_id']:24s} src {f(r['source']['psnr'])}dB novel {mean(nov, 'psnr')}dB ssim {mean(nov, 'ssim')} "
              f"hole {mean(nov, 'hole_fraction')} absrel {mean(nov, 'absrel_covered')} | obj R {f(r['objects']['recall'])} P {f(r['objects']['precision'])} "
              f"| matched {len(sf)}/{len(r['surfaces'])} F {f(sum(x['fscore'] for x in sf) / max(1, len(r['surfaces'])))} hidden {mean(sf, 'recall_hidden')} acc {mean(sf, 'accuracy')} "
              f"| edits {len(ed)}/{len(r['edits'])} in {f(np.mean([e['prediction']['inside_mae'] for e in ed]) if ed else None)} (noop {f(np.mean([e['did_nothing']['inside_mae'] for e in ed]) if ed else None)}) "
              f"out {f(np.mean([e['prediction']['outside_mae'] for e in ed]) if ed else None)}")


if __name__ == "__main__":
    main(*sys.argv[1:])

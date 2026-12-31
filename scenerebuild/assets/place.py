"""Generate a full mesh for each object crop and register it to the observed points."""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..geometry.camera import transform
from ..geometry.mesh import Mesh
from .generate import ROOT, TSR_TO_CAM, frame_crop
from .register import apply, register


def _fit(args):
    path, pts_world, mask, K, T, ground = args
    m = Mesh.load(path)
    # TripoSR answers in the input camera's frame, so the starting pose is known
    m = Mesh(m.vertices @ (T[:3, :3] @ TSR_TO_CAM).T, m.faces, None, m.colors)
    reg = register(m, pts_world, mask, K, T, ground)
    return apply(m, reg), reg


def generate_backs(images, masks, extras, pts_cam, K, T, ground_z, work, min_pixels=900, workers=4):
    """images: one RGB per object (hidden parts painted in). Returns ({index: placed Mesh}, {index: report}); rejected fits only appear in the report."""
    import cv2
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    items, idx = [], []
    reports = {}
    for i, m in enumerate(masks):
        if m.sum() < min_pixels:
            reports[i] = {"generator": "skipped: too few pixels"}
            continue
        p = work / f"{i:03d}"
        cv2.imwrite(f"{p}.png", cv2.cvtColor(frame_crop(images[i], m if extras[i] is None else m | extras[i]), cv2.COLOR_RGB2BGR))
        items.append({"rgba": f"{p}.png", "out": f"{p}.npz"})
        idx.append(i)
    if not items:
        return {}, reports
    job = work / "job.json"
    job.write_text(json.dumps({"items": items, "resolution": 160}))
    subprocess.run([sys.executable, "-m", "scenerebuild.assets.generate", str(job.resolve())],
                   check=True, cwd=ROOT, timeout=1800, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = {r["out"]: r["ok"] for r in json.loads(Path(f"{job}.report.json").read_text())}
    tasks, order = [], []
    for i, it in zip(idx, items):
        if not ok.get(it["out"]):
            reports[i] = {"generator": "failed: empty mesh"}
            continue
        m = cv2.erode(masks[i].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
        m = m if m.sum() > 200 else masks[i]
        w = transform(T, pts_cam[m])
        lo = np.percentile(w[:, 2], 1)
        size = np.ptp(np.percentile(w, (2, 98), axis=0), axis=0).max()
        on_ground = ground_z is not None and lo - ground_z < 0.08 * size
        full = masks[i] if extras[i] is None else masks[i] | extras[i]
        tasks.append((it["out"], w, full, K, T, ground_z if on_ground else None))
        order.append(i)
    placed = {}
    with ProcessPoolExecutor(min(workers, max(1, len(tasks)))) as ex:
        for i, (mesh, reg) in zip(order, ex.map(_fit, tasks)):
            reports[i] = {"generator": reg.reason, "score": {k: round(float(v), 4) for k, v in reg.score.items()}}
            if reg.accepted:
                placed[i] = mesh
    return placed, reports

"""GPU perception in its own process: image -> point map, intrinsics, SAM masks.

    python -m scenerebuild.perception.run IMAGE OUT.npz [IMAGE OUT.npz ...]   # models load once

Holds runs/.gpu.lock while the GPU is in use. Backends (licences checked 2026-12-28):
SAM 2.1 small (Apache-2.0). MoGe-1 ViT-L: code MIT; weights are disputed: the checkpoint card says
MIT, the official README says CC BY-NC-SA 4.0. Treat results as NON-COMMERCIAL until clarified.
"""
from __future__ import annotations

import fcntl
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOGE = ("Ruicheng/moge-vitl", "ad326bfb61facd6c52b5a825bc1e34d7c97d9672")
DAV2 = ("depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99")
SAM = ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03")


def load_image(path, max_side=1280):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"cannot decode image: {path}")
    if min(im.shape[:2]) < 64:
        raise ValueError(f"image too small: {im.shape[1]}x{im.shape[0]}")
    s = max_side / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def load_geometry():
    sys.path.insert(0, str(ROOT / "third_party/MoGe"))
    from huggingface_hub import hf_hub_download
    from moge.model.v1 import MoGeModel
    m = MoGeModel.from_pretrained(hf_hub_download(MOGE[0], "model.pt", revision=MOGE[1])).cuda().eval()
    return m


def geometry(m, rgb, torch):
    x = torch.tensor(rgb / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
    with torch.inference_mode():
        o = m.infer(x, use_fp16=True)
    h, w = rgb.shape[:2]
    K = np.diag([w, h, 1.0]) @ o["intrinsics"].double().cpu().numpy()
    depth = o["depth"].float().cpu().numpy()
    mask = o["mask"].cpu().numpy() & np.isfinite(depth) & (depth > 0)
    return np.where(mask, depth, 0).astype(np.float32), mask, K


def load_relative():
    from transformers import pipeline
    return pipeline("depth-estimation", model=DAV2[0], revision=DAV2[1], device=0)


def relative_geometry(pipe, rgb, torch):
    """Commercially usable alternative (Apache-2.0); field of view is assumed, not estimated."""
    from PIL import Image

    from .relative import solve
    d = pipe(Image.fromarray(rgb))["predicted_depth"].float()
    d = torch.nn.functional.interpolate(d.reshape(1, 1, *d.shape[-2:]), rgb.shape[:2], mode="bilinear")[0, 0]
    z, valid, K, note = solve(d.cpu().numpy().astype(np.float64))
    return z.astype(np.float32), valid, K, note


def load_segments():
    from transformers import pipeline
    return pipeline("mask-generation", model=SAM[0], revision=SAM[1], device=0)


def segments(gen, rgb, torch):
    from PIL import Image
    out = gen(Image.fromarray(rgb), points_per_batch=32, points_per_crop=32,
              pred_iou_thresh=0.8, stability_score_thresh=0.9)
    masks = np.array([np.asarray(m, bool) for m in out["masks"]]).reshape(-1, *rgb.shape[:2])
    return masks, np.array([float(s) for s in out["scores"]], np.float32)


def main(*args):
    import torch
    relative = args[0] == "--relative"
    args = args[1:] if relative else args
    geo = (load_relative, relative_geometry) if relative else (load_geometry, geometry)
    jobs = [(load_image(i), Path(o)) for i, o in zip(args[::2], args[1::2])]
    infos = [{"backends": {"geometry": "@".join(DAV2 if relative else MOGE), "segmentation": "@".join(SAM)},
              "image_size": [rgb.shape[1], rgb.shape[0]]} for rgb, _ in jobs]
    res = [{} for _ in jobs]
    (ROOT / "runs").mkdir(exist_ok=True)
    with open(ROOT / "runs/.gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, loader, fn in (("geometry", *geo),
                                 ("segmentation", load_segments, segments)):
            model = loader()
            for (rgb, _), info, r in zip(jobs, infos, res):
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                r[name] = fn(model, rgb, torch)
                info[name] = {"seconds": round(time.time() - t, 2),
                              "peak_allocated_mb": torch.cuda.max_memory_allocated() // 2**20,
                              "peak_reserved_mb": torch.cuda.max_memory_reserved() // 2**20}
            del model
            torch.cuda.empty_cache()
    for (rgb, out), info, r in zip(jobs, infos, res):
        depth, valid, K = r["geometry"][:3]
        if len(r["geometry"]) > 3:
            info["geometry"].update(r["geometry"][3])
        masks, scores = r["segmentation"]
        tmp = Path(str(out) + ".tmp.npz")
        np.savez(tmp, rgb=rgb, depth=depth, valid=valid, K=K, scores=scores,
                 masks=np.packbits(masks, axis=-1), info=json.dumps(info))
        tmp.replace(out)
        print(json.dumps(info), len(masks))


def load(path):
    with np.load(path) as d:
        h, w = d["depth"].shape
        return dict(rgb=d["rgb"], depth=d["depth"].astype(np.float64), valid=d["valid"], K=d["K"],
                    scores=d["scores"], info=json.loads(str(d["info"])),
                    masks=np.unpackbits(d["masks"], axis=-1, count=w).astype(bool).reshape(-1, h, w))


if __name__ == "__main__":
    main(*sys.argv[1:])

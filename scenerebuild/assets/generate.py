"""Image-to-3D for object crops in its own GPU process (TripoSR, code and weights MIT).

    python -m scenerebuild.assets.generate JOB.json
JOB: {"items": [{"rgba": path.png, "out": path.npz}], "resolution": 192}

Output meshes are in TripoSR's frame: +Z up, the input camera looks from +X towards -X.
"""
from __future__ import annotations

import fcntl
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ("stabilityai/TripoSR", "5b521936b01fbe1890f6f9baed0254ab6351c04a")
# maps TripoSR axes to OpenCV camera axes for the assumed frontal input camera
TSR_TO_CAM = np.array([[0.0, 1, 0], [0, 0, -1], [-1, 0, 0]])


def _shims(torch):
    """TripoSR needs a CUDA-compiled marching cubes and imports rembg/imageio; replace them."""
    from skimage.measure import marching_cubes as mc

    def marching_cubes(vol, iso):
        a = vol.float().cpu().numpy()
        if not a.min() < iso < a.max():
            return torch.zeros((0, 3)), torch.zeros((0, 3), dtype=torch.long)
        v, f, _, _ = mc(a, iso)
        return torch.from_numpy(v[:, ::-1].copy()), torch.from_numpy(f.astype(np.int64))

    m = types.ModuleType("torchmcubes")
    m.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = m
    for n in ("rembg", "imageio"):
        sys.modules.setdefault(n, types.ModuleType(n))
    sys.modules["rembg"].remove = None


VIT_RENAMES = (("encoder.layer.", "layers."), ("attention.attention.query", "attention.q_proj"),
               ("attention.attention.key", "attention.k_proj"),
               ("attention.attention.value", "attention.v_proj"),
               ("attention.output.dense", "attention.o_proj"),
               ("intermediate.dense", "mlp.fc1"), ("output.dense", "mlp.fc2"))


def load_model(directory, torch):
    """Strict load; newer transformers releases renamed the ViT parameters."""
    from omegaconf import OmegaConf
    from tsr.system import TSR
    cfg = OmegaConf.load(directory / "config.yaml")
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    sd = torch.load(directory / "model.ckpt", map_location="cpu", weights_only=True)
    if any(".mlp.fc1." in k for k in model.state_dict()):
        new = {}
        for k, v in sd.items():
            if k.startswith("image_tokenizer.model."):
                for a, b in VIT_RENAMES:
                    k = k.replace(a, b)
            new[k] = v
        sd = new
    model.load_state_dict(sd, strict=True)
    return model


def frame_crop(rgb, mask, ratio=0.85, size=512):
    """Object centred on grey, as TripoSR expects."""
    import cv2
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(np.ceil(max(y1 - y0, x1 - x0) / ratio))
    out = np.full((side, side, 3), 127.5, np.float32)
    a = mask[y0:y1, x0:x1, None].astype(np.float32)
    oy, ox = (side - (y1 - y0)) // 2, (side - (x1 - x0)) // 2
    out[oy:oy + y1 - y0, ox:ox + x1 - x0] = rgb[y0:y1, x0:x1] * a + 127.5 * (1 - a)
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
                      ).clip(0, 255).astype(np.uint8)


def main(job_path):
    import torch
    from PIL import Image
    job = json.load(open(job_path))
    _shims(torch)
    sys.path.insert(0, str(ROOT / "third_party/TripoSR"))
    from huggingface_hub import hf_hub_download
    d = Path(hf_hub_download(REPO[0], "model.ckpt", revision=REPO[1])).parent
    hf_hub_download(REPO[0], "config.yaml", revision=REPO[1])
    with open(ROOT / "runs/.gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        m = load_model(d, torch)
        m.renderer.set_chunk_size(8192)
        m.cuda().eval()
        rep = []
        for it in job["items"]:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            with torch.no_grad():
                code = m([Image.open(it["rgba"]).convert("RGB")], device="cuda")
                mesh = m.extract_mesh(code, True, resolution=job.get("resolution", 192))[0]
            ok = len(mesh.faces) > 0
            if ok:
                # keep the main body: floaters break registration
                parts = mesh.split(only_watertight=False)
                if len(parts) > 1:
                    big = max(len(p.faces) for p in parts)
                    import trimesh
                    mesh = trimesh.util.concatenate([p for p in parts if len(p.faces) > 0.05 * big])
                np.savez_compressed(it["out"], vertices=mesh.vertices.astype(np.float32),
                                    faces=mesh.faces.astype(np.int32),
                                    colors=(mesh.visual.vertex_colors[:, :3] / 255).astype(np.float32))
            rep.append({"out": it["out"], "ok": ok, "vertices": len(mesh.vertices),
                        "seconds": round(time.time() - t, 2),
                        "peak_allocated_mb": torch.cuda.max_memory_allocated() // 2**20,
                        "peak_reserved_mb": torch.cuda.max_memory_reserved() // 2**20})
    json.dump(rep, open(str(job_path) + ".report.json", "w"), indent=1)
    print("GENERATE_OK", json.dumps(rep))


if __name__ == "__main__":
    main(sys.argv[1])

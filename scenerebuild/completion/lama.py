"""LaMa inpainting (Apache-2.0) as a GPU subprocess: python -m scenerebuild.completion.lama IN.npz OUT.npy"""
from __future__ import annotations

import fcntl
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models/lama/generator.safetensors"


def inpaint(rgb, mask):
    if not WEIGHTS.exists():
        raise FileNotFoundError("LaMa weights missing: see scripts/convert_lama.py")
    with tempfile.TemporaryDirectory() as d:
        np.savez(f"{d}/in.npz", rgb=rgb, mask=mask)
        subprocess.run([sys.executable, "-m", "scenerebuild.completion.lama", f"{d}/in.npz", f"{d}/out.npy"],
                       check=True, cwd=ROOT, timeout=600)
        return np.load(f"{d}/out.npy")


def _generator():
    """Import only the network definition; its package pulls in unused training dependencies."""
    base = ROOT / "third_party/lama/saicinpainting"
    for name, path in (("saicinpainting", base), ("saicinpainting.training", base / "training"),
                       ("saicinpainting.training.modules", base / "training/modules")):
        m = types.ModuleType(name)
        m.__path__ = [str(path)]
        sys.modules[name] = m
    ut = types.ModuleType("saicinpainting.utils")
    ut.get_shape = lambda t: getattr(t, "shape", None)
    sys.modules["saicinpainting.utils"] = ut
    st = types.ModuleType("saicinpainting.training.modules.spatial_transform")
    st.LearnableSpatialTransformWrapper = None      # not used by big-lama's config
    sys.modules[st.__name__] = st
    from saicinpainting.training.modules.ffc import FFCResNetGenerator
    lfu = {"enable_lfu": False}
    return FFCResNetGenerator(4, 3, ngf=64, n_downsampling=3, n_blocks=18, add_out_act="sigmoid",
                              init_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, **lfu},
                              downsample_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, **lfu},
                              resnet_conv_kwargs={"ratio_gin": .75, "ratio_gout": .75, **lfu})


def main(src, dst):
    import torch
    from safetensors.torch import load_file
    d = np.load(src)
    rgb, mask = d["rgb"], d["mask"]
    h, w = mask.shape
    H, W = -h % 8 + h, -w % 8 + w
    img = np.pad(rgb, ((0, H - h), (0, W - w), (0, 0)), "symmetric")
    m = np.pad(mask, ((0, H - h), (0, W - w)), "symmetric")
    with open(ROOT / "runs/.gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        g = _generator()
        g.load_state_dict(load_file(WEIGHTS), strict=True)
        g.cuda().eval()
        x = torch.tensor(img / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)[None]
        k = torch.tensor(m, dtype=torch.float32, device="cuda")[None, None]
        with torch.inference_mode():
            y = g(torch.cat([x * (1 - k), k], 1))
        print("LAMA_OK peak_reserved_mb", torch.cuda.max_memory_reserved() // 2**20)
    out = (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    np.save(dst, out[:h, :w])


if __name__ == "__main__":
    main(*sys.argv[1:3])

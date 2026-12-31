"""Extract LaMa generator tensors from the official checkpoint without running its pickle code.

Every class outside a small allow-list becomes an inert placeholder.
Usage: python scripts/convert_lama.py best.ckpt models/lama/generator.safetensors
"""
import pickle
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import save_file

ALLOWED = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
           ("torch._utils", "_rebuild_parameter")}


class Inert:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return Inert()

    def __setstate__(self, s):
        pass

    def __setitem__(self, k, v):
        pass

    def append(self, v):
        pass

    def extend(self, v):
        pass


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        return Inert


src, dst = sys.argv[1:3]
mod = types.ModuleType("safe_pickle")
mod.Unpickler, mod.load = Safe, lambda f, **k: Safe(f, **k).load()
sd = torch.load(src, map_location="cpu", weights_only=False, pickle_module=mod)["state_dict"]
gen = {k[len("generator."):]: v.contiguous().clone() for k, v in sd.items() if k.startswith("generator.")}
Path(dst).parent.mkdir(parents=True, exist_ok=True)
save_file(gen, dst)
print(len(gen), "tensors", sum(v.numel() for v in gen.values()) / 1e6, "M values")

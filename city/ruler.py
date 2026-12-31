"""The ruler of FORM.md section 8. All errors are 0 for a picture against itself and at most 1.

    python -m city.ruler PICTURE_THINGS_DIR PICTURE BUILD_DIR -o marks.json [--horizon Y]

BUILD_DIR: beauty.png, passes.npz (`depth` metres with inf = sky, `ids`), scene.json; optional
cost.json and flight frames flight*/passes.npz or flight/*.npz (for the holes).
Pictures are uint8 RGB arrays; depth of the reference and the build is compared as relative inverse depth.
"""
import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from city.things import inverse

SCENE = ("outline", "position", "depth_order", "colour", "brightness", "style")
STYLE_SIDE = 512
# The raw distance lies in 0..1; the six pairs of concept 06..09 have a mean of 0.165. The scale was 6.0 (two unrelated
# night pictures come to about 1), but every early build was then cut off at 1 and builds could not be told apart.
# Set to 2.0 on 2026-12-30, before any exam mark. It reacts strongly to blur: compare only renders of one size.
STYLE_SCALE = 2.0
ALEXNET = "alexnet-owt-7be5be79.pth"


def candidates(ids, scene):
    """Every role (all its ids) and every single object of a build as (name, role, ids)."""
    roles = {}
    for o in scene:
        roles.setdefault(o.get("role", ""), []).append(o["id"])
    out = [(role, role, members) for role, members in roles.items()]
    out += [(f"#{o['id']}", o.get("role", ""), [o["id"]]) for o in scene if len(roles[o.get("role", "")]) > 1]
    return out


def match(masks, things, ids, scene):
    """For each reference mask: (IoU, matched role, build mask or None).

    A thing that names a role is compared with that role; otherwise with the best role or object.
    """
    values, index = np.unique(ids, return_inverse=True)
    index = index.reshape(ids.shape)
    total = np.bincount(index.ravel(), minlength=len(values))
    slot = {int(v): i for i, v in enumerate(values)}
    cands = candidates(ids, scene)
    member = np.zeros((len(cands), len(values)), bool)
    for c, (_, _, members) in enumerate(cands):
        member[c, [slot[m] for m in members if m in slot]] = True
    area = member @ total
    out = []
    for mask, thing in zip(masks, things):
        inter = member @ np.bincount(index[mask], minlength=len(values))
        iou = inter / np.maximum(area + mask.sum() - inter, 1)
        if thing.get("role"):
            allowed = [c for c, x in enumerate(cands) if x[0] == thing["role"]]
        else:
            allowed = list(range(len(cands)))
        best = max(allowed, key=lambda c: iou[c], default=None)
        if best is None or iou[best] == 0:
            out.append((0.0, thing.get("role", ""), None))
        else:
            out.append((float(iou[best]), cands[best][1], member[best][index]))
    return out


def outline_error(matched):
    return float(1 - np.mean([iou for iou, _, _ in matched])) if matched else 0.0


def centre(mask):
    y, x = np.nonzero(mask)
    return np.array([(x.mean() + 0.5) * 1000 / mask.shape[1], (y.mean() + 0.5) * 1000 / mask.shape[0]])


def position_error(masks, things, matched):
    """Centre distance / 1000 over the things named as landmarks, or over all things when none is."""
    chosen = [i for i, t in enumerate(things) if t.get("role", "").startswith("landmark")] or range(len(things))
    d = [1.0 if matched[i][2] is None else
         min(float(np.linalg.norm(centre(masks[i]) - centre(matched[i][2]))) / 1000, 1.0) for i in chosen]
    return float(np.mean(d)) if d else 0.0


def depth_order_error(reference, build, pairs=2000, margin=0.02, seed=0):
    """Share of wrong pairs. Both are relative inverse depth; pairs the reference holds level are skipped."""
    a, b = np.random.default_rng(seed).integers(0, reference.size, (2, pairs * 4))
    r = reference.ravel()[a].astype(np.float64) - reference.ravel()[b]
    use = np.nonzero(np.abs(r) > margin * np.ptp(reference))[0][:pairs]
    if not len(use):
        return 0.0
    s = build.ravel()[a[use]].astype(np.float64) - build.ravel()[b[use]]
    return float(np.mean(np.sign(r[use]) != np.sign(s)))


def lab(rgb):
    """sRGB uint8 -> CIE Lab (D65)."""
    c = np.asarray(rgb, np.float64) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz /= [0.95047, 1.0, 1.08883]
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def colour_error(picture, build, depth=None):
    """Mean Lab distance / 100 of a 3 x 3 grid and of the near, middle and far thirds of the reference depth."""
    p, q = lab(picture), lab(build)
    h, w = p.shape[:2]
    regions = []
    for i in range(3):
        for j in range(3):
            regions.append(np.s_[i * h // 3:(i + 1) * h // 3, j * w // 3:(j + 1) * w // 3])
    if depth is not None:
        low, high = np.quantile(depth, [1 / 3, 2 / 3])
        regions += [depth > high, (depth > low) & (depth <= high), depth <= low]
    d = [np.linalg.norm(p[r].reshape(-1, 3).mean(0) - q[r].reshape(-1, 3).mean(0))
         for r in regions if p[r].size]
    return float(min(np.mean(d) / 100, 1.0))


def brightness_error(picture, build, bins=32):
    """Earth mover's distance of the luma histograms (0 = same, 1 = black against white)."""
    def cdf(a):
        luma = np.asarray(a, np.float64) @ [0.2126, 0.7152, 0.0722]
        hist = np.histogram(luma, bins, (0, 256))[0]
        return np.cumsum(hist) / hist.sum()
    return float(np.abs(cdf(picture) - cdf(build)).sum() / (bins - 1))


@lru_cache(1)
def alexnet():
    """The fixed ImageNet AlexNet of the torch cache (no VGG16 or DINO weights are on this machine)."""
    import torch
    from torchvision.models import alexnet as build
    hub = Path(os.environ.get("TORCH_HOME", "~/.cache/torch")).expanduser() / "hub/checkpoints"
    net = build()
    net.load_state_dict(torch.load(hub / ALEXNET, map_location="cpu", weights_only=True))
    return net.features.eval().requires_grad_(False)


def grams(picture):
    """Gram matrices of the five ReLU layers of a picture whose long side is 512 px. CPU, deterministic."""
    import torch
    im = Image.fromarray(np.asarray(picture, np.uint8))
    s = STYLE_SIDE / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x = torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)
    x = ((x - torch.tensor([0.485, 0.456, 0.406])[:, None, None])
         / torch.tensor([0.229, 0.224, 0.225])[:, None, None])[None]
    out = []
    with torch.inference_mode():
        for layer in alexnet():
            x = layer(x)
            if isinstance(layer, torch.nn.ReLU):
                f = x[0].flatten(1)
                out.append((f @ f.T / f.shape[1]).numpy().astype(np.float64))
    return out


def style_distance(picture, build):
    """Unscaled: mean over layers of |G1 - G2|^2 / (|G1|^2 + |G2|^2)."""
    return float(np.mean([((a - b) ** 2).sum() / max((a ** 2).sum() + (b ** 2).sum(), 1e-12)
                          for a, b in zip(grams(picture), grams(build))]))


def style_error(picture, build):
    return min(STYLE_SCALE * style_distance(picture, build), 1.0)


def holes_error(depths, horizon=500.0, margin=50.0):
    """Share of pixels below the horizon (0..1000, plus a margin for the far edge) that hit nothing."""
    shares = []
    for d in depths:
        low = d[int(np.ceil(d.shape[0] * min(horizon + margin, 1000) / 1000)):]
        if low.size:
            shares.append(float(np.mean(~np.isfinite(low))))
    return float(np.mean(shares)) if shares else 0.0


def errors(picture, masks, things, depth, build, build_depth, ids, scene):
    """All errors of one picture against one build. `depth` may be None (then no depth order)."""
    matched = match(masks, things, ids, scene)
    e = {
        "outline": outline_error(matched),
        "position": position_error(masks, things, matched),
        "depth_order": None if depth is None else depth_order_error(depth, inverse(build_depth)),
        "colour": colour_error(picture, build, depth),
        "brightness": brightness_error(picture, build),
        "style": style_error(picture, build),
    }
    e["scene"] = float(np.mean([e[k] for k in SCENE if e[k] is not None]))
    e["things"] = [{"name": t["name"], "iou": round(iou, 4), "role": role}
                   for t, (iou, role, _) in zip(things, matched)]
    return e


def resized(array, size, mode):
    if array.shape[1::-1] == size:
        return array
    return np.asarray(Image.fromarray(array).resize(size, mode))


def measure(things_dir, picture, build_dir, horizon=500.0):
    things_dir, build_dir = Path(things_dir), Path(build_dir)
    info = json.loads((things_dir / "things.json").read_text())
    with np.load(things_dir / "masks.npz") as d:
        masks = d["masks"]
    depth = np.load(things_dir / "depth.npy") if (things_dir / "depth.npy").exists() else None
    picture = np.asarray(Image.open(picture).convert("RGB"))
    size = picture.shape[1::-1]
    if masks.shape[1:] != picture.shape[:2]:
        raise SystemExit(f"the things are {masks.shape[1:]}, the picture is {picture.shape[:2]}")
    build = resized(np.asarray(Image.open(build_dir / "beauty.png").convert("RGB")), size, Image.LANCZOS)
    with np.load(build_dir / "passes.npz") as d:
        build_depth = resized(d["depth"].astype(np.float32), size, Image.NEAREST)
        ids = resized(d["ids"].astype(np.int32), size, Image.NEAREST)
    scene = json.loads((build_dir / "scene.json").read_text())
    out = errors(picture, masks, info["things"], depth, build, build_depth, ids, scene)
    frames = sorted(build_dir.glob("flight*/passes.npz")) or sorted(build_dir.glob("flight/*.npz"))
    out["holes"] = holes_error((np.load(f)["depth"] for f in frames), horizon) if frames else None
    cost = build_dir / "cost.json"
    cost = json.loads(cost.read_text()) if cost.exists() else {}
    out.update({k: cost.get(k) for k in ("gpu_peak_mb", "seconds", "paid_tokens")})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="city.ruler")
    ap.add_argument("things_dir")
    ap.add_argument("picture")
    ap.add_argument("build_dir")
    ap.add_argument("-o", "--out", default="marks.json")
    ap.add_argument("--horizon", type=float, default=500.0, help="picture y of eye level, for the holes")
    a = ap.parse_args(argv)
    out = measure(a.things_dir, a.picture, a.build_dir, a.horizon)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(" ".join(f"{k} {out[k]:.4f}" for k in (*SCENE, "scene", "holes") if out[k] is not None))


if __name__ == "__main__":
    main()

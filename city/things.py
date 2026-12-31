"""The reference of a picture: one mask per thing and a relative depth map.

    python -m city.things PICTURE BOXES.json -o THINGS_DIR           (SAM 2.1 + Depth Anything V2 Small)
    python -m city.things PICTURE --ids ids.npz --scene scene.json -o THINGS_DIR    (rendered picture, no model)

depth.npy is relative inverse depth: 1 nearest, 0 sky. Boxes and points are 0..1000.
"""
import argparse
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SAM = ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03")
DEPTH = ("depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99")
LOCK = Path(os.environ.get("CITY_GPU_LOCK", Path(__file__).resolve().parents[1] / "runs/.gpu.lock"))
MOST = 10
BACKGROUND = ("ground", "sky", "water")
COLOURS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212)]


def inverse(depth):
    """Metres (inf = sky) -> relative inverse depth in 0..1."""
    d = np.asarray(depth, np.float64)
    inv = np.where(np.isfinite(d) & (d > 0), 1.0 / np.maximum(d, 1e-3), 0.0)
    return (inv / max(inv.max(), 1e-12)).astype(np.float32)


@contextmanager
def gpu():
    import torch
    if not torch.cuda.is_available():
        yield "cpu"
        return
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield "cuda"
        finally:
            torch.cuda.empty_cache()


def segment(picture, boxes, device):
    import torch
    from transformers import Sam2Model, Sam2Processor
    processor = Sam2Processor.from_pretrained(SAM[0], revision=SAM[1])
    model = Sam2Model.from_pretrained(SAM[0], revision=SAM[1]).to(device).eval()
    w, h = picture.size
    scale = np.array([w / 1000, h / 1000])
    masks, scores = [], []
    for b in boxes:
        prompt = {"input_boxes": [[(np.array(b["box"]).reshape(2, 2) * scale).ravel().tolist()]]}
        if b.get("points"):
            pts = (np.array(b["points"]) * scale).tolist()
            prompt.update(input_points=[[pts]], input_labels=[[[1] * len(pts)]])
        x = processor(images=picture, return_tensors="pt", **prompt).to(device)
        with torch.inference_mode():
            out = model(**x, multimask_output=False)
        m = processor.post_process_masks(out.pred_masks.cpu(), x["original_sizes"].cpu())[0]
        masks.append(despeckle(np.asarray(m[0, 0], bool)))
        scores.append(float(out.iou_scores[0, 0, 0]))
    return np.array(masks), scores


def despeckle(mask, least=0.02):
    """Drop loose bits smaller than `least` of the whole mask."""
    from scipy import ndimage
    label, n = ndimage.label(mask)
    if n < 2:
        return mask
    size = np.bincount(label.ravel())
    size[0] = 0
    return (size >= least * mask.sum())[label]


def exclusive(masks):
    """A pixel belongs to one thing, as in an id map: the smallest mask that holds it."""
    taken = np.zeros(masks.shape[1:], bool)
    for i in np.argsort(masks.sum((1, 2)), kind="stable"):
        masks[i] &= ~taken
        taken |= masks[i]
    return masks


def estimate_depth(picture, device):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(DEPTH[0], revision=DEPTH[1])
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH[0], revision=DEPTH[1]).to(device).eval()
    x = processor(images=picture, return_tensors="pt").to(device)
    with torch.inference_mode():
        d = model(**x).predicted_depth
        d = torch.nn.functional.interpolate(d[:, None], picture.size[::-1], mode="bilinear")[0, 0]
    d = d.float().cpu().numpy()
    return (d - d.min()) / max(float(d.max() - d.min()), 1e-12)


def from_ids(ids, scene):
    """The ten largest things of an id map. A named role (landmark:0) is one thing, each building its own."""
    groups = {}
    for o in scene:
        role = o.get("role", "")
        if role.split(":")[0] in BACKGROUND:
            continue
        key = role if ":" in role else f"{role}#{o['id']}"
        g = groups.setdefault(key, {"name": o.get("name") or key, "true_role": role, "ids": []})
        g["ids"].append(o["id"])
    found = [(np.isin(ids, g.pop("ids")), g) for g in groups.values()]
    found = sorted((f for f in found if f[0].any()), key=lambda f: -int(f[0].sum()))[:MOST]
    masks = np.array([m for m, _ in found], bool).reshape(-1, *ids.shape)
    return masks, [dict(g, role="", box=box_of(m)) for m, g in found]


def box_of(mask):
    y, x = np.nonzero(mask)
    h, w = mask.shape
    return [round(float(v)) for v in (x.min() * 1000 / w, y.min() * 1000 / h,
                                      (x.max() + 1) * 1000 / w, (y.max() + 1) * 1000 / h)]


def overlay(picture, masks, things, boxes=True):
    a = np.asarray(picture.convert("RGB"), np.float32).copy()
    for i, m in enumerate(masks):
        colour = np.array(COLOURS[i % len(COLOURS)], np.float32)
        a[m] = a[m] * 0.45 + colour * 0.55
        edge = m & ~(np.roll(m, 3, 0) & np.roll(m, -3, 0) & np.roll(m, 3, 1) & np.roll(m, -3, 1))
        a[edge] = colour
    im = Image.fromarray(a.astype(np.uint8))
    draw = ImageDraw.Draw(im)
    w, h = im.size
    for i, (m, t) in enumerate(zip(masks, things)):
        colour = COLOURS[i % len(COLOURS)]
        x0, y0, x1, y1 = np.array(t["box"]) * [w / 1000, h / 1000, w / 1000, h / 1000]
        if boxes:
            draw.rectangle([x0, y0, x1, y1], outline=colour)
        if m.any():
            y, x = np.nonzero(m)
            text = f"{i} {t['name']}"
            at = (float(np.median(x)), float(np.median(y)))
            draw.rectangle(draw.textbbox(at, text, font_size=18, anchor="mm"), fill=(0, 0, 0))
            draw.text(at, text, fill=colour, font_size=18, anchor="mm")
    return im


def save(folder, picture, path, masks, things, depth):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "masks.npz", masks=masks)
    if depth is None:
        (folder / "depth.npy").unlink(missing_ok=True)
    else:
        np.save(folder / "depth.npy", depth.astype(np.float32))
    for m, t in zip(masks, things):
        t["area"] = round(float(m.mean()), 4)
    (folder / "things.json").write_text(json.dumps(
        {"picture": str(path), "width": picture.width, "height": picture.height, "things": things},
        indent=1, ensure_ascii=False))
    overlay(picture, masks, things).save(folder / "overlay.png")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="city.things")
    ap.add_argument("picture")
    ap.add_argument("boxes", nargs="?")
    ap.add_argument("--ids", help="npz with `ids` (and `depth`) of a rendered picture")
    ap.add_argument("--scene", help="scene.json of the same render")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    if bool(a.boxes) == bool(a.ids) or bool(a.ids) != bool(a.scene):
        ap.error("give BOXES.json, or --ids with --scene")
    picture = Image.open(a.picture).convert("RGB")

    if a.ids:
        source = Path(a.ids)
        with np.load(source) as d:
            ids = d["ids"]
            depth = d["depth"] if "depth" in d else None
        if depth is None and (source.parent / "passes.npz").exists():
            with np.load(source.parent / "passes.npz") as d:
                depth = d["depth"]
        if ids.shape != (picture.height, picture.width):
            ap.error(f"ids are {ids.shape}, the picture is {(picture.height, picture.width)}")
        masks, things = from_ids(ids, json.loads(Path(a.scene).read_text()))
        depth = None if depth is None else inverse(depth)
    else:
        boxes = json.loads(Path(a.boxes).read_text())
        if not 1 <= len(boxes) <= MOST:
            ap.error(f"{a.boxes} holds {len(boxes)} boxes; give 1 to {MOST}")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        with gpu() as device:
            masks, scores = segment(picture, boxes, device)
            masks = exclusive(masks)
            depth = estimate_depth(picture, device)
        things = [{"name": b["name"], "role": b.get("role", ""), "box": b["box"], "score": round(s, 3)}
                  for b, s in zip(boxes, scores)]

    save(a.out, picture, a.picture, masks, things, depth)
    for i, t in enumerate(things):
        print(i, t["name"], "area %.4f" % t["area"], "score %s" % t.get("score", "-"))


if __name__ == "__main__":
    main()

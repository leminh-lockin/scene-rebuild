"""Measure a finished Blender scene against a production scene folder.

Run `python -m production.measure FILE.blend SCENE_DIR -o report.json`.
Only the worker imports Blender. The report's six comparison scores are
survival, mean outline, depth order, render-wide colour, mean holes and closed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import uniform_filter
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2lab

from scenerebuild.evaluation.metrics import psnr, ssim
from scenerebuild.export.blend import blender_path

OBJECT_DROP = 0.10
TOLERANCES = {
    "survival": 0.001,
    "outline": 0.005,
    "depth_order": 0.005,
    "colour": 0.5,
    "holes": 0.001,
    "closed": 0.001,
}
LOWER_IS_BETTER = {"colour", "holes"}
RAY_WIDTH = 320
RENDER_WIDTH = 480
SAMPLES = 32
THREADS = 6
DEPTH_PAIRS = 20_000
ORBIT_YAWS = (0, -15, 15, -30, 30, -45, 45)
WORKER = Path(__file__).with_name("measure_blender.py").resolve()


def _read_json(path):
    with Path(path).open() as source:
        return json.load(source)


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as output:
        temp = Path(output.name)
        try:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
            output.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _worker(blend, directory, **job):
    directory.mkdir()
    request = directory / "job.json"
    request.write_text(
        json.dumps({
            "out": str(directory),
            "ray_width": RAY_WIDTH,
            "render_width": RENDER_WIDTH,
            "samples": SAMPLES,
            "threads": THREADS,
            "yaws": ORBIT_YAWS,
            **job,
        }),
        encoding="utf-8",
    )
    cmd = [
        blender_path(), "-b", "--factory-startup", "-Y", "-t", str(THREADS),
        str(Path(blend).resolve()), "--python-exit-code", "1", "-P", str(WORKER), "--", str(request),
    ]
    process = subprocess.run(
        cmd, cwd=WORKER.parents[1], capture_output=True, text=True,
        env={**os.environ, "TMPDIR": str(directory), "OPENBLAS_NUM_THREADS": str(THREADS)},
        timeout=300,
    )
    if process.returncode or "MEASURE_OK" not in process.stdout.splitlines():
        raise RuntimeError(f"Blender measurement failed ({process.returncode})\n"
                           f"{process.stdout[-2000:]}\n{process.stderr[-4000:]}")
    return _read_json(directory / "worker.json")


def _image(path, size=None):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if size is not None:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32) / 255


def _mask(path, size):
    with Image.open(path) as source:
        mask = np.asarray(source.convert("L").resize(size, Image.Resampling.NEAREST))
    return mask > 0 if mask.max() <= 1 else mask >= 128


def _nearest(array, shape):
    """Sample corresponding pixel centres without interpolating depth across edges."""
    h, w = shape
    y = ((np.arange(h) + 0.5) * array.shape[0] / h).astype(int)
    x = ((np.arange(w) + 0.5) * array.shape[1] / w).astype(int)
    return array[np.ix_(y, x)]


def _depth(path):
    with np.load(path) as data:
        points = data["points"]
        valid = data["valid"].astype(bool)
        if points.shape != (*valid.shape, 3) or valid.ndim != 2:
            raise ValueError("depth.npz must contain points (H,W,3) and valid (H,W)")
        z = points[..., 2]
        return np.where(valid & np.isfinite(z) & (z > 0), z, np.nan)


def _depth_order(reference, actual, holes):
    reference = _nearest(reference, actual.shape).ravel().astype(np.float64)
    valid = np.flatnonzero(np.isfinite(reference))
    valid = valid[np.argsort(reference[valid], kind="stable")]
    z = reference[valid]
    # Count all partners > 1.1 times each shallower pixel. Sampling from the
    # cumulative counts is uniform over eligible pairs, even in flat scenes.
    first_far = np.searchsorted(z, z * 1.1, side="right")
    cumulative = np.r_[0, np.cumsum(z.size - first_far, dtype=np.int64)]
    if cumulative[-1] == 0:
        return {"score": None, "pairs": 0, "correct": 0}
    samples = np.random.default_rng(0).integers(cumulative[-1], size=DEPTH_PAIRS)
    near = np.searchsorted(cumulative, samples, side="right") - 1
    far = first_far[near] + samples - cumulative[near]
    a, b = valid[near], valid[far]
    actual, holes = actual.ravel(), holes.ravel()
    correct = ~holes[a] & ~holes[b] & np.isfinite(actual[a]) & np.isfinite(actual[b])
    correct &= actual[a] < actual[b]
    return {"score": float(correct.mean()), "pairs": DEPTH_PAIRS, "correct": int(correct.sum())}


def _visible_iou(ids, masks, group_count):
    labels = ids.ravel() + 1  # Bin 0 is a ray miss.
    area = np.bincount(labels, minlength=group_count + 1)[1:]
    result = np.zeros((len(masks), group_count))
    for row, mask in enumerate(masks):
        intersection = np.bincount(labels[mask.ravel()], minlength=group_count + 1)[1:]
        union = mask.sum() + area - intersection
        np.divide(intersection, union, out=result[row], where=union > 0)
    return result


def _matches(mode, objects, groups, ious):
    if mode == "ids":
        by_id = {}
        for index, group in enumerate(groups):
            if group["sr_id"] is not None:
                by_id.setdefault(group["sr_id"], []).append(index)
        return {
            row: by_id[obj["id"]][0]
            for row, obj in enumerate(objects)
            if len(by_id.get(obj["id"], [])) == 1
        }
    if mode != "iou":
        raise ValueError(f"unknown match mode {mode!r}")
    # Keep known architecture out of non-architecture matches. Untagged
    # meshes are eligible for either type, with the same one-to-one constraint.
    allowed = np.ones_like(ious, dtype=bool)
    for column, group in enumerate(groups):
        if group["architecture"] is not None:
            allowed[:, column] = [
                (obj["kind"] == "architecture") == group["architecture"] for obj in objects
            ]
    eligible = (ious >= 0.5) & allowed
    # Prefer the maximum number of threshold-passing matches, breaking ties
    # by their total IoU. Zero-weight assignments act as unmatched slots.
    weights = np.where(eligible, 1 + min(ious.shape) + ious, 0)
    rows, columns = linear_sum_assignment(weights, maximize=True)
    return {int(r): int(c) for r, c in zip(rows, columns) if eligible[r, c]}


def _iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def _mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _colour_map(render, photo):
    target_size = (render.shape[1], render.shape[0])
    photo = _image(photo, target_size)
    # Work in Lab after a 9x9 pixel box blur at the comparison resolution.
    return np.linalg.norm(
        rgb2lab(uniform_filter(render, size=(9, 9, 1)))
        - rgb2lab(uniform_filter(photo, size=(9, 9, 1))),
        axis=2,
    )


def measure(blend, scene_dir, *, match="ids"):
    """Return a JSON-compatible measurement report for a production folder."""
    start = perf_counter()
    if match not in {"ids", "iou"}:
        raise ValueError(f"unknown match mode {match!r}")
    scene_dir = Path(scene_dir).resolve()
    scene = _read_json(scene_dir / "scene.json")
    camera = _read_json(scene_dir / "camera.json")
    objects = scene["objects"]
    object_ids = [obj["id"] for obj in objects]
    if len(set(object_ids)) != len(object_ids):
        raise ValueError("scene.json contains duplicate object IDs")
    depth = _depth(scene_dir / "depth.npz")
    valid = np.isfinite(depth)
    if not valid.any():
        raise ValueError("depth.npz has no valid positive depth to define the orbit pivot")
    median = float(np.median(depth[valid]))
    if match == "iou":  # preview-v1 scenes are in perception units, not metres
        median /= _read_json(scene_dir / "camera.json").get("metres_per_unit", 1.0) if (scene_dir / "camera.json").exists() else 1.0
    with TemporaryDirectory(prefix="scene-measure-") as tmp:
        directory = Path(tmp) / "blender"
        worker = _worker(
            blend, directory, mode="measure", median_depth=median,
            width=scene["width"], height=scene["height"], walk=camera.get("walk"),
            outdoor=bool(scene.get("outdoor", False)), match=match,
            listed={obj["id"]: obj["kind"] for obj in objects},
        )
        with np.load(directory / "view_00.npz") as arrays:
            ids, scene_z, holes = arrays["ids"], arrays["z"], arrays["holes"]
        masks = [_mask(scene_dir / obj["mask"], ids.shape[::-1]) for obj in objects]
        groups = worker["groups"]
        ious = _visible_iou(ids, masks, len(groups))
        matched = _matches(match, objects, groups, ious)
        render = _image(directory / "view_00.png")
        colour = _colour_map(render, scene_dir / scene["photo"])
        outlines = None
        if match == "ids":
            outlines = np.load(directory / "isolated.npy", mmap_mode="r")
        rows = []
        for i, (obj, mask) in enumerate(zip(objects, masks)):
            index = matched.get(i)
            group = groups[index] if index is not None else None
            mask_colour = _mask(scene_dir / obj["mask"], colour.shape[::-1])
            visible = float(ious[i, index]) if group else 0.0
            isolated = None
            if group and outlines is not None:
                isolated = _iou(outlines[group["isolated_index"]], mask)
            reasons = []
            if obj["kind"] != "architecture":
                if group:
                    reasons = group["closed_failures"][:]
                    if obj["kind"] != "flat":
                        reasons.extend(group["photo_failures"])
                else:
                    duplicate = match == "ids" and sum(g["sr_id"] == obj["id"] for g in groups) > 1
                    reasons = ["ambiguous sr_id roots" if duplicate else "no matched mesh"]
            rows.append({
                "id": obj["id"],
                "name": obj["name"],
                "kind": obj["kind"],
                "area": float(obj["area"]),
                "matched_object": group["name"] if group else None,
                "survives": bool(group and (isolated is None or isolated >= 0.25)),
                "outline_iou": visible,
                "unoccluded_iou": isolated,
                "colour_delta_e76": float(colour[mask_colour].mean()) if mask_colour.any() else None,
                "closed": None if obj["kind"] == "architecture" else not reasons,
                "closed_failures": reasons,
            })
        if outlines is not None:
            del outlines

    architecture = [row for row in rows if row["kind"] == "architecture"]
    others = [row for row in rows if row["kind"] != "architecture"]
    views = worker["views"]
    order = _depth_order(depth, scene_z, holes)
    return {
        "version": 1,
        "blend": str(Path(blend).resolve()),
        "scene": str(scene_dir),
        "match": match,
        "camera": worker["camera"],
        "median_depth_m": worker["median_depth_m"],
        "pivot": worker["pivot"],
        "outdoor": bool(scene.get("outdoor", False)),
        "removed": scene.get("removed", []),
        "photo_crops_allowed": bool(scene.get("photo_crops_allowed", False)),
        "settings": {
            "threads": THREADS,
            "render_samples": SAMPLES,
            "evaluated_triangles": worker["triangles"],
            "ray_resolution": list(ids.shape[::-1]),
            "render_resolution": list(colour.shape[::-1]),
            "alpha_cutouts": worker["alpha_cutouts"],
            "images_outside_library": worker.get("images_outside_library", []),
        },
        "survival": _mean(row["survives"] for row in others),
        "outline": _mean(row["outline_iou"] for row in rows),
        "outline_large": _mean(row["outline_iou"] for row in rows if row["area"] > 0.01),
        "depth_order": order["score"],
        "depth_order_pairs": {"total": order["pairs"], "correct": order["correct"]},
        "colour": float(colour.mean()),
        "holes": _mean(view["holes"] for view in views),
        "closed": _mean(row["closed"] for row in others),
        "closed_failures": {row["id"]: row["closed_failures"] for row in others if not row["closed"]},
        "architecture": {
            "listed": len(architecture),
            "surviving": sum(row["survives"] for row in architecture),
            "survival": _mean(row["survives"] for row in architecture),
            "mesh_groups": [group["name"] for group in groups if group["architecture"]],
        },
        "objects": rows,
        "views": views,
        "elapsed_seconds": round(perf_counter() - start, 3),
    }


def compare(old, new):
    """Return (accepted, reasons) using the six top-level scores.

    An unavailable score on both sides is skipped. If a score becomes
    available or disappears, reject the comparison as incomparable.
    """
    improved = False
    rejected = False
    reasons = []
    for key, name in (("scene", "scene folder"), ("match", "matching mode")):
        a, b = (Path(str(x[key])).name if key in x else None for x in (old, new))
        if a != b:
            rejected = True
            reasons.append(f"{name} differs ({a} → {b}): not comparable")
    foreign = new.get("settings", {}).get("images_outside_library")
    if foreign and not new.get("photo_crops_allowed"):
        rejected = True
        reasons.append(f"images that are not from the material library: {', '.join(foreign)}")
    before = {row["id"]: row for row in old.get("objects", [])}
    for row in new.get("objects", []):   # a better mean must not pay for one ruined object
        was = before.get(row["id"])
        if was and (was["outline_iou"] or 0) - (row["outline_iou"] or 0) > OBJECT_DROP:
            rejected = True
            reasons.append(f"{row['id']} lost its outline: {was['outline_iou']:.2f} → {row['outline_iou'] or 0:.2f}")
    for name, tolerance in TOLERANCES.items():
        before, after = old[name], new[name]
        if before is None and after is None:
            reasons.append(f"{name:<12} unavailable in both reports")
            continue
        if before is None or after is None or not (math.isfinite(before) and math.isfinite(after)):
            rejected = True
            reasons.append(f"{name:<12} incomparable ({before} → {after})")
            continue
        delta = (before - after) if name in LOWER_IS_BETTER else (after - before)
        if abs(delta) <= tolerance or math.isclose(abs(delta), tolerance, rel_tol=1e-12):
            verdict = "within tolerance"
        elif delta > 0:
            improved, verdict = True, "improved"
        else:
            rejected, verdict = True, "worse"
        reasons.append(f"{name:<12} {before:.6f} → {after:.6f}  {verdict} (±{tolerance:g})")
    if not improved:
        reasons.append("No measure improved by more than its tolerance.")
    return improved and not rejected, reasons


def _cpu_lpips():
    try:
        import lpips
        import torch
    except ImportError:
        return None
    # The pretrained AlexNet backbone is normally downloaded by torchvision.
    # Use it only from the local torch cache; an offline caller can supply a model.
    cache = Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
    if not cache.is_file():
        return None
    model = lpips.LPIPS(net="alex", verbose=False).cpu().eval()

    def distance(prediction, truth):
        def tensor(rgb):
            return torch.from_numpy(rgb.transpose(2, 0, 1)[None] * 2 - 1)

        threads = torch.get_num_threads()
        try:
            if threads > THREADS:
                torch.set_num_threads(THREADS)
            with torch.inference_mode():
                return float(model(tensor(prediction), tensor(truth)).item())
        finally:
            if threads > THREADS:
                torch.set_num_threads(threads)

    return distance


def measure_truth(candidate_blend, truth_blend, camera, *, median_depth=None, lpips_fn=None):
    """Score candidate against truth at identical poses without alignment.

    camera is an OpenCV camera dict or path to camera.json. An omitted
    median_depth is inferred from the truth view's ray hits. lpips_fn accepts
    two float32 HWC RGB arrays in [0,1] (candidate first) and returns a scalar.
    SSIM and PSNR are always reported. LPIPS uses cached CPU weights if
    available. Truth misses are outside the depth metric, candidate misses
    at truth hits have infinite error, and exact PSNR is infinite.
    """
    if not isinstance(camera, dict):
        camera = _read_json(camera)
    if median_depth is None:
        median_depth = camera.get("median_depth")
    if median_depth is not None and (not math.isfinite(median_depth) or median_depth <= 0):
        raise ValueError("median_depth must be positive and finite")
    distance = lpips_fn if lpips_fn is not None else _cpu_lpips()
    with TemporaryDirectory(prefix="scene-truth-") as tmp:
        truth_dir, candidate_dir = Path(tmp) / "truth", Path(tmp) / "candidate"
        settings = {"mode": "truth", "camera": camera, "median_depth": median_depth,
                    "width": camera["width"], "height": camera["height"]}
        truth = _worker(truth_blend, truth_dir, **settings)
        _worker(candidate_blend, candidate_dir, **settings, poses=truth["views"])
        views, all_errors, squared_errors = [], [], []
        for i, pose in enumerate(truth["views"]):
            stem = f"view_{i:02d}"
            expected = _image(truth_dir / f"{stem}.png")
            actual = _image(candidate_dir / f"{stem}.png")
            squared_errors.append(np.mean((actual - expected) ** 2, dtype=np.float64))
            with np.load(candidate_dir / f"{stem}.npz") as arrays:
                predicted_depth = arrays["depth"]
            with np.load(truth_dir / f"{stem}.npz") as arrays:
                true_depth = arrays["depth"]
            valid = np.isfinite(true_depth)
            overlap = np.isfinite(predicted_depth[valid])
            errors = np.full(int(valid.sum()), np.inf, dtype=np.float32)
            expected_depth = true_depth[valid][overlap]
            errors[overlap] = np.abs(predicted_depth[valid][overlap] - expected_depth) / expected_depth
            all_errors.append(errors)
            views.append({
                **pose,
                "lpips": float(distance(actual, expected)) if distance is not None else None,
                "ssim": ssim(actual, expected),
                "psnr": psnr(actual, expected),
                "median_relative_depth_error": float(np.median(errors)) if errors.size else None,
                "depth_coverage": float(overlap.mean()) if overlap.size else None,
            })
    errors = np.concatenate(all_errors)
    mse = np.mean(squared_errors)
    return {
        "median_depth_m": truth["median_depth_m"],
        "pivot": truth["pivot"],
        "lpips": _mean(view["lpips"] for view in views),
        "ssim": _mean(view["ssim"] for view in views),
        "psnr": float(-10 * np.log10(mse)) if mse > 0 else math.inf,
        "median_relative_depth_error": float(np.median(errors)) if errors.size else None,
        "views": views,
    }


def _table(report):
    def number(value, digits=3):
        return f"{value:.{digits}f}" if value is not None else "n/a"

    rows = [
        ("Survival", number(report["survival"])),
        ("Architecture", f'{report["architecture"]["surviving"]}/{report["architecture"]["listed"]} listed, '
                         f'{len(report["architecture"]["mesh_groups"])} mesh groups'),
        ("Outline (all / >1%)", f'{number(report["outline"])} / {number(report["outline_large"])}'),
        ("Depth order", f'{number(report["depth_order"])} ({report["depth_order_pairs"]["total"]:,} pairs)'),
        ("Colour (mean ΔE76)", number(report["colour"], 2)),
        ("Holes (mean / worst)", f'{number(report["holes"])} / {number(max(v["holes"] for v in report["views"]))}'),
        ("Closed", number(report["closed"])),
    ]
    return "\n".join(f"{name:<22} {value}" for name, value in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blend", type=Path, nargs="?")
    parser.add_argument("scene_dir", type=Path, nargs="?")
    parser.add_argument("-o", "--output", type=Path, default=Path("report.json"))
    parser.add_argument("--match", choices=("ids", "iou"), default="ids")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("OLD", "NEW"))
    args = parser.parse_args(argv)
    if args.compare is not None:
        if args.blend is not None or args.scene_dir is not None:
            parser.error("--compare takes two reports in place of a blend and scene directory")
        accepted, reasons = compare(*map(_read_json, args.compare))
        print("ACCEPT" if accepted else "REJECT")
        print(*reasons, sep="\n")
        return int(not accepted)
    if args.blend is None or args.scene_dir is None:
        parser.error("supply a .blend file and scene directory, or use --compare OLD NEW")
    report = measure(args.blend, args.scene_dir, match=args.match)
    _write_report(args.output, report)
    print(_table(report))
    print(f"{args.output} ({report['elapsed_seconds']:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fit a city form to a picture and its existing masks and relative depth."""

import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from tempfile import TemporaryDirectory

import numpy as np

if __name__ == "__main__" and "--" in sys.argv:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from city import job

if "--" not in sys.argv:
    from PIL import Image

    from city import form as forms, ruler, things
from city.cam import Cam
from city.layout import ASPECT, CORNERS, LIGHT_GROUPS, bounds, layout, link_points

CACHE = Path(__file__).with_name("kinds.json")
ROOT = Path(__file__).resolve().parents[1]
ITEMS = {"landmarks": "landmark", "near": "near", "signs": "sign", "links": "link"}
KIND_MARGIN = .12
KIND_SEPARATION = .075
JUDGE_WIDTH = 640


def profile(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("empty silhouette")
    crop = mask[y.min():y.max() + 1, x.min():x.max() + 1]
    resized = ruler.resized(crop.astype(np.uint8), (80, 80), Image.NEAREST)
    return np.packbits(resized).tobytes().hex()


def blender(command, *args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
        str(Path.home() / ".cache/sr-nosound"), env.get("LD_LIBRARY_PATH"))))
    subprocess.run([str(job.BLENDER), "-b", "--factory-startup", "-t", "5", "--python-exit-code", "1",
                    "-P", str(Path(__file__).resolve()), "--", command, *map(str, args)],
                   cwd=job.ROOT, env=env, check=True)


def make_profiles(output, kinds, landmark=None):
    import bpy
    from city.build import object_vertices
    from mathutils import Vector

    if landmark is None:
        from city.kit.mega import landmark

    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    camera = bpy.data.objects.new("Silhouette camera", bpy.data.cameras.new("Silhouette camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.clip_end = 5000
    camera.rotation_euler = Vector((0, 1, 0)).to_track_quat("-Z", "Y").to_euler()
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples = "CPU", 1
    scene.render.resolution_x = scene.render.resolution_y = 128
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    material = bpy.data.materials.new("Solid silhouette")
    scene.view_layers[0].material_override = material
    dimensions = dict(cantilever=(180, 150), ring=(115, 115), disc=(160, 48), dome=(140, 65),
                      shell_hall=(140, 60), orbital=(140, 125), pagoda=(80, 145), waterfall_deck=(160, 100))
    result = {}
    with TemporaryDirectory(dir=output.parent) as scratch:
        for kind in kinds:
            width, height = dimensions.get(kind, (58, 180))
            obj = landmark(kind=kind, width=width, height=height, depth=width * .36, seed=0, lod=1)
            members = [obj, *obj.children_recursive]
            for member in members:
                if member.name not in scene.collection.objects:
                    scene.collection.objects.link(member)
            vertices = np.asarray(object_vertices(obj))
            lo, hi = vertices.min(0), vertices.max(0)
            camera.location = ((lo[0] + hi[0]) / 2, lo[1] - 400, (lo[2] + hi[2]) / 2)
            camera.data.ortho_scale = max(hi[0] - lo[0], hi[2] - lo[2]) * 1.08
            name = Path(scratch) / f"{kind}.png"
            scene.render.filepath = str(name)
            bpy.ops.render.render(write_still=True)
            # Blender ships without Pillow. The PNG's alpha is linear in bpy.
            image = bpy.data.images.load(str(name), check_existing=False)
            pixels = np.empty(128 * 128 * 4, np.float32)
            image.pixels.foreach_get(pixels)
            result[kind] = pixels.reshape(128, 128, 4)[::-1, :, 3] > .5
            bpy.data.images.remove(image)
            for member in reversed(members):
                bpy.data.objects.remove(member, do_unlink=True)
    np.savez_compressed(output, **result)


def overlap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(inter / max(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter, 1))


def link_box(cam, spec):
    path = link_points(cam, spec)
    w = spec["width"]
    h = w * (1.25 if spec["kind"] == "arch_bridge" else .65 if spec["train"] or spec["kind"] == "tube" else .15)
    vertices = path[:, None] + CORNERS * (w, w, h) - (0, 0, .16 * w)
    return np.clip(bounds(cam.project(vertices.reshape(-1, 3))), 0, 1000)


def assignments(form, masks, records, cam):
    from scipy.optimize import linear_sum_assignment

    objects = [(key, i, spec.get("box") if key != "links" else link_box(cam, spec))
               for key in ITEMS for i, spec in enumerate(form[key])]
    selected = [i for i, mask in enumerate(masks) if mask.any()]
    scores = np.zeros((len(objects), len(selected)))
    boxes = {j: things.box_of(masks[j]) for j in selected}
    for row, (key, i, box) in enumerate(objects):
        for col, j in enumerate(selected):
            role = records[j].get("role", "")
            if role and role not in (ITEMS[key], f"{ITEMS[key]}:{i}"):
                continue
            scores[row, col] = overlap(box, boxes[j])
            if role == f"{ITEMS[key]}:{i}":
                scores[row, col] += 1
    matches = {}
    for row, col in zip(*linear_sum_assignment(scores, maximize=True)):
        if scores[row, col] < .4:
            continue
        key, i, box = objects[row]
        j = selected[col]
        matches[key, i] = j
        spec = form[key][i]
        if key in ("landmarks", "near") and overlap(box, boxes[j]) >= .4:
            spec["box"] = boxes[j]
    return matches


def depth_region(depth, box):
    h, w = depth.shape[:2]
    x0, y0, x1, y1 = np.round(np.asarray(box) * [w, h, w, h] / 1000).astype(int)
    y0, x0 = np.clip([y0, x0], 0, [h - 1, w - 1])
    return np.s_[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]


def kind_scores(box, mask, occluded, profiles):
    region = depth_region(mask, box)
    target, clear = mask[region], ~occluded[region]
    h, w = target.shape
    if not target.any():
        return {}
    outside = mask.sum() - target.sum()
    scores = {}
    # Excess silhouette on a known foreground object is unobservable.
    for kind, packed in profiles.items():
        template = np.unpackbits(np.frombuffer(bytes.fromhex(packed), np.uint8)).reshape(80, 80)
        predicted = ruler.resized(template, (w, h), Image.NEAREST).astype(bool) & clear
        scores[kind] = float((predicted & target).sum() / ((predicted | target).sum() + outside))
    return scores


def kind_choice(current, scores, margin=KIND_MARGIN):
    if current not in scores or len(scores) < 2:
        return current
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    if (scores[first] >= .70 and scores[first] - scores[second] >= KIND_SEPARATION
            and scores[first] - scores[current] >= margin):
        return first
    return current


def landmark_kinds(original, trial, matches, masks, depth, profiles):
    decisions = []
    for i, spec in enumerate(original["landmarks"]):
        j = matches.get(("landmarks", i))
        if j is None or spec["kind"] not in profiles:
            continue
        mask = masks[j]
        occluded = np.zeros_like(mask)
        for (key, k), m in matches.items():
            other = original[key][k]
            if m != j and max(other.get("d", 0), other.get("d1", 0), other.get("d0", 0)) < .85 * spec["d"]:
                occluded |= masks[m]
        if depth is not None:
            close = np.quantile(depth[mask], .9)
            if close > 0:
                occluded |= depth > max(close * 1.16, close + .008 * np.ptp(depth))
        occluded &= ~mask
        box = spec["box"]
        observed = trial["landmarks"][i]["box"]
        # Keep the reader's frame where a foreground object clips the observed edges.
        region = depth_region(mask, box)
        if overlap(box, observed) > .78 and occluded[region].mean() < .08:
            box = observed
        scores = kind_scores(box, mask, occluded, profiles)
        current = spec["kind"]
        winner = kind_choice(current, scores)
        trial["landmarks"][i]["kind"] = winner
        if len(scores) >= 2:
            first, second = sorted(scores, key=scores.get, reverse=True)[:2]
            decisions.append({"landmark": i, "from": current, "to": winner, "challenger": first,
                              "original_iou": scores[current], "challenger_iou": scores[first],
                              "gain": scores[first] - scores[current], "required_gain": KIND_MARGIN,
                              "runner_up_iou": scores[second], "required_separation": KIND_SEPARATION,
                              "visible_fraction": float((~occluded[region]).mean()),
                              "reason": "clear visible IoU gain" if winner != current else "kept reader kind"})
    return decisions


def ground_line(depth):
    """Find a positively sloped lower depth envelope using scanline quantiles."""
    y = (np.arange(len(depth)) + .5) / len(depth) * 1000
    valid = (y > 590) & (y < 985)
    x = y[valid]
    low = np.where(depth[valid] > .001, depth[valid], np.inf).min(1)
    finite = np.isfinite(low)
    x, low = x[finite], low[finite]
    if len(x) < 8 or np.ptp(low) < 1e-5:
        return None
    best = (0, None)
    tol = .013 * max(np.ptp(low), 1e-5)
    for i in range(0, len(x), max(1, len(x) // 35)):
        for j in range(i + len(x) // 3, len(x), max(1, len(x) // 18)):
            slope = (low[j] - low[i]) / (x[j] - x[i])
            if slope <= 0:
                continue
            predicted = low[i] + slope * (x - x[i])
            inliers = np.abs(low - predicted) < tol
            if inliers.sum() < max(6, .23 * len(x)):
                continue
            score = inliers.mean() - 1.6 * np.mean(low < predicted - 2 * tol)
            if score > best[0]:
                a, b = np.polyfit(x[inliers], low[inliers], 1)
                if a > 0 and -300 <= -b / a <= 980:
                    best = (score, (float(a), float(-b / a)))
    return best[1]


if __name__ == "__main__" and "--" in sys.argv:
    index = sys.argv.index("--") + 1
    command, *args = sys.argv[index:]
    if command == "_profiles":
        make_profiles(Path(args[0]), args[1:])
    elif command == "_build":
        from city import build

        sys.argv.pop(index)
        build.main()
    raise SystemExit


def roof_samples(form, cam):
    """Capture the seeded layout once, and move the samples within each trial district."""
    roof, indices, fractions, widths, depths = [], [], [], [], []
    extent = np.asarray([d["d"] for d in form["districts"]])
    frontage = np.asarray([d["x"] for d in form["districts"]])
    tops = np.asarray([d["tops"] for d in form["districts"]])
    probe = deepcopy(form)
    for spec in probe["districts"]:
        if spec["density"] == 0:
            spec["density"] = .3
    for item in layout(probe, aspect=cam.aspect):
        if item["part"] != "tower" or item["xyz"][1] <= 1:
            continue
        x, d, _ = item["xyz"]
        arg, scale = item["args"], item["scale"]
        y = cam.project((x, d, arg["floors"] * 3.4 * scale[2]))[1]
        sx = cam.project((x, d, cam.height))[0]
        candidates = np.flatnonzero((extent[:, 0] <= d) & (d <= extent[:, 1]) &
                                    (frontage[:, 0] <= sx) & (sx <= frontage[:, 1]))
        index = min(candidates, key=lambda i: abs(y - tops[i].mean()), default=-1)
        roof.append((sx, d, y))
        indices.append(index)
        fractions.append(np.clip((y - tops[index, 0]) / np.ptp(tops[index]), 0, 1) if index >= 0 else 0)
        widths.append(arg["width"] * scale[0])
        depths.append(arg["depth"] * scale[1])
    return (np.asarray(roof).reshape(-1, 3), np.array(indices, int), np.asarray(fractions),
            np.asarray(widths), np.asarray(depths), extent)


def family_bounds(form, cam, roofs, projected_links):
    roof, index, fraction, width, thickness, initial_depths = roofs
    trial = roof.copy()
    density = np.ones(len(trial))
    for i, spec in enumerate(form["districts"]):
        use = index == i
        high, low = spec["tops"]
        trial[use, 2] = high + fraction[use] * (low - high)
        d0, d1 = initial_depths[i]
        near, far = spec["d"]
        trial[use, 1] = near + (trial[use, 1] - d0) * (far - near) / (d1 - d0)
        density[use] = spec["density"]
    use = (density > 0) & ((np.arange(len(trial)) * .61803398875 % 1) < (.38 + .62 * density))
    xyz = cam.point(*trial[use].T)
    xyz[:, 2] = np.maximum(xyz[:, 2], 5)
    dimensions = np.stack((width[use] * (.65 + .35 * density[use]), thickness[use], xyz[:, 2]), axis=1)
    base = xyz.copy()
    base[:, 2] = 0
    roof_xy = cam.project(base[:, None] + dimensions[:, None] * CORNERS)[..., :2]
    roof_boxes = np.concatenate((roof_xy.min(1), roof_xy.max(1)), axis=1)
    for key in ("landmarks", "near", "signs"):
        for item in form[key]:
            box = item["box"]
            x = np.array([box[0], box[2]])
            y = np.array([box[1], box[3]])
            projected = cam.project(cam.point(x, y, item["d"]))
            projected_links.append(bounds(projected))
    return np.vstack((roof_boxes, np.asarray(projected_links).reshape(-1, 4)))


def geometry(original, masks, records, depth, aspect, profiles, deadline):
    trial = deepcopy(original)
    cam = Cam(trial, aspect)
    matches = assignments(trial, masks, records, cam)
    kinds = landmark_kinds(original, trial, matches, masks, depth, profiles)
    if depth is None or not np.ptp(depth):
        return trial, {"tries": 1, "matches": len(matches), "kinds": kinds}

    h, w = depth.shape
    cols = (np.arange(w) + .5) * 1000 / w
    cols = cols[::max(1, w // 80)]
    sky = depth <= max(1e-7, float(depth.min()) + .001 * np.ptp(depth))
    for mask in masks:
        sky[mask] = False
    silhouette = np.where(sky.all(0), 1000, (~sky).argmax(0) * 1000 / h)[::max(1, w // 80)]
    roofs = roof_samples(original, cam)
    ground = ground_line(depth)

    targets, points, keys, confidence = [], [], [], []
    for key in ITEMS:
        for i, item in enumerate(trial[key]):
            match = matches.get((key, i))
            fields = ("d0", "d1") if key == "links" else ("d",)
            if key == "links":
                xy = [item["points"][0], item["points"][-1]]
                boxes = [[x - 16, y - 12, x + 16, y + 12] for x, y in xy]
            else:
                boxes = [item["box"]]
                xy = [np.mean(np.asarray(item["box"]).reshape(2, 2), axis=0)]
            for field, box, point in zip(fields, boxes, xy):
                reg = depth_region(depth, np.clip(box, 0, 1000))
                z = depth[reg]
                if match is not None and masks[match][reg].any():
                    z = z[masks[match][reg]]
                z = z[z > 0]
                if len(z):
                    targets.append(float(np.median(z)))
                    confidence.append(1. if match is not None and key != "links" else .10)
                    points.append(point)
                    keys.append((key, i, field))

    observed, weight = np.asarray(targets), np.asarray(confidence)
    p = np.asarray(points).reshape(-1, 2)
    ds = np.array([trial[k][i][field] for k, i, field in keys])
    def surface_distances(camera, values):
        result = values.copy()
        for j, (key, i, _) in enumerate(keys):
            if key not in ("landmarks", "near"):
                continue
            box = trial[key][i]["box"]
            ratio = .36 if key == "landmarks" else .8
            width = camera.width_at(box[0], box[2], values[j])
            result[j] -= .5 * min(.32 * values[j], ratio * width)
        return result

    camera_depth = cam.project(cam.point(*p.T, surface_distances(cam, ds)))[:, 2]
    reliable = weight > .5
    anchor = reliable if reliable.sum() >= 3 else np.ones(len(ds), bool)
    scale = float(np.median((camera_depth * observed)[anchor])) if len(ds) else 1.
    if ground:
        slope, horizon = ground
        leveled = Cam({"camera": {**trial["camera"], "horizon": horizon}}, aspect)
        calibrated = slope * 500 * leveled.height / (leveled.c * leveled.tan_z)
        if .65 < scale / calibrated < 1.5:
            scale = .85 * calibrated + .15 * scale
    r, c = np.triu_indices(len(ds), k=1)
    comparable = (np.abs(np.log(observed[r] / observed[c])) > .12) & reliable[r] & reliable[c]
    r, c = r[comparable], c[comparable]

    params, start = [], []

    def add(container, key, node):
        lo, hi = node["lo"], node["hi"]
        fn = np.log if node["log"] else float
        a, b = fn(lo), fn(hi)
        params.append((container, key, a, b - a, node["log"], lo, hi))
        start.append((fn(container[key]) - a) / (b - a))

    schema = forms.SCHEMA["fields"]
    for block in ("camera", "layers"):
        for key, node in schema[block]["fields"].items():
            add(trial[block], key, node)
    for key, i, field in keys:
        node = schema[key]["item"]["fields"][field]
        if key == "near":
            d = original[key][i]["d"]
            node = {**node, "lo": max(node["lo"], .75 * d), "hi": min(node["hi"], 1.25 * d)}
        add(trial[key][i], field, node)
    for district in trial["districts"]:
        fields = schema["districts"]["item"]["fields"]
        add(district, "density", fields["density"])
        for key in ("tops", "d"):
            for i, node in enumerate(fields[key]["items"]):
                add(district[key], i, node)
    initial = np.array(start)
    original_values = [container[key] for container, key, *_ in params]
    tries = 0

    ample = depth[~sky & (depth > .002)]
    apparent = scale / ample if len(ample) else ds
    q = np.quantile(apparent, [.36, .95, .999]) if len(apparent) else None
    if q is not None:
        q[2] = max(q[2], .85 * max(d["d"][1] for d in original["districts"]))

    def loss(x):
        nonlocal tries
        tries += 1
        for j, (container, key, a, span, log, low, high) in enumerate(params):
            t = x[j]
            v = a + t * span
            decoded = float(np.exp(v) if log else v)
            container[key] = original_values[j] if t == initial[j] else min(high, max(low, decoded))
        if any(d[key][0] >= d[key][1] for d in trial["districts"] for key in ("tops", "d")):
            return 10.
        layers = tuple(trial["layers"].values())
        if layers[1] >= layers[2]:
            return 10.
        camera = Cam(trial, aspect)
        links = [link_box(camera, spec) for spec in trial["links"]]
        boxes = family_bounds(trial, camera, roofs, links.copy())
        occupancy = (boxes[:, 0, None] <= cols) & (cols <= boxes[:, 2, None]) & (boxes[:, 3, None] > 0)
        line = np.where(occupancy, boxes[:, 1, None], 1000).min(0, initial=1000)
        skyline = np.minimum(abs(np.clip(line, 0, 1000) - silhouette) / 1000, .35).mean()
        # LOD boundaries have only weak image evidence. Use observed range and near/mid area shares.
        layer_error = 0.
        if q is not None:
            layer_error = np.maximum(0, abs(np.log(np.array(layers) / q)) - [.55, .36, .48]).mean()
        drift = abs(x - initial)
        regularity = .18 * drift.mean() + .22 * drift[1] + .010 * drift[3:6].sum()
        regularity += .013 * drift[6:6 + len(keys)][~reliable].sum()
        val = .33 * skyline + .032 * layer_error + regularity
        if ground:
            slope, horizon = ground
            pred = scale * camera.c * camera.tan_z / (500 * camera.height)
            val += .42 * abs(camera.horizon - horizon) / 1000 + .045 * min(2., abs(np.log(pred / slope)))
        if len(ds):
            estimated = np.array([trial[k][i][field] for k, i, field in keys])
            projected = camera.project(camera.point(*p.T, surface_distances(camera, estimated)))[:, 2]
            err = np.abs(np.log(np.maximum(projected, 1) * observed / scale))
            val += .20 * np.average(np.minimum(err, 1.2), weights=weight)
            if len(r):
                rank = np.sign(observed[r] - observed[c])
                diff = rank * np.log(projected[c] / projected[r])
                val += .09 * np.maximum(0, .04 - diff).mean()
        for (key, i), j in matches.items():
            if key == "links":
                val += .006 * (1 - overlap(links[i], things.box_of(masks[j])))
        return float(val)

    best = initial.copy()
    before = best_loss = loss(best)
    if ground:
        start = best.copy()
        start[2] = np.clip((ground[1] + 300) / 1600, 0, 1)
        if (value := loss(start)) < best_loss:
            best, best_loss = start, value
    for step in (.14, .07, .035, .0175):
        for j in range(len(best)):
            if monotonic() >= deadline:
                break
            centre = best[j]
            for sign in (-1, 1):
                p_try = best.copy()
                p_try[j] = np.clip(centre + sign * step, 0, 1)
                if (value := loss(p_try)) < best_loss:
                    best, best_loss = p_try, value
    loss(best)
    return trial, {"tries": tries, "matches": len(matches), "loss_before": before, "loss_after": best_loss,
                   "ground_horizon": ground[1] if ground else None, "kinds": kinds}


def rgb_of(lab, clip=True):
    v = (lab[0] + 16) / 116
    f = np.array([v + lab[1] / 500, v, v - lab[2] / 200])
    xyz = np.where(f > 6 / 29, f ** 3, (116 * f - 16) * 27 / 24389) * [.95047, 1, 1.08883]
    rgb = xyz @ np.array([[3.2406, -.9689, .0557], [-1.5372, 1.8758, -.2040], [-.4986, .0415, 1.057]])
    if clip:
        rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - .055)


def hex_color(rgb):
    return "#" + "".join(f"{v:02x}" for v in np.round(np.clip(rgb, 0, 1) * 255).astype(int))


class LookSpace:
    def __init__(self, ranges, palettes=None):
        self.fields = [(k, (0, -128, -128), (100, 127, 127), "hex") if v == "hex"
                       else (k, v[0], v[1], v[2]) for k, v in ranges.items()
                       if v == "hex" or (isinstance(v, tuple) and len(v) == 3 and v[2] in ("log", "lin")
                                         and k not in ("grain", "wet"))]
        self.palettes = palettes or {}
        weights = {"saturation": 10., "gain_signs": 3.}
        tails = {"saturation": 2.2, "gain_signs": .6}
        self.pull_weights = np.array([weights.get(key, 1.) for key, _, _, scale in self.fields
                                      for _ in range(3 if scale == "hex" else 1)])
        self.pull_tails = np.array([tails.get(key, 0.) for key, _, _, scale in self.fields
                                    for _ in range(3 if scale == "hex" else 1)])

    def encode(self, look):
        out = []
        for key, low, high, scale in self.fields:
            value = look[key]
            if scale == "hex":
                value = ruler.lab([int(value[n:n + 2], 16) for n in (1, 3, 5)])
            if scale == "log":
                value, low, high = np.log([value, low, high])
            out.extend(np.atleast_1d((value - np.asarray(low)) / (np.asarray(high) - low)))
        return np.clip(out, 0, 1)

    def decode(self, values, base):
        look, i = dict(base), 0
        values = np.clip(values, 0, 1)
        for key, low, high, scale in self.fields:
            if scale == "hex":
                lab = np.asarray(low) + values[i:i + 3] * (np.asarray(high) - low)
                if key in self.palettes:
                    lab = palette_color(lab, self.palettes[key])
                look[key] = hex_color(rgb_of(lab))
                i += 3
            else:
                if scale == "log":
                    v = np.exp(np.log(low) + values[i] * np.log(high / low))
                else:
                    v = low + values[i] * (high - low)
                look[key] = base[key] if abs(v - base[key]) < 1e-10 else min(high, max(low, float(v)))
                i += 1
        return look

    def tone_indices(self):
        index, tone, gains = 0, [], []
        for key, _, _, scale in self.fields:
            if key in ("exposure", "contrast"):
                tone.append(index)
            if key.startswith("gain_"):
                gains.append(index)
            index += 3 if scale == "hex" else 1
        return tone + gains

    def pull(self, values, anchors):
        drift = abs(values[..., None, :] - anchors)
        distance = np.sqrt(np.average(drift ** 2, axis=-1, weights=self.pull_weights))
        distance += np.maximum(0, drift - .07) @ self.pull_tails
        return distance @ [.55, .45]


def picture_palettes(picture, layers):
    lab = ruler.lab(picture)
    luma = lab[..., 0]
    y = np.indices(layers.shape)[0] / len(layers)
    sky, far = layers == 0, layers == 1
    city = ~sky
    lit = city & (luma >= max(40, np.quantile(luma[city], .80))) if city.any() else city
    air = far & (luma <= np.quantile(luma[far], .75)) if far.any() else far
    if not sky.any():
        sky = (y < .36) & (layers <= 1)
    regions = {"sky_high": sky & (y < .30), "sky_low": sky & (y >= .30),
               "haze_high": air & (y < .42), "haze_low": air & (y >= .42),
               "tint_windows": lit, "tint_street": lit & (layers >= 2),
               "tint_key": city & (luma < 45), "shadow_tint": city & (luma < 35),
               "highlight_tint": lit, "canyon_color": lit & (layers >= 2)}
    result = {}
    for key, region in regions.items():
        fallback = sky if key.startswith("sky_") else air if key.startswith("haze_") else lit
        pixels = lab[region if region.sum() >= 16 else fallback]
        if not len(pixels):
            continue
        a, b = pixels[:, 1:].T
        chroma = np.hypot(a, b)
        hue = np.arctan2(b, a)
        # Smooth a circular histogram, then retain the well supported hue families.
        bins = 24
        counts, edges = np.histogram(hue, bins, (-np.pi, np.pi), weights=chroma * pixels[:, 0])
        smooth = counts * 2 + np.roll(counts, 1) + np.roll(counts, -1)
        peak = (smooth >= .23 * smooth.max()) & (smooth >= np.roll(smooth, 1)) & (smooth > np.roll(smooth, -1))
        centers = (edges[1:] + edges[:-1]) / 2
        radius = np.abs(np.angle(np.exp(1j * (hue[:, None] - centers[peak]))))
        caps = [np.clip(np.quantile(chroma[use], .90) + 5, 7, 54) for use in (radius < np.pi / 6).T]
        result[key] = (centers[peak], np.asarray(caps), np.median(pixels, axis=0))
    return result


def palette_color(lab, palette):
    hues, caps, _ = palette
    if not len(hues):
        return np.array([lab[0], 0., 0.])
    angle = np.arctan2(lab[2], lab[1])
    delta = np.angle(np.exp(1j * (angle - hues)))
    index = np.argmin(abs(delta))
    theta = hues[index] + np.clip(delta[index], -np.pi / 8, np.pi / 8)
    chroma = min(np.hypot(*lab[1:]), caps[index])
    ab = chroma * np.array([np.cos(theta), np.sin(theta)])
    # Keep the hue at the edge of the sRGB gamut as well.
    low, high = 0., 1.
    if ((raw := rgb_of([lab[0], *ab], clip=False)) < 0).any() or (raw > 1).any():
        for _ in range(8):
            middle = (low + high) / 2
            rgb = rgb_of([lab[0], *(ab * middle)], clip=False)
            if (rgb < 0).any() or (rgb > 1).any():
                high = middle
            else:
                low = middle
        ab *= low
    return np.array([lab[0], *ab])


def layers_of(depth, reference=None):
    """Sky plus three depth cuts. Transfer the rendered area shares to the reference."""
    sky = ~np.isfinite(depth) | (depth >= 1e9)
    order = np.where(sky, -np.inf, -depth).ravel().argsort(kind="stable")
    non_sky = int((~sky).sum())
    weights = np.array([sky.sum(), non_sky / 3, non_sky / 3, non_sky / 3]) / depth.size
    out = np.empty(depth.size, np.int64)
    cuts = np.rint(np.cumsum(weights) * depth.size).astype(int)
    for i, idx in enumerate(np.split(order, cuts[:-1])):
        out[idx] = i
    target = out.reshape(depth.shape)
    if reference is None:
        return target, target
    order = reference.ravel().argsort(kind="stable")
    ref = np.empty_like(out)
    for i, idx in enumerate(np.split(order, cuts[:-1])):
        ref[idx] = i
    return target, ref.reshape(depth.shape)


class Statistics:
    def __init__(self, layers, device):
        import torch

        h, w = layers.shape
        self.device = device
        ii, jj = np.indices((h, w))
        grid = 3 * (ii * 3 // h) + jj * 3 // w
        regions = np.concatenate((layers[None] == np.arange(4)[:, None, None],
                                  grid[None] == np.arange(9)[:, None, None]))
        self.regions = torch.as_tensor(regions.reshape(13, -1), device=device, dtype=torch.float32)
        count = self.regions.sum(1, keepdim=True)
        self.use = count[:, 0] > 0
        self.means = self.regions / count.clamp_min(1)
        self.labels = torch.as_tensor(layers.ravel(), device=device)
        self.counts = count[:4].clamp_min(1)
        self.matrix = torch.tensor([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]],
                                   device=device) / torch.tensor([.95047, 1., 1.08883], device=device)
        self.luma = torch.tensor([.2126, .7152, .0722], device=device)
        conv = ruler.alexnet()[0]
        self.style_weight = conv.weight.to(device)
        self.style_bias = conv.bias.to(device)
        self.style_mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
        self.style_std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]

    def __call__(self, image):
        import torch
        from torch.nn import functional as f

        image = image.clamp(0, 1)
        n, h, w, _ = image.shape
        lin = torch.where(image <= .04045, image / 12.92, ((image + .055) / 1.055) ** 2.4)
        xyz = lin @ self.matrix
        v = torch.where(xyz > 216 / 24389, xyz.clamp_min(1e-8) ** (1 / 3), (24389 / 27 * xyz + 16) / 116)
        lab = torch.stack((1.16 * v[..., 1] - .16, 2.5 * (v[..., 0] - v[..., 1]),
                           (v[..., 1] - v[..., 2])), dim=-1)
        flat = lab.reshape(n, -1, 3)
        mean = self.means @ flat
        spread = ((self.means @ flat.square() - mean.square()).clamp_min(0) + 1e-7).sqrt()
        lum = image @ self.luma
        color_bins = ((lab[..., 1:] + .45) * (7 / .90)).long().clamp(0, 6)
        brightness = (lum * 16).long().clamp(0, 15)

        def cdf(bins, count):
            idx = bins.reshape(n, -1) + count * self.labels
            hist = image.new_zeros(n, count * 4)
            hist.scatter_add_(1, idx, torch.ones_like(idx, dtype=image.dtype))
            return hist.reshape(n, 4, count) / self.counts

        colors = cdf(color_bins[..., 0] * 7 + color_bins[..., 1], 49)
        light = cdf(brightness, 16).cumsum(-1)
        near_peak = f.max_pool2d(lum[:, None], 5, stride=1, padding=2)[:, 0]
        broad = f.avg_pool2d(lum[:, None], 5, stride=1, padding=2, count_include_pad=False)[:, 0]
        gradient = (lum - broad).square()
        energy = (self.means @ gradient.reshape(n, -1, 1))[:, :4, 0]
        energy = (energy / (spread[:, :4, 0].square() + .002) + .001).log()
        halo = (near_peak - lum - .18).clamp_min(0) * near_peak
        glow = (self.means @ (halo * broad).reshape(n, -1, 1))[:, :4, 0]
        # The ruler's first Gram layer at search resolution.
        rgb = f.interpolate(image.permute(0, 3, 1, 2), size=(32, 56), mode="bilinear", align_corners=False)
        rgb = (rgb - self.style_mean) / self.style_std
        features = f.conv2d(rgb, self.style_weight, self.style_bias, stride=4, padding=2).relu().flatten(2)
        gram = features @ features.transpose(1, 2) / features.shape[-1]
        vivid = vivid_histogram(lab[..., 1:], lum, self.labels, self.counts)
        return mean, spread, light, colors, energy, glow, gram, vivid


def vivid_histogram(ab, luminance, labels, counts, bins=24):
    import torch

    n = len(ab)
    hue = (torch.atan2(ab[..., 1], ab[..., 0]) + np.pi) * (bins / (2 * np.pi))
    lower = hue.floor()
    fraction = (hue - lower).reshape(n, -1)
    chroma = ab.norm(dim=-1)
    mass = (chroma * luminance * ((luminance - .28) / .42).clamp(0, 1)).reshape(n, -1)
    vivid = ((chroma - .16) / .20).clamp(0, 1).reshape(n, -1) * mass
    weights = torch.stack((mass, vivid), dim=1)
    hist = ab.new_zeros((n, 2, 4 * bins))
    for offset, weight in ((0, 1 - fraction), (1, fraction)):
        idx = (lower.long().reshape(n, -1) + offset) % bins + bins * labels
        hist.scatter_add_(2, idx[:, None, :].expand_as(weights), weights * weight[:, None, :])
    return hist.reshape(n, 2, 4, bins) / counts


def vivid_loss(hist, target):
    error = (hist - target).abs().sum(-1) / (target.sum(-1) + .035)
    return error[:, 0].mean(1) + .65 * error[:, 1].mean(1)


def feature_loss(features, target, use):
    mean, spread, light, colors, energy, glow, gram, vivid = features
    a, b, c, d, e, f, g, h = target
    return (2.5 * (mean[:, use] - a[:, use]).abs().mean((1, 2))
            + .8 * (spread[:, use] - b[:, use]).abs().mean((1, 2))
            + .65 * (light - c).abs().sum((1, 2)) / (16 * 4)
            + .05 * (colors - d).abs().sum((1, 2))
            + .025 * (energy - e).abs().mean(1)
            + 1.5 * (glow - f).abs().mean(1)
            + .28 * vivid_loss(vivid, h)
            + .025 * (gram - g).square().sum((1, 2)) / (gram.square().sum((1, 2)) + g.square().sum() + 1e-8))


def resized_passes(passes, size, device):
    import torch

    result = {}
    for k, value in passes.items():
        if k in ("horizon", "ids"):
            continue
        if value.ndim == 2:
            array = ruler.resized(value.astype(np.float32), size, Image.NEAREST)
        else:
            array = np.stack([ruler.resized(c.astype(np.float32), size, Image.BOX)
                              for c in value.transpose(2, 0, 1)], axis=2)
        result[k] = torch.as_tensor(array.copy(), device=device)
    result["horizon"] = passes["horizon"]
    return result


def statistical_look(defaults, palettes):
    initial = dict(defaults)
    for key, (_, _, lab) in palettes.items():
        if key in initial and key.startswith(("sky_", "haze_")):
            initial[key] = hex_color(rgb_of(lab))
    return initial


def fit_tones(start, space, evaluate, score, deadline, budget):
    values, best = space.encode(start), start
    for step in (.18, .08, .035, .015):
        for index in space.tone_indices():
            if budget < 2 or monotonic() >= deadline:
                return best, score
            variants = np.repeat(values[None, :], 2, axis=0)
            variants[:, index] = np.clip(variants[:, index] + np.array([-step, step]), 0, 1)
            looks = [space.decode(v, start) for v in variants]
            scores = evaluate(looks)
            budget -= len(looks)
            j = int(scores.argmin())
            if scores[j] < score:
                best, score, values = looks[j], float(scores[j]), variants[j]
    return best, score


def search_look(passes, image, depth, current, look_module, deadline, max_tries, width):
    import cma
    import torch

    torch.set_num_threads(5)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    palette_layers = layers_of(passes["depth"], depth)[1]
    palettes = picture_palettes(image, palette_layers)
    width = min(width, passes["depth"].shape[1])
    height = max(3, round(width * passes["depth"].shape[0] / passes["depth"].shape[1]))
    size = width, height
    image = ruler.resized(image, size, Image.BOX)
    ref = None if depth is None else ruler.resized(depth, size, Image.NEAREST)
    render_depth = ruler.resized(passes["depth"], size, Image.NEAREST)
    output_layers, ref_layers = layers_of(render_depth, ref)
    space = LookSpace({k: v for k, v in look_module.RANGES.items() if k in current}, palettes)
    defaults = {k: look_module.DEFAULT.get(k, v) for k, v in current.items()}
    for key in ("time", "wet", "moon", "key_dir", "grain"):
        defaults[key] = current[key]
    starts = {"form": current, "default": defaults, "statistical": statistical_look(defaults, palettes)}
    anchors = np.array([space.encode(current), space.encode(defaults)])
    winners, tries, first = [], 0, None
    start_scores = {}

    used_devices = set()
    with torch.inference_mode():
        for i, (label, start) in enumerate(starts.items()):
            if device == "cuda":
                lock = None
                try:
                    lock = things.LOCK.open("r")
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    if lock:
                        lock.close()
                    lock = None
            else:
                lock = None
            run_device = "cuda" if lock else "cpu"
            used_devices.add(run_device)
            lock_deadline = monotonic() + 105 if lock else deadline
            try:
                target = Statistics(ref_layers, run_device)(
                    torch.as_tensor(image.copy(), device=run_device)[None].float() / 255)
                stats = Statistics(output_layers, run_device)
                inputs = resized_passes(passes, size, run_device)

                def evaluate(batch):
                    nonlocal tries
                    tries += len(batch)
                    out = look_module.apply(inputs, batch)
                    pull = space.pull(np.array([space.encode(look) for look in batch]), anchors)
                    return feature_loss(stats(out), target, stats.use).cpu().numpy() + .16 * pull

                if i == 2 and "exposure" in look_module.RANGES:
                    guess = look_module.apply(inputs, start).mean().item()
                    correction = 2 * np.log2((image.mean() / 255 + .01) / (guess + .01))
                    lo, hi, _ = look_module.RANGES["exposure"]
                    start["exposure"] = float(np.clip(start["exposure"] + correction, lo, hi))
                initial = space.encode(start)
                start = space.decode(initial, start)
                start_loss = float(evaluate([start])[0])
                if first is None:
                    first = start_loss
                options = {"bounds": [0, 1], "seed": 129 + i, "popsize": 16, "verbose": -9,
                           "verb_log": 0}
                best_look, best = start, start_loss
                allotted = max(0, deadline - monotonic()) / (3 - i)
                stop = min(lock_deadline, monotonic() + allotted)
                limit = tries + max(0, (max_tries - tries - (2 - i)) // (3 - i))
                if i == 0:
                    best_look, best = fit_tones(start, space, evaluate, start_loss, stop, limit - tries)
                    winners.append((best, "form tone search", best_look))
                es = cma.CMAEvolutionStrategy(space.encode(best_look), .085 if i == 0 else .11, options)
                checkpoint = (tries + limit) // 2
                while monotonic() < stop and tries + 16 <= limit:
                    population = es.ask()
                    batch = [space.decode(v, start) for v in population]
                    scores = np.concatenate([evaluate(batch[k:k + 8]) for k in range(0, len(batch), 8)])
                    es.tell(population, scores.tolist())
                    j = int(scores.argmin())
                    if scores[j] < best:
                        best_look, best = batch[j], float(scores[j])
                    if checkpoint is not None and tries >= checkpoint:
                        winners.append((best, label + " search midpoint", best_look))
                        checkpoint = None
                winners.extend(((start_loss, label, start), (best, label + " search", best_look)))
                start_scores[label] = {"before": start_loss, "best": best}
                del target, stats, inputs
            finally:
                if lock:
                    torch.cuda.empty_cache()
                    lock.close()
    return [(label, look) for _, label, look in sorted(winners, key=lambda entry: entry[0])], {
        "tries": tries, "device": "+".join(sorted(used_devices)), "loss_before": first,
        "loss_after": min(v for v, _, _ in winners), "starts": start_scores}


def rendered(form, folder, width, samples):
    folder.mkdir(parents=True, exist_ok=True)
    form_path = folder / "form.yaml"
    forms.save(form, form_path)
    scene_file = folder.resolve() / "scene.blend"
    blender("_build", form_path.resolve(), scene_file)
    subprocess.run([sys.executable, "-m", "city.job", "render", str(scene_file), str(folder.resolve()), "--width", str(width),
                    "--samples", str(samples), "--passes", "--device", "cpu"], cwd=ROOT, check=True)
    with np.load(folder / "passes.npz") as doc:
        passes = dict(doc)
    passes["depth"][passes["depth"] >= 1e9] = np.inf
    return passes, json.loads((folder / "scene.json").read_text())


def display(passes, look, look_module):
    import torch

    with torch.inference_mode():
        image = look_module.apply(passes, look, grain=True)
    return np.round(image.cpu().numpy().clip(0, 1) * 255).astype(np.uint8)


def district_adjustment(form, photo, build, ref_depth, render_depth):
    updated = deepcopy(form)
    shape = photo.shape[1::-1]
    build = ruler.resized(build, shape, Image.LANCZOS)
    render_depth = ruler.resized(render_depth, shape, Image.NEAREST)
    bl, pl = ruler.lab(build), ruler.lab(photo)
    relative = things.inverse(render_depth)
    reference = np.sort(ref_depth, axis=None) if ref_depth is not None else None
    if reference is not None:
        sorted_depth = np.sort(relative, axis=None)
        scale = render_depth[np.isfinite(render_depth)].min(initial=np.inf)
    for spec in updated["districts"]:
        x0, x1 = spec["x"]
        region = depth_region(pl, [x0, spec["tops"][0], x1, 1000])
        rendered_mask = (render_depth[region] >= spec["d"][0]) & (render_depth[region] <= spec["d"][1])
        if rendered_mask.sum() < 24:
            continue
        picture_mask = rendered_mask
        if reference is not None:
            start, end = spec["d"]
            limits = np.searchsorted(sorted_depth, scale / np.array([end, start]))
            lo, hi = reference[np.clip(limits, 0, len(reference) - 1)]
            picture_mask = (lo <= ref_depth[region]) & (ref_depth[region] <= hi)
        a, b = pl[region][picture_mask], bl[region][rendered_mask]
        if len(a) < 24:
            continue
        bright = max(25, np.quantile(b[:, 0], .83))
        for field, am, bm in (("lit", a[:, 0] > bright, b[:, 0] > bright),
                              ("neon", (a[:, 0] > bright) & (np.linalg.norm(a[:, 1:], axis=1) > 24),
                               (b[:, 0] > bright) & (np.linalg.norm(b[:, 1:], axis=1) > 24))):
            spec[field] = float(np.clip(spec[field] + .45 * np.clip(np.log((am.mean() + .025) /
                                                                         (bm.mean() + .025)), -.4, .4), 0, 1))
        spec["density"] = float(np.clip(spec["density"] + .45 * (picture_mask.mean() - rendered_mask.mean()), 0, 1))
    return updated


def load_profiles(cache, scratch):
    if cache is not None and cache.exists():
        profiles = json.loads(cache.read_text())
        if profiles and all(isinstance(v, str) and len(v) == 1600 for v in profiles.values()):
            return profiles
    if not (Path(__file__).parent / "kit/mega.py").exists():
        return {}
    asset = scratch / "silhouettes.npz"
    blender("_profiles", asset, *forms.LANDMARKS)
    with np.load(asset) as doc:
        profiles = {kind: profile(doc[kind]) for kind in doc.files}
    return profiles


def final_histogram(image, layers):
    import torch

    ab = torch.from_numpy((ruler.lab(image)[..., 1:] / 100).astype(np.float32))
    lum = torch.from_numpy((image @ np.array([.2126, .7152, .0722], np.float32)) / 255)
    labels = torch.from_numpy(layers.ravel())
    counts = torch.bincount(labels, minlength=4).clamp_min(1)[:, None]
    return vivid_histogram(ab[None], lum[None], labels, counts)


def changes(before, after, reasons, prefix=""):
    edits = []
    for key, old in (before.items() if isinstance(before, dict) else enumerate(before)):
        new = after[key]
        path = f"{prefix}[{key}]" if isinstance(key, int) else f"{prefix}.{key}".strip(".")
        if old != new:
            if isinstance(old, dict):
                edits.extend(changes(old, new, reasons, path))
            elif isinstance(old, list) and old and isinstance(old[0], dict):
                edits.extend(changes(old, new, reasons, path))
            else:
                why = reasons.get(path, reasons["default"])
                edits.append({"field": path, "from": old, "to": new, "reason": why})
    return edits


def run(picture, things_dir, source, out, minutes=4.8, width=224, samples=4, max_tries=1536,
        profiles_path=CACHE, look_module=None):
    import torch

    if look_module is None:
        from city import look as look_module

    torch.set_num_threads(5)
    started = monotonic()
    end = started + 60 * minutes
    image = np.asarray(Image.open(picture).convert("RGB"))
    size = image.shape[1::-1]
    records = json.loads((things_dir / "things.json").read_text())["things"]
    records = [{**thing, "role": thing.get("role") or ""} for thing in records]
    with np.load(things_dir / "masks.npz") as doc:
        masks = doc["masks"].astype(bool)
    depth_path = things_dir / "depth.npy"
    depth = np.load(depth_path).astype(np.float32) if depth_path.exists() else None
    if masks.shape != (len(records), *image.shape[:2]) or (depth is not None and depth.shape != image.shape[:2]):
        raise ValueError("picture, masks and depth must have the same image dimensions")
    if depth is not None:
        depth = np.nan_to_num(depth, posinf=0, neginf=0)
    original = forms.defaults(forms.load(source))
    errors = forms.check(original)
    if errors:
        raise ValueError("\n".join(errors))
    out.mkdir(parents=True, exist_ok=True)
    trace = {"comparison_width": JUDGE_WIDTH, "samples": samples}
    judge_size = JUDGE_WIDTH, round(JUDGE_WIDTH / ASPECT)
    photo = ruler.resized(image, judge_size, Image.LANCZOS)
    photo_depth = None if depth is None else ruler.resized(depth, judge_size, Image.NEAREST)
    reference_grams = ruler.grams(photo)
    space = LookSpace({k: v for k, v in look_module.RANGES.items() if k in original["look"]})
    anchors = np.array([space.encode({**look_module.DEFAULT, **original["look"]}),
                        space.encode({**original["look"], **look_module.DEFAULT})])

    def structure(passes, scene):
        built_depth = ruler.resized(passes["depth"], size, Image.NEAREST)
        ids = ruler.resized(passes["ids"], size, Image.NEAREST)
        matched = ruler.match(masks, records, ids, scene)
        fixed = dict(outline=ruler.outline_error(matched), position=ruler.position_error(masks, records, matched),
                     depth_order=None if depth is None else ruler.depth_order_error(depth, things.inverse(built_depth)))
        layers, ref = layers_of(passes["depth"], photo_depth)
        return fixed, layers, final_histogram(photo, ref)

    def judge(rgb, look, evidence):
        fixed, layers, target = evidence
        if rgb.shape[1::-1] != judge_size:
            raise ValueError(f"candidate must be rendered at {judge_size}")
        gram = ruler.grams(rgb)
        style = min(ruler.STYLE_SCALE * float(np.mean([
            ((a - b) ** 2).sum() / max((a ** 2).sum() + (b ** 2).sum(), 1e-12)
            for a, b in zip(reference_grams, gram)])), 1.)
        result = dict(fixed, colour=ruler.colour_error(photo, rgb, photo_depth),
                      brightness=ruler.brightness_error(photo, rgb), style=style)
        result["scene"] = float(np.mean([v for v in result.values() if v is not None]))
        result["bright_colours"] = float(vivid_loss(final_histogram(rgb, layers), target)[0])
        result["look_pull"] = float(space.pull(space.encode(look), anchors))
        result["selection"] = result["scene"] + .10 * result["bright_colours"] + .09 * result["look_pull"]
        return result

    with TemporaryDirectory(prefix=".fit-", dir=out) as name:
        scratch = Path(name).resolve()
        os.environ.setdefault("MPLCONFIGDIR", str(scratch))
        step = monotonic()
        base_passes, base_scene = rendered(original, scratch / "baseline", JUDGE_WIDTH, samples)
        before = display(base_passes, original["look"], look_module)
        base_evidence = structure(base_passes, base_scene)
        before_loss = judge(before, original["look"], base_evidence)
        base_seconds = monotonic() - step
        trace["baseline"] = {"seconds": base_seconds, "ruler": before_loss}
        best_rgb, best_form, best_loss = before, original, before_loss
        choice = {"render": "baseline", "look": "input"}

        step = monotonic()
        profiles = load_profiles(profiles_path, scratch)
        geometry_end = min(end - base_seconds, step + max(3, minutes * 3))
        candidate, info = geometry(original, masks, records, depth, ASPECT, profiles, geometry_end)
        trace["geometry"] = {**info, "seconds": monotonic() - step, "profiles": len(profiles)}
        reasons = {"default": "improved the depth and skyline fit"}
        for key in ("landmarks", "near"):
            for i in range(len(original[key])):
                reasons[f"{key}[{i}].box"] = "matched the reference mask box"
                if key == "near":
                    reasons[f"{key}[{i}].d"] = "fit relative depth within 25% of the form distance"
        for entry in info["kinds"]:
            reasons[f"landmarks[{entry['landmark']}].kind"] = entry["reason"]
        trace["geometry"]["changes"] = changes(original, candidate, reasons)
        results = []

        def attempt(form, passes, evidence, label, stop, limit, input_label="input"):
            nonlocal best_form, best_rgb, best_loss, choice
            step = monotonic()
            looks, stats = search_look(passes, photo, photo_depth, original["look"], look_module, stop, limit, width)
            seen, scored = set(), []
            for start, look in [(input_label, form["look"]), *looks]:
                key = json.dumps(look, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                rgb = display(passes, look, look_module)
                score = judge(rgb, look, evidence)
                scored.append({"look": start, "score": score})
                if score["selection"] < best_loss["selection"]:
                    best_form, best_rgb, best_loss = {**form, "look": look}, rgb, score
                    choice = {"render": label, "look": start}
            results.append({**stats, "render": label, "seconds": monotonic() - step,
                            "comparisons": scored})

        try_geometry = candidate != original and monotonic() + base_seconds * 1.2 < end
        if try_geometry:
            step = monotonic()
            candidate_passes, candidate_scene = rendered(candidate, scratch / "geometry", JUDGE_WIDTH, samples)
            trace["candidate_render"] = {"seconds": monotonic() - step}
            stop = monotonic() + max(0, end - monotonic() - 10) * .68
            attempt(candidate, candidate_passes, structure(candidate_passes, candidate_scene), "geometry", stop, max_tries)
        attempt(original, base_passes, base_evidence, "baseline", end - 6,
                max(3, max_tries // 2) if try_geometry else max_tries)
        if end - monotonic() > max(base_seconds * 1.35 + 12, 20):
            source_passes = candidate_passes if choice["render"] == "geometry" else base_passes
            update = district_adjustment(best_form, image, best_rgb, depth, source_passes["depth"])
            if update != best_form:
                step = monotonic()
                refined_passes, refined_scene = rendered(update, scratch / "districts", JUDGE_WIDTH, samples)
                district_reasons = {"default": "matched brightness and neon shares in the district's depth band"}
                edits = changes(best_form, update, district_reasons)
                trace["district_render"] = {"seconds": monotonic() - step, "changes": edits}
                inherited = f"{choice['look']} from {choice['render']}"
                attempt(update, refined_passes, structure(refined_passes, refined_scene), "districts", end - 6,
                        max(3, max_tries // 2), inherited)
                if choice["render"] == "districts":
                    reasons.update({edit["field"]: edit["reason"] for edit in edits})
        trace["look"] = results

    Image.fromarray(before).save(out / "before.png")
    Image.fromarray(best_rgb).save(out / "after.png")
    forms.save(best_form, out / "form.yaml")
    reasons.update({f"look.{key}": f"{choice['look']} won the 640 px comparison of ruler, bright hues and look pull"
                    for key in original["look"]})
    trace.update(ruler_before=before_loss, ruler_after=best_loss, elapsed_seconds=monotonic() - started,
                 fallback=best_form == original, tries=trace["geometry"]["tries"] + sum(x["tries"] for x in results),
                 winner=choice, changes=changes(original, best_form, reasons))
    (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(f"Ruler scene error {before_loss['scene']:.4f} -> {best_loss['scene']:.4f}")
    return trace


def main():
    parser = argparse.ArgumentParser(prog="python -m city.fit")
    parser.add_argument("picture", nargs="?", type=Path)
    parser.add_argument("things", nargs="?", type=Path)
    parser.add_argument("form", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--minutes", type=float, default=4.8)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--profiles", type=Path, metavar="CACHE", help="render the kit profiles and exit")
    args = parser.parse_args()
    if args.profiles:
        path = args.profiles.resolve()
        with TemporaryDirectory(dir=path.parent) as name:
            asset = Path(name) / "silhouettes.npz"
            blender("_profiles", asset, *forms.LANDMARKS)
            with np.load(asset) as doc:
                values = {kind: profile(doc[kind]) for kind in doc.files}
        path.write_text(json.dumps(values, indent=1) + "\n")
        return
    if not all((args.picture, args.things, args.form, args.output)) or args.minutes <= 0 or args.samples <= 0:
        parser.error("provide PICTURE THINGS_DIR FORM OUT_DIR, a positive time budget and positive samples")
    run(args.picture, args.things, args.form, args.output, args.minutes, samples=args.samples)


if __name__ == "__main__":
    main()

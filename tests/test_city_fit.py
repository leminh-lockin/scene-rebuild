"""Unit checks and the Blender CPU recovery proof."""
import json
import os
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from city import fit


def stand_in_mega(kind, width, height, depth, **kwargs):
    from city.build import boxes, material

    mat = material("Fit proof landmark", (.035, .065, .11), (.75, .43, .18), 22, 12, .68)
    if kind == "frame_tower":
        pieces = [((-width * .435, 0, height / 2), (width * .13, depth, height)),
                  ((width * .435, 0, height / 2), (width * .13, depth, height)),
                  ((0, 0, height * .92), (width, depth, height * .16)),
                  ((0, 0, height * .09), (width, depth, height * .18))]
    else:
        pieces = [((0, 0, height / 2), (width, depth, height))]
    return boxes(kind, [(*piece, mat, 0) for piece in pieces])


def stand_in_apply(passes, looks, grain=False):
    import torch

    scalar = not isinstance(looks, list)
    looks = [looks] if scalar else looks
    depth = torch.as_tensor(passes["depth"])
    device = depth.device
    alpha = torch.as_tensor(passes["alpha"], device=device)[None, ..., None]

    def values(field):
        return torch.tensor([look[field] for look in looks], device=device)[:, None, None, None]

    groups = ("windows", "signs", "street", "accent", "key")
    light = sum(values("gain_" + key) * torch.as_tensor(passes[key], device=device) for key in groups)
    sky = torch.tensor([.025, .052, .105], device=device) * values("gain_sky")
    out = (light + sky * (1 - alpha)).clamp_min(0)
    out = (out * values("exposure").exp2()).pow(values("contrast")).clamp_min(0)
    out = (out / (1 + out)).sqrt()
    return out[0] if scalar else out


def test_profiles_and_unlabelled_assignment():
    from city import form

    solid = np.ones((20, 12), bool)
    frame = solid.copy()
    frame[3:-3, 2:-2] = False
    image = np.zeros((50, 50), bool)
    image[10:30, 10:22] = frame
    data = form.defaults({"landmarks": [{"kind": "tower", "box": [207, 207, 460, 610]}]})
    start = data["landmarks"][0]["box"]
    profiles = {"tower": fit.profile(solid), "frame_tower": fit.profile(frame)}
    found, info = fit.geometry(data, [image], [{}], None, 1, profiles, monotonic())
    assert info["matches"] == 1
    assert found["landmarks"][0]["kind"] == "frame_tower"
    assert found["landmarks"][0]["box"] == [200, 200, 440, 600]
    assert fit.overlap(start, found["landmarks"][0]["box"]) > .8
    assert fit.kind_choice("tower", {"tower": .78, "frame_tower": .82}) == "tower"


def test_kind_ignores_foreground():
    from city import form

    box = [200, 200, 700, 800]
    foreground = np.zeros((50, 50), bool)
    foreground[10:40, 19:28] = True
    solid = np.zeros_like(foreground)
    solid[10:40, 10:35] = True
    visible = solid & ~foreground
    profiles = {"tower": fit.profile(solid), "frame_tower": fit.profile(visible)}
    scores = fit.kind_scores(box, visible, foreground, profiles)
    assert scores["tower"] == 1.
    assert fit.kind_choice("tower", scores) == "tower"
    data = form.defaults({"landmarks": [{"kind": "tower", "box": box, "d": 200}],
                          "near": [{"kind": "facade", "box": [380, 200, 560, 800], "d": 30}]})
    depth = np.full(solid.shape, .30, np.float32)
    depth[foreground] = .95
    records = [{"role": "landmark:0"}, {"role": "near:0"}]
    found, info = fit.geometry(data, [visible, foreground], records, depth, 1, profiles, monotonic() + 3)
    assert found["landmarks"][0]["kind"] == "tower"
    assert info["kinds"][0]["visible_fraction"] < .7


def test_near_distance_resists_conflicting_depth():
    from city import form

    data = form.defaults({
        "landmarks": [{"box": [x, 200, x + 150, 550], "d": d} for x, d in zip((0, 200, 400), (100, 200, 400))],
        "near": [{"box": [650, 50, 950, 750], "kind": "facade", "d": 30}],
    })
    depth = np.zeros((80, 100), np.float32)
    masks = []
    for spec, inverse in zip([*data["landmarks"], *data["near"]], (.36, .18, .09, .12)):
        mask = np.zeros_like(depth, bool)
        mask[fit.depth_region(depth, spec["box"])] = True
        masks.append(mask)
        depth[mask] = inverse
    records = [{"role": role} for role in ("landmark:0", "landmark:1", "landmark:2", "near:0")]
    found, _ = fit.geometry(data, masks, records, depth, fit.ASPECT, {}, monotonic() + 5)
    assert 30 < found["near"][0]["d"] <= 37.5


def test_depth_layers_and_camera():
    from city import form

    y = (np.arange(80) + .5) * 1000 / 80
    depth = np.broadcast_to(np.maximum(0, y - 410)[:, None] * .001, (80, 64)).copy()
    depth[20:55, 25:30] = .2
    assert abs(fit.ground_line(depth)[1] - 410) < .01
    original = form.defaults({"camera": {"horizon": 560}, "life": {"plants": 0}})
    recovered, stats = fit.geometry(original, [], [], depth, 16 / 9, {}, monotonic() + 5)
    assert abs(recovered["camera"]["horizon"] - 410) < 20
    assert stats["tries"] > 5 and not form.check(recovered)
    z, r = fit.layers_of(np.where(depth > 0, 1 / np.maximum(depth, 1e-9), np.inf), depth)
    assert np.array_equal(np.bincount(z.ravel()), np.bincount(r.ravel()))


def test_look_encoding():
    space = fit.LookSpace({"tint": "hex", "gain": (.05, 20, "log"), "wet": (0, 1, "lin")})
    look = {"tint": "#76acdd", "gain": 3.4, "wet": .65}
    decoded = space.decode(space.encode(look), look)
    assert decoded["tint"] == look["tint"] and abs(decoded["gain"] - 3.4) < 1e-8
    assert decoded["wet"] == .65


def test_picture_palette_and_vivid_pixels():
    photo = np.zeros((40, 40, 3), np.uint8)
    photo[:20] = [25, 45, 67]
    photo[20:] = [220, 140, 66]
    layers = np.where(np.indices(photo.shape[:2])[0] < 20, 0, 3)
    palettes = fit.picture_palettes(photo, layers)
    space = fit.LookSpace({"sky_high": "hex", "tint_street": "hex"}, palettes)
    extreme = {"sky_high": "#00bfff", "tint_street": "#fa64ef"}
    decoded = space.decode(space.encode(extreme), extreme)
    sky, lit = [fit.ruler.lab([int(decoded[key][i:i + 2], 16) for i in (1, 3, 5)])
                for key in extreme]
    assert np.hypot(*sky[1:]) < 30 and sky[2] < 0
    assert lit[2] > 0
    target = fit.final_histogram(photo, layers)
    swapped = photo.copy()
    swapped[20:] = [65, 167, 210]
    dimmed = (photo * .6).astype(np.uint8)
    assert fit.vivid_loss(target, target)[0] == 0
    assert fit.vivid_loss(fit.final_histogram(swapped, layers), target)[0] > .08
    assert fit.vivid_loss(fit.final_histogram(dimmed, layers), target)[0] > .03


def test_district_lighting_uses_matched_depth():
    from city import form, things

    depth = np.broadcast_to(np.linspace(60, 900, 35), (40, 35)).astype(np.float32)
    data = form.defaults({"districts": [{"d": [190, 750], "tops": [0, 600]}]})
    before = np.full((*depth.shape, 3), 45, np.uint8)
    photo = before.copy()
    photo[:12, :, :] = [250, 140, 40]
    updated = fit.district_adjustment(data, photo, before, things.inverse(depth), depth)["districts"][0]
    assert updated["lit"] > data["districts"][0]["lit"]
    assert updated["neon"] > data["districts"][0]["neon"]


def sampled_silhouettes(specs, output):
    from city.kit.mega import landmark

    data = json.loads(specs.read_text())

    def sampled(kind, **_):
        args, yaw = data[int(kind)]
        obj = landmark(**args)
        obj.rotation_euler.z = yaw
        return obj

    fit.make_profiles(output, list(map(str, range(len(data)))), sampled)


def kind_proof(out, profiles, render):
    from city import form

    sampled = []
    for seed in range(24):
        truth = form.sample(seed)
        cam = fit.Cam(truth, fit.ASPECT)
        for i, spec in enumerate(truth["landmarks"]):
            x0, y0, x1, y1 = spec["box"]
            d = spec["d"]
            width = cam.width_at(x0, x1, d)
            height = np.ptp(cam.point(500, np.array([y0, y1]), d)[:, 2])
            x = cam.point((x0 + x1) / 2, (y0 + y1) / 2, d)[0]
            args = {k: spec[k] for k in ("kind", "lean", "variant", "body", "window", "accent")}
            args.update(width=width, height=height, depth=min(.36 * width, .32 * d), seed=seed * 8 + i,
                        lod=1 + int(d > truth["layers"]["mid_end"]))
            sampled.append((seed, i, args, float(np.arctan2(x, d))))
    specs, asset = out / "sampled.json", out / "sampled.npz"
    specs.write_text(json.dumps([(args, yaw) for _, _, args, yaw in sampled]))
    render("_sampled", specs, asset)
    split = {"calibration": [], "holdout": []}
    with np.load(asset) as rendered:
        for n, (seed, i, args, _) in enumerate(sampled):
            actual = args["kind"]
            crop = rendered[str(n)]
            y, x = np.nonzero(crop)
            target = crop[y.min():y.max() + 1, x.min():x.max() + 1].copy()
            occluded = np.zeros_like(target)
            h, w = target.shape
            if (seed + i) % 3 == 0:
                occluded[h // 2:, w // 3: w * 3 // 4] = True
            target &= ~occluded
            scores = fit.kind_scores([0, 0, 1000, 1000], target, occluded, profiles)
            alternatives = sorted((k for k in profiles if k != actual), key=scores.get, reverse=True)
            wrong = alternatives[0] if n % 2 else alternatives[(seed + i) % len(alternatives)]
            split["calibration" if seed < 12 else "holdout"].append((actual, wrong, scores))

    def counts(rows, margin):
        spoiled = corrected = wrong_changes = 0
        for actual, wrong, scores in rows:
            spoiled += fit.kind_choice(actual, scores, margin) != actual
            choice = fit.kind_choice(wrong, scores, margin)
            corrected += choice == actual
            wrong_changes += choice != wrong
        return spoiled, corrected, wrong_changes

    for name, rows in split.items():
        for margin in ((.04, .08, fit.KIND_MARGIN, .16, .20) if name == "calibration" else (fit.KIND_MARGIN,)):
            spoiled, corrected, changed = counts(rows, margin)
            print(f"Kind {name}, IoU margin {margin:.2f}: {spoiled}/{len(rows)} correct kinds spoiled, "
                  f"{corrected}/{changed} changes from wrong kinds correct ({corrected}/{len(rows)} recovered)",
                  flush=True)
        spoiled, corrected, changed = counts(rows, fit.KIND_MARGIN)
        assert spoiled == 0 and changed >= 5 and corrected / changed >= .80


def proof(out):
    from PIL import Image
    from city import form, things

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", str(out / "cache"))
    truth_path = ROOT / "forms/09.f.yaml"
    truth = form.defaults(form.load(truth_path))
    try:
        from city import look
    except ImportError:
        ranges = {k: (.05, 20., "log") for k in truth["look"] if k.startswith("gain_")}
        ranges.update(exposure=(-4., 4., "lin"), contrast=(.5, 2., "lin"))
        look = SimpleNamespace(RANGES=ranges, DEFAULT={},
                               apply=stand_in_apply)
        defaults = form.defaults({})["look"]
        look.DEFAULT.update({k: defaults[k] for k in ranges})
    real_blender = fit.blender

    def render_test(command, *args):
        # Run the fixture inside Blender, without installing a kit into city/.
        with patch.object(fit, "__file__", str(Path(__file__).resolve())):
            real_blender(command, *args)

    with patch.object(fit, "blender", render_test):
        silhouettes = out / "profiles.npz"
        real_kit = (ROOT / "city/kit/mega.py").exists()
        fit.blender("_profiles", silhouettes, *(form.LANDMARKS if real_kit else ("tower", "frame_tower")))
        with np.load(silhouettes) as doc:
            profiles = {kind: fit.profile(doc[kind]) for kind in doc.files}
        if real_kit:
            kind_proof(out, profiles, fit.blender)
        profile_path = out / "kinds.json"
        profile_path.write_text(json.dumps(profiles))
        passes, scene = fit.rendered(truth, out / "truth", fit.JUDGE_WIDTH, 4)
        photo = Image.fromarray(fit.display(passes, truth["look"], look))
        photo.save(out / "photo.png")
        ids = passes["ids"]
        masks, records = things.from_ids(ids, scene)
        chosen = "landmark:2"
        if not any(t["true_role"] == chosen for t in records):
            obj_ids = [obj["id"] for obj in scene if obj["role"] == chosen]
            frame = np.isin(ids, obj_ids)
            masks = np.concatenate((masks[:9], [frame]))
            records = records[:9] + [{"name": chosen, "box": things.box_of(frame), "role": chosen}]
        things.save(out / "things", photo, out / "photo.png", masks, records, things.inverse(passes["depth"]))
        bad = form.defaults(form.load(truth_path))
        bad["camera"]["horizon"] += 150
        bad["landmarks"][2]["kind"] = "tower"
        for i, factor in ((0, 1.55), (1, .56), (2, 1.7), (7, .55)):
            bad["landmarks"][i]["d"] *= factor
        bad["near"][2]["d"] *= .7
        bad["look"].update(exposure=2.4, contrast=.72, gain_windows=4., gain_accent=3., gain_sky=1.7)
        form.save(bad, out / "disturbed.yaml")
        trace = fit.run(out / "photo.png", out / "things", out / "disturbed.yaml", out / "fit",
                        minutes=4.6, samples=4, max_tries=600, profiles_path=profile_path,
                        look_module=look)
    after = form.defaults(form.load(out / "fit/form.yaml"))
    form_before, form_after = (form.mark(truth, x)["error"] for x in (bad, after))
    print(f"Form error {form_before:.4f} -> {form_after:.4f}")
    print(f"Horizon {bad['camera']['horizon']:.0f} -> {after['camera']['horizon']:.0f} (truth 415)")
    print(f"Landmark 2 {bad['landmarks'][2]['kind']} -> {after['landmarks'][2]['kind']}")
    print(f"Fit {trace['elapsed_seconds']:.1f}s at {trace['comparison_width']}px")
    assert trace["ruler_after"]["scene"] < .8 * trace["ruler_before"]["scene"]
    assert form_after < .8 * form_before
    assert after["landmarks"][2]["kind"] == truth["landmarks"][2]["kind"]
    assert trace["elapsed_seconds"] < 300
    assert {entry["field"] for entry in trace["changes"]} >= {"landmarks[2].kind", "look.exposure"}


if __name__ == "__main__":
    if "--" in sys.argv:
        index = sys.argv.index("--") + 1
        command, *args = sys.argv[index:]
        if command == "_profiles":
            fixture = None if (ROOT / "city/kit/mega.py").exists() else stand_in_mega
            fit.make_profiles(Path(args[0]), args[1:], fixture)
        elif command == "_sampled":
            sampled_silhouettes(*map(Path, args))
        elif command == "_build":
            from city import build

            def module(name):
                if name == "city.kit.mega" and not (ROOT / "city/kit/mega.py").exists():
                    return SimpleNamespace(landmark=stand_in_mega)
                return real_module(name)

            real_module = build.optional_module
            with patch.object(build, "optional_module", module):
                sys.argv.pop(index)
                build.main()
    else:
        proof(Path(sys.argv[1]))

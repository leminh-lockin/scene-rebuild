"""Props of city/kit: signs, near, life, ground. pytest starts Blender, which runs this same file."""
import hashlib
import json
import math
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(os.environ.get("BLENDER", "~/.local/opt/blender-5.3.1-linux-x64/blender")).expanduser()
TEXTS = ["Chợ Đêm Sông Hồng", "蓬萊新城", "東海テック", "한강", "Thành Phố Bầu Trời", "Ga Trung Chuyển Trên Không Số 1"]
WATER = [[(-60, 150), (60, 120), (200, 500), (20, 520)]]
PARK = [[(-320, 200), (-90, 210), (-60, 520), (-330, 600)]]
NEAR = {"terrace": (9, 20, 28), "facade": (14, 40, 20), "market": (10, 13, 28), "railing": (4, 3, 20),
        "branches": (12, 9, 4), "corner": (18, 20, 16)}
LIFE = ["person", "tree", "plant", "flyer", "boat", "airship"]


def _info(ob):
    me = ob.data
    lo = [min(v.co[i] for v in me.vertices) for i in range(3)]
    hi = [max(v.co[i] for v in me.vertices) for i in range(3)]
    h = hashlib.sha256()
    for v in me.vertices:
        h.update(b"%.4f %.4f %.4f;" % tuple(v.co))
    for p in me.polygons:
        h.update(repr((tuple(p.vertices), me.materials[p.material_index].name)).encode())
    return {"lo": lo, "hi": hi, "faces": len(me.polygons), "hash": h.hexdigest(), "group": ob.lightgroup,
            "props": {k: (list(v) if hasattr(v, "__len__") else v) for k, v in ob.items()}}


def _meshes(jobs, out):
    """Runs inside Blender: build the near parts listed in the file jobs, save their world triangles."""
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from city.kit import near
    found = {}
    for name, args, xyz in json.loads(Path(jobs).read_text()):
        me = near.near(**args).data
        me.calc_loop_triangles()
        v = np.array([p.co for p in me.vertices]) + xyz
        found[name] = v[np.array([t.vertices for t in me.loop_triangles])]
    np.savez(out, **found)
    print("PROPS {}")


def _build():
    """Runs inside Blender: build everything and print what it looks like."""
    sys.path.insert(0, str(ROOT))
    from city.kit import ground, life, near, signs
    out = {}
    for kind, (w, h, d) in NEAR.items():
        for side in ("left", "right", "bottom"):
            out[f"near/{kind}/{side}"] = _info(near.near(kind, side, w, h, d, "warm", "dark", 8, 3))
    wall = [[-3.0, -1.0, 127.0, 131.0]]
    out["metric/facade"] = _info(near.near("facade", "left", 13, 140, 6, "warm", "dark", 8, 3, 124.6, wall))
    out["metric/terrace"] = _info(near.near("terrace", "left", 11, 128.6, 68, "warm", "dark", 8, 3, 121.0))
    out["near/again"] = _info(near.near("market", "left", 10, 13, 28, "warm", "dark", 8, 3))
    out["near/other_seed"] = _info(near.near("market", "left", 10, 13, 28, "warm", "dark", 8, 4))
    for name in LIFE:
        for lod in (0, 1, 2):
            out[f"life/{name}/{lod}"] = _info(getattr(life, name)(5, lod))
    for i, text in enumerate(TEXTS):
        for direction, w, h in (("horizontal", 8.0, 2.0), ("vertical", 2.0, 9.0)):
            plate = ("dark", "red", "blue", "none")[i % 4]
            out[f"sign/{i}/{direction}"] = _info(signs.sign(text, w, h, direction, "#ffeecc", plate, i))
    for kind in ground.KINDS:
        out[f"ground/{kind}"] = _info(ground.ground(kind, WATER if kind in ("water", "mixed") else [],
                                                    PARK if kind in ("park", "mixed") else [], 1500, 2))
    out["ground/10km"] = _info(ground.ground("mixed", WATER, PARK, (-5000, -1000, 5000, 9000), 2))

    chars = sorted({c for t in TEXTS for c in unicodedata.normalize("NFC", t) if not c.isspace()})
    cache = {}

    def shape(c):
        verts, faces = signs.glyphs(c, cache)
        return tuple((round(x, 3), round(y, 3)) for x, y, _ in verts), len(faces)

    shapes = {c: shape(c) for c in chars}
    accents = {c: unicodedata.normalize("NFD", c)[0] for c in chars
               if not signs.is_cjk(c) and unicodedata.normalize("NFD", c)[0] != c}
    out["glyphs"] = {"count": len(chars), "empty": [c for c in chars if not shapes[c][1]],
                     "missing_box": [c for c in chars if shapes[c] == shape("\U0010fffd")],
                     "distinct": len(set(shapes.values())), "accented": len(accents),
                     "accent_lost": [c for c, base in accents.items() if shape(c) == shape(base)]}
    print("PROPS " + json.dumps(out))


def _run(*extra):
    env = dict(os.environ, LD_LIBRARY_PATH=str(Path("~/.cache/sr-nosound").expanduser()))
    r = subprocess.run([str(BLENDER), "-b", "--factory-startup", "-t", "5", "--python-exit-code", "1",
                        "-P", __file__, *(["--", *map(str, extra)] if extra else [])], capture_output=True, text=True, env=env, timeout=600)
    lines = [s for s in r.stdout.splitlines() if s.startswith("PROPS ")]
    assert r.returncode == 0 and lines, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(lines[0][6:])


if "bpy" in sys.modules or __name__ == "__main__":
    if "--" in sys.argv:
        _meshes(*sys.argv[sys.argv.index("--") + 1:])
    else:
        _build()
else:
    import pytest

    @pytest.fixture(scope="module")
    def built():
        if not BLENDER.exists():
            pytest.skip("no Blender")
        return _run(), _run()

    def size(o):
        return [b - a for a, b in zip(o["lo"], o["hi"])]

    def test_same_arguments_same_mesh(built):
        a, b = built
        assert [k for k in a if a[k] != b[k]] == []
        assert a["near/again"]["hash"] != a["near/other_seed"]["hash"]

    def test_near_sizes_groups_and_properties(built):
        a = built[0]
        for kind, (w, h, d) in NEAR.items():
            for side in ("left", "right", "bottom"):
                o = a[f"near/{kind}/{side}"]
                assert o["faces"] > (30 if (kind, side) == ("railing", "bottom") else 300) and o["group"] in ("street", "windows"), (kind, side)
                for got, want in zip(size(o), (w, d, h)):
                    assert got < want + 5, (kind, side, size(o))
                assert size(o)[0] > 0.7 * w and o["hi"][2] > 0.7 * h or (side == "bottom" and kind == "terrace")
                if kind in ("terrace", "market", "railing"):
                    assert 0 <= o["props"]["floor"] < h
            left, right = a[f"near/{kind}/left"], a[f"near/{kind}/right"]
            assert left["lo"][0] == pytest.approx(-right["hi"][0], abs=1e-3)
        for kind in ("facade", "corner"):
            x0, x1, y, z0, z1 = a[f"near/{kind}/left"]["props"]["sign_wall"]
            assert x1 > x0 and z1 > z0 and y < 0

    def test_near_at_true_size(built):
        a = built[0]
        f, t = a["metric/facade"], a["metric/terrace"]
        assert size(f)[0] < 18 and size(f)[1] < 10 and 140 <= f["hi"][2] < 146
        assert f["lo"][2] == pytest.approx(0, abs=0.1)
        assert f["props"]["sign_wall"][:2] == [-3.0, -1.0] and f["props"]["sign_wall"][3:] == [127.0, 131.0]
        assert t["props"]["floor"] == 121.0 and t["lo"][2] == pytest.approx(0, abs=0.1)

    def test_near_placement():
        sys.path.insert(0, str(ROOT))
        import yaml

        from city.cam import Cam
        from city.layout import ASPECT, layout

        for name in ("09.f", "near06", "near07", "near08"):
            form = yaml.safe_load((ROOT / f"forms/{name}.yaml").read_text())
            cam, items = Cam(form, ASPECT), layout(form, 0)
            parts = [i for i in items if i["part"] == "near"]
            assert len(parts) == len(form["near"])
            for i in parts:
                assert i["fixed"] and i["scale"] == (1, 1, 1)
                args = i["args"]
                assert args["width"] < 60 and args["depth"] < 160, (name, args)
                if args["kind"] in ("terrace", "market") and args["side"] != "bottom":
                    assert cam.height - 16.01 <= args["floor"] <= cam.height - 2.9, (name, args["floor"])
            walls = [i for i in parts if i["args"]["kind"] in ("facade", "corner")]
            near_text = {s["text"] for s in form["signs"] if s["host"] == "near"}
            hung = [i for i in items if i["part"] == "sign" and i.get("fixed") and i["args"]["text"] in near_text]
            assert len(hung) == (sum(s["host"] == "near" for s in form["signs"]) if walls else 0), name
            for s in hung:
                x, y, z = s["xyz"]
                assert any(
                    0 < w["xyz"][1] - w["args"]["depth"] / 2 - y < 1
                    and abs(x - w["xyz"][0]) + s["args"]["width"] / 2 <= w["args"]["width"] / 2
                    and w["args"]["floor"] - 0.01 <= z + (w["args"]["kind"] == "corner") * 99
                    and z + s["args"]["height"] <= w["args"]["height"] for w in walls), (name, s["args"]["text"])
            assert all(0.95 <= i["scale"][2] <= 1.05 for i in items if i["part"] == "person")

    def test_life_sizes_and_lods(built):
        a = built[0]
        want = {"person": (2, 1.4, 2.0), "tree": (2, 4.0, 11), "plant": (2, 0.8, 3.2), "flyer": (1, 3.5, 7),
                "boat": (1, 14, 32), "airship": (1, 38, 80)}
        for name, (axis, low, high) in want.items():
            for lod in (0, 1, 2):
                o = a[f"life/{name}/{lod}"]
                assert low < size(o)[axis] < high, (name, lod, size(o))
                assert abs(o["lo"][2]) < 0.35 * size(o)[2], (name, o["lo"])
            f = [a[f"life/{name}/{lod}"]["faces"] for lod in (0, 1, 2)]
            assert f[0] >= f[1] >= f[2] and f[2] < 300, (name, f)
        assert 180 < a["life/person/0"]["faces"] < 400

    def test_every_letter_is_drawn(built):
        g = built[0]["glyphs"]
        assert g["empty"] == [] and g["missing_box"] == [] and g["accent_lost"] == []
        assert g["distinct"] == g["count"] and g["accented"] >= 9

    def test_signs_fit_their_box_and_face_front(built):
        a = built[0]
        for i in range(len(TEXTS)):
            for direction, w, h in (("horizontal", 8.0, 2.0), ("vertical", 2.0, 9.0)):
                o = a[f"sign/{i}/{direction}"]
                assert o["group"] == "signs"
                assert o["lo"][0] >= -w / 2 - 1e-3 and o["hi"][0] <= w / 2 + 1e-3, (i, direction, o)
                assert o["lo"][2] >= -1e-3 and o["hi"][2] <= h + 1e-3, (i, direction, o)
                assert -0.6 < o["lo"][1] < 0

    def test_ground(built):
        a = built[0]
        for name in ("street", "water", "park", "mixed"):
            o = a[f"ground/{name}"]
            assert o["group"] == "street" and size(o)[0] == pytest.approx(3000, rel=0.02)
            assert size(o)[1] == pytest.approx(3000, rel=0.02)
        for name in ("water", "mixed"):
            assert a[f"ground/{name}"]["lo"][2] < -1.0
        assert a["ground/street"]["lo"][2] >= 0
        big = a["ground/10km"]
        assert size(big)[0] == pytest.approx(10000, rel=0.02) and big["faces"] < 400_000


def outline_iou(cam, triangles, box, size=(640, 360)):
    """IoU of a mesh's outline in the picture, cut to the picture, with its box."""
    import numpy as np
    from PIL import Image, ImageDraw

    image = Image.new("1", size)
    draw = ImageDraw.Draw(image)
    flat = triangles.reshape(-1, 3)
    depth = (flat[:, 1] * cam.c + (flat[:, 2] - cam.height) * cam.s).reshape(-1, 3)
    scale = np.array(size) / 1000
    for tri, z in zip(triangles, depth):
        points = []
        for i in range(3):                              # cut at the plane just in front of the camera
            j = (i + 1) % 3
            if z[i] >= 0.3:
                points.append(tri[i])
            if (z[i] >= 0.3) != (z[j] >= 0.3):
                points.append(tri[i] + (tri[j] - tri[i]) * (0.3 - z[i]) / (z[j] - z[i]))
        if len(points) > 2:
            xy = cam.project(np.array(points))[:, :2] * scale
            draw.polygon([(float(x), float(y)) for x, y in np.clip(xy, -4000, 4000)], fill=1)
    shape = np.array(image, bool)
    want = np.zeros_like(shape)
    x0, y0, x1, y1 = (np.array(box) * np.r_[scale, scale]).round().astype(int)
    want[y0:y1, x0:x1] = True
    return float((shape & want).sum() / max((shape | want).sum(), 1))


def near_outlines(folder, forms):
    """[(form name, spec, IoU)] for the near parts of the forms, branches left out."""
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from city.cam import Cam
    from city.layout import ASPECT, layout

    jobs, cases = [], []
    for name, form in forms:
        cam = Cam(form, ASPECT)
        items = [i for i in layout(form, 0) if i["part"] == "near"]
        for n, (spec, item) in enumerate(zip(form["near"], items)):
            if spec["kind"] == "branches" or (spec["kind"], spec["side"]) == ("railing", "bottom"):
                continue
            key = f"{name}-{n}"
            jobs.append((key, item["args"], list(item["xyz"])))
            cases.append((key, name, cam, spec))
    (folder / "jobs.json").write_text(json.dumps(jobs))
    _run(folder / "jobs.json", folder / "near.npz")
    meshes = np.load(folder / "near.npz")
    return [(name, spec, outline_iou(cam, meshes[key], spec["box"])) for key, name, cam, spec in cases]


WANT_IOU = {"facade": 0.75, "corner": 0.75, "terrace": 0.6, "market": 0.6, "railing": 0.6}

if "bpy" not in sys.modules and __name__ != "__main__":
    def test_near_outline_fills_its_box(tmp_path):
        if not BLENDER.exists():
            pytest.skip("no Blender")
        import yaml

        sys.path.insert(0, str(ROOT))
        from city.form import sample
        forms = [("09", yaml.safe_load((ROOT / "forms/09.f.yaml").read_text()))]
        forms += [(f"s{seed}", sample(seed)) for seed in range(20)]
        found = near_outlines(tmp_path, forms)
        assert len(found) > 22
        bad = [(name, spec["kind"], spec["side"], spec["box"], spec["d"], round(iou, 2))
               for name, spec, iou in found if iou < WANT_IOU[spec["kind"]]]
        assert not bad, bad


def test_signs_never_write_over_each_other():
    sys.path.insert(0, str(ROOT))
    from city.layout import clear_signs, overlaps

    specs = [dict(box=[930, 75, 998, 480], d=35), dict(box=[934, 283, 996, 365], d=34),
             dict(box=[24, 200, 96, 265], d=7), dict(box=[33, 250, 86, 292], d=7), dict(box=[27, 292, 92, 326], d=7)]
    boxes = clear_signs(specs)
    for i, (a, spec) in enumerate(zip(boxes, specs)):
        x0, y0, x1, y1 = spec["box"]
        assert x0 <= a[0] < a[2] <= x1 and y0 <= a[1] < a[3] <= y1
        assert not any(overlaps(a, b) for b in boxes[i + 1:]), (i, boxes)


def test_bottom_rail_is_low():
    sys.path.insert(0, str(ROOT))
    from city.cam import Cam
    from city.layout import ASPECT, near_metric

    for horizon, box in ((505, [250, 800, 435, 1000]), (722, [250, 800, 430, 1000]), (415, [0, 780, 1000, 1000])):
        cam = Cam(dict(camera=dict(height=40, fov=60, horizon=horizon)), ASPECT)
        part = near_metric(cam, dict(kind="railing", side="bottom", box=box, d=10))
        xa, ya, xb, yb = part["lane"]
        middle = (part["y0"] + part["y1"]) / 2
        for x, y in ((xa, ya), (xb, yb)):
            assert cam.project((x + part["cx"], y + middle, part["height"]))[1] >= 879

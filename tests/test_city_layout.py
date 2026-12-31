from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from city.cam import Cam
from city.layout import ASPECT, LIGHT_GROUPS, bounds, footprint, layout, link_points, overlaps

FORM = ROOT / "forms/try09.yaml"


def try09():
    import yaml
    return yaml.safe_load(FORM.read_text())


def test_camera_roundtrip():
    camera = Cam({"camera": {"height": 81, "fov": 73, "horizon": 350}}, ASPECT)
    for x, y, d in ((13, 60, 25), (500, 350, 173), (901, 614, 552), (375, 921, 12)):
        p = camera.point(x, y, d)
        got = camera.project(p)
        np.testing.assert_allclose(got[:2], (x, y), atol=1e-9)
        assert p[1] == d
        assert np.isclose(got[2], p[1]*camera.c + (p[2]-camera.height)*camera.s)
        assert (camera.ground(x, y) is None) == (y <= camera.horizon)
        if y > camera.horizon:
            ground = camera.ground(x, y)
            assert ground[2] == 0
            np.testing.assert_allclose(camera.project(ground)[:2], (x, y))
    assert camera.width_at(325, 600, 40) * 2 == camera.width_at(325, 600, 80)


def test_try09_layout():
    form = try09()
    items = layout(form, 0)
    assert items == layout(form, 0)
    assert items != layout(form, 1)
    assert [i["id"] for i in items] == list(range(1, len(items) + 1))
    counts = Counter(i["role"] for i in items)
    assert counts["tower"] >= 400
    assert counts["sign_host"] >= sum(s.get("host") == "own" for s in form["signs"])
    assert len({json.dumps(i["args"], sort_keys=True) for i in items if i["part"] == "tower"}) <= 60
    cam = Cam(form, ASPECT)
    protected = [(s["box"], s["d"]) for s in form["landmarks"] + form["signs"]]
    for spec in form["links"]:
        geometry = link_points(cam, spec)
        np.testing.assert_allclose(cam.project(geometry)[:, :2], spec["points"])
        np.testing.assert_allclose(geometry[[0, -1], 1], [spec["d0"], spec["d1"]])
        points = np.asarray(spec["points"]) * (ASPECT, 1)
        lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        np.testing.assert_allclose(1 / geometry[:, 1], 1/spec["d0"] +
                                   lengths / lengths[-1] * (1/spec["d1"] - 1/spec["d0"]))
        for a, b in zip(geometry[:-1], geometry[1:]):
            for p in np.linspace(a, b, 8):
                px, py = cam.project(p)[:2]
                protected.append(((px-.1, py-.1, px+.1, py+.1), p[1]))
    for i in items:
        if i["role"] != "tower":
            continue
        x, d, _ = i["xyz"]
        sx, sy, sz = i["scale"]
        args = i["args"]
        w, dep, h = args["width"]*sx, args["depth"]*sy, args["floors"]*3.4*sz
        corners = footprint(x, d, w, dep, h)
        roofs = cam.project(corners[1::2])[:, 1]
        wedge = cam.project(corners[::2] + (0, 0, cam.height))[:, 0]
        assert any(
            spec["x"][0] <= min(wedge) and max(wedge) <= spec["x"][1]
            and spec["d"][0] <= d-dep/2 and d+dep/2 <= spec["d"][1]
            and spec["tops"][0] - 1e-8 <= min(roofs) and max(roofs) <= spec["tops"][1] + 1e-8
            for spec in form["districts"]
        )
        full = bounds(cam.project(corners))
        for box, distance in protected:
            front = d-dep/2
            if distance > front and overlaps(full, box):
                back = min(d+dep/2, distance)
                clipped = footprint(x, (front+back)/2, w, back-front, h)
                assert not overlaps(bounds(cam.project(clipped)), box)
    extension = np.asarray([i["xyz"] for i in items if i["role"] == "extension"])
    assert np.min(extension[:, 1]) < -100
    for sign in (-1, 1):
        assert np.count_nonzero((extension[:, 1] > 60) & (extension[:, 0]*sign > 120)) > 100


def test_life_surfaces():
    form = dict(camera=dict(height=28, horizon=300), ground=dict(kind="mixed",
                water=[[(320, 570), (580, 570), (650, 820), (280, 820)]],
                park=[[(700, 580), (870, 580), (895, 860), (675, 860)]]),
                districts=[], links=[dict(kind="footbridge", points=[[10, 420], [240, 420]],
                                          d0=60, d1=60, width=5)],
                life=dict(people=12, trees=7, boats=6, flyers=4, plants=.05, airships=1))
    items = layout(form, 7)
    assert Counter(i["role"] for i in items) >= Counter(person=12, tree=7, boat=6, flyer=4, airship=1)
    cam = Cam(form, ASPECT)
    for i in items:
        if i["part"] == "person":
            assert i["xyz"][2] >= 0
        if i["part"] in ("boat", "tree"):
            x, y, _ = cam.project(i["xyz"])
            assert (280 < x < 650 and 570 < y < 820) if i["part"] == "boat" else 675 < x < 895 and 580 < y < 860
    assert any(i["part"] == "person" and i["xyz"][2] > 1 for i in items)
    assert any(i["part"] == "person" and i["xyz"][2] == 0 for i in items)


def inspect_blender(pass_file):
    import bpy
    from mathutils import Vector
    from city.build import build, layout_sha256, load_form, object_vertices

    form = load_form(FORM)
    cam = Cam(form, ASPECT)
    scene = bpy.context.scene
    camera = scene.camera
    for point in ((87, 121, 255), (694, 815, 34)):
        from bpy_extras.object_utils import world_to_camera_view
        view = world_to_camera_view(scene, camera, Vector(cam.point(*point)))
        np.testing.assert_allclose([1000*view.x, 1000*(1-view.y)], point[:2], atol=.001)
    errors = []
    objects = sorted((obj for obj in scene.objects if obj.get("city_role") == "landmark"),
                     key=lambda obj: obj.pass_index)
    assert len(objects) == len(form["landmarks"])
    for obj, spec in zip(objects, form["landmarks"]):
        target = np.array(spec["box"])
        found = bounds(cam.project(object_vertices(obj, obj.matrix_world)))
        errors.append(float(np.max(np.abs(found-target)/np.tile(target[2:]-target[:2], 2))))
    assert max(errors) < .03, errors
    print(f"Largest landmark box edge error {100*max(errors):.4f}%")

    data = np.load(pass_file)
    depth, ids = data["depth"], data["ids"]
    h, w = depth.shape
    assert (w, h) == (640, 360) and ids.dtype == np.int32 and ids.shape == (h, w)
    index = json.loads(pass_file.with_name("scene.json").read_text())
    assert all(str(i) in index for i in np.unique(ids) if i)
    for group in LIGHT_GROUPS:
        assert data[group].shape == (h, w, 3)
        assert np.isfinite(data[group]).all()
    assert np.any(data["windows"] > 0)
    discrepancies = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin = camera.location
    for x in range(47, w, 43):
        for y in range(43, h, 37):
            target = cam.point((x+.5)*1000/w, (y+.5)*1000/h, 1)
            direction = (Vector(target) - origin).normalized()
            hit, location, _, _, obj, _ = scene.ray_cast(depsgraph, origin, direction)
            if hit and obj.pass_index == ids[y, x] and depth[y, x] > 0:
                expected = cam.project(location)[2]
                discrepancies.append(abs(expected - depth[y, x]) / expected)
    assert len(discrepancies) >= 20, len(discrepancies)
    assert np.median(discrepancies) < .015, np.percentile(discrepancies, [50, 95])
    print(f"Passes {w}×{h}, {len(np.unique(ids))-1} visible IDs, "
          f"{len(discrepancies)} view-axis depth checks (median error {100*np.median(discrepancies):.3f}%)")
    digest = scene["city_layout_sha256"]
    start = perf_counter()
    rebuilt = build(form, scene=scene)
    assert layout_sha256(rebuilt) == digest
    assert scene["city_layout_sha256"] == digest
    print(f"Repeat build {perf_counter()-start:.2f} s | identical scene list")


def proof():
    from city.job import BLENDER

    out = ROOT / "runs/t61/proof"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=str(out / "cache"),
               LD_LIBRARY_PATH=str(Path.home() / ".cache/sr-nosound"))
    started = perf_counter()
    test_camera_roundtrip()
    test_try09_layout()
    test_life_surfaces()
    print(f"Determinism, projection, district and life checks passed in {perf_counter()-started:.2f} s", flush=True)
    blend = out / "try09.blend"
    blender = [str(BLENDER), "-b", "-t", "5", "--factory-startup", "--python-exit-code", "1"]
    subprocess.run([*blender, "-P", "city/build.py", "--", str(FORM), str(blend)], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, "-m", "city.job", "render", str(blend), str(out),
                    "--width", "640", "--samples", "12", "--passes", "--device", "cpu"],
                   cwd=ROOT, env=env, check=True)
    subprocess.run([*blender, str(blend), "-P", str(Path(__file__).resolve()), "--", str(out / "passes.npz")],
                   cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    if "--" in sys.argv:
        inspect_blender(Path(sys.argv[-1]))
    else:
        proof()

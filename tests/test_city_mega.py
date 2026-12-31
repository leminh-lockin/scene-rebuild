"""city/kit/mega.py and links.py, built once in a CPU-only Blender process (nothing is rendered)."""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(os.environ.get("BLENDER", Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender"))

SCRIPT = r"""
import hashlib, json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[sys.argv.index("--") + 1])
import bpy
from city.kit import links, mega


def parts(o):
    return [o, *o.children]


def stats(o):
    digest, verts, faces = hashlib.sha256(), [], 0
    for p in parts(o):
        uv = [round(x, 4) for d in p.data.uv_layers["UVMap"].data for x in d.uv]
        co = [tuple(round(x, 4) for x in v.co) for v in p.data.vertices]
        digest.update(repr((co, uv, [f.material_index for f in p.data.polygons])).encode())
        verts += [v.co for v in p.data.vertices]
        faces += len(p.data.polygons)
    return {"lo": [min(v[i] for v in verts) for i in range(3)], "hi": [max(v[i] for v in verts) for i in range(3)],
            "faces": faces, "hash": digest.hexdigest(), "groups": [p.lightgroup for p in parts(o)],
            "names": [p.name for p in parts(o)]}


out = {"mega": {}, "links": {}}
for kind in mega.LANDMARK:
    r = out["mega"][kind] = {}
    for label, lean, variant, lod in (("base", 0, 0, 1), ("again", 0, 0, 1), ("lean", 14, 1, 1), ("back", -25, 4, 1),
                                      ("near", 0, 3, 0), ("far", 0, 2, 2)):
        r[label] = stats(mega.landmark(kind, 90, 160, 70, "glass", "warm", "#88eeff", lean, variant, 3, lod))
for kind in links.KINDS:
    pts = [(-90, 300, 20), (-20, 260, 24), (40, 330, 22), (110, 300, 20)]
    out["links"][kind] = {label: stats(links.link(kind, pts, 9, "#ffaa44", True, True, 0, 2)) for label in ("base", "again")}
    out["links"][kind]["two_points"] = stats(links.link(kind, [(0, 0, 8), (0, 12, 8)], 3, "#ffaa44", False, False))
path = [(0, 0, 10), (-20, 40, 10), (-30, 90, 10)]
o = links.train(path, (-8, 16, 10), "#ffaa44", 1)
one = links.train([(0, 0, 0), (0, 80, 0)], (0, 20, 0))
out["train"] = {"curve": stats(o), "again": stats(links.train(path, (-8, 16, 10), "#ffaa44", 1)), "straight": stats(one)}
print("JSON " + json.dumps(out))
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not BLENDER.exists():
        pytest.skip("Blender not installed; set $BLENDER")
    script = tmp_path_factory.mktemp("city") / "build.py"
    script.write_text(SCRIPT)
    env = dict(os.environ, LD_LIBRARY_PATH=str(Path.home() / ".cache/sr-nosound"), PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([str(BLENDER), "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1", "-P", str(script),
                          "--", str(ROOT)], capture_output=True, text=True, env=env, timeout=600)
    lines = [x for x in run.stdout.splitlines() if x.startswith("JSON ")]
    assert lines, run.stdout[-3000:] + run.stderr[-3000:]
    return json.loads(lines[0][5:])


def test_every_kind_of_the_form_builds(built):
    form = (ROOT / "docs/FORM.md").read_text()
    listed = form.split("LANDMARK: ")[1].split(".")[0].split(", ")
    assert set(built["mega"]) == set(listed)
    assert set(built["links"]) == {"road", "rail", "footbridge", "arch_bridge", "tube"}


@pytest.mark.parametrize("label", ["base", "lean", "back", "near", "far"])
def test_size_and_origin(built, label):
    for kind, r in built["mega"].items():
        lo, hi = r[label]["lo"], r[label]["hi"]
        for axis, want in enumerate((90, 70, 160)):
            assert hi[axis] - lo[axis] == pytest.approx(want, rel=0.03), (kind, label, axis)
        assert (lo[0] + hi[0]) / 2 == pytest.approx(0, abs=2.7), (kind, label)
        assert (lo[1] + hi[1]) / 2 == pytest.approx(0, abs=2.1), (kind, label)
        assert lo[2] == pytest.approx(0, abs=0.01), (kind, label)


def test_same_arguments_same_mesh(built):
    for group in ("mega", "links"):
        for kind, r in built[group].items():
            assert r["base"]["hash"] == r["again"]["hash"], kind


def test_face_budget(built):
    for kind, r in built["mega"].items():
        assert r["base"]["faces"] < 40_000, kind
        assert r["far"]["faces"] < 300, (kind, r["far"]["faces"])


def test_light_groups(built):
    for kind, r in built["mega"].items():
        assert r["base"]["groups"] == ["windows", "accent"], kind
        assert r["base"]["names"][1].split(".")[0].endswith("_accent"), kind
    for kind, r in built["links"].items():
        assert r["base"]["groups"] == ["street"], kind


def test_train_has_its_true_size(built):
    one = built["train"]["straight"]
    size = [b - a for a, b in zip(one["lo"], one["hi"])]
    assert size[0] == pytest.approx(3.0, abs=0.2)
    assert size[1] == pytest.approx(2 * 25 + 0.7, abs=1.0)
    assert one["hi"][2] == pytest.approx(3.8, abs=0.35)
    assert one["lo"][1] == pytest.approx(20, abs=1.0)
    assert built["train"]["curve"]["hash"] == built["train"]["again"]["hash"]
    assert built["train"]["curve"]["groups"] == ["street"]

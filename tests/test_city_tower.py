"""city/kit/tower.py and mats.py, checked inside one Blender process."""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(os.environ.get("BLENDER", Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender"))

PROBE = """
import json, sys
sys.path.insert(0, ROOT)
import bpy
from city.kit import mats, tower

def digest(ob):
    me = ob.data
    return repr(([tuple(round(c, 4) for c in v.co) for v in me.vertices],
                 [(tuple(p.vertices), me.materials[p.material_index].name) for p in me.polygons],
                 [tuple(round(c, 3) for c in d.uv) for d in me.uv_layers.active.data]))

def stats(ob, size):
    me = ob.data
    lo = [min(v.co[i] for v in me.vertices) for i in range(3)]
    hi = [max(v.co[i] for v in me.vertices) for i in range(3)]
    want_lo, want_hi = (-size[0] / 2, -size[1] / 2, 0), (size[0] / 2, size[1] / 2, size[2])
    error = max(max(abs(lo[i] - want_lo[i]), abs(hi[i] - want_hi[i])) / size[i] for i in range(3))
    uv = me.uv_layers.active.data
    wrong_v = 0.0
    for p in me.polygons:
        if me.materials[p.material_index].name.startswith("facade"):
            for i in p.loop_indices:
                wrong_v = max(wrong_v, abs(uv[i].uv.y - me.vertices[me.loops[i].vertex_index].co.z))
    return {"faces": len(me.polygons), "error": error, "uv": len(uv), "loops": len(me.loops),
            "v_error": wrong_v, "group": ob.lightgroup}

sizes = [(8, 22.0, 18.0), (34, 28.0, 24.0), (90, 46.0, 40.0)]
out = {"towers": {}, "differ": [], "same": []}
for family in tower.FAMILIES:
    for floors, w, d in ([(2, 18.0, 12.0)] if family == "old_roof" else sizes):
        for lod in (0, 1, 2):
            ob = tower.tower(family, floors, w, d, seed=3, lod=lod)
            key = f"{family} {floors} {lod}"
            out["towers"][key] = stats(ob, (w, d, floors * mats.FLOOR))
    a = digest(tower.tower(family, 20, seed=7))
    out["same"].append(a == digest(tower.tower(family, 20, seed=7)))
    out["differ"].append(a != digest(tower.tower(family, 20, seed=8, lit=0.9)))
for body in mats.BODY:
    for crown in tower.CROWNS:
        ob = tower.tower("slab", 24, 26, 22, body=body, crown=crown)
        out["towers"][f"slab-{body}-{crown} 24 1"] = stats(ob, (26, 22, 24 * mats.FLOOR))

made = [mats.facade(b, w, 0.4) for b in mats.BODY for w in mats.WINDOW]
made += [mats.body("white"), mats.neon("#12abef"), mats.lamp("cool"), mats.glass(), mats.water(),
         mats.ground("street"), mats.ground("park"), mats.ground("mixed"), mats.leaf(), mats.skin()]
out["cached"] = mats.facade("dark", "warm", 0.4) == mats.facade("dark", "warm", 0.4)
out["emit"] = []
for m in bpy.data.materials:
    nodes = [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeEmission"]
    if nodes:
        out["emit"].append([m.name, len(nodes), nodes[0].name, nodes[0].inputs["Strength"].default_value])
    for link in m.node_tree.links:
        assert link.is_valid, m.name
print("RESULT " + json.dumps(out))
"""


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    if not BLENDER.exists():
        pytest.skip(f"no Blender at {BLENDER}")
    script = tmp_path_factory.mktemp("tower") / "probe.py"
    script.write_text(f"ROOT = {str(ROOT)!r}\n{PROBE}")
    env = dict(os.environ, LD_LIBRARY_PATH=str(Path.home() / ".cache/sr-nosound"))
    run = subprocess.run([str(BLENDER), "-b", "--factory-startup", "-t", "5",
                          "--python-exit-code", "1", "-P", str(script)],
                         capture_output=True, text=True, env=env, timeout=600)
    lines = [x for x in run.stdout.splitlines() if x.startswith("RESULT ")]
    assert run.returncode == 0 and lines, run.stdout[-3000:] + run.stderr[-3000:]
    return json.loads(lines[0][7:])


def test_same_arguments_same_mesh(result):
    assert all(result["same"]) and all(result["differ"])


def test_size_within_two_percent(result):
    assert {k: v["error"] for k, v in result["towers"].items() if v["error"] > 0.02} == {}


def test_face_budgets(result):
    limit = {"0": 80000, "1": 4000, "2": 299}
    over = {k: v["faces"] for k, v in result["towers"].items() if v["faces"] > limit[k.split()[-1]]}
    assert over == {}


def test_uv_in_metres_and_light_group(result):
    for key, v in result["towers"].items():
        assert v["uv"] == v["loops"] > 0, key
        assert v["v_error"] < 1e-3, key
        assert v["group"] == "windows", key


def test_materials_cached_with_one_emit_node(result):
    assert result["cached"] and result["emit"]
    assert all(n == 1 and name == "EMIT" and strength == 1.0
               for _, n, name, strength in result["emit"])

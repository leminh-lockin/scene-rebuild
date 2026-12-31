"""Black-box CLI tests for `python -m scenerebuild`.

Every test drives the installed command through a subprocess and inspects only its exit
code, stdout, stderr and the files it produces. Nothing here imports the CLI internals.

A single native .blend is built once (module scope) from the synthetic analytic room shared
with test_pipeline / test_blender, using the real export path (pipeline.build + export.blend).
All edit / relight / inspect / export commands run against that file. The `image` command is
never run to completion because it needs the GPU; only its pre-GPU error paths are exercised,
and those are verified (by reading cli.cmd_image) to raise before perception touches the GPU.

CPU only, no network. Each headless Blender launch is well under a second plus a few seconds of
mesh work, so the whole module finishes in a fraction of the 90 s budget.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import pytest

from scenerebuild.export import blend as B
from scenerebuild.pipeline import build

from test_pipeline import room          # shared synthetic analytic room


PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- helpers

def _blender_or_skip():
    try:
        return B.blender_path()
    except FileNotFoundError as e:
        pytest.skip(f"Blender not available: {e}. Set $BLENDER to run the CLI tests.")


def cli(*args, timeout=120):
    """Run `python -m scenerebuild ...` and return (returncode, stdout, stderr)."""
    r = subprocess.run([PY, "-m", "scenerebuild", *map(str, args)],
                       cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def inspect_nodes(blend_path):
    """Return {id: node-dict} from `inspect --json` so tests can read locations/sizes/support."""
    code, out, err = cli("inspect", blend_path, "--json")
    assert code == 0, f"inspect failed ({code}):\n{out}\n{err}"
    data = json.loads(out)
    return {n["id"]: n for n in data["nodes"]}, data


def count_suns(blender, blend_path):
    """Count SUN lights in a .blend via a throwaway headless Blender launch."""
    expr = ("import bpy;print('SUNS', sum(1 for o in bpy.context.scene.objects "
            "if o.type=='LIGHT' and o.data.type=='SUN'))")
    r = subprocess.run([blender, "-b", str(blend_path), "--python-expr", expr],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"sun-count launch failed:\n{r.stdout[-1500:]}\n{r.stderr[-800:]}"
    line = next(l for l in r.stdout.splitlines() if l.startswith("SUNS "))
    return int(line.split()[1])


def blender_triangle_count(blender, blend_path):
    """Total triangles across every mesh object, counted inside Blender."""
    expr = (
        "import bpy\n"
        "tot=0\n"
        "for o in bpy.context.scene.objects:\n"
        "    if o.type=='MESH':\n"
        "        m=o.data; m.calc_loop_triangles(); tot+=len(m.loop_triangles)\n"
        "print('TRIS', tot)\n"
    )
    r = subprocess.run([blender, "-b", str(blend_path), "--python-expr", expr],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"triangle-count launch failed:\n{r.stdout[-1500:]}\n{r.stderr[-800:]}"
    line = next(l for l in r.stdout.splitlines() if l.startswith("TRIS "))
    return int(line.split()[1])


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def base_blend():
    """Build the synthetic room to a native .blend once; reused read-only by every test."""
    blender = _blender_or_skip()
    perc, truth = room()
    run_dir = tempfile.mkdtemp(prefix="sr_cli_run_")
    build(perc, run_dir, name="qa", inpaint_backend="telea", completion="mirror")
    blend_path = os.path.join(run_dir, "scene.blend")
    B.build(run_dir, blend_path)
    assert os.path.exists(blend_path), "export.blend.build produced no .blend file"
    return dict(blender=blender, blend=blend_path, truth=truth)


@pytest.fixture
def workdir():
    return tempfile.mkdtemp(prefix="sr_cli_out_")


# --------------------------------------------------------------------------- image error paths
# These exit before the GPU: cli.cmd_image checks is_file / suffix / exists first, and the
# unreadable-image case fails inside run.load_image, which raises before the perception
# subprocess is launched. The `image` command is never run to completion.

def test_image_missing_file(workdir):
    code, out, err = cli("image", os.path.join(workdir, "nope.png"), "-o", os.path.join(workdir, "o.blend"))
    assert code == 1
    assert err.strip() == f"error: no such image: {os.path.join(workdir, 'nope.png')}"


def test_image_unreadable(workdir):
    bad = os.path.join(workdir, "bad.png")
    with open(bad, "w") as f:
        f.write("this is not a PNG")
    code, out, err = cli("image", bad, "-o", os.path.join(workdir, "o.blend"))
    assert code == 1
    assert err.strip() == f"error: cannot decode image: {bad}"


def test_image_wrong_output_suffix(workdir):
    img = os.path.join(workdir, "real.png")
    with open(img, "w") as f:
        f.write("x")                     # only needs to exist; suffix is checked before decoding
    code, out, err = cli("image", img, "-o", os.path.join(workdir, "o.gltf"))
    assert code == 1
    assert err.strip() == "error: output must end in .blend"


def test_image_existing_output_without_force(workdir):
    img = os.path.join(workdir, "real.png")
    existing = os.path.join(workdir, "exists.blend")
    for p in (img, existing):
        with open(p, "w") as f:
            f.write("x")
    code, out, err = cli("image", img, "-o", existing)
    assert code == 1
    assert err.strip() == f"error: {os.path.realpath(existing)} exists; use --force to replace it"


# --------------------------------------------------------------------------- edit error paths

def test_edit_missing_blend(workdir):
    missing = os.path.join(workdir, "nope.blend")
    code, out, err = cli("edit", missing, "--object", "object_001", "--move", "1", "0", "0",
                         "-o", os.path.join(workdir, "o.blend"))
    assert code == 1
    assert err.strip() == f"error: no such file: {missing}"


def test_edit_unknown_object(base_blend, workdir):
    code, out, err = cli("edit", base_blend["blend"], "--object", "ghost", "--move", "1", "0", "0",
                         "-o", os.path.join(workdir, "o.blend"))
    assert code == 1
    # one-line message, surfaced from blender/edit_scene.py's EDIT_ERROR
    lines = [l for l in err.splitlines() if l.strip()]
    assert lines[-1].startswith("error: no object 'ghost'.")
    assert "Available:" in lines[-1]


def test_edit_no_action_given(base_blend, workdir):
    code, out, err = cli("edit", base_blend["blend"], "--object", "object_001",
                         "-o", os.path.join(workdir, "o.blend"))
    assert code == 1
    assert err.strip() == "error: nothing to do: give --move, --rotate, --scale, --color or --delete"


def test_edit_refuses_to_overwrite_input(base_blend):
    code, out, err = cli("edit", base_blend["blend"], "--object", "object_001", "--move", "1", "0", "0",
                         "-o", base_blend["blend"])
    assert code == 1
    assert err.strip() == "error: refusing to overwrite the input file"


# --------------------------------------------------------------------------- edit: move

def test_edit_move_shifts_only_target_with_its_parts(base_blend, workdir):
    """--move changes only the named object's location by exactly the move vector, and its
    inferred child parts move rigidly with it (the node's bounding-box size is preserved).
    Other objects stay put.
    """
    before, _ = inspect_nodes(base_blend["blend"])
    out = os.path.join(workdir, "moved.blend")
    dx, dy, dz = 1.0, -0.5, 0.25
    code, so, se = cli("edit", base_blend["blend"], "--object", "object_001",
                       "--move", str(dx), str(dy), str(dz), "-o", out)
    assert code == 0, se
    assert os.path.exists(out)
    after, _ = inspect_nodes(out)

    exp = [round(before["object_001"]["location"][i] + d, 3) for i, d in enumerate((dx, dy, dz))]
    assert after["object_001"]["location"] == pytest.approx(exp, abs=1e-3)

    # the whole node (observed + inferred parts) translated rigidly: size is unchanged.
    assert after["object_001"]["size"] == pytest.approx(before["object_001"]["size"], abs=1e-3), \
        "inferred child parts did not move with the object (bounding box changed)"
    # the inferred part is still present and still counted
    assert "inferred" in after["object_001"]["triangles"]
    assert after["object_001"]["triangles"] == before["object_001"]["triangles"]

    # everything else is untouched
    for other in ("ground_01", "wall_01", "object_002"):
        assert after[other]["location"] == pytest.approx(before[other]["location"], abs=1e-3), other
        assert after[other]["size"] == pytest.approx(before[other]["size"], abs=1e-3), other


# --------------------------------------------------------------------------- edit: delete

def test_edit_delete_keeps_others_including_supported(base_blend, workdir):
    """Deleting the ground removes it and leaves the other nodes exactly where they were,
    including object_001, which the ground supported.
    """
    before, _ = inspect_nodes(base_blend["blend"])
    assert before["object_001"]["support"] == "ground_01", "fixture: object_001 rests on the ground"

    out = os.path.join(workdir, "deleted.blend")
    code, so, se = cli("edit", base_blend["blend"], "--object", "ground_01", "--delete", "-o", out)
    assert code == 0, se
    after, _ = inspect_nodes(out)

    assert "ground_01" not in after, "the deleted node must be gone"
    for other in ("wall_01", "object_001", "object_002"):
        assert other in after, f"{other} must survive deleting the ground"
        assert after[other]["location"] == pytest.approx(before[other]["location"], abs=1e-3), other
        assert after[other]["size"] == pytest.approx(before[other]["size"], abs=1e-3), other


# --------------------------------------------------------------------------- edit: rotate / scale / color

def test_edit_rotate_changes_only_target(base_blend, workdir):
    before, _ = inspect_nodes(base_blend["blend"])
    out = os.path.join(workdir, "rot.blend")
    code, so, se = cli("edit", base_blend["blend"], "--object", "object_001", "--rotate", "90", "-o", out)
    assert code == 0, se
    after, _ = inspect_nodes(out)

    # a 90 degree yaw keeps the location but swaps the in-plane footprint (x <-> y extents).
    assert after["object_001"]["location"] == pytest.approx(before["object_001"]["location"], abs=1e-3)
    bx, by, bz = before["object_001"]["size"]
    ax, ay, az = after["object_001"]["size"]
    assert az == pytest.approx(bz, abs=1e-2), "height must be unchanged by a yaw"
    assert ax == pytest.approx(by, abs=1e-2) and ay == pytest.approx(bx, abs=1e-2), \
        "a 90 degree yaw must swap the x and y extents"
    for other in ("ground_01", "wall_01", "object_002"):
        assert after[other]["location"] == pytest.approx(before[other]["location"], abs=1e-3), other


def test_edit_scale_changes_only_target(base_blend, workdir):
    before, _ = inspect_nodes(base_blend["blend"])
    out = os.path.join(workdir, "scl.blend")
    factor = 2.0
    code, so, se = cli("edit", base_blend["blend"], "--object", "object_001", "--scale", str(factor), "-o", out)
    assert code == 0, se
    after, _ = inspect_nodes(out)

    for i in range(3):
        assert after["object_001"]["size"][i] == pytest.approx(before["object_001"]["size"][i] * factor, rel=0.02), i
    for other in ("ground_01", "wall_01", "object_002"):
        assert after[other]["size"] == pytest.approx(before[other]["size"], abs=1e-3), other
        assert after[other]["location"] == pytest.approx(before[other]["location"], abs=1e-3), other


def test_edit_color_succeeds_and_preserves_geometry(base_blend, workdir):
    """--color recolours only the target; it changes no geometry, so locations, sizes and
    triangle counts are all preserved.
    """
    before, _ = inspect_nodes(base_blend["blend"])
    out = os.path.join(workdir, "col.blend")
    code, so, se = cli("edit", base_blend["blend"], "--object", "object_001",
                       "--color", "0.2", "0.4", "0.9", "-o", out)
    assert code == 0, se
    assert os.path.exists(out)
    after, _ = inspect_nodes(out)
    for nid in before:
        assert after[nid]["location"] == pytest.approx(before[nid]["location"], abs=1e-3), nid
        assert after[nid]["size"] == pytest.approx(before[nid]["size"], abs=1e-3), nid
        assert after[nid]["triangles"] == before[nid]["triangles"], nid


# --------------------------------------------------------------------------- relight

def test_relight_adds_exactly_one_sun_when_run_twice(base_blend, workdir):
    """Each relight produces exactly one sun (the previous EstimatedSun is replaced, not
    accumulated) and leaves every object where it was.
    """
    before, _ = inspect_nodes(base_blend["blend"])
    r1 = os.path.join(workdir, "r1.blend")
    r2 = os.path.join(workdir, "r2.blend")

    code, so, se = cli("relight", base_blend["blend"], "-o", r1)
    assert code == 0, se
    code, so, se = cli("relight", r1, "-o", r2)      # relight an already-relit file
    assert code == 0, se

    assert count_suns(base_blend["blender"], r1) == 1, "first relight must add exactly one sun"
    assert count_suns(base_blend["blender"], r2) == 1, "relighting twice must still leave one sun"

    for out in (r1, r2):
        after, _ = inspect_nodes(out)
        for nid in before:
            assert after[nid]["location"] == pytest.approx(before[nid]["location"], abs=1e-3), (out, nid)


# --------------------------------------------------------------------------- inspect

def test_inspect_json_is_valid_json(base_blend):
    code, out, err = cli("inspect", base_blend["blend"], "--json")
    assert code == 0, err
    data = json.loads(out)               # raises if not valid JSON
    assert "nodes" in data and isinstance(data["nodes"], list) and data["nodes"]
    ids = {n["id"] for n in data["nodes"]}
    assert {"ground_01", "wall_01", "object_001", "object_002"} <= ids
    for n in data["nodes"]:
        assert set(n) >= {"id", "kind", "support", "location", "size", "triangles"}


# --------------------------------------------------------------------------- export

def test_export_wrong_suffix(base_blend, workdir):
    code, out, err = cli("export", base_blend["blend"], "-o", os.path.join(workdir, "out.gltf"))
    assert code == 1
    assert err.strip() == "error: only .glb export is implemented"


def test_export_glb_matches_triangle_count(base_blend, workdir):
    """export writes a GLB that trimesh can load, with the same total triangle count as the
    source .blend meshes.
    """
    import trimesh

    glb = os.path.join(workdir, "scene.glb")
    code, out, err = cli("export", base_blend["blend"], "-o", glb)
    assert code == 0, err
    assert os.path.exists(glb) and os.path.getsize(glb) > 0

    loaded = trimesh.load(glb)
    if isinstance(loaded, trimesh.Scene):
        glb_tris = sum(len(g.faces) for g in loaded.geometry.values())
    else:
        glb_tris = len(loaded.faces)

    blend_tris = blender_triangle_count(base_blend["blender"], base_blend["blend"])
    assert glb_tris == blend_tris, f"GLB has {glb_tris} triangles, .blend has {blend_tris}"

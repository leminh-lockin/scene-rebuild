"""CPU-only QA for the Blender export (scenerebuild.export.blend + blender/*.py).

The synthetic room from test_pipeline is exported to a native .blend, then reopened in a
*fresh* Blender process to check that it survived the round trip:

  * object names, kinds and custom properties,
  * textures are packed into the file (no external dependency),
  * the camera reproduces the source intrinsics (a known world point projects to the pixel
    the synthetic model predicts),
  * a CPU-only geometry pass (render=False, geometry=True -> no GPU) ray-casts the scene and
    the recovered depth matches the analytic depth.

GPU is never requested: render=False avoids blender/render_views.py's gpu() path, and the
whole thing is skipped with a clear reason when Blender is not installed.

export.blend.views(render=True) would request the GPU; this module only ever calls it with
render=False and geometry=True.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

import numpy as np
import pytest

from scenerebuild.export import blend as B
from scenerebuild.geometry.camera import invert_rigid, project, transform
from scenerebuild.pipeline import build

from test_pipeline import room          # shared synthetic analytic room


# --------------------------------------------------------------------------- skip if no Blender

def _blender_or_skip():
    try:
        return B.blender_path()
    except FileNotFoundError as e:
        pytest.skip(f"Blender not available: {e}. Set $BLENDER to run the export tests.")


_INSPECT = r"""
import bpy, json
sc = bpy.context.scene
meshes = [o for o in sc.objects if o.type == "MESH"]
objs = {o.name: {"kind": o.get("kind"), "provenance": o.get("provenance"),
                 "node_id": o.get("node_id"), "support": o.get("support"),
                 "label": o.get("label"), "confidence": o.get("confidence")}
        for o in meshes}
cam = sc.camera
info = {
    "objects": objs,
    "mesh_count": len(meshes),
    "packed_images": sum(i.packed_file is not None for i in bpy.data.images),
    "total_images": len([i for i in bpy.data.images if i.type == "IMAGE"]),
    "resolution": [sc.render.resolution_x, sc.render.resolution_y],
    "version": sc.get("scenerebuild_version"),
    "camera_name": cam.name,
    "lens": cam.data.lens,
    "sensor_width": cam.data.sensor_width,
    "shift_x": cam.data.shift_x,
    "shift_y": cam.data.shift_y,
    "collections": sorted(c.name for c in bpy.data.collections),
}
print("INSPECT_JSON " + json.dumps(info))
"""


@pytest.fixture(scope="module")
def exported():
    """Build the scene, export a .blend, reopen it for a geometry pass and an inspection dump.

    Three short headless Blender launches total; each is only a few seconds on CPU.
    """
    blender = _blender_or_skip()
    perc, truth = room()
    run_dir = tempfile.mkdtemp(prefix="sr_run_")
    scene = build(perc, run_dir, name="qa", inpaint_backend="telea", completion="mirror")
    blend_path = os.path.join(run_dir, "scene.blend")

    B.build(run_dir, blend_path)
    assert os.path.exists(blend_path), "export.blend.build produced no .blend file"

    # geometry-only pass in a fresh process: render=False keeps it strictly CPU (no GPU request)
    views_dir = tempfile.mkdtemp(prefix="sr_views_")
    ret = B.views(blend_path, views_dir, [{"name": "source", "translate": [0, 0, 0]}],
                  geometry=True, render=False)
    assert ret is None, "views(render=False) must not produce a render report"
    geo = dict(np.load(os.path.join(views_dir, "source.npz")))

    # inspection dump from a third fresh process
    script = os.path.join(tempfile.mkdtemp(), "inspect.py")
    with open(script, "w") as f:
        f.write(_INSPECT)
    proc = subprocess.run([blender, "-b", blend_path, "--python-exit-code", "1", "-P", script],
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"inspection launch failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-800:]}"
    line = next(l for l in proc.stdout.splitlines() if l.startswith("INSPECT_JSON "))
    info = json.loads(line[len("INSPECT_JSON "):])

    return dict(scene=scene, truth=truth, run_dir=run_dir, blend=blend_path, geo=geo, info=info)


# --------------------------------------------------------------------------- object names

def test_blend_has_expected_node_names(exported):
    info = exported["info"]
    scene = exported["scene"]
    names = set(info["objects"])
    # every scene node id becomes a mesh object of that name
    for n in scene.nodes:
        assert n.id in names, f"node {n.id} missing from the .blend"
    # objects and structure are present
    kinds = {v["kind"] for v in info["objects"].values() if v["kind"]}
    assert "object" in kinds and "ground" in kinds and "wall" in kinds
    assert sum(v["kind"] == "object" for v in info["objects"].values()) == 2


def test_blend_has_collections(exported):
    cols = set(exported["info"]["collections"])
    assert {"Structure", "Objects", "Background"} <= cols


# --------------------------------------------------------------------------- custom properties

def test_object_custom_properties(exported):
    objs = exported["info"]["objects"]
    scene = exported["scene"]
    # the main part of every node carries kind / label / node_id; parts carry provenance
    for n in scene.nodes:
        o = objs[n.id]
        assert o["node_id"] == n.id
        assert o["kind"] == n.kind
        assert o["label"] == n.name
        assert o["provenance"] == n.parts[0].provenance == "observed"
    # at least one object is explicitly supported by the ground, and that id is a real object
    supports = [v["support"] for v in objs.values() if v.get("support")]
    assert any(s in objs for s in supports), "support property must reference an existing object"
    assert exported["info"]["version"] == scene.version


def test_inferred_parts_are_tagged(exported):
    objs = exported["info"]["objects"]
    inferred = [k for k, v in objs.items() if v["provenance"] == "inferred"]
    assert inferred, "mirror completion must create inferred back parts in the .blend"
    assert all("__inferred_" in k for k in inferred)


# --------------------------------------------------------------------------- packed textures

def test_textures_are_packed(exported):
    info = exported["info"]
    assert info["total_images"] >= 1, "the baked source/background textures should be present"
    assert info["packed_images"] == info["total_images"], \
        "all images must be packed into the .blend (no external file dependency)"


# --------------------------------------------------------------------------- camera projection

def test_camera_resolution_matches_source(exported):
    info = exported["info"]
    truth = exported["truth"]
    assert info["resolution"] == [truth["w"], truth["h"]]


def test_camera_projects_known_point_to_expected_pixel(exported):
    """A known world point projects, through the stored K and the camera pose the geometry pass
    reported, to the pixel the synthetic model predicts (and that pixel is on the box)."""
    truth = exported["truth"]
    scene = exported["scene"]
    K = np.array(scene.camera.K)
    cam_to_world = np.array(exported["geo"]["cam_to_world"])

    box = truth["objects"]["box"]
    # a point on the visible top-front edge of the box, safely inside its silhouette
    p_world = np.array([(box["min_world"][0] + box["max_world"][0]) / 2,
                        box["min_world"][1],              # nearest face
                        box["max_world"][2] - 0.02])      # just below the top
    uv, z = project(transform(invert_rigid(cam_to_world), p_world[None]), K)
    u, v = uv[0]
    assert z[0] > 0, "the point must be in front of the camera"
    assert 0 <= u < truth["w"] and 0 <= v < truth["h"], "projection must land inside the image"
    # the pixel must belong to the box mask in the synthetic ground truth
    box_mask = truth["masks"][truth["obj_names"].index("box")]
    assert box_mask[int(np.floor(v)), int(np.floor(u))], \
        "the known box point does not project onto the box silhouette"


# --------------------------------------------------------------------------- raycast depth vs synthetic

def test_raycast_depth_matches_synthetic(exported):
    """The CPU geometry pass ray-casts the exported scene; its depth must match the analytic
    depth of the synthetic room almost everywhere (only silhouette edges may disagree)."""
    truth = exported["truth"]
    geo = exported["geo"]
    rc = geo["depth"]                       # (H/step, W/step)
    step = truth["h"] // rc.shape[0]
    gt = truth["depth"][::step, ::step][:rc.shape[0], :rc.shape[1]]
    valid = truth["valid"][::step, ::step][:rc.shape[0], :rc.shape[1]]

    both = valid & np.isfinite(rc) & (gt > 0) & (rc > 0)
    assert both.mean() > 0.9, "the raycast must return geometry for most observed pixels"
    rel = np.abs(rc[both] - gt[both]) / gt[both]
    # the bulk must agree tightly; a few silhouette-boundary pixels are allowed to differ
    assert np.median(rel) < 0.02, f"median relative depth error too large: {np.median(rel):.4f}"
    assert np.percentile(rel, 90) < 0.05, f"p90 relative depth error too large: {np.percentile(rel, 90):.4f}"
    assert np.mean(rel < 0.05) > 0.95, "more than 5% of pixels disagree with the synthetic depth"


def test_raycast_identifies_objects(exported):
    """The geometry pass labels object pixels, and the ball and box both occupy a sensible
    share of the frame (neither vanished nor swallowed the scene)."""
    geo = exported["geo"]
    names = list(geo["names"])
    ids = geo["ids"]
    object_ids = [i for i, n in enumerate(names) if n.startswith("object_")]
    assert len(object_ids) == 2, f"expected two object labels, got {names}"
    for oid in object_ids:
        frac = (ids == oid).mean()
        assert 0.002 < frac < 0.3, f"object label {names[oid]} covers an implausible {frac:.3f} of the frame"

"""CPU-only QA for scenerebuild.pipeline.build and scenerebuild.perception.run.load_image.

Everything is driven by a synthetic, analytic "room": a floor plane, a back wall, one
solid box and one ball, all ray-traced so the depth, masks and intrinsics are exact. No
GPU, no network: build() is called with inpaint_backend="telea" and completion in
{"none", "mirror"} so the LaMa and TripoSR subprocesses are never touched.

The scene is also the shared fixture for test_blender.py, which imports room() from here.

Coordinate conventions (see scenerebuild/geometry/camera.py):
  image  u right, v down, pixel centre of top-left is (0.5, 0.5)
  camera OpenCV: +x right, +y down, +z forward; depth is the z coordinate
  world  right-handed, +Z up; cam_to_world maps camera -> world
"""
from __future__ import annotations

import os
import tempfile

import cv2
import numpy as np
import pytest

from scenerebuild.geometry.camera import (
    intrinsics,
    invert_rigid,
    project,
    rays,
    transform,
    world_from_ground,
)
from scenerebuild.geometry.mesh import Mesh
from scenerebuild.perception.run import load_image
from scenerebuild.pipeline import build
from scenerebuild.scene.layout import analyse


# --------------------------------------------------------------------------- scene geometry
#
# All ray-surface intersections return the camera-frame z coordinate (depth), using the fact
# that rays(K, w, h) has z == 1, so a point t * ray has z == t.


def _plane_depth(ray, normal, offset):
    """Depth where each z=1 ray meets the plane normal.x + offset = 0 (inf if it never does)."""
    den = ray @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        z = -offset / den
    return np.where((den < -1e-6) & (z > 0), z, np.inf)


def _sphere_depth(ray, centre, radius):
    """Nearest hit of a sphere. Rays are not unit (z==1) so the quadratic uses a = |ray|^2."""
    a = (ray * ray).sum(-1)
    b = ray @ centre
    c = centre @ centre - radius * radius
    disc = b * b - a * c
    t = np.where(disc >= 0, (b - np.sqrt(np.maximum(disc, 0.0))) / a, np.inf)
    return np.where((disc >= 0) & (t > 0), t, np.inf)


def _box_depth(ray, cam_to_world, cmin, cmax):
    """Nearest hit of a world-axis-aligned box, by the slab method in world space.

    The parametric t along a ray equals the camera-frame depth because the ray has z == 1.
    """
    o = cam_to_world[:3, 3]                       # camera centre in world
    d = ray @ cam_to_world[:3, :3].T              # ray directions in world
    tmin = np.full(d.shape[:2], -np.inf)
    tmax = np.full(d.shape[:2], np.inf)
    hit = np.ones(d.shape[:2], bool)
    for k in range(3):
        dk = d[..., k]
        par = np.abs(dk) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (cmin[k] - o[k]) / dk
            t2 = (cmax[k] - o[k]) / dk
        tlo, thi = np.minimum(t1, t2), np.maximum(t1, t2)
        tmin = np.maximum(tmin, np.where(par, -np.inf, tlo))
        tmax = np.minimum(tmax, np.where(par, np.inf, thi))
        hit &= ~(par & ((o[k] < cmin[k]) | (o[k] > cmax[k])))
    hit &= tmax >= np.maximum(tmin, 0.0)
    return np.where(hit & (tmin > 0), tmin, np.inf)


def room(w=200, h=150, f=240.0, pitch_deg=10.0, cam_height=1.5,
         wall_dist=8.0, with_ground=True, with_wall=True, with_objects=True, sky_top=0):
    """Build a synthetic perception dict with the same keys as perception.run.load().

    Returns (perc, truth) where perc has rgb/depth/valid/K/scores/info/masks and truth carries
    the exact camera pose, per-surface ids and the analytic object extents for later checks.

    with_ground/with_wall/with_objects toggle the parts; sky_top>0 marks that many top image
    rows as sky (no geometry), to exercise the sky path.
    """
    K = intrinsics(f, f, (w - 1) / 2.0, (h - 1) / 2.0)
    ray = rays(K, w, h)

    pitch = np.radians(pitch_deg)
    ng = np.array([0.0, -np.cos(pitch), -np.sin(pitch)])
    ng = ng / np.linalg.norm(ng)
    # Camera pose derived from the same ground the pipeline will fit: world +Z is the ground normal.
    cam_to_world = world_from_ground(ng, cam_height)

    layers = []           # (name, depth array)
    if with_ground:
        layers.append(("ground", _plane_depth(ray, ng, cam_height)))
    if with_wall:
        layers.append(("wall", _plane_depth(ray, np.array([0.0, 0.0, -1.0]), wall_dist)))
    obj_truth = {}
    if with_objects:
        # ball resting on the floor (tangent to z=0), left of centre
        ball_r = 0.33
        ball_c_world = np.array([-0.60, 3.0, ball_r])
        ball_c_cam = transform(invert_rigid(cam_to_world), ball_c_world[None])[0]
        layers.append(("ball", _sphere_depth(ray, ball_c_cam, ball_r)))
        obj_truth["ball"] = dict(centre_world=ball_c_world, radius=ball_r)
        # tall box resting on the floor, right of centre
        box_min = np.array([0.20, 3.6, 0.0])
        box_max = np.array([0.75, 4.2, 1.20])
        layers.append(("box", _box_depth(ray, cam_to_world, box_min, box_max)))
        obj_truth["box"] = dict(min_world=box_min, max_world=box_max)

    names = [n for n, _ in layers]
    stack = np.stack([d for _, d in layers], 0)
    which = np.argmin(stack, 0)
    depth = np.min(stack, 0)
    valid = np.isfinite(depth)
    if sky_top:
        valid[:sky_top] = False
    depth = np.where(valid, depth, 0.0).astype(np.float64)

    rgb = np.zeros((h, w, 3), np.uint8)
    palette = {"ground": (120, 110, 100), "wall": (70, 90, 130),
               "ball": (210, 60, 60), "box": (60, 200, 70)}
    for i, nm in enumerate(names):
        rgb[(which == i) & valid] = palette[nm]
    if sky_top:
        rgb[:sky_top] = (135, 180, 235)

    masks, obj_names = [], []
    for i, nm in enumerate(names):
        if nm in ("ball", "box"):
            masks.append((which == i) & valid)
            obj_names.append(nm)
    masks = np.array(masks) if masks else np.zeros((0, h, w), bool)
    scores = np.full(len(masks), 0.95, np.float32)

    perc = dict(rgb=rgb, depth=depth, valid=valid, K=K, scores=scores,
                info={"synthetic": True, "image_size": [w, h]}, masks=masks)
    truth = dict(cam_to_world=cam_to_world, K=K, w=w, h=h, names=names, which=which,
                 valid=valid, depth=depth, masks=masks, obj_names=obj_names, objects=obj_truth)
    return perc, truth


def _build(perc, tmp_path, completion="mirror", backend="telea", name="scene"):
    out = str(tmp_path)
    return build(perc, out, name=name, inpaint_backend=backend, completion=completion), out


# --------------------------------------------------------------------------- up-axis recovery

def test_up_axis_is_world_z_aligned_with_ground_normal(tmp_path):
    perc, truth = room()
    scene, _ = _build(perc, tmp_path, completion="none")
    assert scene.up_axis == "Z"
    # world +Z (row 2 of cam_to_world rotation) must equal the fitted ground normal direction.
    lay = analyse(perc)
    world_up_in_cam = lay.cam_to_world[2, :3]      # third world axis expressed in camera frame
    ground_n = lay.planes[0].normal
    # ground plane[0] is the ground; its normal points to the camera side, world +Z == that normal
    cos = abs(world_up_in_cam @ ground_n) / (np.linalg.norm(world_up_in_cam) * np.linalg.norm(ground_n))
    assert cos > 0.999, f"world up not aligned with ground normal (cos={cos:.4f})"
    # and the camera sits at +Z = cam_height above the ground plane (z=0 in world)
    assert lay.cam_to_world[2, 3] == pytest.approx(1.5, abs=1e-3)


# --------------------------------------------------------------------------- object count

def test_object_count_is_two(tmp_path):
    perc, truth = room()
    lay = analyse(perc)
    assert lay.has_ground is True
    assert [p.kind for p in lay.planes] == ["ground", "wall"]
    assert len(lay.objects) == 2, "the box and the ball must be recovered as two objects"
    scene, _ = _build(perc, tmp_path, completion="none")
    kinds = [n.kind for n in scene.nodes]
    assert kinds.count("object") == 2
    assert "ground" in kinds and "wall" in kinds


# --------------------------------------------------------------------------- provenance labels

def test_provenance_labels_match_completion(tmp_path):
    # completion="none": object nodes carry only observed geometry
    scene_none, _ = _build(room()[0], tmp_path / "none", completion="none")
    for n in scene_none.nodes:
        if n.kind == "object":
            assert [p.provenance for p in n.parts] == ["observed"]
        for p in n.parts:
            assert p.provenance in ("observed", "inferred", "generated")

    # completion="mirror": each object gains an inferred back from the mirrored shell
    scene_mirror, _ = _build(room()[0], tmp_path / "mirror", completion="mirror")
    obj_nodes = [n for n in scene_mirror.nodes if n.kind == "object"]
    assert obj_nodes, "expected object nodes"
    for n in obj_nodes:
        provs = [p.provenance for p in n.parts]
        assert provs[0] == "observed"
        assert "inferred" in provs, "mirror completion must add an inferred back part"
        assert "generated" not in provs, "mirror must not claim generated geometry (no GPU)"
    assert scene_mirror.provenance["completion"] == "mirror"
    assert scene_mirror.provenance["inpaint"] == "telea"
    # the material table keeps a provenance for every material it declares
    for m in scene_mirror.materials:
        assert m.provenance in ("observed", "inferred", "generated")


# --------------------------------------- no inferred/generated face on visible empty space

def _project_parts(scene, out, provenances):
    """Yield (node, part, projected uv, projected depth) for parts whose provenance is wanted."""
    Tc = np.array(scene.camera.cam_to_world)
    K = np.array(scene.camera.K)
    for n in scene.nodes:
        for p in n.parts:
            if p.provenance not in provenances:
                continue
            m = Mesh.load(os.path.join(out, p.mesh))
            v = m.vertices + np.array(n.location)
            uv, z = project(transform(invert_rigid(Tc), v), K)
            yield n, p, uv, z


def test_no_inferred_face_in_front_of_visible_empty_space(tmp_path):
    """A photo pixel the camera saw as free background must not be covered by inferred or
    generated geometry sitting in front of that observed surface. This is exactly the guarantee
    respect_view() makes for object backs; the structural inpaint only fills hidden pixels.
    """
    perc, truth = room()
    scene, out = _build(perc, tmp_path, completion="mirror")
    depth, valid = perc["depth"], perc["valid"]
    occ = np.any(perc["masks"], axis=0) if len(perc["masks"]) else np.zeros_like(valid)
    hidden = np.load(os.path.join(out, "labels.npz"))["hidden"]
    w, h = scene.camera.width, scene.camera.height
    slack = 0.02

    violations = 0
    for n, p, uv, z in _project_parts(scene, out, {"inferred", "generated"}):
        x = np.floor(uv[:, 0]).astype(int)
        y = np.floor(uv[:, 1]).astype(int)
        inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        xi, yi, zi = x[inside], y[inside], z[inside]
        # "visible empty space": valid, not an object pixel, not an occluded(hidden) pixel.
        # A vertex offends only if it sits in FRONT of the observed surface there.
        empty = valid[yi, xi] & ~occ[yi, xi] & ~hidden[yi, xi]
        in_front = empty & (zi < depth[yi, xi] * (1 - slack))
        violations += int(in_front.sum())
    assert violations == 0, f"{violations} inferred/generated vertices float in visible empty space"


def test_completion_none_emits_no_inferred_object_geometry(tmp_path):
    perc, _ = room()
    scene, out = _build(perc, tmp_path, completion="none")
    for n in scene.nodes:
        if n.kind == "object":
            assert all(p.provenance == "observed" for p in n.parts)


# --------------------------------------------------------------------------- determinism

def _hash_tree(root):
    import hashlib
    out = {}
    for base, _, files in os.walk(root):
        for fn in files:
            fp = os.path.join(base, fn)
            out[os.path.relpath(fp, root)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    return out


def test_build_is_byte_deterministic(tmp_path):
    perc, _ = room()
    _build(perc, tmp_path / "a", completion="mirror")
    _build(perc, tmp_path / "b", completion="mirror")
    ha, hb = _hash_tree(tmp_path / "a"), _hash_tree(tmp_path / "b")
    assert set(ha) == set(hb), "the two runs produced different file sets"
    diff = [k for k in ha if ha[k] != hb[k]]
    assert diff == [], f"non-deterministic outputs: {diff}"


# --------------------------------------------------------------------------- support links

def test_support_links_box_to_ground(tmp_path):
    """The box reaches the floor in the visible front shell, so it must be supported by the
    ground node, and that reference must resolve (scene.validate passes on save).
    """
    perc, _ = room()
    scene, _ = _build(perc, tmp_path, completion="none")
    ground_ids = {n.id for n in scene.nodes if n.kind == "ground"}
    assert ground_ids, "expected a ground node"
    obj = [n for n in scene.nodes if n.kind == "object"]
    supported_by_ground = [n for n in obj if n.support in ground_ids]
    assert supported_by_ground, "at least one object (the box) must rest on the ground"
    # every support/parent reference resolves to a real node (validate() enforces this on save)
    ids = {n.id for n in scene.nodes}
    for n in scene.nodes:
        for ref in (n.support, n.parent):
            assert ref is None or ref in ids
    scene.validate()


# --------------------------------------------------------------------------- scene without a ground plane

def test_scene_without_ground_plane(tmp_path):
    perc, _ = room(with_ground=False, with_objects=True)
    lay = analyse(perc)
    assert lay.has_ground is False
    assert "ground" not in [p.kind for p in lay.planes]
    scene, _ = _build(perc, tmp_path, completion="none")
    # the pipeline still produces a valid scene with a consistent up axis and no ground node
    assert scene.up_axis == "Z"
    assert all(n.kind != "ground" for n in scene.nodes)
    scene.validate()


# --------------------------------------------------------------------------- scene with sky

def test_scene_with_sky_writes_environment(tmp_path):
    perc, _ = room(with_objects=False, sky_top=60)
    assert (~perc["valid"]).mean() > 0.005, "fixture must actually contain sky pixels"
    scene, out = _build(perc, tmp_path, completion="none")
    sky = scene.provenance.get("sky_texture")
    assert sky, "sky present in the image should yield a sky_texture provenance entry"
    assert os.path.exists(os.path.join(out, sky)), "the sky equirectangular texture must be written"


def test_scene_without_sky_has_no_environment(tmp_path):
    perc, _ = room(with_objects=True, sky_top=0)
    assert perc["valid"].all(), "this fixture has geometry everywhere"
    scene, _ = _build(perc, tmp_path, completion="none")
    assert scene.provenance.get("sky_texture") in (None, "", False)


# --------------------------------------------------------------------------- image with no objects

def test_image_with_no_objects(tmp_path):
    perc, _ = room(with_objects=False)
    assert len(perc["masks"]) == 0
    lay = analyse(perc)
    assert len(lay.objects) == 0
    scene, _ = _build(perc, tmp_path, completion="mirror")
    assert sum(n.kind == "object" for n in scene.nodes) == 0
    # structure still recovered
    assert {"ground", "wall"} <= {n.kind for n in scene.nodes}
    scene.validate()


# --------------------------------------------------------------------------- invalid image input

def test_load_image_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError, match="cannot decode image"):
        load_image(str(tmp_path / "nope.png"))


def test_load_image_rejects_too_small(tmp_path):
    p = tmp_path / "tiny.png"
    cv2.imwrite(str(p), np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(ValueError, match="too small"):
        load_image(str(p))


def test_load_image_downscales_large_side(tmp_path):
    p = tmp_path / "big.png"
    cv2.imwrite(str(p), np.zeros((200, 4000, 3), np.uint8))
    im = load_image(str(p), max_side=1280)
    assert max(im.shape[:2]) == 1280
    assert im.shape[2] == 3            # returned as RGB

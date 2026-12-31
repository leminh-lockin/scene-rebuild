"""Placement solver tests with a synthetic camera and an L-shaped sofa mesh.

A known pose is recovered within 3 deg / 3 cm / 3 %, including when 30 % of the
object's mask is hidden by a nearer occluder. No Blender, CPU only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from production import place
from production.place import pose_matrix, _fast_depth_raster
from scenerebuild.geometry.camera import intrinsics, invert_rigid, transform


# --------------------------------------------------------------------------- #
# Synthetic asset: an L-shaped, sofa-like box mesh (Z-up already, floor origin).
# --------------------------------------------------------------------------- #
def l_sofa_zup():
    """An L-shaped sofa as a watertight-ish box union, Z-up, origin on the floor.

    Footprint in x,y is an L: a long base run plus a shorter return. Height ~0.8 m.
    Returned mesh is Z-up with its floor-contact centre at the origin, so it
    matches what ``solve`` expects after its own Y-up->Z-up/floor step is skipped
    (we pass ``is_glb=False``).
    """
    boxes = [
        # (x0, y0, x1, y1, z0, z1)
        (-0.9, -0.5, 0.9, 0.1, 0.0, 0.8),   # long run
        (0.3, 0.1, 0.9, 0.9, 0.0, 0.8),     # short return -> makes the L
    ]
    verts = []
    faces = []
    for (x0, y0, x1, y1, z0, z1) in boxes:
        base = len(verts)
        corners = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        verts.extend(corners)
        quads = [
            (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
            (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ]
        for a, b, c, d in quads:
            faces.append((base + a, base + b, base + c))
            faces.append((base + a, base + c, base + d))
    v = np.array(verts, float)
    # Normalise to floor-contact centre (as to_zup_floor would, without the Y->Z turn).
    lo, hi = v.min(0), v.max(0)
    v[:, 0] -= 0.5 * (lo[0] + hi[0])
    v[:, 1] -= 0.5 * (lo[1] + hi[1])
    v[:, 2] -= lo[2]
    return v, np.array(faces, np.int64)


def synthetic_camera():
    """A camera looking down at the floor origin from an oblique angle, Z-up world."""
    W, H = 1280, 852
    K = intrinsics(1000.0, 1000.0, W / 2, H / 2)
    eye = np.array([2.5, -3.5, 2.2])
    target = np.array([0.0, 0.0, 0.4])
    from production.orbit import look_at

    cam_to_world = look_at(eye, target)
    return W, H, K, cam_to_world


def render_mask_depth(verts_world, faces, K, cam_to_world, W, H):
    """Project a world mesh into full-res mask + camera-space depth map."""
    world_to_cam = invert_rigid(cam_to_world)
    cam = transform(world_to_cam, verts_world)
    from scenerebuild.geometry.camera import project

    uv, z = project(cam, K)
    mask, depth = _fast_depth_raster(uv, z, faces, W, H)
    return mask, depth


def write_scene(tmp, K, cam_to_world, W, H, mask, depth, obj_id,
                occluder_mask=None, occluder_depth=None):
    """Write camera.json, scene.json, masks and depth.npz into a scene folder."""
    import cv2

    scene_dir = Path(tmp)
    (scene_dir / "masks").mkdir(parents=True, exist_ok=True)

    (scene_dir / "camera.json").write_text(json.dumps({
        "width": W, "height": H, "K": K.tolist(),
        "cam_to_world": cam_to_world.tolist(), "metres_per_unit": 1.0,
    }))

    cv2.imwrite(str(scene_dir / "masks" / f"{obj_id}.png"),
                (mask.astype(np.uint8) * 255))

    objects = [{"id": obj_id, "name": "l sofa", "kind": "furniture",
                "mask": f"masks/{obj_id}.png"}]

    # Build the depth volume (H, W, 3): we only need the z channel to be right.
    pts = np.zeros((H, W, 3), np.float32)
    valid = np.zeros((H, W), bool)
    fin = np.isfinite(depth)
    pts[..., 2] = np.where(fin, depth, 0.0)
    valid |= fin

    if occluder_mask is not None:
        occ_id = "occluder_1"
        cv2.imwrite(str(scene_dir / "masks" / f"{occ_id}.png"),
                    (occluder_mask.astype(np.uint8) * 255))
        objects.append({"id": occ_id, "name": "box", "kind": "prop",
                        "mask": f"masks/{occ_id}.png"})
        of = np.isfinite(occluder_depth)
        pts[..., 2] = np.where(of, occluder_depth, pts[..., 2])
        valid |= of

    (scene_dir / "scene.json").write_text(json.dumps({
        "photo": "", "width": W, "height": H, "objects": objects,
    }))
    np.savez_compressed(scene_dir / "depth.npz", points=pts, valid=valid)
    return scene_dir


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
GT_YAW = 35.0
GT_X, GT_Y = 0.4, -0.2
GT_SCALE = 1.1


def ground_truth_world():
    verts0, faces = l_sofa_zup()
    pose = pose_matrix(GT_YAW, GT_X, GT_Y, 0.0, (GT_SCALE, GT_SCALE, GT_SCALE))
    return transform(pose, verts0), faces, verts0


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_recover_known_pose(tmp_path):
    W, H, K, c2w = synthetic_camera()
    verts_world, faces, verts0 = ground_truth_world()
    mask, depth = render_mask_depth(verts_world, faces, K, c2w, W, H)
    scene_dir = write_scene(tmp_path, K, c2w, W, H, mask, depth, "sofa_1")

    native_h = (verts0.max(0) - verts0.min(0))[2]
    result = place.solve(verts0, faces, scene_dir, "sofa_1",
                         height=native_h * GT_SCALE, is_glb=False, n_yaw=30)

    assert result["iou"] > 0.9
    dyaw = abs((result["yaw_deg"] - GT_YAW + 180) % 360 - 180)
    assert dyaw < 3.0, f"yaw off by {dyaw}"
    assert abs(result["location"][0] - GT_X) < 0.03
    assert abs(result["location"][1] - GT_Y) < 0.03
    assert abs(result["location"][2] - 0.0) < 1e-6
    for s in result["scale"]:
        assert abs(s / GT_SCALE - 1.0) < 0.03, f"scale {s} vs {GT_SCALE}"
    assert result["seconds"] < 60.0
    assert "runner_up" in result


def test_recover_with_30pct_occlusion(tmp_path):
    W, H, K, c2w = synthetic_camera()
    verts_world, faces, verts0 = ground_truth_world()
    mask, depth = render_mask_depth(verts_world, faces, K, c2w, W, H)

    # Build a nearer occluder covering ~30% of the mask from the left.
    ys, xs = np.nonzero(mask)
    x_lo, x_hi = xs.min(), xs.max()
    cut = int(x_lo + 0.30 * (x_hi - x_lo))
    occ_mask = np.zeros_like(mask)
    occ_mask[:, :cut] = True
    occ_mask &= _dilate_cols(mask, cut)   # only where it actually overlaps the sofa column

    # Occluder depth: nearer than the sofa everywhere it covers.
    sofa_med = np.median(depth[mask & np.isfinite(depth)])
    occ_depth = np.full((H, W), np.inf, np.float32)
    occ_depth[occ_mask] = sofa_med - 0.5

    # The visible target mask loses the covered part.
    visible_mask = mask & ~occ_mask
    covered = np.count_nonzero(mask & occ_mask) / max(1, np.count_nonzero(mask))
    assert 0.2 < covered < 0.45, f"occlusion fraction {covered}"

    scene_dir = write_scene(tmp_path, K, c2w, W, H, visible_mask, depth, "sofa_1",
                            occluder_mask=occ_mask, occluder_depth=occ_depth)

    native_h = (verts0.max(0) - verts0.min(0))[2]
    result = place.solve(verts0, faces, scene_dir, "sofa_1",
                         height=native_h * GT_SCALE, is_glb=False, n_yaw=30)

    dyaw = abs((result["yaw_deg"] - GT_YAW + 180) % 360 - 180)
    assert dyaw < 3.0, f"yaw off by {dyaw} (iou {result['iou']})"
    assert abs(result["location"][0] - GT_X) < 0.03, result["location"]
    assert abs(result["location"][1] - GT_Y) < 0.03, result["location"]
    for s in result["scale"]:
        assert abs(s / GT_SCALE - 1.0) < 0.03, f"scale {s}"


def _dilate_cols(mask, cut):
    """Columns up to ``cut`` kept true wherever the mask has any pixel (helper)."""
    out = np.zeros_like(mask)
    out[:, :cut] = True
    return out


def test_recover_clipped_pose_on_raised_support_from_flipped_seed(tmp_path):
    W, H, K, c2w = synthetic_camera()
    verts0, faces = l_sofa_zup()
    location = [1.7, 0.6, 0.55]
    scale = 1.15
    pose = pose_matrix(GT_YAW, *location, (scale,) * 3)
    mask, depth = render_mask_depth(transform(pose, verts0), faces, K, c2w, W, H)
    assert mask[:, -1].sum() > 100
    scene_dir = write_scene(tmp_path, K, c2w, W, H, mask, depth, "sofa_1")

    result = place.solve(verts0, faces, scene_dir, "sofa_1", support=location[2],
                         free_scale=True, init_yaw=GT_YAW + 180, is_glb=False)

    assert result["iou"] > 0.95
    assert abs((result["yaw_deg"] - GT_YAW + 180) % 360 - 180) < 3
    np.testing.assert_allclose(result["location"], location, atol=0.03)
    assert result["location"][2] == location[2]
    np.testing.assert_allclose(result["scale"], scale, rtol=0.03)


def test_depth_raster_interpolates_and_resolves_crossing_surfaces():
    uv = np.tile([[0, 0], [8, 0], [0, 8]], (2, 1))
    z = np.array([2, 8, 8, 4, 4, 4], float)
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    mask, depth = _fast_depth_raster(uv, z, faces, 8, 8)

    assert mask[0, 0] and mask[1, 5] and not mask[7, 7]
    assert depth[0, 0] == pytest.approx(1 / (0.875 / 2 + 0.125 / 8))
    assert depth[1, 5] == pytest.approx(4)
    assert np.isinf(depth[7, 7])
    _, reversed_depth = _fast_depth_raster(uv, z, faces[::-1], 8, 8)
    np.testing.assert_array_equal(depth, reversed_depth)


def test_intersections_detects_overlap():
    verts0, faces = l_sofa_zup()
    a = transform(pose_matrix(0, 0.0, 0.0, 0.0, (1, 1, 1)), verts0)
    b = transform(pose_matrix(0, 0.2, 0.0, 0.0, (1, 1, 1)), verts0)   # overlaps a
    far = transform(pose_matrix(0, 10.0, 0.0, 0.0, (1, 1, 1)), verts0)

    pairs = place.intersections([(a, faces), (b, faces), (far, faces)], samples=4000)
    got = {(p["a"], p["b"]) for p in pairs}
    assert (0, 1) in got
    assert (0, 2) not in got and (1, 2) not in got
    vol = [p["volume"] for p in pairs if (p["a"], p["b"]) == (0, 1)][0]
    assert vol > 0.0


def test_intersections_respects_box_orientation():
    verts, faces = l_sofa_zup()
    a = transform(pose_matrix(45, 0, 0, 0, (1, 0.2, 1)), verts[:8])
    b = a + [-0.2, 0.2, 0]
    assert np.all(np.minimum(a.max(0), b.max(0)) > np.maximum(a.min(0), b.min(0)))
    assert place.intersections([(a, faces[:12]), (b, faces[:12])]) == []


def test_debug_image_written(tmp_path):
    import cv2

    W, H, K, c2w = synthetic_camera()
    verts_world, faces, verts0 = ground_truth_world()
    mask, depth = render_mask_depth(verts_world, faces, K, c2w, W, H)
    scene_dir = write_scene(tmp_path, K, c2w, W, H, mask, depth, "sofa_1")
    out_png = tmp_path / "debug.png"
    native_h = (verts0.max(0) - verts0.min(0))[2]
    place.solve(verts0, faces, scene_dir, "sofa_1", height=native_h * GT_SCALE,
                is_glb=False, n_yaw=24, debug=out_png)
    assert cv2.imread(str(out_png)).shape[1] == 960

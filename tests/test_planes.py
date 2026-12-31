"""QA for scenerebuild.geometry.planes.

Builds a noisy synthetic room (floor + two walls) with known plane equations in
camera space, then checks that sequential RANSAC recovers each plane: correct
unit normal (pointing to the camera), correct offset, and inliers that land on
the right surface.
"""
import numpy as np
import pytest

from scenerebuild.geometry import camera as C
from scenerebuild.geometry import mesh as M
from scenerebuild.geometry import planes as P


# plane equations n.x + d = 0 in camera space (OpenCV: +x right, +y down, +z fwd).
# normals point toward the camera side, d > 0 (camera at origin).
ROOM = [
    (np.array([0.0, -1.0, 0.0]), 1.5),   # floor below the camera
    (np.array([1.0, 0.0, -0.2]), 2.0),   # side wall, slightly angled
    (np.array([0.0, 0.0, -1.0]), 6.0),   # back wall
]


def _render_room(w=120, h=90, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    K = C.intrinsics(90.0, 90.0, (w - 1) / 2, (h - 1) / 2)
    rays = C.rays(K, w, h)
    depth = np.full((h, w), np.inf)
    label = np.full((h, w), -1)
    for i, (n, d) in enumerate(ROOM):
        n = n / np.linalg.norm(n)
        den = rays @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(den < -1e-6, -d / den, np.inf)
        z = np.where(z > 0, z, np.inf)
        take = z < depth
        depth[take] = z[take]
        label[take] = i
    valid = np.isfinite(depth)
    depth_n = depth.copy()
    depth_n[valid] += rng.normal(0, noise, valid.sum()) * depth[valid]
    pts = rays * np.where(valid, depth_n, 0.0)[..., None]
    normals = M.normals_from_points(pts)
    return pts, normals, valid, label


def _truth_unit():
    return [(n / np.linalg.norm(n), d) for n, d in ROOM]


def test_recovers_all_three_planes():
    pts, normals, valid, label = _render_room()
    got = P.extract_planes(pts, normals, valid, seed=0)
    assert len(got) == 3, f"expected 3 planes, got {len(got)}"


def test_plane_normals_and_offsets_match_truth():
    pts, normals, valid, label = _render_room()
    got = P.extract_planes(pts, normals, valid, seed=0)
    for n_true, d_true in _truth_unit():
        best = max(got, key=lambda pl: abs(pl.normal @ n_true))
        # normal aligned to truth (same hemisphere: toward camera)
        assert best.normal @ n_true > 0.99
        assert np.linalg.norm(best.normal) == pytest.approx(1.0, abs=1e-6)
        # offset positive and close to truth
        assert best.offset > 0
        assert best.offset == pytest.approx(d_true, rel=0.03)


def test_inliers_land_on_correct_surface():
    pts, normals, valid, label = _render_room()
    got = P.extract_planes(pts, normals, valid, seed=0)
    for i, (n_true, d_true) in enumerate(_truth_unit()):
        best = max(got, key=lambda pl: abs(pl.normal @ n_true))
        inl = best.inliers
        assert inl.sum() > 0
        # the dominant ground-truth label among this plane's inliers is plane i
        labels_here = label[inl]
        labels_here = labels_here[labels_here >= 0]
        dominant = np.bincount(labels_here, minlength=3).argmax()
        assert dominant == i
        # the recovered plane equation holds on its own inliers
        resid = np.abs(pts[inl] @ best.normal + best.offset)
        assert np.median(resid) < 0.05


def test_depth_from_plane_ray_hits():
    """Plane.depth returns the z where each ray meets the plane; inf behind/parallel."""
    pts, normals, valid, label = _render_room()
    got = P.extract_planes(pts, normals, valid, seed=0)
    # take the back wall (normal ~ -z)
    back = max(got, key=lambda pl: pl.normal @ np.array([0, 0, -1.0]))
    # a forward ray must hit it at ~ its offset distance
    z = back.depth(np.array([[0.0, 0.0, 1.0]]))
    assert np.isfinite(z[0])
    assert z[0] == pytest.approx(back.offset, rel=0.02)
    # a ray pointing backwards never meets a plane in front -> inf
    z_back = back.depth(np.array([[0.0, 0.0, -1.0]]))
    assert not np.isfinite(z_back[0])


def test_deterministic_with_seed():
    pts, normals, valid, _ = _render_room()
    a = P.extract_planes(pts, normals, valid, seed=0)
    b = P.extract_planes(pts, normals, valid, seed=0)
    assert len(a) == len(b)
    for pa, pb in zip(a, b):
        assert np.allclose(pa.normal, pb.normal)
        assert pa.offset == pytest.approx(pb.offset)

"""QA for scenerebuild.geometry.mesh.

Checks the depth-edge-aware meshing claims:
  * a steeply slanted (grazing) plane survives depth_edges and grid_mesh intact,
  * a real depth step is cut,
  * face winding gives normals that face the camera at the origin,
  * UVs use a bottom-left origin,
  * compact() drops unused vertices and reindexes,
  * save/load npz round trips.
"""
import numpy as np
import pytest

from scenerebuild.geometry import camera as C
from scenerebuild.geometry import mesh as M


def _cam(w, h):
    K = C.intrinsics(60.0, 60.0, (w - 1) / 2, (h - 1) / 2)
    return K, C.rays(K, w, h)


def _slanted_floor(w, h):
    """Organised points on a steeply slanted plane n.x + d = 0, d > 0.

    Depth ranges by ~2.8x across the image (a grazing floor), so any naive
    absolute-depth-jump test would wrongly cut it.
    """
    K, rays = _cam(w, h)
    n = np.array([0.0, -0.4, -0.2])
    n = n / np.linalg.norm(n)
    d = 2.0
    den = rays @ n
    depth = np.where(den < -1e-6, -d / den, np.nan)
    valid = np.isfinite(depth) & (depth > 0)
    pts = rays * np.nan_to_num(depth)[..., None]
    return pts, depth, valid, (n, d)


def _depth_step(w, h, near=2.0, far=5.0):
    K, rays = _cam(w, h)
    depth = np.where(np.arange(w)[None, :] < w // 2, near, far).astype(float)
    depth = np.broadcast_to(depth, (h, w)).copy()
    valid = np.ones((h, w), bool)
    pts = rays * depth[..., None]
    return pts, depth, valid


# -------------------------------------------- slanted plane must NOT be cut

def test_depth_edges_ignores_slant():
    w, h = 40, 30
    _, depth, valid, _ = _slanted_floor(w, h)
    # sanity: this really is a grazing plane
    assert np.nanmax(depth) / np.nanmin(depth) > 2.0
    edges = M.depth_edges(depth, valid)
    assert edges.sum() == 0, "a flat slanted plane must not be flagged as a depth edge"


def test_grid_mesh_keeps_whole_slanted_plane():
    w, h = 40, 30
    pts, depth, valid, _ = _slanted_floor(w, h)
    mesh = M.grid_mesh(pts, valid, depth=depth)
    assert len(mesh.faces) == 2 * (h - 1) * (w - 1)


# -------------------------------------------- depth step MUST be cut

def test_depth_edges_flags_step():
    w, h = 40, 30
    _, depth, valid = _depth_step(w, h)
    edges = M.depth_edges(depth, valid)
    flagged_cols = np.where(edges.any(0))[0]
    # the step sits between columns w//2-1 and w//2
    assert set(flagged_cols) == {w // 2 - 1, w // 2}


def test_grid_mesh_cuts_the_step():
    w, h = 40, 30
    pts, depth, valid = _depth_step(w, h)
    full = M.grid_mesh(pts, valid)
    all_quads = 2 * (h - 1) * (w - 1)
    # the seam column of quads (h-1 quads, 2 tris each) must be removed
    assert len(full.faces) == all_quads - 2 * (h - 1)


# -------------------------------------------- winding / normals to camera

def test_face_normals_point_toward_camera():
    w, h = 40, 30
    pts, depth, valid, _ = _slanted_floor(w, h)
    mesh = M.grid_mesh(pts, valid, depth=depth)
    fn = M.face_normals(mesh)
    centroids = mesh.vertices[mesh.faces].mean(axis=1)
    # camera at origin: a face facing the camera has normal . centroid < 0
    dots = (fn * centroids).sum(axis=1)
    assert np.all(dots < 0)


def test_normals_from_points_face_camera():
    w, h = 20, 16
    pts, depth, valid, _ = _slanted_floor(w, h)
    n = M.normals_from_points(pts)
    # every normal should point back toward the origin: n . p < 0
    dots = (n * pts).sum(-1)
    assert np.all(dots <= 1e-9)
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=1e-6)


# -------------------------------------------- UV origin bottom-left

def test_uv_origin_bottom_left():
    w, h = 40, 30
    pts, depth, valid, _ = _slanted_floor(w, h)
    mesh = M.grid_mesh(pts, valid, depth=depth)
    # reconstruct expected per-pixel uv (bottom-left: image top row -> v near 1)
    uv = C.pixel_grid(w, h) / [w, h]
    uv[..., 1] = 1 - uv[..., 1]
    # top image row has the largest v, bottom image row the smallest
    assert uv[0, 0, 1] > uv[-1, 0, 1]
    assert mesh.uvs[:, 1].max() == pytest.approx(uv[0, 0, 1])
    assert mesh.uvs[:, 1].min() == pytest.approx(uv[-1, 0, 1])
    # u increases left-to-right
    assert uv[0, 0, 0] < uv[0, -1, 0]


# -------------------------------------------- compact()

def test_compact_drops_unused_and_reindexes():
    # 4 vertices but only 3 referenced by a single face
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 9]], float)
    faces = np.array([[0, 1, 2]])
    uvs = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0.5]], float)
    colors = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    m = M.Mesh(verts, faces, uvs, colors).compact()
    assert len(m.vertices) == 3
    # the unused vertex [9,9,9] is gone
    assert not np.any(np.all(m.vertices == [9, 9, 9], axis=1))
    # faces reindex into the compacted vertex list and still describe the triangle
    assert m.faces.shape == (1, 3)
    tri = m.vertices[m.faces[0]]
    assert np.allclose(sorted(map(tuple, tri)), sorted(map(tuple, verts[:3])))
    assert len(m.uvs) == 3 and len(m.colors) == 3


def test_compact_preserves_geometry_after_meshing():
    w, h = 30, 24
    pts, depth, valid, _ = _slanted_floor(w, h)
    mesh = M.grid_mesh(pts, valid, depth=depth)  # already compacted inside
    # every face index is in range and every vertex is referenced
    assert mesh.faces.max() < len(mesh.vertices)
    assert set(np.unique(mesh.faces)) == set(range(len(mesh.vertices)))


# -------------------------------------------- npz round trip

def test_save_load_round_trip(tmp_path):
    w, h = 30, 24
    pts, depth, valid, _ = _slanted_floor(w, h)
    mesh = M.grid_mesh(pts, valid, depth=depth)
    mesh.colors = np.clip(np.random.default_rng(0).random((len(mesh.vertices), 3)), 0, 1)
    path = tmp_path / "m.npz"
    mesh.save(str(path))
    back = M.Mesh.load(str(path))
    assert np.allclose(back.vertices, mesh.vertices.astype(np.float32), atol=1e-6)
    assert np.array_equal(back.faces, mesh.faces)
    assert np.allclose(back.uvs, mesh.uvs.astype(np.float32), atol=1e-6)
    assert np.allclose(back.colors, mesh.colors.astype(np.float32), atol=1e-6)


def test_save_load_without_optional_fields(tmp_path):
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    faces = np.array([[0, 1, 2]])
    m = M.Mesh(verts, faces)  # no uvs, no colors
    path = tmp_path / "bare.npz"
    m.save(str(path))
    back = M.Mesh.load(str(path))
    assert back.uvs is None and back.colors is None
    assert np.allclose(back.vertices, verts.astype(np.float32))
    assert np.array_equal(back.faces, faces)

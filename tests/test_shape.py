"""CPU-only QA for scenerebuild.completion.shape: tuck_behind, respect_view, mirrored_back.

These are the guards that keep single-view object completion honest: generated/guessed
geometry must never contradict what the photo actually shows. The tests use a trivial
pinhole camera at the world origin (cam_to_world = identity, OpenCV frame) so that a
camera-space point's depth is simply its z coordinate and projections are easy to reason
about. No GPU, no network.
"""
from __future__ import annotations

import numpy as np

from scenerebuild.geometry.camera import (
    intrinsics,
    invert_rigid,
    project,
    rays,
    transform,
)
from scenerebuild.geometry.mesh import Mesh
from scenerebuild.completion.shape import mirrored_back, respect_view, tuck_behind


W, H, F = 64, 48, 50.0
K = intrinsics(F, F, (W - 1) / 2.0, (H - 1) / 2.0)
T = np.eye(4)                       # camera frame == world frame (OpenCV)


def _ray(u, v):
    """Camera-space direction (z==1) through the centre of pixel (u, v)."""
    return np.array([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], 1.0])


def _point(u, v, depth):
    """World point that projects to pixel (u, v) at the given depth (z)."""
    return _ray(u, v) * depth


def _mesh(points, faces=None):
    pts = np.asarray(points, float)
    if faces is None:
        faces = np.zeros((0, 3), int)
    return Mesh(pts, np.asarray(faces, int))


def _scene_depth(obj_depth=3.0, bg_depth=5.0):
    """A centred square object at obj_depth over a flat background at bg_depth."""
    depth = np.full((H, W), bg_depth)
    valid = np.ones((H, W), bool)
    mask = np.zeros((H, W), bool)
    mask[18:30, 26:38] = True
    depth[mask] = obj_depth
    return depth, valid, mask


def _project(mesh):
    uv, z = project(transform(invert_rigid(T), mesh.vertices), K)
    return uv, z


# --------------------------------------------------------------- tuck_behind

def test_tuck_behind_pushes_front_vertex_behind_observed_depth():
    depth, valid, mask = _scene_depth(obj_depth=3.0)
    u, v = 32, 24                                  # inside the mask
    mesh = _mesh([_point(u, v, 1.0)])              # a full 2 units in front of the surface
    out = tuck_behind(mesh, mask, depth, K, T, slack=0.004)
    _, z = _project(out)
    # the pushed vertex now sits just behind the observed depth, never in front of it
    assert z[0] >= depth[v, u] * (1 - 1e-6)
    assert np.isclose(z[0], depth[v, u] * 1.004, rtol=2e-3), z[0]


def test_tuck_behind_leaves_vertices_already_behind():
    depth, valid, mask = _scene_depth(obj_depth=3.0)
    u, v = 32, 24
    behind = _point(u, v, 4.0)                     # already behind the 3.0 surface
    out = tuck_behind(_mesh([behind]), mask, depth, K, T)
    assert np.allclose(out.vertices[0], behind), "a vertex already behind the surface must not move"


def test_tuck_behind_never_in_front_for_a_whole_shell():
    """No vertex that projects inside the mask may remain strictly in front of the observed depth."""
    depth, valid, mask = _scene_depth(obj_depth=3.0)
    rng = np.random.default_rng(0)
    # a cloud of vertices projecting across the mask at random depths from 0.5 (well in front) out
    verts = []
    ys, xs = np.where(mask)
    for _ in range(300):
        i = rng.integers(len(xs))
        d = rng.uniform(0.5, 6.0)
        verts.append(_point(int(xs[i]), int(ys[i]), d))
    out = tuck_behind(_mesh(verts), mask, depth, K, T, slack=0.004)
    uv, z = _project(out)
    x = np.floor(uv[:, 0]).astype(int)
    y = np.floor(uv[:, 1]).astype(int)
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z > 0)
    on_mask = np.zeros(len(z), bool)
    on_mask[inside] = mask[y[inside], x[inside]]
    assert np.all(z[on_mask] >= depth[y[on_mask], x[on_mask]] * (1 - 1e-6)), \
        "tuck_behind left a vertex in front of the observed depth"


def test_tuck_behind_keeps_faces_and_counts():
    depth, valid, mask = _scene_depth()
    verts = [_point(32, 24, 1.0), _point(33, 24, 1.0), _point(32, 25, 1.0)]
    out = tuck_behind(_mesh(verts, [[0, 1, 2]]), mask, depth, K, T)
    assert len(out.vertices) == 3 and len(out.faces) == 1


# --------------------------------------------------------------- respect_view

def test_respect_view_drops_face_over_empty_space_in_front():
    depth, valid, mask = _scene_depth(obj_depth=3.0, bg_depth=5.0)
    # a guessed triangle on a background pixel (outside the mask) sitting in front of the 5.0 surface
    verts = [_point(5, 5, 2.0), _point(6, 5, 2.0), _point(5, 6, 2.0)]
    out = respect_view(_mesh(verts, [[0, 1, 2]]), mask, depth, valid, K, T)
    assert len(out.faces) == 0, "a face floating in visibly empty space must be dropped"


def test_respect_view_keeps_face_inside_own_silhouette():
    depth, valid, mask = _scene_depth(obj_depth=3.0)
    # a guessed triangle projecting inside the object's own mask is allowed (it is the hidden side)
    verts = [_point(32, 24, 2.5), _point(33, 24, 2.5), _point(32, 25, 2.5)]
    out = respect_view(_mesh(verts, [[0, 1, 2]]), mask, depth, valid, K, T)
    assert len(out.faces) == 1


def test_respect_view_keeps_face_hidden_behind_nearer_surface():
    depth, valid, mask = _scene_depth(obj_depth=3.0, bg_depth=5.0)
    # make a small nearer occluder (1.0) covering where the guessed face projects;
    # a guessed vertex at 3.0 then hides behind that visibly nearer surface
    depth = depth.copy()
    depth[39:42, 39:42] = 1.0
    verts = [_point(40, 40, 3.0), _point(41, 40, 3.0), _point(40, 41, 3.0)]
    out = respect_view(_mesh(verts, [[0, 1, 2]]), mask, depth, valid, K, T)
    assert len(out.faces) == 1, "geometry hidden behind a visibly nearer surface is allowed"


def test_respect_view_keeps_faces_outside_the_frame():
    depth, valid, mask = _scene_depth()
    # vertices that project outside the image are not contradicted by the photo
    far = [_point(-50, -50, 3.0), _point(-51, -50, 3.0), _point(-50, -51, 3.0)]
    out = respect_view(_mesh(far, [[0, 1, 2]]), mask, depth, valid, K, T)
    assert len(out.faces) == 1


def test_respect_view_passthrough_empty_mesh():
    depth, valid, mask = _scene_depth()
    empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), int))
    out = respect_view(empty, mask, depth, valid, K, T)
    assert len(out.faces) == 0


# --------------------------------------------------------------- mirrored_back

def test_mirrored_back_reverses_winding():
    front = _mesh([_point(32, 24, 3.0), _point(33, 24, 3.0), _point(32, 25, 3.0)], [[0, 1, 2]])
    back = mirrored_back(front, T[:3, 3])
    assert len(back.faces) == 1
    assert np.array_equal(back.faces, front.faces[:, ::-1]), "the back must face the opposite way"


def test_mirrored_back_lies_behind_the_front_from_the_camera():
    eye = T[:3, 3]
    front = _mesh([_point(28, 24, 3.0), _point(36, 24, 3.0), _point(32, 28, 3.2)], [[0, 1, 2]])
    back = mirrored_back(front, eye)
    df = np.linalg.norm(front.vertices - eye, axis=1)
    db = np.linalg.norm(back.vertices - eye, axis=1)
    # every mirrored vertex is at least as far from the camera as its source (never pokes forward)
    assert np.all(db >= df - 1e-6), "mirrored back must not protrude in front of the observed shell"


def test_mirrored_back_is_a_horizontal_reflection_keeping_height():
    # the reflection is through an upright plane: world z (height) is preserved exactly
    front = _mesh([_point(30, 20, 3.0), _point(34, 20, 3.1), _point(32, 26, 3.4)], [[0, 1, 2]])
    back = mirrored_back(front, T[:3, 3])
    assert np.allclose(back.vertices[:, 2], front.vertices[:, 2]), "height must be preserved"


def test_mirrored_back_degenerate_when_centred_on_eye():
    # a shell whose centroid is right at the camera (zero horizontal offset) yields no back
    pts = np.array([[0.0, -0.1, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]])
    back = mirrored_back(Mesh(pts, np.array([[0, 1, 2]])), np.zeros(3))
    assert len(back.faces) == 0 and len(back.vertices) == 0

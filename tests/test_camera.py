"""QA for scenerebuild.geometry.camera.

Conventions under test (from camera.py docstring):
  image: u right, v down, top-left pixel centre at (0.5, 0.5)
  camera (OpenCV): +x right, +y down, +z forward; depth is z
  world (Blender): right-handed, +Z up
  world_from_ground returns cam_to_world mapping the ground plane to Z=0,
  the ground normal to world +Z, and the flattened view direction to world +Y.
"""
import numpy as np
import pytest

from scenerebuild.geometry import camera as C


def _K():
    return C.intrinsics(fx=500.0, fy=480.0, cx=320.0, cy=240.0)


# ---------------------------------------------------------------- projection

def test_project_backproject_round_trip():
    """backproject(depth) then project() recovers the pixel grid and the depth."""
    w, h = 64, 48
    K = _K()
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.5, 10.0, size=(h, w))

    pts = C.backproject(depth, K)
    uv, z = C.project(pts, K)

    expected_uv = C.pixel_grid(w, h)
    assert np.allclose(uv, expected_uv, atol=1e-9)
    assert np.allclose(z, depth, atol=1e-9)
    # depth is z, i.e. the third coordinate, not the ray length
    assert np.allclose(pts[..., 2], depth, atol=1e-12)


def test_backproject_is_z_not_ray_length():
    """A pixel off the principal point must keep depth == z, not Euclidean range."""
    K = _K()
    depth = np.array([[4.0]])
    # Make a one-pixel image whose single pixel sits at the principal point only if
    # cx,cy land on (0.5). They do not here, so x,y are non-zero and range > z.
    pts = C.backproject(depth, K)
    p = pts[0, 0]
    assert p[2] == pytest.approx(4.0)
    assert np.linalg.norm(p) > 4.0  # range strictly exceeds z off-axis


# --------------------------------------------------------------- half pixels

def test_pixel_grid_half_pixel_centres():
    g = C.pixel_grid(4, 3)
    assert g.shape == (3, 4, 2)
    # top-left pixel centre is (0.5, 0.5)
    assert tuple(g[0, 0]) == (0.5, 0.5)
    # bottom-right pixel centre is (w-0.5, h-0.5)
    assert tuple(g[-1, -1]) == (3.5, 2.5)


def test_ray_at_principal_point_uses_half_pixel():
    """The ray that is purely forward (x=y=0) sits at pixel (cx, cy), which for a
    convention with half-pixel centres means cx,cy are pixel-centre coordinates."""
    K = C.intrinsics(500.0, 500.0, cx=31.5, cy=23.5)  # centre of a 64x48 image
    r = C.rays(K, 64, 48)
    # pixel index (23, 31) has centre (31.5, 23.5) == (cx, cy) -> ray (0,0,1)
    assert np.allclose(r[23, 31], [0.0, 0.0, 1.0], atol=1e-12)


# ------------------------------------------------------------ resize of K

def test_resize_intrinsics_scales_centres_consistently():
    """A pixel centre in the old image must map to the matching centre after resize.

    The top-left pixel centre (0.5,0.5) in old coords corresponds to (0.5*sx,0.5*sy).
    """
    K = _K()
    old_wh = (640, 480)
    new_wh = (320, 240)  # half size
    Kr = C.resize_intrinsics(K, old_wh, new_wh)
    sx, sy = 0.5, 0.5
    assert Kr[0, 0] == pytest.approx(K[0, 0] * sx)
    assert Kr[1, 1] == pytest.approx(K[1, 1] * sy)
    assert Kr[0, 2] == pytest.approx(K[0, 2] * sx)
    assert Kr[1, 2] == pytest.approx(K[1, 2] * sy)
    assert Kr[2, 2] == pytest.approx(1.0)


def test_resize_intrinsics_fov_preserved_for_centred_K():
    """Scaling preserves the field of view: f/width is invariant under resize."""
    K = C.intrinsics_from_fov_x(np.radians(60.0), 640, 480)
    Kr = C.resize_intrinsics(K, (640, 480), (320, 240))
    assert K[0, 0] / 640 == pytest.approx(Kr[0, 0] / 320)
    # recovered fov matches
    fov_old = 2 * np.arctan(0.5 * 640 / K[0, 0])
    fov_new = 2 * np.arctan(0.5 * 320 / Kr[0, 0])
    assert fov_old == pytest.approx(fov_new)
    assert fov_old == pytest.approx(np.radians(60.0))


# -------------------------------------------------- rigid transform helpers

def test_invert_rigid_round_trip():
    rng = np.random.default_rng(1)
    # random rotation via QR
    A = rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    T = np.eye(4)
    T[:3, :3] = Q
    T[:3, 3] = rng.standard_normal(3)
    Ti = C.invert_rigid(T)
    assert np.allclose(T @ Ti, np.eye(4), atol=1e-12)
    pts = rng.standard_normal((20, 3))
    assert np.allclose(C.transform(Ti, C.transform(T, pts)), pts, atol=1e-12)


# -------------------------------------------------- world_from_ground

def _is_rotation(R):
    return np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1.0)


def test_world_from_ground_axis_floor_simple():
    """Floor normal points up (-y in cam). Ground -> Z=0, camera above at Z=offset."""
    n = np.array([0.0, -1.0, 0.0])
    offset = 1.5
    T = C.world_from_ground(n, offset)
    assert _is_rotation(T[:3, :3])
    # camera origin above ground
    assert np.allclose(C.transform(T, np.zeros(3)), [0, 0, offset])
    # ground point maps to Z=0
    ground_pt = np.array([0.4, offset, 2.0])  # n.x+d=0 -> -y+1.5=0 -> y=1.5
    assert abs(n @ ground_pt + offset) < 1e-9
    assert C.transform(T, ground_pt)[2] == pytest.approx(0.0, abs=1e-9)
    # the ground normal maps to world +Z
    assert np.allclose(T[:3, :3] @ n, [0, 0, 1], atol=1e-9)


def test_world_from_ground_tilted_camera_handedness_and_axes():
    """Tilted camera: normal not aligned with an axis, forward not in the ground.

    Requirements:
      * returned matrix is a proper (right-handed) rotation, det +1
      * ground normal -> world +Z
      * the view direction flattened onto the ground -> world +Y
      * the three world axes are mutually orthonormal (x = y cross n)
    """
    # camera pitched down and rolled: pick an arbitrary unit normal with d>0.
    n = np.array([0.2, -0.9, 0.3])
    n = n / np.linalg.norm(n)
    offset = 2.0
    forward = np.array([0.0, 0.0, 1.0])
    T = C.world_from_ground(n, offset, forward_cam=forward)
    R = T[:3, :3]
    assert _is_rotation(R)

    # normal -> +Z
    assert np.allclose(R @ n, [0, 0, 1], atol=1e-9)

    # flattened forward -> +Y. Flatten in camera space, then it should map to +Y.
    f_flat = forward - n * (forward @ n)
    f_flat /= np.linalg.norm(f_flat)
    mapped = R @ f_flat
    assert mapped[2] == pytest.approx(0.0, abs=1e-9)  # stays in ground plane
    assert np.allclose(mapped, [0, 1, 0], atol=1e-9)

    # world x axis completes a right-handed frame: x = y cross z in world == +X
    # equivalently cross(mapped_y, mapped_normal) maps to +X
    assert np.allclose(R @ np.cross(f_flat, n), [1, 0, 0], atol=1e-9)


def test_world_from_ground_flips_when_camera_below():
    """If offset is given with the wrong sign (camera below), it flips so d>0."""
    n = np.array([0.0, -1.0, 0.0])
    T = C.world_from_ground(n, offset=-1.5)
    # camera must end up above ground: world Z of origin > 0
    assert C.transform(T, np.zeros(3))[2] > 0

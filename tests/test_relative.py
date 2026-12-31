"""The unknown shift of relative inverse depth is recovered from right angles."""
import numpy as np

from scenerebuild.geometry.camera import intrinsics_from_fov_x, rays
from scenerebuild.perception.relative import solve

W, H, FOV = 240, 180, 60.0


def room(back_only=False):
    r = rays(intrinsics_from_fov_x(np.radians(FOV), W, H), W, H)
    with np.errstate(divide="ignore"):
        floor = np.where(r[..., 1] > 1e-6, 1.2 / r[..., 1], np.inf)
        side = np.where(r[..., 0] < -1e-6, -1.6 / r[..., 0], np.inf)
    z = np.full((H, W), 4.0)
    return z if back_only else np.minimum(np.minimum(floor, side), z)


def test_metric_shape_from_affine_inverse_depth():
    z = room()
    d, valid, K, info = solve(7.0 / z + 3.0, sky=np.zeros((H, W), bool), fov_deg=FOV)
    r = d[valid] / z[valid]
    assert info["shift_source"] == "right-angle assumption" and info["assumed_fov_deg"] == FOV
    assert np.abs(r / np.median(r) - 1).mean() < 0.03


def test_single_plane_does_not_claim_a_solution():
    z = room(True) + np.linspace(0, 0.5, W)[None]
    *_, info = solve(1 / z, sky=np.zeros((H, W), bool), fov_deg=FOV)
    assert info["shift_source"] == "default"

"""Unit tests for the pure orbit maths (numpy only, no Blender)."""
from __future__ import annotations

import numpy as np
import pytest

from production import orbit


def simple_cam(eye=(0.0, -4.0, 1.5)):
    """A camera at ``eye`` looking toward +Y (forward), Z up."""
    # Forward +Y, right +X, down -Z (OpenCV y down).
    m = np.eye(4)
    m[:3, 0] = [1.0, 0.0, 0.0]   # right
    m[:3, 1] = [0.0, 0.0, -1.0]  # down
    m[:3, 2] = [0.0, 1.0, 0.0]   # forward
    m[:3, 3] = eye
    return m


def test_position_and_forward():
    m = simple_cam()
    assert np.allclose(orbit.camera_position(m), [0.0, -4.0, 1.5])
    assert np.allclose(orbit.camera_forward(m), [0.0, 1.0, 0.0])


def test_pivot_from_depth_on_central_ray():
    m = simple_cam()
    piv = orbit.pivot_from_depth(m, 4.0)
    # Camera at y=-4 looking +Y, depth 4 -> y=0.
    assert np.allclose(piv, [0.0, 0.0, 1.5])


def test_look_at_points_at_target():
    eye = np.array([1.0, 2.0, 3.0])
    target = np.array([4.0, 2.0, 0.0])
    m = orbit.look_at(eye, target)
    fwd = m[:3, 2]
    expect = target - eye
    expect = expect / np.linalg.norm(expect)
    assert np.allclose(fwd, expect)
    assert np.allclose(m[:3, 3], eye)
    # Axes orthonormal, right-handed-ish (OpenCV).
    R = m[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)


def test_orbit_zero_is_identity_pose():
    m = simple_cam()
    piv = orbit.pivot_from_depth(m, 4.0)
    out = orbit.orbit_pose(m, 0.0, pivot=piv)
    # Same position, same forward direction.
    assert np.allclose(orbit.camera_position(out), orbit.camera_position(m), atol=1e-9)
    assert np.allclose(orbit.camera_forward(out), orbit.camera_forward(m), atol=1e-9)


def test_orbit_keeps_pivot_and_radius():
    m = simple_cam()
    piv = orbit.pivot_from_depth(m, 4.0)
    r0 = np.linalg.norm(orbit.camera_position(m)[:2] - piv[:2])
    for yaw in (-45, -15, 15, 30, 90):
        out = orbit.orbit_pose(m, yaw, pivot=piv)
        pos = orbit.camera_position(out)
        # Pivot stays centred: forward points at pivot.
        fwd = orbit.camera_forward(out)
        to_piv = piv - pos
        to_piv = to_piv / np.linalg.norm(to_piv)
        assert np.allclose(fwd, to_piv, atol=1e-9)
        # Height unchanged (rotation about vertical axis), radius preserved.
        assert np.isclose(pos[2], orbit.camera_position(m)[2], atol=1e-9)
        r = np.linalg.norm(pos[:2] - piv[:2])
        assert np.isclose(r, r0, atol=1e-9)


def test_orbit_direction_sign():
    m = simple_cam()  # at (0,-4,1.5) looking +Y
    piv = orbit.pivot_from_depth(m, 4.0)  # (0,0,1.5)
    # Positive yaw = CCW looking down +Z. Starting at angle -90deg (pointing -Y
    # from pivot), +90 yaw should swing the camera toward +X side.
    pos_plus = orbit.camera_position(orbit.orbit_pose(m, 90.0, pivot=piv))
    assert pos_plus[0] > 0.5  # moved to +X
    pos_minus = orbit.camera_position(orbit.orbit_pose(m, -90.0, pivot=piv))
    assert pos_minus[0] < -0.5


def test_orbit_needs_pivot_or_depth():
    with pytest.raises(ValueError):
        orbit.orbit_pose(simple_cam(), 15.0)


def test_pull_in_stays_on_pivot_side_of_wall():
    eye, pivot = np.array([0.0, 0.0, 10.0]), np.zeros(3)
    # Wall 6 m from the pivot, eye 10 m away and outside: it moves to 5.7 m from the pivot.
    assert np.allclose(orbit.pull_in(eye, pivot, hit_distance=6.0), [0, 0, 5.7])
    # A wall farther away than the eye does not matter.
    assert np.allclose(orbit.pull_in(eye, pivot, hit_distance=12.0), eye)


def test_pull_in_degenerate():
    eye = np.array([1.0, 1.0, 1.0])
    out = orbit.pull_in(eye, eye, hit_distance=3.0)
    assert np.allclose(out, eye)


def test_walk_single_key_repeats():
    keys = [[0, 0, 1, 0, 0]]
    out = orbit.catmull_rom_walk(keys, 5)
    assert out.shape == (5, 5)
    assert np.allclose(out, np.tile(keys, (5, 1)))


def test_walk_hits_endpoints():
    keys = [[0, 0, 1, 0, 0], [2, 0, 1, 90, 0], [4, 0, 1, 180, 0]]
    out = orbit.catmull_rom_walk(keys, 24)
    assert out.shape == (24, 5)
    assert np.allclose(out[0, :3], [0, 0, 1], atol=1e-6)
    assert np.allclose(out[-1, :3], [4, 0, 1], atol=1e-6)


def test_walk_constant_speed():
    # Straight line: constant speed means equal spacing between frames.
    keys = [[0, 0, 0, 0, 0], [5, 0, 0, 0, 0], [10, 0, 0, 0, 0]]
    out = orbit.catmull_rom_walk(keys, 11)
    steps = np.linalg.norm(np.diff(out[:, :3], axis=0), axis=1)
    assert np.allclose(steps, steps[0], atol=1e-3)


def test_walk_yaw_unwrap_no_jump():
    # Yaw crossing +180/-180 should interpolate the short way.
    keys = [[0, 0, 0, 170, 0], [1, 0, 0, -170, 0]]
    out = orbit.catmull_rom_walk(keys, 10)
    # Unwrapped target is 190, so values should climb past 180, not dive to -170.
    assert out[-1, 3] > 180.0

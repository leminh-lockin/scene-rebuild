"""Synthetic wall views drawn by intersecting camera rays with a vertical plane."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scenerebuild.geometry.camera import intrinsics, rays, world_from_ground
from scenerebuild.geometry.mesh import Mesh, face_normals
from scenerebuild.scene.facade import extract_buildings, to_meshes


def _street(*, distance=14, angles=(0, 0, 0), heights=(6, 6), colors=None,
            windows=True, occluder=None, focal=525):
    w, h = 820, 620
    K = intrinsics(focal, focal, w / 2, h / 2)
    T = world_from_ground([0, -1, 0], 2)
    T[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix() @ T[:3, :3]
    T[:3, 3] = [3, -4, 2]
    directions = rays(K, w, h) @ T[:3, :3].T
    depth = distance / directions[..., 1]
    u = depth * directions[..., 0]
    z = 2 + depth * directions[..., 2]
    roof = np.where(u < 0, heights[0], heights[1])
    wall = (abs(u) < 6) & (z >= 0) & (z < roof)
    sky = z >= roof
    rgb = np.full((h, w, 3), (145, 184, 220), np.uint8)
    if colors is None:
        colors = [(174, 121, 85), (105, 142, 166)]
    rgb[wall & (u < 0)] = colors[0]
    rgb[wall & (u >= 0)] = colors[1]
    if windows:
        for col in (-5, -3, -1, 1, 3, 5):
            for row in (1, 3, 5):
                pane = wall & (abs(u - col) < 0.55) & (abs(z - row) < 0.65)
                rgb[pane] = (255, 242, 160) if col == -3 else (33, 45, 61)
    if occluder:
        x0, x1, z0, z1 = occluder
        hidden = (x0 < u) & (u < x1) & (z0 < z) & (z < z1)
        rgb[hidden] = (240, 25, 25)
        depth[hidden] *= 0.6
        wall[hidden] = False
    depth[sky] = 0
    normal = T[:3, :3].T @ [0, -1, 0]
    return extract_buildings(rgb, depth, wall, normal, distance, K, T, sky)


def test_blank_buildings_split_by_roof_only():
    color = (162, 132, 105)
    buildings, frame = _street(heights=(4, 6), colors=[color, color], windows=False)
    assert len(buildings) == 2
    for building, height in zip(buildings, (4, 6)):
        assert building.height == pytest.approx(height, abs=0.06)
        assert not building.height_cut
        assert building.windows == []
        assert np.allclose(building.wall_color, np.array(color) / 255)
    assert buildings[0].x1 == pytest.approx(0, abs=0.06)
    assert buildings[0].x1 == buildings[1].x0
    assert all(not group.windows for group in to_meshes(buildings, frame))


@pytest.mark.parametrize("angles", [(0, 0, 0), (0.12, -0.15, 0.17)])
def test_color_split_and_window_grid(angles):
    buildings, frame = _street(angles=angles)
    assert np.allclose(frame.origin, [3, 10, 0])
    assert np.allclose(frame.normal, [0, -1, 0])
    assert np.allclose(frame.along, [1, 0, 0])
    assert len(buildings) == 2
    for building, start in zip(buildings, (-6, 0)):
        assert (building.x0, building.x1, building.height) == pytest.approx(
            (start, start + 6, 6), abs=0.08)
        assert building.storeys == 3
        assert len(building.windows) == 9
        assert 0 < building.confidence <= 1
        for i, win in enumerate(building.windows):
            left, right, bottom, top, lit = win
            x, z = start + 1 + 2 * (i % 3), 1 + 2 * (i // 3)
            assert (left, right, bottom, top) == pytest.approx(
                (x - 0.55, x + 0.55, z - 0.65, z + 0.65), abs=0.08)
            assert lit == (x == -3)
            assert not win.inferred


@pytest.mark.parametrize("occluder, inferred", [
    ((-3.8, -2.2, 0, 3.8), [1, 4]),
    ((-3.8, -3, 0, 3.8), [1, 4]),
    ((-3.8, -2.2, 0, 6), [1, 4, 7]),
    ((-5.8, -4.1, 0, 6), [0, 3, 6]),
    ((-6, 0, 2, 4), [3, 4, 5]),
])
def test_partial_occluder_fills_only_hidden_cells(occluder, inferred):
    buildings, frame = _street(occluder=occluder)
    left, right = buildings
    assert len(left.windows) == len(right.windows) == 9
    assert [i for i, win in enumerate(left.windows) if win.inferred] == inferred
    assert not any(win.inferred for win in right.windows)
    assert left.confidence < right.confidence
    meshes = to_meshes(buildings, frame)
    assert [i for i, win in enumerate(meshes[0].windows) if win.inferred] == inferred


def test_cropped_height_and_distance_confidence():
    cropped, _ = _street(heights=(20, 20), windows=False)
    assert all(b.height_cut for b in cropped)
    assert cropped[0].height == pytest.approx(2 + 310 * 14 / 525, abs=0.08)
    near, _ = _street()
    far, _ = _street(distance=35)
    assert 0 < far[0].confidence < near[0].confidence
    assert _street(distance=150)[0] == []
    assert _street(angles=(0, 0, 1.51), focal=5000)[0] == []


def test_closed_bodies_and_separate_recessed_panes():
    buildings, frame = _street(angles=(0.12, -0.15, 0.17))
    groups = to_meshes(buildings, frame)
    assert len(groups) == 2
    for building, (body, panes) in zip(buildings, groups):
        assert isinstance(body, Mesh)
        assert np.allclose(body.colors, building.wall_color)
        assert body.vertices[:, 2].min() == 0
        assert body.vertices[:, 2].max() == pytest.approx(building.height)
        depths = (frame.origin - body.vertices) @ frame.normal
        assert depths.min() == pytest.approx(0)
        assert depths.max() == pytest.approx(building.depth_guess)
        edges = np.concatenate([body.faces[:, [0, 1]], body.faces[:, [1, 2]], body.faces[:, [2, 0]]])
        # Each directed edge must occur once with a matching reversed edge.
        directed = set(map(tuple, edges))
        assert len(directed) == len(edges)
        assert all((b, a) in directed for a, b in directed)
        a, b, c = body.vertices[body.faces].transpose(1, 0, 2)
        volume = np.sum(a * np.cross(b, c)) / 6
        assert 0 < volume < (building.x1 - building.x0) * building.height * building.depth_guess
        assert len(panes) == len(building.windows)
        for win, pane in zip(building.windows, panes):
            assert isinstance(pane, Mesh)
            assert pane.vertices.shape == pane.colors.shape == (4, 3)
            assert pane.faces.shape == (2, 3)
            assert np.allclose(face_normals(pane), frame.normal)
            assert pane.lit == win.lit
            assert np.all((pane.colors >= 0) & (pane.colors <= 1))
            inset = (frame.origin - pane.vertices) @ frame.normal
            assert np.all((inset > 0) & (inset < building.depth_guess))

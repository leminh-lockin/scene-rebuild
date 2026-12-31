import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scenerebuild.assets.register import apply, register
from scenerebuild.geometry.camera import intrinsics, invert_rigid, rays, transform
from scenerebuild.geometry.mesh import Mesh


def _chair():
    parts = []
    for extents, center in [
        ([1.2, 0.9, 0.2], [0, 0, 0.1]),
        ([0.2, 0.9, 1.1], [-0.5, 0, 0.75]),
        ([0.5, 0.2, 0.45], [0.15, 0.35, 0.425]),
    ]:
        parts.append(trimesh.creation.box(extents).apply_translation(center))
    return trimesh.util.concatenate(parts)


def _observe(shape, rotation):
    """Intersect camera rays with the triangles independently of registration."""
    K = intrinsics(360, 360, 128, 112)
    cam = np.eye(4)
    cam[:3, :3] = Rotation.from_euler("x", -108, degrees=True).as_matrix()
    cam[:3, 3] = [0, -4, 2.05]
    scale = 1.45
    world = scale * (shape.vertices @ rotation.T)
    world += [0.22, 0.18, -world[:, 2].min()]
    vertices = transform(invert_rigid(cam), world)
    direction = rays(K, 256, 224)
    depth = np.full(direction.shape[:2], np.inf)
    for a, b, c in vertices[shape.faces]:
        # Inverse triangle matrix gives barycentrics divided by ray depth.
        tri = np.stack([a, b, c], axis=1)
        if abs(np.linalg.det(tri)) < 1e-12:
            continue
        weights = direction @ np.linalg.inv(tri).T
        inside = (weights >= 0).all(axis=2)
        depth[inside] = np.minimum(depth[inside], 1 / weights[inside].sum(axis=1))
    mask = np.isfinite(depth)
    y, x = np.nonzero(mask)
    mask[y.min():y.max(), x.min():x.min() + int(0.16 * np.ptp(x))] = False
    clean = transform(cam, direction[mask] * depth[mask, None])
    noise = np.random.default_rng(21).normal(1, 0.01, mask.sum())
    points = transform(cam, direction[mask] * (depth[mask] * noise)[:, None])
    return (points, mask, K, cam), world, clean


def _check_surface(fitted, clean):
    surface = trimesh.Trimesh(fitted.vertices, fitted.faces, process=False)
    sample = clean[::max(1, len(clean) // 500)]
    _, distance, _ = trimesh.proximity.closest_point_naive(surface, sample)
    assert np.median(distance) < 0.025


@pytest.mark.parametrize("kind,angles,known,ground", [
    ("box", [0, 0, 37], True, None),
    ("chair", [0, 0, -32], True, 0),
    ("chair", [90, 0, 59], False, 0),
    ("chair", [45, 23, 64], False, 0),
])
def test_partial_registration(kind, angles, known, ground):
    shape = _chair() if kind == "chair" else trimesh.creation.box([1.4, 0.8, 1.1])
    rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    observation, truth, clean = _observe(shape, rotation)
    mesh = Mesh(shape.vertices, shape.faces, colors=np.ones_like(shape.vertices))
    reg = register(mesh, *observation, ground_z=ground, up_axis_known=known)
    assert reg.accepted, (reg.reason, reg.score)
    fitted = apply(mesh, reg)
    assert fitted.colors is mesh.colors
    assert fitted.faces is mesh.faces
    assert np.linalg.det(reg.R) == pytest.approx(1)
    assert reg.scale == pytest.approx(1.45, rel=0.04)
    if ground is not None:
        assert fitted.vertices[:, 2].min() == pytest.approx(ground, abs=0.01)
    # Compare the full vertex set, including the hidden vertices, modulo symmetry.
    assert cKDTree(fitted.vertices).query(truth)[0].max() < 0.10
    _check_surface(fitted, clean)


def test_sphere_with_offset_origin():
    shape = trimesh.creation.icosphere(subdivisions=2)
    observation, truth, clean = _observe(shape, np.eye(3))
    mesh = Mesh(0.25 * shape.vertices + [2, -1, 3], shape.faces)
    reg = register(mesh, *observation, ground_z=0)
    assert reg.accepted, (reg.reason, reg.score)
    fitted = apply(mesh, reg)
    assert reg.scale == pytest.approx(1.45 / 0.25, rel=0.04)
    assert np.allclose(fitted.vertices.mean(axis=0), truth.mean(axis=0), atol=0.04)
    assert np.allclose(np.ptp(fitted.vertices, axis=0), np.ptp(truth, axis=0), atol=0.06)
    _check_surface(fitted, clean)


def test_wrong_shape():
    observation, _, _ = _observe(_chair(), np.eye(3))
    wrong = trimesh.creation.icosphere(subdivisions=2)
    reg = register(Mesh(wrong.vertices, wrong.faces), *observation, ground_z=0)
    assert not reg.accepted
    assert "threshold" in reg.reason

"""Single-view similarity registration using a visible-surface depth buffer."""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..geometry.camera import invert_rigid, project, transform
from ..geometry.mesh import Mesh


@dataclass
class Registration:
    scale: float
    R: np.ndarray
    t: np.ndarray
    score: dict
    accepted: bool
    reason: str


def apply(mesh: Mesh, reg: Registration) -> Mesh:
    """Map local vertices to world coordinates, preserving vertex attributes."""
    return replace(mesh, vertices=reg.scale * (mesh.vertices @ reg.R.T) + reg.t)


def _proxy(vertices, faces, bins):
    """Cluster dense meshes for the search, retaining the original mesh for output."""
    if len(faces) < 3000:
        return vertices, faces
    cells = np.floor(vertices * bins + 0.5).astype(int)
    _, group = np.unique(cells, axis=0, return_inverse=True)
    count = np.bincount(group)
    centers = np.stack([np.bincount(group, v) / count for v in vertices.T], axis=1)
    a, b, c = group[faces].T
    keep = (a != b) & (a != c) & (b != c)
    if not keep.any():
        return vertices, faces
    return centers, group[faces[keep]]


def _render(vertices, faces, K, size):
    """Rasterize both sides at pixel centers, keeping the closest triangle per ray."""
    uv, z = project(vertices, K)
    if z.min() <= 0:
        return np.zeros((size, size)), np.zeros((size, size), int)
    tri = uv[faces] - 0.5
    lo = np.ceil(tri.min(axis=1)).clip(0, size).astype(int)
    hi = np.floor(tri.max(axis=1) + 1).clip(0, size).astype(int)
    width, height = (hi - lo).T
    counts = width * height
    f = np.repeat(np.arange(len(faces)), counts)
    offset = np.arange(len(f)) - (counts.cumsum() - counts)[f]
    x = lo[f, 0] + offset % width[f]
    y = lo[f, 1] + offset // width[f]
    a, b, c = tri.transpose(1, 0, 2)
    e, g = (b - a).T, (c - a).T
    det = e[0] * g[1] - e[1] * g[0]
    dx, dy = x - a[f, 0], y - a[f, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (dx * g[1, f] - dy * g[0, f]) / det[f]
        v = (dy * e[0, f] - dx * e[1, f]) / det[f]
    inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    f, u, v = f[inside], u[inside], v[inside]
    pixel = (y * size + x)[inside]
    za, zb, zc = (1 / z[faces]).T
    depth = 1 / ((1 - u - v) * za[f] + u * zb[f] + v * zc[f])
    buffer = np.full(size * size, np.inf)
    np.minimum.at(buffer, pixel, depth)
    visible = depth == buffer[pixel]
    ids = np.zeros_like(buffer, dtype=int)
    ids[pixel[visible]] = f[visible]
    buffer[np.isinf(buffer)] = 0
    return buffer.reshape(size, size), ids.reshape(size, size)


def _boundary(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                             borderType=cv2.BORDER_CONSTANT).astype(bool)


class _View:
    """Square crop centered on the mask, with lengths in observed object units."""

    def __init__(self, mask, K, points, span, resolution):
        y, x = np.nonzero(mask)
        center = np.array([x.min() + x.max() + 1, y.min() + y.max() + 1]) / 2
        factor = resolution / span
        self.size = int(resolution * 2)
        self.K = K.copy()
        self.K[:2, 2] -= center
        self.K[:2] *= factor
        self.K[:2, 2] += self.size / 2
        M = np.eye(2, 3) * factor
        M[:, 2] = (self.size - 1) / 2 - factor * (center - 0.5)
        self.mask = cv2.warpAffine(mask.astype(np.uint8), M, (self.size,) * 2,
                                   flags=cv2.INTER_NEAREST).astype(bool)
        if not self.mask.any():
            self.mask[np.floor((y + 0.5 - center[1]) * factor + self.size / 2).astype(int),
                      np.floor((x + 0.5 - center[0]) * factor + self.size / 2).astype(int)] = True
        self.frame = cv2.warpAffine(np.ones_like(mask, np.uint8), M, (self.size,) * 2,
                                    flags=cv2.INTER_NEAREST).astype(bool)
        self.interior = self.frame & ~_boundary(self.frame)
        self.edge = np.column_stack(np.nonzero(_boundary(self.mask) & self.interior))[:, ::-1]
        self.edge_tree = cKDTree(self.edge)
        self.points = points
        uv, _ = project(points, self.K)
        self.pixels = np.floor(uv).astype(int).clip(0, self.size - 1)
        self.resolution = resolution
        self.focal = self.K.diagonal()[:2]

    def surface(self, vertices, faces):
        depth, ids = _render(vertices, faces, self.K, self.size)
        y, x = np.nonzero(depth)
        uv = np.column_stack((x, y)) + 0.5
        xy = (uv - self.K[:2, 2]) / self.focal
        surface = np.column_stack((xy, np.ones(len(x)))) * depth[y, x, None]
        return depth, ids, surface, uv


def _score(view, vertices, faces, ground_error, screen=False):
    if screen:
        depth, _ = _render(vertices, faces, view.K, view.size)
    else:
        depth, _, surface, _ = view.surface(vertices, faces)
    if not depth.any():
        return dict(loss=np.inf)
    rendered = (depth > 0) & view.frame
    overlap = (rendered & view.mask).sum()
    iou = overlap / (rendered | view.mask).sum()
    coverage = overlap / view.mask.sum()
    # Only observations query the visible surface. Missing mask pixels can be occluded.
    x, y = view.pixels.T
    z = depth[y, x]
    front = np.where(z > 0, np.maximum(view.points[:, 2] - z, 0), 0)
    if screen:
        # Cheap projective error for ranking the initial hypotheses.
        distances = np.where(z > 0, abs(view.points[:, 2] - z), 0.16)
    else:
        distances = cKDTree(surface).query(view.points)[0]
    loss = (np.minimum(distances, 0.16).mean() + 0.45 * np.minimum(front, 0.16).mean()
            + 0.10 * (1 - coverage) + 0.055 * (1 - iou) + abs(ground_error))
    return dict(loss=float(loss), iou=float(iou), coverage=float(coverage),
                median_distance=float(np.median(distances)),
                inlier_fraction=float(np.mean(distances < 0.055)),
                front_fraction=float(np.mean(front > 0.065)),
                ground_error=float(abs(ground_error)))


def _jacobian(offset, normal):
    """Derivative along a normal for translation, rotation and log scale."""
    return np.column_stack((normal, np.cross(offset, normal),
                            np.sum(offset * normal, axis=1)))


def _step(view, vertices, faces, center, up, ground, tilt, radius):
    depth, ids, surface, uv = view.surface(vertices, faces)
    if not len(surface):
        return np.zeros(7)
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    dist, indices = cKDTree(surface).query(view.points)
    matched = surface[indices]
    normal = normals[ids[depth > 0][indices]]
    delta = view.points - matched
    # At an exposed edge the closest point may be outside the triangle plane.
    residual = np.sum(delta * normal, axis=1)
    edge = np.abs(residual) < 0.6 * dist
    normal[edge] = delta[edge] / np.maximum(dist[edge, None], 1e-12)
    residual[edge] = dist[edge]
    J = _jacobian(matched - center, normal)
    w = 1 / (1 + (dist / radius) ** 2)
    A = J.T @ (w[:, None] * J)
    b = J.T @ (w * residual)

    # A nearby side face can hide a depth violation from nearest-point ICP.
    x, y = view.pixels.T
    z = depth[y, x]
    gap = view.points[:, 2] - z
    front = (z > 0) & (gap > 0.025)
    if front.any():
        rays = view.points[front] / view.points[front, 2, None]
        hits = rays * z[front, None]
        normal = normals[ids[y[front], x[front]]]
        residual = gap[front] * np.sum(rays * normal, axis=1)
        J = _jacobian(hits - center, normal)
        w = 0.45 / (1 + (gap[front] / radius) ** 2)
        A += J.T @ (w[:, None] * J)
        b += J.T @ (w * residual)

    # Match contours in both directions, with bounded influence for occluder cuts.
    contour = (_boundary(depth > 0) & view.interior)[depth > 0]
    pixels = uv[contour] - 0.5
    edge_points = surface[contour]
    if len(pixels) and len(view.edge):
        _, target = view.edge_tree.query(pixels)
        _, source = cKDTree(pixels).query(view.edge)
        offsets = np.vstack((view.edge[target] - pixels, view.edge - pixels[source]))
        points = np.vstack((edge_points, edge_points[source]))
        length = np.linalg.norm(offsets, axis=1)
        direction = offsets / np.maximum(length[:, None], 1e-12)
        normal = np.column_stack((direction, -np.sum(direction * points[:, :2], axis=1)
                                  / points[:, 2]))
        residual = length * points[:, 2] / view.focal.mean()
        J = _jacobian(points - center, normal)
        w = (0.65 * len(view.points) / len(points)) / (1 + (residual / radius) ** 2) ** 2
        A += J.T @ (w[:, None] * J)
        b += J.T @ (w * residual)

    if ground is not None:
        lowest = vertices[np.argmin(vertices @ up)]
        J = _jacobian((lowest - center)[None], up[None])[0]
        A += len(view.points) * np.outer(J, J)
        b += len(view.points) * J * (ground - lowest @ up)
    if tilt is not None:
        # Penalize departure from upright, leaving yaw unconstrained.
        A[3:6, 3:6] += len(view.points) * 0.06 * (np.eye(3) - np.outer(up, up))
        b[3:6] -= len(view.points) * 0.06 * tilt
    A += np.diag([0.001] * 3 + [0.002] * 4) * len(view.points)
    return np.linalg.solve(A, b)


def _initial(view, vertices, faces, R, up, ground, scale_factor):
    rotated = vertices @ R.T
    depth = np.median(view.points[:, 2])
    extent = np.ptp(rotated[:, :2], axis=0)
    scale = scale_factor * depth * view.resolution / (extent * view.focal).max()
    center = np.r_[((view.size / 2 - view.K[:2, 2]) / view.focal) * depth, depth]
    # Align the projected box, then estimate the offset of the observed front.
    uv, _ = project(scale * rotated + center, view.K)
    center[:2] += (view.size / 2 - (uv.min(axis=0) + uv.max(axis=0)) / 2) * depth / view.focal
    z, _ = _render(scale * rotated + center, faces, view.K, view.size)
    x, y = view.pixels.T
    valid = z[y, x] > 0
    if valid.any():
        dz = np.median(view.points[valid, 2] - z[y[valid], x[valid]])
        center += dz * center / depth
    if ground is not None:
        center += up * (ground - (scale * rotated + center) @ up).max()
    return scale, R, center


def _refine(view, vertices, faces, pose, up, ground, upright, iterations, radius):
    scale, R, center = pose
    for i in range(iterations):
        transformed = scale * (vertices @ R.T) + center
        tilt = np.cross(up, R[:, 2]) if upright else None
        step = _step(view, transformed, faces, center, up, ground, tilt,
                     max(0.032, radius * (1 - i / iterations)))
        step /= max(1, np.linalg.norm(step[3:6]) / 0.23, abs(step[6]) / 0.14)
        center = center + step[:3]
        R = Rotation.from_rotvec(step[3:6]).as_matrix() @ R
        if upright:
            axis = np.cross(R[:, 2], up)
            angle = np.arctan2(np.linalg.norm(axis), R[:, 2] @ up)
            if angle > 0.14:
                R = Rotation.from_rotvec(axis * (angle - 0.14) / np.linalg.norm(axis)).as_matrix() @ R
        scale *= np.exp(step[6])
        if np.linalg.norm(step) < 1e-4:
            break
    return scale, R, center


def _rotations(upright):
    if upright:
        return Rotation.from_euler("z", np.arange(36)[:, None] * 10, degrees=True).as_matrix()
    # Sample the direction of the local Z axis on a Fibonacci sphere, then spin
    # around it. Include axis-aligned starts for meshes with a different up axis.
    i = np.arange(32)
    azimuth = i * np.pi * (3 - np.sqrt(5))
    polar = np.arccos(1 - (2 * i + 1) / len(i))
    axes = Rotation.from_euler("ZY", np.column_stack((azimuth, polar))).as_matrix()
    spin = Rotation.from_euler("z", np.arange(8)[:, None] * 45, degrees=True).as_matrix()
    cube = Rotation.create_group("O").as_matrix()
    return np.concatenate([cube, (axes[:, None] @ spin).reshape(-1, 3, 3)])


def register(mesh: Mesh, points_world, mask, K, cam_to_world, ground_z: float | None,
             up_axis_known=True, seed=0) -> Registration:
    """Fit a local mesh to a partial world-space observation.

    Distances in score are relative to the mask's longest span at median depth.
    A rejected result still carries the best estimated transform when available.
    """
    mask = np.asarray(mask, bool)
    K = np.asarray(K, float)
    camera = invert_rigid(np.asarray(cam_to_world, float))
    points = transform(camera, points_world)
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    vertices = np.asarray(mesh.vertices, float)
    faces = np.asarray(mesh.faces, int)
    if len(points) < 12 or mask.sum() < 12:
        return Registration(1., np.eye(3), np.zeros(3), {}, False, "insufficient observations")
    if (not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or not np.ptp(vertices, axis=0).max()):
        return Registration(1., np.eye(3), np.zeros(3), {}, False, "invalid mesh")
    origin = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    extent = np.ptp(vertices, axis=0).max()
    vertices = (vertices - origin) / extent
    span = np.ptp(np.nonzero(mask), axis=1).max() + 1
    unit = np.median(points[:, 2]) * span / K.diagonal()[:2].mean()
    points /= unit
    up = camera[:3, 2]
    ground = None if ground_z is None else (ground_z + up @ camera[:3, 3]) / unit
    rng = np.random.default_rng(seed)
    points = points[rng.permutation(len(points))]
    coarse = _View(mask, K, points[:600], span, 48)
    v, f = _proxy(vertices, faces, 14)
    rotations = _rotations(up_axis_known)
    factors = (1., 1.2) if up_axis_known else (1.1,)
    poses = [_initial(coarse, v, f, camera[:3, :3] @ R, up, ground, factor)
             for R in rotations for factor in factors]

    def evaluate(pose, view, v, f, screen=False):
        s, R, c = pose
        transformed = s * (v @ R.T) + c
        error = 0 if ground is None else s * (v @ (R.T @ up)).min() + c @ up - ground
        return _score(view, transformed, f, error, screen)

    for view, count, steps, radius in [(coarse, 24 if up_axis_known else 40, 12, 0.14),
                                       (_View(mask, K, points[:1400], span, 80), 9, 18, 0.085),
                                       (_View(mask, K, points[:3500], span, 144), 3, 24, 0.055)]:
        poses.sort(key=lambda p: evaluate(p, view, v, f, view is coarse)["loss"])
        if view.resolution == 144:
            v, f = _proxy(vertices, faces, 34)
        poses = [_refine(view, v, f, p, up, ground, up_axis_known, steps, radius)
                 for p in poses[:count]]
    scores = [evaluate(p, view, vertices, faces) for p in poses]
    best = min(range(len(scores)), key=lambda i: scores[i]["loss"])
    scale, R, center = poses[best]
    score = scores[best]
    reason = "accepted"
    for key, limit, sign in [("iou", 0.48, -1), ("coverage", 0.72, -1),
                             ("median_distance", 0.045, 1), ("inlier_fraction", 0.65, -1),
                             ("front_fraction", 0.22, 1), ("ground_error", 0.025, 1)]:
        if key not in score or sign * (score[key] - limit) > 0:
            reason = f"failed {key} threshold {limit}"
            break
    R = camera[:3, :3].T @ R
    scale *= unit / extent
    t = camera[:3, :3].T @ (unit * center - camera[:3, 3]) - scale * (R @ origin)
    return Registration(float(scale), R, t, score, reason == "accepted", reason)

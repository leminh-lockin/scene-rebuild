"""Cheap hidden-side guess for objects."""
from __future__ import annotations

import numpy as np

from ..geometry.camera import invert_rigid, project, transform
from ..geometry.mesh import Mesh


def mirrored_back(front, eye):
    """Reflect the seen shell through the upright plane at its far extent, facing the viewer.

    Exact for upright cylinders, spheres and boxes seen at a corner; only a guess otherwise.
    From the source camera the copy lies behind the original, so the input view is unchanged.
    """
    v = front.vertices
    d = np.median(v, axis=0) - eye
    d[2] = 0
    n = np.linalg.norm(d)
    if n < 1e-9:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 2)))
    d /= n
    s = v @ d
    far = np.percentile(s, 97)
    w = v + np.outer(2 * (np.maximum(far, s) - s), d)
    return Mesh(w, front.faces[:, ::-1].copy(), front.uvs)


def respect_view(mesh, mask, depth, valid, K, cam_to_world, slack=0.02):
    """Drop guessed faces the photo rules out.

    A guessed point must project inside the object's own silhouette, or lie behind
    something else that is visibly nearer, or fall outside the frame. Anywhere else the
    photo shows that the space is empty.
    """
    if len(mesh.faces) == 0:
        return mesh
    uv, z = project(transform(invert_rigid(cam_to_world), mesh.vertices), K)
    h, w = mask.shape
    x, y = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ok = ~inside
    xi, yi, zi = x[inside], y[inside], z[inside]
    ok[inside] = mask[yi, xi] | (valid[yi, xi] & (depth[yi, xi] < zi * (1 - slack)) & ~mask[yi, xi]
                                 & (depth[yi, xi] < np.median(depth[mask])))
    keep = ok[mesh.faces].all(1)
    return Mesh(mesh.vertices, mesh.faces[keep], mesh.uvs, mesh.colors).compact()


def tuck_behind(mesh, mask, depth, K, cam_to_world, slack=0.004):
    """Push generated vertices that sit in front of the observed surface to just behind it."""
    T = invert_rigid(cam_to_world)
    p = transform(T, mesh.vertices)
    uv, z = project(p, K)
    h, w = mask.shape
    x, y = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    ok = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ok[ok] = mask[y[ok], x[ok]]
    want = depth[y[ok], x[ok]] * (1 + slack)
    s = np.ones(len(z))
    s[ok] = np.maximum(1.0, want / z[ok])
    return Mesh(transform(cam_to_world, p * s[:, None]), mesh.faces, mesh.uvs, mesh.colors)

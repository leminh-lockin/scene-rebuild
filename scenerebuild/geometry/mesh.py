"""Grid meshes from depth, cut at occlusion boundaries, plus mesh I/O."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import pixel_grid


@dataclass
class Mesh:
    vertices: np.ndarray              # (V,3)
    faces: np.ndarray                 # (F,3) triangles, counter-clockwise seen from outside
    uvs: np.ndarray | None = None     # (V,2) per vertex, origin bottom-left (Blender/OpenGL)
    colors: np.ndarray | None = None  # (V,3) sRGB 0..1

    def save(self, path):
        d = {"vertices": np.asarray(self.vertices, np.float32),
             "faces": np.asarray(self.faces, np.int32)}
        if self.uvs is not None:
            d["uvs"] = np.asarray(self.uvs, np.float32)
        if self.colors is not None:
            d["colors"] = np.asarray(self.colors, np.float32)
        np.savez_compressed(path, **d)

    @staticmethod
    def load(path):
        with np.load(path) as d:
            return Mesh(d["vertices"], d["faces"], d["uvs"] if "uvs" in d else None,
                        d["colors"] if "colors" in d else None)

    def compact(self):
        used, inv = np.unique(self.faces, return_inverse=True)
        return Mesh(self.vertices[used], inv.reshape(-1, 3),
                    None if self.uvs is None else self.uvs[used],
                    None if self.colors is None else self.colors[used])


def normals_from_points(points):
    """Per-pixel normals of an organised point map, facing the camera at the origin."""
    p = np.asarray(points, float)
    du, dv = np.zeros_like(p), np.zeros_like(p)
    du[:, 1:-1] = p[:, 2:] - p[:, :-2]
    du[:, 0], du[:, -1] = p[:, 1] - p[:, 0], p[:, -1] - p[:, -2]
    dv[1:-1] = p[2:] - p[:-2]
    dv[0], dv[-1] = p[1] - p[0], p[-1] - p[-2]
    n = np.cross(dv, du)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    flip = (n * p).sum(-1) > 0
    n[flip] *= -1
    return n


def depth_edges(depth, valid, rel=0.04):
    """Pixels touching a depth jump, ignoring constant slope (so grazing floors survive).

    The test uses the second difference of inverse depth: inverse depth is exactly
    linear in pixel coordinates on any plane, whatever its slant.
    """
    inv = np.where(valid, 1.0 / np.maximum(depth, 1e-9), np.nan)
    out = np.zeros(depth.shape, bool)
    for ax in (0, 1):
        a = np.moveaxis(inv, ax, 0)
        d2 = np.abs(a[2:] - 2 * a[1:-1] + a[:-2]) / np.maximum(a[1:-1], 1e-9)
        m = np.zeros(a.shape, bool)
        m[1:-1] = np.nan_to_num(d2, nan=np.inf) > rel
        out |= np.moveaxis(m, 0, ax)
    return out & valid


def grid_mesh(points, mask, depth=None, rel_jump=0.06, step=1):
    """Triangulate an organised point map inside `mask`.

    A quad is dropped if it spans an occlusion: some corner's inverse depth is further
    from the others than `rel_jump`, beyond what the local plane slope explains.
    """
    h, w = mask.shape
    ys, xs = np.arange(0, h, step), np.arange(0, w, step)
    p = points[np.ix_(ys, xs)]
    m = mask[np.ix_(ys, xs)]
    z = (points[..., 2] if depth is None else depth)[np.ix_(ys, xs)]
    inv = 1.0 / np.maximum(z, 1e-9)
    gh, gw = m.shape
    idx = np.arange(gh * gw).reshape(gh, gw)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    ok = m[:-1, :-1] & m[:-1, 1:] & m[1:, 1:] & m[1:, :-1]
    ia, ib, ic, id_ = inv[:-1, :-1], inv[:-1, 1:], inv[1:, 1:], inv[1:, :-1]
    mean = (ia + ib + ic + id_) / 4
    twist = np.abs(ia + ic - ib - id_) / mean             # 0 on any plane
    span = (np.maximum.reduce([ia, ib, ic, id_]) - np.minimum.reduce([ia, ib, ic, id_])) / mean
    ok &= (twist < rel_jump) & (span < 6 * rel_jump)
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    # image y is down: a,d,c / a,c,b is counter-clockwise when seen from the camera
    f = np.concatenate([np.stack([a, d, c], -1), np.stack([a, c, b], -1)])
    uv = pixel_grid(w, h)[np.ix_(ys, xs)] / [w, h]
    uv[..., 1] = 1 - uv[..., 1]
    if len(f) == 0:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 2)))
    return Mesh(p.reshape(-1, 3), f, uv.reshape(-1, 2)).compact()


def face_normals(mesh):
    v = mesh.vertices[mesh.faces]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

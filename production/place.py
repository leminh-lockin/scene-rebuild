"""Place one asset in a reconstructed scene by matching its silhouette (CPU only).

Given an asset (a GLB, or an ``.npz`` carrying ``vertices``/``faces``) and a scene
folder (``camera.json``, ``scene.json``, ``masks/``, ``depth.npz``), find where a
named object stands: its yaw, ground position, uniform scale, and -- with
``--stretch`` -- separate scales along the asset's own width/depth/height within
+-15%. The asset always sits on the support height; it never floats.

    python -m production.place asset.glb <scene dir> --id armchair_1 \
        [--height 0.9 | --free-scale] [--support 0.0] [--init-yaw deg] \
        [--stretch] [--debug out.png] -o placement.json

From Python::

    solve(vertices, faces, scene_dir, id, ...) -> dict

Conventions follow ``scenerebuild.geometry.camera``: image u right / v down,
OpenCV camera (+x right, +y down, +z forward), world Blender Z-up with the floor
at z=0. ``cam_to_world`` in ``camera.json`` maps camera points to world points.

The returned pose maps the asset (Z-up, origin at its floor-contact centre,
metres before scaling) into the world: ``world = yaw(Rz) @ diag(scale) @ asset
+ [x, y, support_z]``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# The CLI does small linear algebra operations and rasterizes on one CPU thread.
# Set the limits before either NumPy or SciPy loads its BLAS library.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull, QhullError

from scenerebuild.geometry.camera import invert_rigid, project, resize_intrinsics, transform

# Working raster width; small on purpose (CPU-only, <60 s per object).
RASTER_W = 320
DEBUG_W = 960
STRETCH = 0.15            # per-axis scale may move +-15% around the uniform scale
DEPTH_W = 0.6
WALL_W = 0.1
NEAR = 0.02


# --------------------------------------------------------------------------- #
# Asset loading
# --------------------------------------------------------------------------- #
def load_asset(path):
    """Load vertices/faces from a GLB or an ``.npz`` (vertices, faces)."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path) as d:
            return np.asarray(d["vertices"], float), np.asarray(d["faces"], np.int64)
    import trimesh

    scene = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(scene, trimesh.Scene):
        scene = scene.dump(concatenate=True)
    return np.asarray(scene.vertices, float), np.asarray(scene.faces, np.int64)


def to_zup_floor(vertices, faces, is_glb=True):
    """GLB assets are Y-up; return vertices as Z-up with origin at floor-contact centre.

    Y-up -> Z-up is a +90 deg turn about X: (x, y, z) -> (x, -z, y). Then the xy
    centre of the footprint is moved to the origin and the lowest point to z=0.
    """
    v = np.asarray(vertices, float).copy()
    if is_glb:
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    # Centre the footprint on x,y (midpoint of the axis-aligned extent) and drop to the floor.
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    v[:, 0] -= 0.5 * (lo[0] + hi[0])
    v[:, 1] -= 0.5 * (lo[1] + hi[1])
    v[:, 2] -= lo[2]
    return v, np.asarray(faces, np.int64)


# --------------------------------------------------------------------------- #
# Scene loading
# --------------------------------------------------------------------------- #
class Scene:
    """Everything the solver reads from a scene folder, at raster resolution."""

    def __init__(self, scene_dir, obj_id, support=None):
        scene_dir = Path(scene_dir)
        cam = json.loads((scene_dir / "camera.json").read_text())
        self.full_w = int(cam["width"])
        self.full_h = int(cam["height"])
        self.full_K = np.asarray(cam["K"], float)
        self.cam_to_world = np.asarray(cam["cam_to_world"], float)
        self.world_to_cam = invert_rigid(self.cam_to_world)

        # Raster resolution: scale down to RASTER_W, keep aspect.
        self.scale = RASTER_W / self.full_w
        self.w = RASTER_W
        self.h = max(1, int(round(self.full_h * self.scale)))
        self.K = resize_intrinsics(self.full_K, (self.full_w, self.full_h), (self.w, self.h))

        scene_json = scene_dir / "scene.json"
        sj = json.loads(scene_json.read_text()) if scene_json.exists() else {}
        self.photo = sj.get("photo")
        self.objects = sj.get("objects", [])
        self.obj = next((obj for obj in self.objects if obj.get("id") == obj_id), None)

        # Target mask (the object we are placing) at raster size.
        self.mask = self._load_mask(scene_dir, self.obj) if self.obj else None

        # Depth in camera space at raster size.
        self.depth, self.depth_valid = self._load_depth(scene_dir)

        # Occlusion: pixels owned by other objects whose median depth is nearer.
        self.occluder = self._build_occlusion(scene_dir, obj_id)
        self.target = self.mask & ~self.occluder if self.mask is not None else None
        self.target_area = np.count_nonzero(self.target)

        # Walls (as planes) for the poke-through penalty.
        self.planes = self._load_planes(scene_dir)

        self.support = 0.0 if support is None else float(support)

    # -- loaders ---------------------------------------------------------- #
    def _read_png_mask(self, path):
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        if (img.shape[1], img.shape[0]) != (self.w, self.h):
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_NEAREST_EXACT)
        return img > 127

    def _load_mask(self, scene_dir, obj):
        rel = obj.get("mask")
        if not rel:
            return None
        return self._read_png_mask(scene_dir / rel)

    def _load_depth(self, scene_dir):
        import cv2

        npz = scene_dir / "depth.npz"
        if not npz.exists():
            return None, None
        with np.load(npz) as d:
            pts = np.asarray(d["points"], np.float32)
            valid = np.asarray(d["valid"], bool)
        depth = cv2.resize(pts[..., 2], (self.w, self.h), interpolation=cv2.INTER_NEAREST_EXACT)
        valid = cv2.resize(valid.astype(np.uint8), (self.w, self.h),
                           interpolation=cv2.INTER_NEAREST_EXACT) > 0
        valid &= np.isfinite(depth) & (depth > 0)
        return depth, valid

    def _build_occlusion(self, scene_dir, obj_id):
        """A boolean map of pixels covered by a NEARER other object's mask.

        Those pixels are ignored when scoring: the target cannot legitimately
        be seen there, so a miss there must not be punished. Nearness is judged
        pixel by pixel; walls and floors never hide furniture.
        """
        occ = np.zeros((self.h, self.w), bool)
        if self.depth is None or not self.objects:
            return occ
        my_depth = self._mask_median_depth(self.mask)
        if my_depth is None:
            return occ
        for o in self.objects:
            if o.get("id") == obj_id or o.get("kind") == "architecture":
                continue
            m = self._load_mask(scene_dir, o)
            if m is not None:
                occ |= m & self.depth_valid & (self.depth < 0.97 * my_depth)
        return occ

    def _mask_median_depth(self, mask):
        if mask is None or self.depth is None:
            return None
        sel = mask & self.depth_valid
        if not sel.any():
            return None
        return float(np.median(self.depth[sel]))

    def _load_planes(self, scene_dir):
        p = scene_dir / "planes.json"
        if not p.exists():
            return []
        out = []
        for pl in json.loads(p.read_text()):
            if pl.get("kind") != "wall":
                continue
            n = np.asarray(pl["normal"], float)
            c = np.asarray(pl["centre"], float)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n = n / nn
            if (self.cam_to_world[:3, 3] - c) @ n < 0:
                n = -n
            out.append((n, float(n @ c)))
        return out

# --------------------------------------------------------------------------- #
# Projection and rasterisation
# --------------------------------------------------------------------------- #
def pose_matrix(yaw_deg, x, y, z, scale):
    """4x4 asset(Z-up, floor origin) -> world for a yaw / position / per-axis scale."""
    a = np.radians(yaw_deg)
    c, s = np.cos(a), np.sin(a)
    sx, sy, sz = scale
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([sx, sy, sz])
    T[:3, 3] = [x, y, z]
    return T


def project_vertices(verts_world, scene):
    """World vertices -> (uv at raster size, camera-space z)."""
    cam = transform(scene.world_to_cam, verts_world)
    uv, z = project(cam, scene.K)
    return uv, z


def _fast_depth_raster(uv, z, faces, w, h):
    """Rasterize in-frame pixel centres with a perspective-correct Z buffer."""
    inverse_depth = np.zeros(h * w, np.float32)
    _raster_triangles(uv, z, faces, w, h, inverse_depth)
    inverse_depth = inverse_depth.reshape(h, w)
    mask = inverse_depth > 0
    depth = np.full((h, w), np.inf, np.float32)
    np.divide(1, inverse_depth, out=depth, where=mask)
    return mask, depth


def _raster_triangles(uv, z, faces, w, h, inverse_depth):
    # Each triangle only visits pixel centres within its clipped bounding box.
    if np.any(z < NEAR):
        faces = faces[np.all(z[faces] >= NEAR, axis=1)]
    x, y = (uv - 0.5).T
    a, b, c = faces.T
    ax, bx, cx = x[a], x[b], x[c]
    ay, by, cy = y[a], y[b], y[c]
    left = np.maximum(0, np.ceil(np.minimum(np.minimum(ax, bx), cx)))
    top = np.maximum(0, np.ceil(np.minimum(np.minimum(ay, by), cy)))
    right = np.minimum(w - 1, np.floor(np.maximum(np.maximum(ax, bx), cx)))
    bottom = np.minimum(h - 1, np.floor(np.maximum(np.maximum(ay, by), cy)))
    abx, acx, aby, acy = bx - ax, cx - ax, by - ay, cy - ay
    area = abx * acy - aby * acx
    keep = (left <= right) & (top <= bottom) & (np.abs(area) > 1e-12)
    left, top, right, bottom = (edge[keep].astype(np.int32) for edge in (left, top, right, bottom))
    width = right - left + 1
    count = width * (bottom - top + 1)
    if not len(count):
        return

    ax, ay, abx, aby, acx, acy, area = (
        value[keep] for value in (ax, ay, abx, aby, acx, acy, area)
    )
    za, zb, zc = (1.0 / z[index[keep]] for index in (a, b, c))

    # Chunk by bounding-box pixel count to bound temporary allocations.
    start = np.cumsum(count) - count
    end = start + count
    for lo in range(0, end[-1], 300_000):
        hi = min(lo + 300_000, end[-1])
        first = np.searchsorted(end, lo, side="right")
        last = np.searchsorted(start, hi, side="left")
        counts = np.minimum(end[first:last], hi) - np.maximum(start[first:last], lo)
        rows = np.repeat(np.arange(first, last), counts)
        step = np.arange(lo, hi) - start[rows]
        dy, dx = np.divmod(step, width[rows])
        px, py = left[rows] + dx, top[rows] + dy
        dx, dy = px - ax[rows], py - ay[rows]
        u = (dx * acy[rows] - dy * acx[rows]) / area[rows]
        v = (dy * abx[rows] - dx * aby[rows]) / area[rows]
        inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        rows = rows[inside]
        inv_z = za[rows] + u[inside] * (zb[rows] - za[rows]) + v[inside] * (zc[rows] - za[rows])
        np.maximum.at(inverse_depth, py[inside] * w + px[inside], inv_z)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_pose(verts0, faces, pose, scene):
    """Score a candidate pose. Returns (total, iou, depth_error).

    Higher IoU and smaller depth and wall errors give a better score.
    """
    camera = transform(scene.world_to_cam @ pose, verts0)
    if np.any(camera[:, 2] < NEAR) or not np.isfinite(camera).all():
        return -1.0, 0.0, 1.0
    uv, z = project(camera, scene.K)
    proj_mask, proj_depth = _fast_depth_raster(uv, z, faces, scene.w, scene.h)

    iou, depth_err = _appearance_score(proj_mask, proj_depth, scene)
    poke = _wall_poke(verts0, pose, scene)
    total = iou - DEPTH_W * depth_err - WALL_W * poke
    return total, iou, depth_err


def _appearance_score(proj_mask, proj_depth, scene):
    """IoU against the target mask (ignoring nearer-occluded pixels) + depth term."""
    gt = scene.target
    if gt is None:
        # No ground-truth mask: fall back to on-screen coverage only.
        return float(proj_mask.mean()), 1.0

    p = proj_mask & ~scene.occluder
    overlap = proj_mask & gt
    inter = np.count_nonzero(overlap)
    union = np.count_nonzero(p) + scene.target_area - inter
    iou = inter / union if union else 0.0

    depth_err = _depth_term(proj_depth, overlap, scene)
    return float(iou), float(depth_err)


def _depth_term(proj_depth, overlap, scene):
    """Robust relative disagreement of the asset's visible depth vs measured depth.

    Compared only where the projected asset and the target mask overlap and the
    measured depth is valid. Capping relative residuals limits the influence of
    bad measurements while retaining differences across the visible surface.
    """
    if scene.depth is None:
        return 0.0
    sel = overlap & scene.depth_valid
    if np.count_nonzero(sel) < 8:
        return 1.0
    dp = proj_depth[sel]
    dm = scene.depth[sel]
    rel = np.abs(dp - dm) / np.maximum(dm, 1e-3)
    return float(np.mean(np.minimum(rel, 0.25)))


def _wall_poke(vertices, pose, scene):
    """Fraction of vertices that sit on the far side of a wall plane (poking through).

    The room is the camera side of each wall. A small margin allows contact.
    """
    if not scene.planes:
        return 0.0
    worst = 0.0
    margin = 0.03
    for n, d in scene.planes:
        normal_asset = pose[:3, :3].T @ n
        offset = pose[:3, 3] @ n - d
        signed = np.einsum("ij,j->i", vertices, normal_asset) + offset
        poke = np.mean(signed < -margin)
        worst = max(worst, float(poke))
    return worst


# --------------------------------------------------------------------------- #
# Initialisation from the mask's measured points
# --------------------------------------------------------------------------- #
def _mask_observations(scene, extent, initial_scale):
    """Image bounds, visible surface position and an initial scale."""
    import cv2

    ys, xs = np.nonzero(scene.target)
    lower = np.array([xs.min(), ys.min()], float)
    upper = np.array([xs.max() + 1, ys.max() + 1], float)
    bounds = np.r_[lower, upper]
    censored = np.r_[lower == 0, upper == (scene.w, scene.h)]
    nearby = cv2.dilate(scene.occluder.astype(np.uint8), np.ones((5, 5), np.uint8))[ys, xs]
    # An edge adjacent to a foreground object can continue underneath it.
    distances = (xs - lower[0], ys - lower[1], upper[0] - xs - 1, upper[1] - ys - 1)
    for i, distance in enumerate(distances):
        edge = distance < 2
        censored[i] |= np.count_nonzero(nearby & edge) > 0.3 * np.count_nonzero(edge)

    valid = scene.depth_valid[ys, xs] if scene.depth is not None else np.zeros(len(xs), bool)
    if valid.any():
        pixels = np.stack((xs[valid] + 0.5, ys[valid] + 0.5), axis=-1)
        depth = scene.depth[ys[valid], xs[valid]]
        measured_depth = float(np.median(depth))
    else:
        pixels = np.array([(lower[0] + upper[0]) / 2, upper[1]])
        ray = (pixels - scene.K[:2, 2]) / scene.K.diagonal()[:2]
        vertical = scene.cam_to_world[2, :3] @ [*ray, 1.0]
        height_above_support = scene.cam_to_world[2, 3] - scene.support
        # Intersect the ray at the visible bottom with the support plane.
        distance = -height_above_support / vertical if abs(vertical) > 1e-6 else 0
        depth = np.asarray(distance if distance > NEAR else max(1.0, abs(height_above_support) * 2))
        measured_depth = None

    camera_xy = (pixels - scene.K[:2, 2]) * depth[..., None] / scene.K.diagonal()[:2]
    world = transform(scene.cam_to_world, np.concatenate((camera_xy, depth[..., None]), axis=-1))
    xy = np.median(world, axis=0)[:2] if valid.any() else world[:2]
    if initial_scale is None:
        # Projected height includes some of the footprint in a downward view.
        native_span = max(extent[2], 0.35 * max(extent), 1e-8)
        scale = (upper[1] - lower[1]) * np.median(depth) / (scene.K[1, 1] * native_span)
    else:
        scale = initial_scale
    return bounds, censored, measured_depth, xy, float(scale)


def _seed_pose(hull, scene, yaw, observations, fixed_scale, axis_factors=(1, 1, 1)):
    """Fit translation and uniform scale to the uncensored silhouette bounds."""
    bounds, censored, measured_depth, xy, scale = observations
    signs = np.array([-1, -1, 1, 1])
    span = max(np.linalg.norm(bounds[2:] - bounds[:2]), 1)
    rotation = pose_matrix(yaw, 0, 0, 0, axis_factors)[:3, :3]
    camera_hull = hull @ (scene.world_to_cam[:3, :3] @ rotation).T
    origin = transform(scene.world_to_cam, np.array([0.0, 0.0, scene.support]))
    camera_xy = scene.world_to_cam[:3, :2]

    def residual(p):
        size = fixed_scale if fixed_scale is not None else scale * np.exp(p[2])
        cam = camera_hull * size + origin + camera_xy @ p[:2]
        z = cam[:, 2]
        uv = cam[:, :2] / np.maximum(z[:, None], NEAR)
        uv = uv * scene.K.diagonal()[:2] + scene.K[:2, 2]
        error = np.r_[uv.min(axis=0), uv.max(axis=0)] - bounds
        error[censored] = np.minimum(error[censored] * signs[censored], 0)
        depth_error = 0.0
        if measured_depth is not None:
            surface_depth = 0.75 * z.min() + 0.25 * z.max()
            depth_error = 0.2 * span * (surface_depth / measured_depth - 1.0)
        return np.r_[error, depth_error, 10 * span * min(z.min() - NEAR, 0)]

    if fixed_scale is None:
        guess = np.r_[xy, 0.0]
        limits = ([-np.inf, -np.inf, -3.0], [np.inf, np.inf, 3.0])
    else:
        guess, limits = xy, (-np.inf, np.inf)
    fit = least_squares(residual, guess, bounds=limits, max_nfev=24)
    size = fixed_scale if fixed_scale is not None else scale * np.exp(fit.x[2])
    return np.r_[yaw, fit.x[:2], np.log(size * np.asarray(axis_factors))]


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #
def solve(vertices, faces, scene_dir, id, *, height=None, free_scale=False,
          support=0.0, init_yaw=None, stretch=False, is_glb=True,
          n_yaw=30, debug=None, _scene=None):
    """Find where the asset stands. Returns a placement dict (see module docstring).

    Input vertices are Y-up for GLB and Z-up when ``is_glb=False``.
    ``height`` fixes the vertical size. With no height the solver estimates scale.
    ``support`` sets the object's base in world metres. ``init_yaw`` seeds the search.
    """
    t0 = time.perf_counter()
    verts0, faces = to_zup_floor(vertices, faces, is_glb=is_glb)
    scene = _scene if _scene is not None else Scene(scene_dir, id, support=support)
    z0 = scene.support
    if not scene.target_area:
        raise ValueError(f"No visible mask for {id!r}")
    if n_yaw < 1:
        raise ValueError("n_yaw must be positive")
    extent = np.ptp(verts0, axis=0)
    if height is not None and (not np.isfinite(height) or height <= 0 or extent[2] <= 0):
        raise ValueError("A positive height requires an asset with positive vertical extent")
    initial_scale = height / extent[2] if height is not None else None
    fixed_scale = None if free_scale else initial_scale
    observations = _mask_observations(scene, extent, initial_scale)
    try:
        hull = verts0[ConvexHull(verts0).vertices]
    except QhullError:
        hull = verts0

    def evaluate(p):
        pose = pose_matrix(p[0], p[1], p[2], z0, np.exp(p[3:]))
        return score_pose(verts0, faces, pose, scene)

    if init_yaw is None:
        yaws = np.linspace(0, 360, n_yaw, endpoint=False)
    else:
        yaws = [float(init_yaw), float(init_yaw) + 180]
    coarse = [_seed_pose(hull, scene, yaw, observations, fixed_scale) for yaw in yaws]
    coarse.sort(key=lambda p: evaluate(p)[0], reverse=True)
    seeds = []
    for p in coarse:
        if all(_yaw_distance(p, q) >= 18 for q in seeds):
            seeds.append(p)
        if len(seeds) == 5:
            break

    def refine(p, *, anisotropic=stretch, fine=False):
        return _refine(evaluate, p, extent, fixed_scale, anisotropic, fine)

    results = [refine(p, anisotropic=False) for p in seeds]
    if stretch:
        results = [refine(p) for p in results]
    results.sort(key=lambda p: evaluate(p)[0], reverse=True)
    best = refine(results[0], fine=True)

    # Turning an asymmetric asset moves its visible features. Compare the
    # turned pose directly and let it also refine from image-aligned placement.
    flipped = best.copy()
    flipped[0] += 180
    relative_scale = np.exp(flipped[3:] - flipped[5])
    opposite = _seed_pose(hull, scene, flipped[0], observations, fixed_scale, relative_scale)
    flip_seed = max((flipped, opposite), key=lambda p: evaluate(p)[0])
    flip_result = refine(flip_seed, fine=True)
    results.extend([best, flipped, flip_result])
    results.sort(key=lambda p: evaluate(p)[0], reverse=True)
    best = results[0]
    runner = next((p for p in results[1:] if _yaw_distance(best, p) >= 10), results[1])

    if debug is not None:
        _write_debug(verts0, faces, best, scene, scene_dir, z0, debug)
    out = _format(best, evaluate(best), z0, id)
    out["runner_up"] = _format(runner, evaluate(runner), z0, id)
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


def _yaw_distance(p, q):
    return abs((p[0] - q[0] + 180) % 360 - 180)


def _refine(evaluate, start, extent, fixed_scale, stretch, fine):
    """Search in world metres, degrees and log scale."""
    adjustable = 0 if fixed_scale is not None else 1
    if stretch:
        adjustable += 2
    p0 = start[:3 + adjustable]
    size = max(extent * np.exp(start[3:]))
    steps = np.array([9.0, 0.07 * size, 0.07 * size] + [0.08] * adjustable)
    if fine:
        steps *= 0.4
    stretch_limits = np.log([1 - STRETCH, 1 + STRETCH])
    max_spread = np.ptp(stretch_limits)

    def unpack(p):
        if adjustable == 0:
            return np.r_[p, start[3:]]
        if not stretch:
            return np.r_[p, p[3], p[3]]
        if fixed_scale is not None:
            base = np.log(fixed_scale)
            return np.r_[p[:3], np.clip(p[3:], base + stretch_limits[0], base + stretch_limits[1]), base]
        scales = p[3:]
        spread = np.ptp(scales)
        # This spread admits a common uniform scale with all axes within ±15%.
        if spread > max_spread:
            centre = (scales.min() + scales.max()) / 2
            scales = centre + (scales - centre) * (max_spread / spread)
        return np.r_[p[:3], scales]

    def objective(p):
        return -evaluate(unpack(p))[0]

    result = minimize(objective, p0, method="Nelder-Mead", options={
        "initial_simplex": np.vstack([p0, p0 + np.diag(steps)]),
        "xatol": 0.001,
        "fatol": 0.00005,
        "maxfev": (320 if fine else 240) if stretch else (190 if fine else 145),
    })
    return unpack(result.x)


def _format(p, score, z0, id):
    _, iou, depth_error = score
    return {
        "id": id,
        "location": [float(p[1]), float(p[2]), z0],
        "yaw_deg": float(p[0] % 360),
        "scale": np.exp(p[3:]).tolist(),
        "iou": iou,
        "depth_error": depth_error,
    }


# --------------------------------------------------------------------------- #
# Debug image
# --------------------------------------------------------------------------- #
def _write_debug(verts0, faces, best, scene, scene_dir, z0, out_path):
    """Photo crop with the mask outline (green) and projected outline (red)."""
    import cv2

    pose = pose_matrix(best[0], best[1], best[2], z0, np.exp(best[3:]))
    uv, z = project(transform(scene.world_to_cam @ pose, verts0), scene.full_K)
    mask = cv2.imread(str(Path(scene_dir) / scene.obj["mask"]), cv2.IMREAD_GRAYSCALE)
    full_size = (scene.full_w, scene.full_h)
    if mask.shape[::-1] != full_size:
        mask = cv2.resize(mask, full_size, interpolation=cv2.INTER_NEAREST_EXACT)
    x, y, w, h = cv2.boundingRect(mask)
    # Include both the target and visible projection in the crop.
    on_screen = np.clip(uv[z >= NEAR], [0, 0], full_size)
    lower, upper = np.array([x, y]), np.array([x + w, y + h])
    if len(on_screen):
        lower = np.minimum(lower, np.floor(on_screen.min(axis=0)).astype(int))
        upper = np.maximum(upper, np.ceil(on_screen.max(axis=0)).astype(int))
    margin = max(12, int(np.max(upper - lower) * 0.12))
    x0, y0 = np.maximum(0, lower - margin)
    x1, y1 = np.minimum(full_size, upper + margin)
    crop_w, crop_h = x1 - x0, y1 - y0
    size = (DEBUG_W, max(1, round(crop_h * DEBUG_W / crop_w)))
    uv = (uv - [x0, y0]) * (np.array(size) / [crop_w, crop_h])
    proj_mask, _ = _fast_depth_raster(uv, z, faces, *size)

    photo = Path(scene_dir) / scene.photo if scene.photo else None
    bg = cv2.imread(str(photo)) if photo and photo.is_file() else None
    if bg is None:
        bg = np.full((size[1], size[0], 3), 60, np.uint8)
    else:
        if bg.shape[1::-1] != full_size:
            bg = cv2.resize(bg, full_size, interpolation=cv2.INTER_AREA)
        bg = cv2.resize(bg[y0:y1, x0:x1], size, interpolation=cv2.INTER_LINEAR)

    mask = cv2.resize(mask[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST_EXACT)
    _draw_outline(bg, mask > 127, (0, 220, 0), 4)
    _draw_outline(bg, proj_mask, (0, 0, 220), 2)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), bg):
        raise OSError(f"Could not write debug image to {out_path}")


def _draw_outline(img, mask, colour, thickness):
    import cv2

    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, colour, thickness, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Intersections between placed meshes
# --------------------------------------------------------------------------- #
def intersections(meshes, samples=20000):
    """Estimate overlap of placed meshes from their upright oriented boxes.

    Each mesh is a ``(vertices_world, faces)`` tuple. Returns ``{"a", "b", "volume"}``
    entries for pairs with positive box overlap in cubic metres. The estimate
    uses the exact rectangle intersection. ``samples`` is accepted for compatibility.
    """
    import cv2

    meshes = [np.asarray(vertices, float) for vertices, _ in meshes]
    if not meshes:
        return []
    # A common local origin keeps OpenCV's float32 rectangle coordinates precise.
    origin = meshes[0][0, :2]
    boxes = []
    for v in meshes:
        rectangle = cv2.minAreaRect((v[:, :2] - origin).astype(np.float32))
        boxes.append((v[:, 2].min(), v[:, 2].max(), rectangle))

    out = []
    for i, (low_a, high_a, rect_a) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            low_b, high_b, rect_b = boxes[j]
            height = min(high_a, high_b) - max(low_a, low_b)
            if height <= 0 or min(rect_a[1]) <= 0 or min(rect_b[1]) <= 0:
                continue
            _, polygon = cv2.rotatedRectangleIntersection(rect_a, rect_b)
            if polygon is not None:
                area = cv2.contourArea(cv2.convexHull(polygon))
                if area > 0:
                    out.append({"a": i, "b": j, "volume": float(area * height)})
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(prog="production.place",
                                 description="Place one asset in a scene by silhouette matching.")
    ap.add_argument("asset", help="GLB file, or .npz with vertices/faces")
    ap.add_argument("scene_dir")
    ap.add_argument("--id", required=True, help="object id to place")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--height", type=float, help="target world height in metres")
    g.add_argument("--free-scale", action="store_true", help="let uniform scale float")
    ap.add_argument("--support", type=float, default=0.0, help="world z the asset stands on")
    ap.add_argument("--init-yaw", type=float, default=None, help="starting yaw in degrees")
    ap.add_argument("--stretch", action="store_true",
                    help="allow per-axis scale within +-15%%")
    ap.add_argument("--n-yaw", type=int, default=30, help="coarse yaw samples (24-36)")
    ap.add_argument("--debug", type=Path, default=None, help="write a debug overlay PNG")
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args(argv)

    is_glb = Path(a.asset).suffix.lower() != ".npz"
    verts, faces = load_asset(a.asset)
    result = solve(verts, faces, a.scene_dir, a.id, height=a.height,
                   free_scale=a.free_scale, support=a.support, init_yaw=a.init_yaw,
                   stretch=a.stretch, is_glb=is_glb, n_yaw=a.n_yaw, debug=a.debug)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(f"PLACE_OK id={a.id} iou={result['iou']:.3f} "
          f"depth_err={result['depth_error']:.3f} seconds={result['seconds']}")
    return 0


if __name__ == "__main__":
    import cv2

    cv2.setNumThreads(1)
    sys.exit(main())

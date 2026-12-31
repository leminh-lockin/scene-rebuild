"""Split an image into structure (ground, walls), objects, residual background and sky."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from ..geometry.camera import backproject, rays, world_from_ground
from ..geometry.mesh import normals_from_points
from ..geometry.planes import extract_planes

K3 = np.ones((3, 3), np.uint8)


@dataclass
class Layout:
    points: np.ndarray            # camera space
    normals: np.ndarray
    valid: np.ndarray             # False = sky / no geometry
    planes: list                  # structural only; planes[0] is ground if has_ground
    has_ground: bool
    cam_to_world: np.ndarray
    objects: list = field(default_factory=list)   # disjoint boolean masks
    structure: np.ndarray | None = None           # (H,W) index into planes, -1 elsewhere


def find_structure(points, normals, valid):
    """Bounding planes only: a plane with much of the scene behind it is furniture, not a wall."""
    planes = extract_planes(points, normals, valid)
    up = np.array([0.0, -1.0, 0.0])
    z = points[..., 2]
    lower = [p for p in planes if p.normal @ up > np.cos(np.radians(50))]
    ground = None
    if lower:
        def below(p):  # share of the scene underneath: 0 for the true ground
            return ((points @ p.normal + p.offset < -0.03 * z) & valid).sum() / valid.sum()
        ok = [p for p in lower if below(p) < 0.05] or lower
        ground = max(ok, key=lambda p: p.inliers.sum())
        ground.kind = "ground"
        up = ground.normal
    out = [ground] if ground is not None else []
    for p in planes:
        if p is ground:
            continue
        c = abs(p.normal @ up)
        behind = ((points @ p.normal + p.offset < -0.04 * z) & valid).sum() / valid.sum()
        if behind > 0.05:
            continue
        if c < np.sin(np.radians(12)):
            p.kind = "wall"
        elif p.normal @ up < -np.cos(np.radians(15)):
            p.kind = "ceiling"
        else:
            continue
        out.append(p)
    return out, ground is not None, up


def _lab(rgb):
    return cv2.cvtColor((rgb / 255).astype(np.float32), cv2.COLOR_RGB2LAB)


def _supports(a, b, up_cam, points):
    """True if part masks a, b look like one built object by the way they are stacked."""
    ha, hb = points[a] @ up_cam, points[b] @ up_cam
    if np.median(ha) > np.median(hb):
        a, b, ha, hb = b, a, hb, ha          # a is the lower part
    if np.percentile(ha, 90) > np.median(hb):
        return False                         # side by side, not stacked
    wa, wb = (np.ptp(np.percentile(points[m][:, 0], (3, 97))) for m in (a, b))
    if np.ptp(np.percentile(ha, (5, 95))) < 0.08 * wa:
        return False                         # a slab (pavement, rug) is ground, not a base
    leg = wa < 0.35 * wb                     # leg or pole under something wider
    storey = 0.6 * wa < wb < 1.1 * wa        # upper storey nearly as wide as the lower one
    return leg or storey


def group_masks(masks, scores, free, points, normals, rgb, min_area, up_cam):
    """Turn part-level SAM masks into whole-object masks.

    Parts join when they touch in 3D and either look alike or one sits inside the other's
    convex hull (a drawer in a cabinet). Different-looking contact (vase on table) stays apart.
    """
    h, w = free.shape
    cand = []
    for i in np.argsort([-m.sum() for m in masks]):
        m = masks[i] & free
        if m.sum() < min_area or m.sum() < 0.5 * masks[i].sum():
            continue
        cand.append(m)
    # A mask that swallows several well separated parts is kept: large-first painting then lets
    # contained parts refine it, and containment merges them back.
    label = np.full((h, w), -1, np.int32)
    for i, m in enumerate(cand):
        label[m] = i
    parts = []
    for i in range(len(cand)):
        cc, n = ndimage.label(label == i)
        if n == 0:
            continue
        sizes = np.bincount(cc.ravel())[1:]
        parts += [(cc == j + 1, i) for j in range(n) if sizes[j] >= max(20, 0.25 * min_area)]
    lost = free & ~np.any([p for p, _ in parts], axis=0) if parts else free
    cc, n = ndimage.label(ndimage.binary_opening(lost, K3))
    sizes = np.bincount(cc.ravel())
    parts += [(cc == j, None) for j in range(1, n + 1) if sizes[j] >= min_area]
    if not parts:
        return []
    lab = _lab(rgb)
    z = points[..., 2]
    med = np.array([np.median(lab[p], axis=0) for p, _ in parts])
    area = np.array([p.sum() for p, _ in parts])
    root = list(range(len(parts)))

    def find(a):
        while root[a] != a:
            a = root[a]
        return a

    ids = np.full((h, w), -1, np.int32)
    for i, (p, _) in enumerate(parts):
        ids[p] = i
    hulls = {}

    def hull(i):
        if i not in hulls:
            c = cv2.convexHull(np.argwhere(parts[i][0])[:, ::-1].astype(np.int32))
            hulls[i] = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), c, 1).astype(bool)
        return hulls[i]

    r = 3  # SAM leaves thin unlabelled seams between touching parts
    pairs = {}
    for dy, dx in ((0, r), (r, 0), (r, r), (r, -r)):
        a = ids[:h - dy, max(0, -dx):w - max(0, dx)]
        b = ids[dy:, max(0, dx):w - max(0, -dx)]
        za = z[:h - dy, max(0, -dx):w - max(0, dx)]
        zb = z[dy:, max(0, dx):w - max(0, -dx)]
        t = (a >= 0) & (b >= 0) & (a != b)
        for i, j, gap in zip(a[t], b[t], np.abs(za[t] - zb[t]) / np.minimum(za[t], zb[t])):
            pairs.setdefault((min(i, j), max(i, j)), []).append(gap)
    for (i, j), gaps in pairs.items():
        gaps = np.array(gaps)
        if len(gaps) < 6 or np.mean(gaps < 0.1) < 0.5:
            continue
        close = np.mean(gaps < 0.02) >= 0.5  # a leg may stand well behind the edge it carries
        chroma = np.linalg.norm(med[i, 1:] - med[j, 1:])
        alike = chroma < 9 and abs(med[i, 0] - med[j, 0]) < 28
        s, b = (i, j) if area[i] < area[j] else (j, i)
        inside = (parts[s][0] & hull(b)).sum() / area[s] > 0.6
        if close and (alike or inside) or _supports(parts[i][0], parts[j][0], up_cam, points):
            root[find(i)] = find(j)
    # pieces of one SAM mask split by a nearer object (legs behind a vase) belong together
    for i in range(len(parts)):
        for j in range(i):
            if parts[i][1] is not None and parts[i][1] == parts[j][1]:
                root[find(i)] = find(j)
    groups = {}
    for i, (p, _) in enumerate(parts):
        g = groups.setdefault(find(i), np.zeros((h, w), bool))
        g |= p
    out = [ndimage.binary_closing(g, K3, iterations=2) & free for g in groups.values()]
    out = sorted((g for g in out if g.sum() >= min_area), key=lambda g: -g.sum())
    taken = np.zeros((h, w), bool)
    for g in out:
        g &= ~taken
        taken |= g
    return out


def analyse(perc, min_object_frac=0.0015):
    depth, valid, K, rgb = perc["depth"], perc["valid"], perc["K"], perc["rgb"]
    h, w = depth.shape
    pts = backproject(depth, K)
    nrm = normals_from_points(np.stack([cv2.GaussianBlur(pts[..., i], (0, 0), 1.0) for i in range(3)], -1))
    planes, has_ground, up = find_structure(pts, nrm, valid)
    if has_ground:
        T = world_from_ground(planes[0].normal, planes[0].offset)
    else:
        T = world_from_ground(up, np.percentile((pts @ -up)[valid], 98) if valid.any() else 1.0)
    z = depth
    dist = np.stack([np.abs(pts @ p.normal + p.offset) / np.maximum(z, 1e-6) for p in planes], -1) \
        if planes else np.full((h, w, 1), np.inf)
    near = dist.min(-1)
    structure = np.where(valid & (near < 0.012), dist.argmin(-1), -1)
    # SAM keeps thin contact regions on the right side: a mask that is mostly structure is structure
    on = structure >= 0
    keep = np.zeros((h, w), bool)
    for m in perc["masks"]:
        a = (m & valid).sum()
        if a and (m & on).sum() < 0.35 * a:
            keep |= m
    free = valid & (keep | ~on)
    for m in perc["masks"]:
        a = (m & valid).sum()
        if a and (m & on).sum() > 0.7 * a:
            free &= ~(m & (near < 0.03))
    free = ndimage.binary_opening(free, K3)
    objects = group_masks(perc["masks"], perc["scores"], free, pts, nrm, rgb, min_object_frac * h * w, up)
    absorb_leftovers(objects, valid & (structure < 0) & ~np.any(objects, axis=0) if objects else None, z)
    lay = Layout(pts, nrm, valid, planes, has_ground, T, objects)
    taken = np.any(objects, axis=0) if objects else np.zeros((h, w), bool)
    lay.structure = np.where(free | taken, -1, structure)
    return lay


def absorb_leftovers(objects, left, z):
    """Give unexplained scraps (tyres, thin trims) to the object they touch at the same depth."""
    if not objects:
        return
    owner = np.full(left.shape, -1)
    for i, m in enumerate(objects):
        owner[m] = i
    area = [m.sum() for m in objects]
    cc, n = ndimage.label(left)
    for j, sl in enumerate(ndimage.find_objects(cc), 1):
        sl = tuple(slice(max(0, a.start - 4), a.stop + 4) for a in sl)
        c = cc[sl] == j
        size = c.sum()
        if size < 8:
            continue
        ring = cv2.dilate(c.astype(np.uint8), K3, iterations=3).astype(bool) & (owner[sl] >= 0)
        ring &= np.abs(z[sl] - np.median(z[sl][c])) < 0.08 * np.median(z[sl][c])
        if ring.sum() < 6:
            continue
        ids, cnt = np.unique(owner[sl][ring], return_counts=True)
        i = ids[cnt.argmax()]
        if size < 0.5 * area[i]:
            objects[i][sl] |= c


def is_background(mask, lay, K):
    """Scenery (building mass, far relief) rather than a movable thing."""
    h, w = mask.shape
    q = (lay.points[mask] @ lay.cam_to_world[:3, :3].T + lay.cam_to_world[:3, 3])
    lo, hi = np.percentile(q, 5, axis=0), np.percentile(q, 95, axis=0)
    if hi[2] - lo[2] < 0.08 * np.max(hi[:2] - lo[:2]) and hi[2] < 0.1 * lay.cam_to_world[2, 3]:
        return True                          # kerb, pavement, rug
    cam_h = lay.cam_to_world[2, 3]
    if lay.has_ground and (~lay.valid).mean() > 0.005 and hi[2] - lo[2] > cam_h and np.max(hi[:2] - lo[:2]) > 4 * cam_h:
        return True                          # building-sized, under an open sky
    border = mask[0].sum() + mask[:, 0].sum() + mask[:, -1].sum()
    return mask.mean() > 0.12 or border > 0.12 * np.sqrt(mask.sum()) * 4


def structure_depth(lay, K, shape):
    """Nearest structural plane along every ray, and its index: the empty stage."""
    h, w = shape
    if not lay.planes:
        return np.full((h, w), np.inf), np.full((h, w), -1)
    r = rays(K, w, h)
    d = np.stack([p.depth(r) for p in lay.planes], -1)
    i = d.argmin(-1)
    return d.min(-1), i

"""Editable building masses from one wall plane. Distances use the scene's units."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from scipy import ndimage, signal

from ..geometry.camera import invert_rigid, project, rays, transform
from ..geometry.mesh import Mesh

UP = np.array([0., 0., 1.])


class WallFrame(NamedTuple):
    origin: np.ndarray
    along: np.ndarray
    normal: np.ndarray


@dataclass
class Window:
    u0: float
    u1: float
    z0: float
    z1: float
    lit: bool
    inferred: bool = False

    def __iter__(self):
        return iter((self.u0, self.u1, self.z0, self.z1, self.lit))

    def __getitem__(self, index):
        return tuple(self)[index]

    def __len__(self):
        return 5


@dataclass
class Building:
    x0: float
    x1: float
    height: float
    depth_guess: float
    storeys: int
    windows: list[Window]
    wall_color: tuple[float, float, float]  # sRGB 0..1
    confidence: float
    height_cut: bool = False


@dataclass
class WindowMesh(Mesh):
    lit: bool = False
    inferred: bool = False


class BuildingMeshes(NamedTuple):
    body: Mesh
    windows: list[WindowMesh]


@dataclass
class _Texture:
    """Rows increase with world Z, columns with distance along the wall."""
    x0: float
    step: float
    rgb: np.ndarray
    wall: np.ndarray
    hidden: np.ndarray
    sky: np.ndarray
    cut: np.ndarray
    quality: np.ndarray


def _frame(normal, offset, T):
    # Put the origin under the camera's perpendicular projection onto the wall.
    # Small deviations from vertical in the fitted plane should not tilt the boxes.
    n = T[:3, :3] @ normal
    horizontal = np.linalg.norm(n[:2])
    if horizontal < 1e-6:
        raise ValueError("Expected a wall, got a horizontal plane")
    facing = np.r_[n[:2], 0.] / horizontal
    origin = T[:3, 3].copy()
    origin[2] = 0
    origin -= facing * ((offset - n[2] * T[2, 3]) / horizontal)
    return WallFrame(origin, np.cross(UP, facing), facing)


def _rectify(rgb, depth, wall_mask, normal, offset, K, T, sky_mask, frame):
    h, w = depth.shape
    # The long axis of a pixel footprint grows as the view approaches grazing.
    # Use camera height as a scale cue for reconstructions with arbitrary units.
    limit = np.clip(0.16 * T[2, 3], 0.04, 0.20)
    focal = min(K[0, 0], K[1, 1])
    directions = rays(K, w, h)[wall_mask]
    den = -directions @ normal
    incidence = den / np.linalg.norm(directions, axis=1)
    with np.errstate(divide="ignore"):
        z = offset / den
        footprint = z / (focal * incidence)
    keep = (incidence >= 0.16) & (footprint <= limit)
    points = transform(T, directions[keep] * z[keep, None])
    points = points[points[:, 2] > 0]
    if not len(points):
        return None
    u = (points - frame.origin) @ frame.along
    step = np.percentile(footprint[keep], 20)
    # Bound memory even when a tiny nearby patch sets the sampling rate.
    step = max(step, np.ptp(u) / 2048, points[:, 2].max() / 1536)
    x0 = u.min() - step / 2
    cols = int(np.ceil(np.ptp(u) / step)) + 1
    rows = int(np.ceil(points[:, 2].max() / step)) + 4
    x = x0 + (np.arange(cols) + 0.5) * step
    height = (np.arange(rows) + 0.5) * step

    # Inverse sample the actual fitted plane, including its small lean, so that
    # the texture has no holes from forward splatting. Keep the same u and Z.
    slope = (T[:3, :3] @ normal)[2] / np.linalg.norm((T[:3, :3] @ normal)[:2])
    base = frame.origin + x[:, None] * frame.along
    world = base + height[:, None, None] * (UP - slope * frame.normal)
    camera = transform(invert_rigid(T), world)
    uv, z = project(camera, K)
    incidence = offset / np.linalg.norm(camera, axis=-1)
    footprint = z / (focal * incidence)
    valid = (z > 0) & (incidence >= 0.16) & (footprint <= limit)
    inside = valid & (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    # OpenCV's remap coordinates place pixel centres at integers.
    coords = (uv - 0.5).astype(np.float32)
    coords[~inside] = -1

    def sample(image):
        return cv2.remap(image, coords, None, cv2.INTER_NEAREST)

    sky = sample(sky_mask.astype(np.uint8)).astype(bool)
    measured = sample(depth)
    near = (measured > 0) & (measured < 0.95 * z)
    wall = inside & sample(wall_mask.astype(np.uint8)).astype(bool) & ~sky & ~near
    hidden = inside & ~sky & ~wall & ((measured <= 1.03 * z) | ~np.isfinite(measured))
    cut = valid & (uv[..., 1] < 0)
    quality = incidence / (1 + footprint / limit + z / (20 * max(T[2, 3], 0.1)))
    return _Texture(x0, step, sample(rgb), wall, hidden, sky, cut, quality)


def _roof(texture):
    """Per-column upper wall edge and evidence immediately above it."""
    wall = texture.wall
    top = np.where(wall.any(axis=0), len(wall) - wall[::-1].argmax(axis=0), 0)
    cols = np.arange(wall.shape[1])
    # Allow a small gap for trim or a slightly eroded wall mask.
    above = np.minimum(top + np.arange(4)[:, None], len(wall) - 1)
    sky = texture.sky[above, cols].any(axis=0)
    cut = texture.cut[above, cols].any(axis=0) & ~sky
    return top, sky, cut


def _splits(texture, top, cut):
    """Compare bands on either side of a possible party wall."""
    wall = texture.wall
    active = np.flatnonzero(top)
    if not len(active):
        return []
    start, end = active[0], active[-1] + 1
    height = np.median(top[active])
    band = max(4, int(0.13 * height))
    if end - start < 2 * band:
        return [start, end]
    # Compare the same elevations across the seam. A window edge can dominate
    # a column's median even though the masonry between storeys matches.
    strip = max(2, band // 2)
    coverage = ndimage.uniform_filter1d(wall.astype(np.float32), strip, axis=1)
    rgb = ndimage.uniform_filter1d(texture.rgb * wall[..., None], strip, axis=1, output=np.float32)
    rgb /= np.maximum(coverage[..., None], 0.01)
    difference = np.linalg.norm(rgb[:, strip:] - rgb[:, :-strip], axis=2)
    shared = (coverage[:, strip:] > 0.5) & (coverage[:, :-strip] > 0.5)
    color = np.zeros(wall.shape[1])
    for i in np.flatnonzero(shared.sum(axis=0) > 0.25 * height):
        color[i + (strip + 1) // 2] = np.percentile(difference[shared[:, i], i], 25) / 24

    # Interpolate across gaps in the silhouette before looking for roof steps.
    columns = np.arange(start, end)
    roof = np.interp(columns, active, top[active])
    roof = ndimage.grey_closing(roof, size=band)
    roof = ndimage.grey_opening(roof, size=2 * band)
    roof = ndimage.median_filter(roof, size=band // 2 * 2 + 1)
    clipped = np.interp(columns, active, cut[active])
    profile = np.column_stack([roof, clipped])
    smooth = ndimage.uniform_filter1d(profile, band, axis=0)
    # Two cropped rooflines carry no evidence of a change in building height.
    roof_step = np.abs(smooth[band:, 0] - smooth[:-band, 0]) / max(5, 0.09 * height)
    roof_step *= 1 - np.minimum(smooth[band:, 1], smooth[:-band, 1])
    first = start + (band + 1) // 2
    strength = np.maximum(color[first:first + len(roof_step)], roof_step)
    peaks, _ = signal.find_peaks(strength, height=1, prominence=0.5, distance=band)
    cuts = first + peaks
    return [start, *cuts[(cuts >= start + band) & (cuts <= end - band)], end]


def _rectangles(rgb, wall, color):
    """Find filled, contrasting rectangles, in bottom-up texture coordinates."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    level = color @ [0.299, 0.587, 0.114]
    h, w = wall.shape
    boxes = []
    for lit in (False, True):
        contrast = gray - level if lit else level - gray
        threshold = max(24, 0.2 * level) if lit else max(11, 0.14 * level)
        mask = wall & (contrast > threshold)
        # Remove thin trim and bridges between adjacent windows.
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, z, width, height, area in stats[1:]:
            if min(width, height) < 4 or area < 0.70 * width * height:
                continue
            if width > 0.65 * w or height > 0.5 * h or not 0.25 < width / height < 4:
                continue
            boxes.append((x, z, width, height, lit))
    return boxes


def _axis(centers, size, occlusion):
    """Fit equally spaced centres to repeated detections along one axis."""
    values = np.sort(centers)
    groups = np.split(values, np.flatnonzero(np.diff(values) > 0.55 * size) + 1)
    positions = np.array([np.median(group) for group in groups])
    if len(positions) < 2:
        return positions
    gaps = np.diff(positions)
    pitch = np.percentile(gaps, 25)
    # With just two observed positions, an occluder midway between them
    # can account for a double gap. Require room for a pane on either side.
    if len(positions) == 2 and pitch > 2.5 * size:
        middle = round(positions.mean())
        if occlusion[middle] > 0.25:
            pitch /= 2
    indices = np.r_[0, np.cumsum(np.maximum(1, np.rint(gaps / pitch).astype(int)))]
    slope, intercept = np.polyfit(indices, positions, 1)
    if slope < size or np.max(np.abs(positions - (intercept + slope * indices))) > 0.3 * size:
        return positions
    # Continue the lattice into the margins. Only cells with evidence of
    # occlusion will be retained there.
    first = int(np.ceil((size / 2 - intercept) / slope))
    last = int(np.floor((len(occlusion) - size / 2 - intercept) / slope))
    return intercept + slope * np.arange(first, last + 1)


def _windows(rgb, wall, hidden, color, x0, step):
    boxes = _rectangles(rgb, wall, color)
    if not boxes:
        return [], 0
    x, z, widths, heights, lit = np.array(boxes).T
    # Sills and pieces of occluded windows are often more numerous than
    # whole panes. Estimate size from the larger half of the candidates.
    areas = widths * heights
    large = areas >= np.median(areas)
    width, height = np.median(widths[large]), np.median(heights[large])
    cx, cz = x + widths / 2, z + heights / 2
    # Reject outliers before fitting the lattice, including long cast shadows.
    similar = ((widths >= 0.55 * width) & (widths <= 1.7 * width) &
               (heights >= 0.55 * height) & (heights <= 1.7 * height))
    if not similar.any():
        return [], 0
    cols = _axis(cx[similar], width, hidden.mean(axis=0))
    rows = _axis(cz[similar], height, hidden.mean(axis=1))
    if not len(cols) or not len(rows):
        return [], 0
    # Keep a strip of masonry between panes even if a noisy grid fit failed.
    if len(cols) > 1:
        width = min(width, 0.95 * np.diff(cols).min())
    if len(rows) > 1:
        height = min(height, 0.95 * np.diff(rows).min())
    observed = {}
    for i in np.flatnonzero(similar):
        col, row = np.argmin(abs(cols - cx[i])), np.argmin(abs(rows - cz[i]))
        if abs(cols[col] - cx[i]) < 0.45 * width and abs(rows[row] - cz[i]) < 0.45 * height:
            observed[row, col] = bool(lit[i])

    windows = []
    storeys = 0
    for row, center_z in enumerate(rows):
        before = len(windows)
        for col, center_x in enumerate(cols):
            left, right = center_x - width / 2, center_x + width / 2
            bottom, top = center_z - height / 2, center_z + height / 2
            if left <= 0 or bottom <= 0 or right >= wall.shape[1] or top >= wall.shape[0]:
                continue
            region = hidden[round(bottom):round(top), round(left):round(right)]
            inferred = region.mean() >= 0.35
            if (row, col) not in observed and (len(observed) < 3 or not inferred):
                continue
            windows.append(Window(x0 + left * step, x0 + right * step,
                                  bottom * step, top * step, observed.get((row, col), False), inferred))
        storeys += len(windows) > before
    return windows, storeys


def extract_buildings(rgb, depth, wall_mask, normal, offset, K, cam_to_world, sky_mask):
    """Return (buildings, frame) for a camera-space plane normal @ point + offset = 0.

    The frame's normal faces the camera and along × up = normal. Window coordinates
    are absolute in this frame, just like x0 and x1. A cut height is a lower bound.
    """
    normal = np.asarray(normal, float)
    scale = np.linalg.norm(normal)
    if not scale or not offset:
        raise ValueError("Expected a nonzero wall normal and offset")
    normal = normal * np.sign(offset) / scale
    offset = abs(offset) / scale
    frame = _frame(normal, offset, cam_to_world)
    texture = _rectify(rgb, depth, wall_mask, normal, offset, K, cam_to_world, sky_mask, frame)
    if texture is None:
        return [], frame
    top, sky, cut = _roof(texture)
    splits = _splits(texture, top, cut)
    buildings = []
    for start, end in zip(splits, splits[1:]):
        section = slice(start, end)
        visible = top[section] > 0
        if not visible.any():
            continue
        roof = sky[section] & visible
        height_cut = cut[section].sum() > roof.sum()
        if height_cut:
            height = top[section][cut[section]].max()
        elif roof.any():
            height = int(round(np.median(top[section][roof])))
        else:
            height = int(np.percentile(top[section][visible], 90))
        region = np.s_[:height, section]
        wall = texture.wall[region]
        if wall.sum() < 16:
            continue
        rgb = texture.rgb[region]
        color = np.median(rgb[wall], axis=0)
        x0 = texture.x0 + start * texture.step
        x1 = texture.x0 + end * texture.step
        windows, storeys = _windows(rgb, wall, texture.hidden[region], color, x0, texture.step)
        height *= texture.step
        confidence = texture.quality[region][wall].mean() * np.sqrt(wall.mean())
        if height_cut or not roof.any():
            confidence *= 0.7
        buildings.append(Building(x0, x1, height, min(x1 - x0, height),
                                  max(1, storeys), windows, tuple(color / 255),
                                  float(confidence), bool(height_cut)))
    return buildings, frame


def _body(building, frame, recess):
    """Tessellate the front at window edges and bridge each change in depth."""
    x0, x1 = building.x0, building.x1
    xs = np.unique([x0, x1] + [x for win in building.windows for x in win[:2]])
    zs = np.unique([0., building.height] + [z for win in building.windows for z in win[2:4]])
    inset = np.zeros((len(zs) - 1, len(xs) - 1), bool)
    for left, right, bottom, top, _ in building.windows:
        i, j = np.searchsorted(xs, [left, right])
        k, l = np.searchsorted(zs, [bottom, top])
        inset[k:l, i:j] = True

    vertices, faces = {}, []

    def vertex(i, j, depth):
        return vertices.setdefault((xs[i], zs[j], depth), len(vertices))

    def quad(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    # Front cells run counter-clockwise. A reveal joins an inset cell to a
    # flush neighbour. The back is a fan so its rim shares every side vertex.
    back = building.depth_guess
    center = vertices.setdefault(((x0 + x1) / 2, building.height / 2, back), len(vertices))
    for j, i in np.ndindex(inset.shape):
        depth = recess if inset[j, i] else 0.
        corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        quad(*(vertex(*p, depth) for p in corners))
        neighbors = [(j - 1, i), (j, i + 1), (j + 1, i), (j, i - 1)]
        for edge, (row, col) in enumerate(neighbors):
            p, q = corners[edge], corners[(edge + 1) % 4]
            outside = not (0 <= row < inset.shape[0] and 0 <= col < inset.shape[1])
            if outside:
                quad(vertex(*q, depth), vertex(*p, depth), vertex(*p, back), vertex(*q, back))
                faces.append((vertex(*q, back), vertex(*p, back), center))
            elif inset[j, i] and not inset[row, col]:
                quad(vertex(*q, depth), vertex(*p, depth), vertex(*p, 0.), vertex(*q, 0.))

    x, z, depth = np.array(list(vertices)).T
    points = frame.origin + x[:, None] * frame.along + z[:, None] * UP - depth[:, None] * frame.normal
    colors = np.tile(building.wall_color, (len(points), 1))
    return Mesh(points, np.asarray(faces, np.int32), colors=colors)


def to_meshes(buildings, frame):
    """Return one (body, windows) group per building, with world-space vertices."""
    frame = WallFrame(*frame)
    groups = []
    for building in buildings:
        recess = min(0.025 * building.height, 0.1 * building.depth_guess)
        body = _body(building, frame, recess)
        windows = []
        for win in building.windows:
            left, right, bottom, top, lit = win
            base = frame.origin - 0.9 * recess * frame.normal
            points = np.array([base + x * frame.along + z * UP for x, z in
                               [(left, bottom), (right, bottom), (right, top), (left, top)]])
            color = (1., 0.93, 0.68) if lit else (0.18, 0.22, 0.29)
            windows.append(WindowMesh(points, np.array([[0, 1, 2], [0, 2, 3]], np.int32),
                                      colors=np.tile(color, (4, 1)), lit=lit,
                                      inferred=getattr(win, "inferred", False)))
        groups.append(BuildingMeshes(body, windows))
    return groups

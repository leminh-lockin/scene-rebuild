"""The city floor: wet streets with a glowing grid, water with quays and lamps, parks with paths.

The object is in world coordinates (put it at the origin, no rotation). Street and park level is z = 0,
water is at WATER_Z. Detail falls off with distance from (0, 0).
"""
import math
import random

import bpy
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from . import life
from .life import glow, mat, paint

KINDS = ("street", "water", "park", "mixed")
WATER_Z = -1.2
NEAR, MID = 700.0, 2000.0


def _box_of(extent):
    """A number is the half side of a square around the origin; four numbers are x0, y0, x1, y1."""
    if isinstance(extent, (int, float)):
        return (-extent, -extent, extent, extent)
    return tuple(map(float, extent))


def _inside(p, poly):
    x, y, hit = p[0], p[1], False
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            hit = not hit
    return hit


class Land:
    def __init__(self, kind, water, park):
        self.kind = kind
        self.water = [[tuple(map(float, p)) for p in q] for q in water or [] if len(q) >= 3]
        self.park = [[tuple(map(float, p)) for p in q] for q in park or [] if len(q) >= 3]

    def at(self, p):
        if any(_inside(p, q) for q in self.water):
            return "water"
        if any(_inside(p, q) for q in self.park):
            return "park"
        if self.kind == "water" and not self.water:
            return "water"
        if self.kind == "park" and not self.park:
            return "park"
        return "street"


def _water():
    """Dark, glossy water. The waves are long across the view and short along it, so every light on the
    far bank draws a long broken streak towards the camera."""
    m = bpy.data.materials.get("water|city")
    if m:
        return m
    m = bpy.data.materials.new("water|city")
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.004, 0.012, 0.022, 1)
    bsdf.inputs["Roughness"].default_value = 0.07
    bsdf.inputs["IOR"].default_value = 3.2
    pos = nodes.new("ShaderNodeNewGeometry")
    height = None
    for sx, sy, amp in ((0.06, 0.55, 0.11), (0.3, 1.6, 0.03)):
        squash = nodes.new("ShaderNodeVectorMath")
        squash.operation = "MULTIPLY"
        squash.inputs[1].default_value = (sx, sy, 1)
        links.new(pos.outputs["Position"], squash.inputs[0])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 1.0
        noise.inputs["Detail"].default_value = 1.0
        links.new(squash.outputs[0], noise.inputs["Vector"])
        scaled = nodes.new("ShaderNodeMath")
        scaled.operation = "MULTIPLY"
        scaled.inputs[1].default_value = amp * 6
        links.new(noise.outputs["Fac"], scaled.inputs[0])
        if height is None:
            height = scaled.outputs[0]
        else:
            total = nodes.new("ShaderNodeMath")
            links.new(height, total.inputs[0])
            links.new(scaled.outputs[0], total.inputs[1])
            height = total.outputs[0]
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 1.0
    links.new(height, bump.inputs["Height"])
    links.new(bump.outputs[0], bsdf.inputs["Normal"])
    return m


def _surfaces(M, land, box):
    x0, y0, x1, y1 = box
    pts, edges = [], []
    rect = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    clipped = [[(min(max(x, x0), x1), min(max(y, y0), y1)) for x, y in q] for q in land.water + land.park]
    for poly in [rect] + clipped:
        n = len(pts)
        pts += [Vector(p) for p in poly]
        edges += [(n + i, n + (i + 1) % len(poly)) for i in range(len(poly))]
    verts, _, tris, *_ = delaunay_2d_cdt(pts, edges, [], 0, 1e-4)
    kinds = {"street": (mat("ground", "street"), 0.0), "park": (mat("ground", "park"), 0.0),
             "water": (_water(), WATER_Z)}
    for tri in tris:
        p = [verts[i] for i in tri]
        c = (p[0] + p[1] + p[2]) / 3
        if not (x0 <= c.x <= x1 and y0 <= c.y <= y1):
            continue
        if (p[1] - p[0]).cross(p[2] - p[0]) < 0:
            p = p[::-1]
        material, z = kinds[land.at(c)]
        M.face([(q.x, q.y, z) for q in p], material)


def _quays(M, land, box, rng):
    x0, y0, x1, y1 = box
    stone, frame = mat("body", "concrete"), mat("body", "dark")
    warm = [glow(c, 6.0) for c in ("#ffb060", "#ffd8a0", "#9fd8ff")]
    warm = [glow("#ffb060", 18.0), glow("#ffd8a0", 14.0), warm[2]]
    for poly in land.water:
        for a, b in zip(poly, poly[1:] + poly[:1]):
            a, b = Vector((*a, 0)), Vector((*b, 0))
            length = (b - a).length
            u = (b - a) / max(length, 1e-6)
            side = Vector((-u.y, u.x, 0))
            if land.at((a + b) / 2 + side * 0.5) == "water":
                side = -side
            done = 0.0
            while done < length:
                mid = a + u * done
                far = math.hypot(mid.x, mid.y)
                step = min(12.0 if far < NEAR else (45.0 if far < MID else 200.0), length - done)
                p, q = mid, mid + u * step
                done += step
                c = (p + q) / 2
                if not (x0 < c.x < x1 and y0 < c.y < y1) or land.at(c + side * 0.5) == "water":
                    continue
                low, high = Vector((0, 0, WATER_Z - 1.0)), Vector((0, 0, 0.35))
                M.face([p + low, q + low, q + high, p + high], stone)
                M.face([p + high, q + high, q + side * 0.8 + high, p + side * 0.8 + high], stone)
                if far >= MID:
                    M.box((c.x, c.y, 0.8), (3.0, 3.0, 0.8), warm[rng.randrange(2)])
                    continue
                under = -side * 0.04 + Vector((0, 0, 0.12))
                M.face([p + under, q + under, q + under + Vector((0, 0, 0.12)), p + under + Vector((0, 0, 0.12))],
                       glow("#ffb060", 11.0))
                M.face([p + side * 0.8 + high, q + side * 0.8 + high, q + side * 3.6 + high, p + side * 3.6 + high],
                       paint("#6a5848", 0.15, 0.2))
                posts = max(1, int(step / 7)) if far >= NEAR else 2
                for i in range(posts):
                    r = p.lerp(q, (i + 0.5) / posts) + side * 0.45
                    if far < NEAR:
                        M.tube((r.x, r.y, 0.3), (r.x, r.y, 2.4), 0.09, 0.07, frame, 4)
                        M.box((r.x, r.y, 2.65), (0.45, 0.45, 0.5), warm[0])
                        M.box((r.x, r.y, 2.98), (0.65, 0.65, 0.12), frame)
                    else:
                        M.box((r.x, r.y, 2.0), (1.0, 1.0, 0.9), warm[0])


def _strip(M, land, box, horizontal, c, lo, hi, width, z, material, step):
    """A flat band along one axis, laid in pieces and left out over water and park."""
    t = lo
    while t < hi:
        u = min(t + step, hi)
        mid = ((t + u) / 2, c) if horizontal else (c, (t + u) / 2)
        if box[0] <= mid[0] <= box[2] and box[1] <= mid[1] <= box[3] and land.at(mid) == "street":
            a, b = c - width / 2, c + width / 2
            q = [(t, a), (u, a), (u, b), (t, b)] if horizontal else [(a, t), (b, t), (b, u), (a, u)]
            M.face([(x, y, z) for x, y in q], material)
        t = u


def _lines(rng, lo, hi, spacing):
    c = math.floor(lo / spacing) * spacing
    while c <= hi:
        if c >= lo:
            yield c + rng.uniform(-0.15, 0.15) * spacing
        c += spacing


def _streets(M, land, box, rng):
    x0, y0, x1, y1 = box
    near = (max(x0, -NEAR), max(y0, -NEAR), min(x1, NEAR), min(y1, NEAR))
    lamps = [glow("#ffb765", 1.0), glow("#ffd9a8", 0.6), glow("#9cc8ff", 0.7)]
    far_glow = [glow("#ff9a48", 0.45), glow("#ffc890", 0.3), glow("#7fb0ff", 0.3)]
    head, tail = glow("#fff2d8", 5.0), glow("#ff2a1c", 4.0)
    frame = mat("body", "dark")
    for horizontal in (False, True):
        a, b = (1, 0) if horizontal else (0, 1)
        lo, hi = near[a], near[a + 2]
        for k, c in enumerate(_lines(rng, near[b], near[b + 2], 62.0)):
            main = k % 4 == 1
            w = 20.0 if main else 9.0
            z = 0.03 if horizontal else 0.05
            for s in (-1, 1):
                _strip(M, land, box, horizontal, c + s * w / 2, lo, hi, 0.45, z, lamps[0 if main else 1], 12.0)
                _strip(M, land, box, horizontal, c + s * (w / 2 + 2.0), lo, hi, 2.6, z - 0.01,
                       paint("#23262e", 0.2, 0.3), 12.0)
            _strip(M, land, box, horizontal, c, lo, hi, 0.25, z, glow("#ffb040", 0.5), 9.0)
            if main:
                for s in (-1, 1):
                    _strip(M, land, box, horizontal, c + s * w / 4, lo, hi, 0.18, z, glow("#c8d4e8", 0.35), 6.0)
            for lane in ((-0.36, -0.12, 0.12, 0.36) if main else (-0.22, 0.22)):
                t = lo + rng.uniform(0, 25)
                while t < hi:
                    x, y = (t, c + lane * w) if horizontal else (c + lane * w, t)
                    if land.at((x, y)) == "street" and x0 < x < x1 and y0 < y < y1:
                        size = (4.2, 1.9) if horizontal else (1.9, 4.2)
                        M.box((x, y, 0.55), (*size, 0.8), paint("#1a1e28", 0.2, 0.7), skip=("-z",))
                        ahead = 1 if lane > 0 else -1
                        for end, light in ((ahead, head), (-ahead, tail)):
                            d = end * 2.14
                            M.box((x + (d if horizontal else 0), y + (0 if horizontal else d), 0.6),
                                  (0.12, 1.7, 0.3) if horizontal else (1.7, 0.12, 0.3), light)
                    t += rng.uniform(9, 40 if main else 70)
            t = lo + rng.uniform(0, 20)
            while t < hi:
                for s in (-1, 1):
                    off = c + s * (w / 2 + 0.9)
                    x, y = (t, off) if horizontal else (off, t)
                    if math.hypot(x, y) < 450 and land.at((x, y)) == "street" and x0 < x < x1 and y0 < y < y1:
                        M.tube((x, y, 0), (x, y, 6.0), 0.12, 0.09, frame, 4)
                        M.box((x, y, 6.1), (0.7, 0.7, 0.25), glow("#ffc880", 8.0))
                t += 26.0
            for s in (-1, 1):
                t = lo + rng.uniform(0, 15)
                while t < hi:
                    off = c + s * (w / 2 + 3.6)
                    x, y = (t, off) if horizontal else (off, t)
                    if land.at((x, y)) == "street" and x0 < x < x1 and y0 < y < y1:
                        run = rng.uniform(2.5, 7)
                        colour = rng.choice(("#ffb060", "#ffd8a8", "#ff5a6a", "#5ce6d6", "#8ab0ff", "#ffb060"))
                        M.box((x, y, 1.0), (run, 0.25, 1.1) if horizontal else (0.25, run, 1.1),
                              glow(colour, 0.8), skip=("-z",))
                        M.box((x, y, 1.65), (run + 0.3, 0.7, 0.16) if horizontal else (0.7, run + 0.3, 0.16),
                              frame, skip=("-z",))
                    t += rng.uniform(11, 34)
    for reach, spacing, width, step in ((MID, 130.0, 6.0, 60.0), (20000.0, 320.0, 12.0, 160.0)):
        outer = (max(x0, -reach), max(y0, -reach), min(x1, reach), min(y1, reach))
        inner = NEAR if reach == MID else MID
        for horizontal in (False, True):
            a, b = (1, 0) if horizontal else (0, 1)
            for c in _lines(rng, outer[b], outer[b + 2], spacing):
                spans = [(outer[a], outer[a + 2])]
                if abs(c) < inner:
                    spans = [(outer[a], -inner), (inner, outer[a + 2])]
                for lo, hi in spans:
                    t = lo
                    while t < hi:
                        u = min(t + step * 2, hi)
                        _strip(M, land, box, horizontal, c, t, u, width * rng.uniform(0.5, 1.2),
                               0.06 if horizontal else 0.09, far_glow[rng.randrange(3)], step)
                        t = u + (step if rng.random() < 0.3 else 0.0)
    specks = [glow(c, 2.0) for c in ("#ffb060", "#ffe0b0", "#8fc0ff", "#ff6060", "#60e0d0")]
    for _ in range(5000):
        r, a = NEAR * math.exp(rng.random() * math.log(12.0)), rng.uniform(0, life.TAU)
        x, y = r * math.cos(a), r * math.sin(a)
        if x0 < x < x1 and y0 < y < y1 and land.at((x, y)) == "street":
            s = 1.0 + r / 600
            for _ in range(rng.randint(1, 4)):
                px = min(max(x + rng.uniform(-25, 25), x0 + s), x1 - s)
                py = min(max(y + rng.uniform(-25, 25), y0 + s), y1 - s)
                M.box((px, py, 1.5), (s, s, 2.0),
                      specks[rng.choice((0, 0, 0, 1, 1, 2, 2, 3, 4))], skip=("-z",))


def _parks(M, land, box, rng):
    """Winding lit paths as part of the floor; returns the paths' points for the planting."""
    stone, lamp = glow("#c09868", 1.1), glow("#ffc070", 24.0)
    pool = glow("#e09850", 0.7)
    frame = mat("body", "dark")
    path_cells = set()
    for poly, (ax0, ay0, ax1, ay1) in _park_areas(land, box):
        def open_at(x, y):
            return ax0 <= x <= ax1 and ay0 <= y <= ay1 and _inside((x, y), poly) and land.at((x, y)) == "park"

        paths = []
        for horizontal, span, gap in ((False, ax1 - ax0, 55.0), (True, ay1 - ay0, 70.0)):
            count = max(1, min(8, int(span / gap)))
            for k in range(count):
                c = (ax0 if not horizontal else ay0) + span * (k + 0.5) / count
                paths.append((horizontal, c, rng.uniform(0, 6), rng.uniform(0, 6)))
        for horizontal, c, ph, ph2 in paths:
            lo, hi = (ax0, ax1) if horizontal else (ay0, ay1)

            def point(t):
                off = c + 11 * math.sin(t / 29 + ph) + 5 * math.sin(t / 12 + ph2)
                return Vector((t, off, 0.08)) if horizontal else Vector((off, t, 0.08))

            t, since, n = lo, 0.0, 0
            while t < hi:
                step = 3.0 if math.hypot(*point(t).xy) < NEAR else 15.0
                p, q = point(t), point(min(t + step, hi))
                if open_at(*((p + q) / 2).xy):
                    side = Vector((-(q - p).y, (q - p).x, 0)).normalized() * 1.5
                    M.face([p - side, q - side, q + side, p + side], stone)
                    for r in (p, (p + q) / 2):
                        path_cells.add((int(r.x // 4), int(r.y // 4)))
                    since += step
                    if since >= 9.0:
                        since, n = 0.0, n + 1
                        r = p + side * (1.4 if n % 2 else -1.4)
                        if math.hypot(r.x, r.y) < MID:          # the warm pool under the lamp
                            M.face([(r.x + 3.2 * math.cos(k * math.pi / 3), r.y + 3.2 * math.sin(k * math.pi / 3), 0.09)
                                    for k in range(6)], pool)
                        if math.hypot(r.x, r.y) < NEAR:
                            M.tube((r.x, r.y, 0), (r.x, r.y, 1.6), 0.08, 0.06, frame, 4)
                            M.box((r.x, r.y, 1.85), (0.5, 0.5, 0.5), lamp)
                        else:
                            M.box((r.x, r.y, 1.2), (1.4, 1.4, 0.8), lamp)
                t += step
    return path_cells


def _park_areas(land, box):
    polys = land.park
    if not polys and land.kind == "park":
        polys = [[(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]]
    for poly in polys:
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        area = (max(min(xs), box[0], -MID), max(min(ys), box[1], -MID),
                min(max(xs), box[2], MID), min(max(ys), box[3], MID))
        if area[0] < area[2] and area[1] < area[3]:
            yield poly, area


def _spots(land, box, rng, path_cells):
    """Places to plant, as (x, y, spacing): every park, and a green bank along every shore."""
    def spacing(x, y):
        far = math.hypot(x, y)
        return 6.0 if far < 450 else (9.0 if far < NEAR else 17.0)

    for poly, (ax0, ay0, ax1, ay1) in _park_areas(land, box):
        y = ay0
        while y < ay1:
            step = spacing((ax0 + ax1) / 2, y)
            x = ax0
            while x < ax1:
                step_x = spacing(x, y)
                px, py = x + rng.uniform(-0.45, 0.45) * step_x, y + rng.uniform(-0.45, 0.45) * step
                if (_inside((px, py), poly) and land.at((px, py)) == "park"
                        and (int(px // 4), int(py // 4)) not in path_cells):
                    yield px, py, step_x
                x += step_x
            y += step
    for poly in land.water:
        for a, b in zip(poly, poly[1:] + poly[:1]):
            a, b = Vector(a), Vector(b)
            length = (b - a).length
            u = (b - a) / max(length, 1e-6)
            side = Vector((-u.y, u.x))
            if land.at((a + b) / 2 + side * 0.5) == "water":
                side = -side
            done = 0.0
            while done < length:
                mid = a + u * done
                step = spacing(mid.x, mid.y)
                done += step
                if math.hypot(mid.x, mid.y) > MID:
                    continue
                for off in (6.0, 13.0, 21.0):
                    p = mid + side * (off + rng.uniform(-3, 3)) + u * rng.uniform(-3, 3)
                    if (box[0] < p.x < box[2] and box[1] < p.y < box[3] and land.at(p) != "water"
                            and rng.random() < 0.7):
                        yield p.x, p.y, step


def _planting(root, land, box, rng, path_cells, bloom):
    """Trees of several shapes, houses with tiled roofs and a few pavilions: instances of small meshes."""
    spots = [s for s in _spots(land, box, rng, path_cells) if math.hypot(s[0], s[1]) > 45]
    if not spots:
        return
    if len(spots) > 2600:                       # near ones first; thin the rest evenly
        near = [s for s in spots if math.hypot(s[0], s[1]) < NEAR][:1800]
        far = [s for s in spots if math.hypot(s[0], s[1]) >= NEAR]
        spots = near + rng.sample(far, min(len(far), 2600 - len(near)))
    kinds = [("green", "round"), ("green", "wide"), ("deep", "tall"), ("lime", "round"), ("deep", "wide"),
             (bloom[0], "round"), (bloom[-1], "wide")]
    weights = [28, 24, 16, 10, 16, 7, 4]
    trees = [life.park_tree(kind, i, shape) for i, (kind, shape) in enumerate(kinds)]
    houses = [life.house(i) for i in range(3)]
    pavilion = life.pavilion()
    taken, places = [], {}

    def put(mesh, xyz, yaw, scale):
        places.setdefault(mesh, []).append((xyz, yaw, scale))

    for x, y, step in spots:
        if any((x - a) ** 2 + (y - b) ** 2 < r * r for a, b, r in taken):
            continue
        roll = rng.random()
        if roll < 0.062:
            front = rng.choice((0.0, math.pi / 2)) + rng.uniform(-0.3, 0.3)
            mesh = pavilion if roll >= 0.055 else houses[rng.randrange(3)]
            put(mesh, (x, y, 0), front, rng.uniform(1.0, 1.35))
            taken.append((x, y, 11.0))
        else:
            put(rng.choices(trees, weights)[0], (x, y, 0), rng.uniform(0, life.TAU),
                rng.uniform(0.65, 1.15) * max(1.0, step / 7.0))
    for mesh, where in places.items():
        life.scatter(mesh, where)[0].parent = root


def ground(kind="street", water_polygons=(), park_polygons=(), extent=4000.0, seed=0, bloom=("pink",)):
    """The floor of the city. Polygons are lists of world (x, y). See the module docstring.

    extent: half the side of a square around the origin, or (x0, y0, x1, y1). kind decides what the
    ground is where no polygon is given: kind water or park with no polygon of that sort fills the extent.
    """
    M, rng = life.Mesh(), random.Random(f"{kind}:{seed}")
    land, box = Land(kind, water_polygons, park_polygons), _box_of(extent)
    _surfaces(M, land, box)
    _quays(M, land, box, rng)
    if not (land.kind == "water" and not land.water) and not (land.kind == "park" and not land.park):
        _streets(M, land, box, rng)
    path_cells = _parks(M, land, box, rng)
    root = M.obj(f"ground_{kind}_{seed}", "street")
    _planting(root, land, box, random.Random(f"plant:{seed}"), path_cells, bloom)
    return root

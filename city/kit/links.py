"""Roads, rails and bridges along a smooth curve through world points; light group `street`."""
import math
import random

from mathutils import Vector

from .mega import Builder, TAU, dim, mats

UP = Vector((0, 0, 1))
CAR, BODY_W, BODY_H = 25.0, 3.0, 3.8  # metres
KINDS = ("road", "rail", "footbridge", "arch_bridge", "tube")


class Curve:
    """Catmull-rom through the points, addressed by length in metres."""

    def __init__(self, points):
        p = [Vector(q) for q in points]
        p = [p[0] * 2 - p[1]] + p + [p[-1] * 2 - p[-2]]
        dense = []
        for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
            for i in range(32):
                t = i / 32
                dense.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                                    + (3 * b - a - 3 * c + d) * t ** 3))
        dense.append(p[-2])
        self.pts, self.at = dense, [0.0]
        for a, b in zip(dense, dense[1:]):
            self.at.append(self.at[-1] + (b - a).length)
        self.length = self.at[-1]

    def point(self, s):
        s = min(max(s, 0.0), self.length)
        lo, hi = 0, len(self.at) - 1
        while hi - lo > 1:
            m = (lo + hi) // 2
            lo, hi = (m, hi) if self.at[m] <= s else (lo, m)
        return self.pts[lo].lerp(self.pts[hi], (s - self.at[lo]) / max(self.at[hi] - self.at[lo], 1e-9))

    def frame(self, s):
        """(position, tangent, right, up)"""
        t = (self.point(s + 0.5) - self.point(s - 0.5)).normalized()
        side = t.cross(UP)
        side = side.normalized() if side.length > 1e-6 else Vector((1, 0, 0))
        return self.point(s), t, side, side.cross(t)

    def place(self, s, x, z):
        p, _, side, up = self.frame(s)
        return p + side * x + up * z

    def stations(self, step, a=0.0, b=None, most=240):
        b = self.length if b is None else b
        n = max(min(int(math.ceil((b - a) / step)), most), 1)
        return [a + (b - a) * i / n for i in range(n + 1)]


def _sweep(b, c, section, mat, step=5.0, closed=True, a=0.0, z=None):
    """Extrude a list of (across, up) offsets along the curve."""
    rings = [[c.place(s, x, y) for x, y in section] for s in c.stations(step, a, z)]
    b.loft(rings, mat, closed=closed)
    if closed:
        b.face(rings[0][::-1], mat)
        b.face(rings[-1], mat)


def _strip(b, c, x, z, w, t, mat, step=5.0):
    _sweep(b, c, [(x - w / 2, z - t / 2), (x + w / 2, z - t / 2), (x + w / 2, z + t / 2), (x - w / 2, z + t / 2)], mat, step)


def _box(b, c, s, x, z, length, width, height, mat):
    """A box standing on the deck, its long side along the curve."""
    p, t, side, up = c.frame(s)
    ring = lambda h: [p + side * (x + i * width / 2) + t * (j * length / 2) + up * (z + h)
                      for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    b.loft([ring(0), ring(height)], mat, cap=mat, bottom=mat)


def _person(b, c, s, x, z, rng):
    p = c.place(s, x, z)
    h = rng.uniform(1.55, 1.85)
    mat = rng.choice(("person", "person", "person2"))
    b.path([p, p + Vector((0, 0, h * 0.55)), p + Vector((0, 0, h * 0.82))], [0.17, 0.3, 0.2], mat, sides=5)
    b.blob(p + Vector((0, 0, h * 0.92)), 0.15, mat, rng)


def _piers(b, c, under, width, floor_z, spacing, style="hammer"):
    n = max(int(c.length / spacing), 1)
    for i in range(n):
        s = c.length * (i + 0.5) / n
        p, t, side, _ = c.frame(s)
        top = p.z - under
        if top - floor_z < 1:
            continue
        r = max(width * 0.11, 0.45)
        foot = Vector((p.x, p.y, floor_z))
        neck = Vector((p.x, p.y, max(top - width * 0.55, floor_z + (top - floor_z) * 0.5)))
        b.path([foot, neck], [r * 1.5, r], "pier", sides=8)
        for k in (-1, 1) if style == "fork" else (-1, 0, 1):
            head = Vector((p.x, p.y, top)) + side * (k * width * 0.36)
            b.beam(neck, head, r * 0.75, "pier", r1=r * 0.5, sides=6)
        b.beam(Vector((p.x, p.y, top - 0.2)) - side * width * 0.45, Vector((p.x, p.y, top - 0.2)) + side * width * 0.45,
               r * 0.45, "pier")
        b.path([Vector((p.x, p.y, neck.z - 0.25)), Vector((p.x, p.y, neck.z + 0.25))], r * 1.15, "glow", sides=8)


def _traffic(b, c, x, side, wid, rng):
    """Cars along one lane; side is the driving direction."""
    s = rng.uniform(0, 25)
    while s < c.length - 5:
        ln = rng.choice((4.2, 4.6, 4.4, 7.5))
        _box(b, c, s, x, 0.35, ln, wid, 0.65, rng.choice(("car", "car", "car2")))
        _box(b, c, s - side * ln * 0.05, x, 1.0, ln * 0.55, wid * 0.88, 0.5, "glass")
        for j in (-1, 1):
            _box(b, c, s + side * ln / 2, x + j * wid * 0.3, 0.55, 0.2, wid * 0.3, 0.3, "head")
            _box(b, c, s - side * ln / 2, x + j * wid * 0.3, 0.6, 0.2, wid * 0.3, 0.24, "tail")
            _box(b, c, s - side * ln * 0.95, x + j * wid * 0.3, 0.55, ln * 0.8, 0.09, 0.07, "trail")
        _box(b, c, s, x + wid / 2, 0.45, ln * 0.8, 0.04, 0.08, "trail")
        s += ln + rng.expovariate(1 / 9) + 3


def _soffit(b, c, half, z, rng):
    """A softly lit underside: two glowing bays between dark ribs and a spine."""
    for k in (-1, 1):
        _strip(b, c, k * half * 0.52, z - 0.02, half * 0.5, 0.04, "soffit2")
        _strip(b, c, k * half * 0.80, z - 0.05, half * 0.07, 0.06, "soffit")
    for s in c.stations(6, most=160):
        _box(b, c, s, 0, z - 0.3, 0.5, half * 1.85, 0.28, "deck")
    _strip(b, c, 0, z - 0.2, half * 0.22, 0.34, "pier")


def _railing(b, c, x, rail="steel", step=2.5, height=1.1):
    _strip(b, c, x, height, 0.12, 0.1, rail, 3)
    _strip(b, c, x, height * 0.55, 0.04, 0.04, rail, 3)
    for s in c.stations(step, most=240):
        _box(b, c, s, x, 0.0, 0.08, 0.08, height, rail)


def _streaks(b, c, x, side, rng):
    """The long exposure of a lane: warm white toward the near end, red away from it."""
    mat = "beam" if side < 0 else "brake"
    s = rng.uniform(0, 8)
    while s < c.length - 4:
        ln = min(rng.uniform(5, 22), c.length - s - 1)
        for j in (-0.55, 0.55):
            _sweep(b, c, [(x + j - 0.22, 0.06), (x + j + 0.22, 0.06)], mat, 6, closed=False, a=s, z=s + ln)
        s += ln + rng.uniform(3, 14)


def road(b, c, width, train, piers, floor_z, rng):
    w = width / 2
    th = max(width * 0.07, 0.8)
    _sweep(b, c, [(-w * 0.7, -th), (w * 0.7, -th), (w, -th * 0.35), (w, 0), (-w, 0), (-w, -th * 0.35)], "deck")
    for k in (-1, 1):
        _strip(b, c, k * w, 0.25, 0.4, 0.5, "rim")
        _railing(b, c, k * w, height=1.2)
        _strip(b, c, k * (w + 0.2), -th * 0.25, 0.08, 0.12, "glow")
    _soffit(b, c, w * 0.72, -th, rng)
    lanes = max(int(width / 3.6) // 2, 1)
    lane = (w - 0.7) / lanes
    for i in range(1, lanes * 2):
        x = -w + 0.7 + lane * i
        if i == lanes:
            _strip(b, c, x, 0.04, 0.22, 0.04, "mark")
            continue
        for s in c.stations(9, most=160)[:-1]:
            _box(b, c, s + 1.5, x, 0.0, 3.0, 0.15, 0.05, "mark")
    for side in (-1, 1):
        for i in range(lanes):
            x = side * (lane * (i + 0.5))
            _traffic(b, c, x, side, min(1.9, lane * 0.7), rng)
            _streaks(b, c, x, side, rng)
            _strip(b, c, x, 0.02, lane * 0.8, 0.02, "wash", 6)
    for s in c.stations(32, 8, c.length - 1, most=60):
        for k in (-1, 1):
            p = c.place(s, k * (w + 0.1), 0)
            q = c.place(s, k * (w - 1.2), 7)
            b.beam(p, p + Vector((0, 0, 6.6)), 0.14, "pier")
            b.beam(p + Vector((0, 0, 6.6)), q, 0.1, "pier")
            _box(b, c, s, k * (w - 1.2), 6.7, 1.1, 0.6, 0.3, "sodium")
    if piers:
        _piers(b, c, th, width, floor_z, 45)


def rail(b, c, width, train, piers, floor_z, rng):
    width = min(max(width, 4.6), 7.0)  # a single track viaduct in proportion to its 3 m cars
    w = width / 2
    deep = max(width * 0.2, 1.2)
    _sweep(b, c, [(-w * 0.35, -deep), (w * 0.35, -deep), (w * 0.7, -0.45), (w, -0.3), (w, 0), (-w, 0), (-w, -0.3),
                  (-w * 0.7, -0.45)], "deck")
    for k in (-1, 1):
        _strip(b, c, k * (w + 0.06), -0.15, 0.08, 0.1, "glow")
        _strip(b, c, k * w * 0.94, 0.3, 0.2, 0.6, "rim")
        _strip(b, c, k * w * 0.82, -0.42, w * 0.2, 0.05, "soffit2")
        _strip(b, c, k * w * 0.5, -deep * 0.72, 0.14, 0.1, "soffit")
    for k in (-1, 1):
        _strip(b, c, k * 0.75, 0.18, 0.16, 0.3, "steel", 4)
    for s in c.stations(2.4, most=400):
        _box(b, c, s, 0, 0.0, 0.5, 2.7, 0.1, "pier")
    for s in c.stations(8, most=120):
        for k in (-1, 1):
            _box(b, c, s, k * w * 0.94, 0.6, 0.25, 0.14, 0.45, "pier")
            _box(b, c, s, k * w * 0.94, 1.05, 0.3, 0.18, 0.14, "lamp")
    if piers:
        _piers(b, c, deep, width, floor_z, 38, "fork")


def _train(b, c, start, cars, rng):
    length, width, gap = CAR, BODY_W, 0.7
    hw, z0, z1 = width / 2, 0.5, BODY_H
    for i in range(cars):
        a = start + i * (length + gap)
        first, last = i == 0, i == cars - 1
        stations = c.stations(length / 14, a, a + length)

        def nose(s):
            u = (s - a) / length
            k = 1.0
            if first and u < 0.3:
                k = math.sqrt(max(1 - (1 - u / 0.3) ** 2, 0.04))
            if last and u > 0.7:
                k = math.sqrt(max(1 - ((u - 0.7) / 0.3) ** 2, 0.04))
            return k

        def band(section, mat, sides=False):
            rings = []
            for s in stations:
                k = nose(s)
                rings.append([c.place(s, x * hw * (0.45 + 0.55 * k), z0 + (y - z0) * (0.35 + 0.65 * k)) for x, y in section])
            b.loft(rings, mat, closed=False)
            return rings

        h = z1 - z0
        lower = band([(-0.82, z0), (-1.0, z0 + h * 0.18), (-1.0, z0 + h * 0.38)], "train")
        band([(1.0, z0 + h * 0.38), (1.0, z0 + h * 0.18), (0.82, z0)], "train")
        belt_l = band([(-1.0, z0 + h * 0.38), (-0.98, z0 + h * 0.7)], "cabin")
        belt_r = band([(0.98, z0 + h * 0.7), (1.0, z0 + h * 0.38)], "cabin")
        roof = band([(-0.98, z0 + h * 0.7), (-0.78, z0 + h * 0.93), (-0.3, z0 + h), (0.3, z0 + h), (0.78, z0 + h * 0.93),
                     (0.98, z0 + h * 0.7)], "train")
        band([(0.82, z0), (-0.82, z0)], "deck")
        for end in (0, -1):
            b.face([lower[end][0], lower[end][1], lower[end][2]] + roof[end]
                   + [belt_r[end][1], c.place(stations[end], hw * 0.4, z0)], "train")
        for x in (-1, 1):
            for y, t, mat in ((0.36, 0.035, "steel"), (0.72, 0.035, "steel"), (0.08, 0.02, "glow")):
                pts = [c.place(s, x * hw * 1.015 * (0.45 + 0.55 * nose(s)), z0 + h * y * (0.35 + 0.65 * nose(s)))
                       for s in stations]
                b.path(pts, h * t / 2, mat, sides=3)
        for s in c.stations(1.9, a + length * (0.3 if first else 0.04), a + length * (0.7 if last else 0.96))[1:-1]:
            for x in (-1, 1):
                _box(b, c, s, x * hw, z0 + h * 0.38, 0.22, 0.1, h * 0.32, "train")
        for _ in range(20):
            s = a + length * rng.uniform(0.3 if first else 0.08, 0.7 if last else 0.92)
            for x in (-1, 1):
                tall = h * rng.uniform(0.14, 0.24)
                _box(b, c, s, x * hw * 1.0, z0 + h * 0.38, 0.45, 0.04, tall, "person")
                _box(b, c, s, x * hw * 0.995, z0 + h * 0.38 + tall, 0.24, 0.04, h * 0.07, "person")
        for u in (0.36, 0.64):
            _box(b, c, a + length * u, 0, z1 - 0.05, length * 0.16, width * 0.45, 0.28, "rim")
        for end, sign in ((0, 1), (1, -1)):
            if (first, last)[end]:
                rows = [[c.place(a + end * length + sign * length * u, x * hw * (0.45 + 0.55 * nose(a + end * length + sign * length * u)),
                                 z0 + h * (y * (0.35 + 0.65 * nose(a + end * length + sign * length * u)) + 0.012))
                         for x, y in ((-0.8, 0.92), (-0.3, 1.0), (0.3, 1.0), (0.8, 0.92))] for u in (0.05, 0.12, 0.2)]
                b.loft(rows, "screen", closed=False)
        if first or last:
            s = a + length * (0.02 if first else 0.98)
            for x in (-0.3, 0.3):
                _box(b, c, s, x * hw, z0 + h * 0.2, 0.3, 0.45, 0.2, "head" if first else "tail")
        for s in (a + length * 0.18, a + length * 0.82):
            _box(b, c, s, 0, 0.25, length * 0.14, width * 0.7, 0.4, "deck")


def footbridge(b, c, width, train, piers, floor_z, rng):
    w = width / 2
    deep = max(width * 0.12, 0.5)
    _sweep(b, c, [(-w * 0.45, -deep - 0.3), (w * 0.45, -deep - 0.3), (w, -0.25), (w, 0), (-w, 0), (-w, -0.25)], "deck", 3)
    _strip(b, c, 0, 0.02, width * 0.86, 0.03, "floor", 3)
    for k in (-1, 1):
        _sweep(b, c, [(k * (w * 0.56), -deep - 0.29), (k * (w * 0.9), -0.33 - deep * 0.2)], "soffit2", 3, closed=False)
    for k in (-1, 1):
        _strip(b, c, k * (w + 0.04), -0.13, 0.07, 0.09, "glow", 3)
        _strip(b, c, k * (w - 0.06), 1.12, 0.14, 0.1, "steel", 3)
        _strip(b, c, k * (w - 0.06), 1.04, 0.05, 0.03, "lamp", 3)
        _strip(b, c, k * (w - 0.06), 0.6, 0.04, 0.04, "steel", 3)
        for s in c.stations(1.8, most=300):
            _box(b, c, s, k * (w - 0.06), 0.0, 0.08, 0.08, 1.1, "steel")
    for s in c.stations(3, 1.5, c.length - 1.5, most=200):
        _box(b, c, s, 0, 0.035, 0.12, width * 0.86, 0.006, "deck")
    _soffit(b, c, w * 0.7, -deep - 0.3, rng)
    for s in c.stations(11, 8, c.length - 6, most=60):
        x = (w - 0.55) * (-1 if int(s / 11) % 2 else 1)
        _box(b, c, s, x, 0, 2.2, 0.7, 0.45, "shell")
        for j in (-0.7, 0.0, 0.7):
            b.blob(c.place(s + j, x, 0.75), rng.uniform(0.35, 0.55), "leaf", rng)
    for _ in range(min(int(c.length * width / 14), 160)):
        _person(b, c, rng.uniform(1, c.length - 1), rng.uniform(-w + 0.5, w - 0.5), 0.03, rng)
    for s in c.stations(14, 4, c.length - 2, most=80):
        x = (w - 0.35) * (1 if int(s / 14) % 2 else -1)
        _box(b, c, s, x, 0, 0.12, 0.12, 3.2, "pier")
        _box(b, c, s, x, 3.2, 0.55, 0.55, 0.3, "lamp")
    if piers:
        _piers(b, c, deep + 0.3, width, floor_z, 32, "fork")


def arch_bridge(b, c, width, train, piers, floor_z, rng):
    w = width / 2
    deep = max(width * 0.08, 0.8)
    _sweep(b, c, [(-w * 0.75, -deep), (w * 0.75, -deep), (w, -0.2), (w, 0), (-w, 0), (-w, -0.2)], "deck")
    for k in (-1, 1):
        _strip(b, c, k * (w + 0.08), -0.3, 0.1, 0.14, "glow")
        _strip(b, c, k * (w - 0.1), 1.05, 0.18, 0.12, "shell")
        for s in c.stations(3, most=240):
            _box(b, c, s, k * (w - 0.1), 0, 0.14, 0.14, 1.05, "shell")
        _strip(b, c, k * (w - 0.6), 0.04, 0.08, 0.04, "lamp")
    _soffit(b, c, w * 0.76, -deep, rng)
    spans = max(round(c.length / 95), 1)
    span = c.length / spans
    for i in range(spans):
        a = span * i
        rise = span * 0.25
        n = 28
        arches = []
        for k in (-1, 1):
            u = [j / n for j in range(n + 1)]
            pts = [c.place(a + span * t, k * w * (1.08 - 0.62 * math.sin(math.pi * t)), -deep + (rise + deep) * 4 * t * (1 - t))
                   for t in u]
            arches.append(pts)
            r = [max(width * 0.06, 0.5) * (1.5 - 0.7 * math.sin(math.pi * t)) for t in u]
            b.path(pts, r, "arch", sides=6)
            b.path([p + Vector((0, 0, r[j] * 1.05)) for j, p in enumerate(pts)], max(width * 0.012, 0.14), "glow", sides=3)
            side = c.frame(a + span / 2)[2]
            b.path([p + side * (k * r[j]) for j, p in enumerate(pts)], max(width * 0.008, 0.1), "glow", sides=3)
            for j in range(3, n - 2, 2):
                if pts[j].z - c.point(a + span * u[j]).z < 2:
                    continue
                foot = a + span * (0.5 + (u[j] - 0.5) * 0.7)
                b.beam(pts[j], c.place(foot, k * (w - 0.1), 0), 0.16, "soffit", sides=3)
                b.blob(c.place(foot, k * (w - 0.1), 0.25), 0.28, "lamp", rng)
        for j in range(8, n - 7, 4):
            b.beam(arches[0][j], arches[1][j], max(width * 0.022, 0.2), "shell")
    for _ in range(min(int(c.length / 6), 70)):
        _person(b, c, rng.uniform(1, c.length - 1), rng.choice((-1, 1)) * rng.uniform(w - 2.2, w - 0.8), 0.05, rng)
    for side in (-1, 1):
        _traffic(b, c, side * width * 0.16, side, min(1.9, width * 0.18), rng)
    _strip(b, c, 0, 0.04, 0.22, 0.04, "mark")
    if piers:
        for i in range(spans + 1):
            s = min(max(span * i, 1.0), c.length - 1.0)
            p, _, side, _ = c.frame(s)
            if p.z - deep - floor_z < 1:
                continue
            foot = Vector((p.x, p.y, floor_z))
            for k in (-1, 1):
                b.beam(foot + side * (k * w * 0.35), c.place(s, k * w * 1.05, -deep), width * 0.12, "shell",
                       r1=width * 0.07, sides=8)
            b.path([foot, foot + Vector((0, 0, 1.5))], width * 0.6, "pier", sides=10)
            ring = [foot + Vector((width * 0.62 * math.cos(TAU * j / 12), width * 0.62 * math.sin(TAU * j / 12), 1.2))
                    for j in range(13)]
            b.path(ring, 0.18, "glow", sides=3)


def tube(b, c, width, train, piers, floor_z, rng):
    r = width / 2
    height = r * 0.9
    centre = height * 0.55

    def oval(a0, a1, n, k=1.0):
        return [(r * k * math.cos(a0 + (a1 - a0) * i / n), centre + height * k * math.sin(a0 + (a1 - a0) * i / n))
                for i in range(n + 1)]

    _sweep(b, c, [(-r * 0.86, -0.35), (r * 0.86, -0.35), (r * 0.86, 0), (-r * 0.86, 0)], "deck", 4)
    _strip(b, c, 0, 0.03, r * 1.3, 0.04, "floor", 4)
    for a0, a1 in ((228, 256), (284, 312)):
        _sweep(b, c, oval(math.radians(a0), math.radians(a1), 3, 1.03), "soffit2", 4, closed=False)
    for a0, a1 in ((math.radians(66), math.radians(114)), (math.radians(216), math.radians(324))):
        _sweep(b, c, oval(a0, a1, 6), "glass", 4, closed=False)
    for deg, mat, t in ((90, "glow", 0.014), (52, "shell", 0.022), (128, "shell", 0.022), (14, "shell", 0.012),
                        (166, "shell", 0.012), (-28, "glow", 0.016), (208, "glow", 0.016), (270, "shell", 0.03)):
        x, z = oval(math.radians(deg), math.radians(deg), 1)[0]
        _strip(b, c, x, z, width * t, width * t, mat, 4)
    for x in (-r * 0.45, r * 0.45):
        _strip(b, c, x, centre + height * 0.82, width * 0.035, 0.08, "lamp", 4)
    step = max(width * 0.75, 4.0)
    for s in c.stations(step / 2, most=200):
        p, _, side, up = c.frame(s)
        b.path([p + side * x + up * z for x, z in oval(math.radians(58), math.radians(122), 6, 0.95)], width * 0.006,
               "soffit", sides=3)
        for k in (-1, 1):
            _box(b, c, s, k * r * 0.83, 0, 0.25, 0.18, 0.9, "floor")
    for i, s in enumerate(c.stations(step, most=120)):
        p, _, side, up = c.frame(s)
        hoop = [p + side * x + up * z for x, z in oval(0, TAU, 20, 1.03)]
        b.path(hoop, width * (0.035 if i % 4 == 0 else 0.018), "shell", sides=4, caps=False)
        if i % 4 == 0:
            b.path([p + side * x + up * z for x, z in oval(0, TAU, 20, 1.1)], width * 0.009, "glow", sides=3, caps=False)
    for _ in range(min(int(c.length / 3), 180)):
        _person(b, c, rng.uniform(1, c.length - 1), rng.uniform(-r * 0.65, r * 0.65), 0.05, rng)
    if piers:
        _piers(b, c, height - centre + 0.3, width, floor_z, 48, "fork")


def _materials(glow):
    return {
        "deck": mats.body("dark"), "pier": mats.body("concrete"), "rim": mats.body("concrete"), "shell": mats.body("white"),
        "steel": mats.body("white"), "train": mats.body("white"), "car": mats.body("dark"), "car2": mats.body("white"),
        "glass": mats.glass(), "person": mats.body("dark"), "person2": mats.body("wood"),
        "glow": mats.neon(dim(glow, 0.3)), "lamp": mats.lamp("warm", 0.16), "floor": mats.neon("#3a2c1e"),
        "soffit": mats.neon(dim(glow, 0.32)), "soffit2": mats.neon(dim(glow, 0.2)), "pave": mats.body("concrete"),
        "cabin": mats.neon("#6e5436"), "arch": mats.neon(dim(glow, 0.55)), "beam": mats.neon("#f0d4a8"), "brake": mats.neon("#98180e"),
        "wash": mats.neon("#2c1a0e"), "sodium": mats.neon("#b88448"), "head": mats.neon("#d8d0c0"), "tail": mats.neon("#c42012"),
        "mark": mats.neon("#33363c"), "trail": mats.neon("#571e14"), "screen": mats.body("glass"), "leaf": mats.leaf("#2f6b34"),
    }


def link(kind, points, width=10.0, glow="#7fe8ff", train=False, piers=True, floor_z=0.0, seed=0):
    """One mesh in world coordinates; the deck (or rail bed) is at the height of the points.

    `train` is only the form's flag: the vehicle is the separate part `train`, so that it can be marked."""
    make = {f.__name__: f for f in (road, rail, footbridge, arch_bridge, tube)}[kind]
    b = Builder(_materials(glow))
    make(b, Curve(points), float(width), train, piers, float(floor_z), random.Random(f"{kind}/{seed}"))
    return b.objects(kind, "street")


def train(points, front=None, glow="#ffd9a8", seed=0):
    """Cars on the curve through `points`, the head at the place nearest `front`, the rest toward the last point."""
    c = Curve(points)
    if front is None:
        head = c.length * 0.4
    else:
        goal = Vector(front)
        head = min(zip(c.at, c.pts), key=lambda x: (x[1] - goal).length_squared)[0]
    head = min(head, max(c.length - CAR, 0.0))
    cars = max(1, min(int((c.length - head + 0.7) / (CAR + 0.7)), 6))
    b = Builder(_materials(glow))
    _train(b, c, head, cars, random.Random(f"train/{seed}"))
    return b.objects("train", "street")

"""Landmarks: `landmark(kind, ...)` returns one mesh object, plus a child `*_accent` for its own light."""
import math
import random

import bpy
import numpy as np
from mathutils import Vector

from . import mats

LANDMARK = ("tower", "twist_tower", "frame_tower", "split_tower", "spire_tower", "cantilever", "leaf_tower",
            "ring", "disc", "dome", "shell_hall", "pagoda", "waterfall_deck", "orbital")
TAU = 2 * math.pi


def dim(hex_, k):
    h = hex_.lstrip("#")
    return "#" + "".join(f"{int(int(h[i:i + 2], 16) * k):02x}" for i in (0, 2, 4))


def _srgb(x):
    return round(255 * (x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055))


def _linear(hex_):
    c = [int(hex_.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def bezier(a, b, c, t):
    return a * (1 - t) ** 2 + b * 2 * t * (1 - t) + c * t * t


def oval(z, rx, ry, n, cx=0.0, cy=0.0, rot=0.0, power=1.0):
    """Superellipse ring; power < 1 gives a rounded rectangle."""
    out = []
    for i in range(n):
        a = TAU * (i + 0.5) / n - math.pi / 2
        c, s = math.cos(a), math.sin(a)
        x, y = rx * math.copysign(abs(c) ** power, c), ry * math.copysign(abs(s) ** power, s)
        out.append(Vector((cx + x * math.cos(rot) - y * math.sin(rot), cy + x * math.sin(rot) + y * math.cos(rot), z)))
    return out


def chamfer(z, rx, ry, c, cx=0.0, cy=0.0):
    return [Vector((cx + x, cy + y, z)) for x, y in (
        (-rx + c, -ry), (rx - c, -ry), (rx, -ry + c), (rx, ry - c),
        (rx - c, ry), (-rx + c, ry), (-rx, ry - c), (-rx, -ry + c))]


class Builder:
    """Collects polygons; material keys that start with 'accent' go to the accent child."""

    def __init__(self, materials):
        self.materials = materials
        self.faces = []

    def face(self, pts, mat, u=None):
        self.faces.append(([Vector(p) for p in pts], mat, u))

    def loft(self, rings, mat, cap=None, bottom=None, closed=True):
        us = []
        for ring in rings:
            d = [0.0]
            for i in range(1, len(ring) + 1):
                d.append(d[-1] + (ring[i % len(ring)] - ring[i - 1]).length)
            us.append(d)
        n = len(rings[0])
        for k in range(len(rings) - 1):
            a, b = rings[k], rings[k + 1]
            for i in range(n if closed else n - 1):
                j = (i + 1) % n
                u = [us[k][i], us[k][i + 1], us[k + 1][i + 1], us[k + 1][i]]
                # an open sheet gets its UV from the face, or the windows shear
                self.face((a[i], a[j], b[j], b[i]), mat, u if closed else None)
        if cap:
            self.face(rings[-1], cap)
        if bottom:
            self.face(rings[0][::-1], bottom)

    def box(self, c, size, mat, rz=0.0):
        sx, sy, sz = (s / 2 for s in size)
        co, si = math.cos(rz), math.sin(rz)
        ring = lambda z: [Vector((c[0] + x * co - y * si, c[1] + x * si + y * co, c[2] + z))
                          for x, y in ((-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy))]
        self.loft([ring(-sz), ring(sz)], mat, cap=mat, bottom=mat)

    def path(self, pts, radius, mat, sides=4, flat=1.0, caps=True):
        """A tube along pts; radius is a number or a list; flat < 1 squashes it vertically."""
        pts = [Vector(p) for p in pts]
        radius = radius if isinstance(radius, (list, tuple)) else [radius] * len(pts)
        rings, prev = [], None
        for i, p in enumerate(pts):
            t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
            if prev is None:
                prev = t.orthogonal() if abs(t.z) > 0.95 else t.cross(Vector((0, 0, 1)))
            side = (prev - t * prev.dot(t)).normalized()
            prev, up = side, t.cross(side)
            rings.append([p + (side * math.cos(a) + up * math.sin(a) * flat) * radius[i]
                          for a in (TAU * (k + 0.5) / sides for k in range(sides))])
        self.loft(rings, mat, cap=mat if caps else None, bottom=mat if caps else None)

    def beam(self, a, b, r0, mat, r1=None, sides=4):
        self.path([a, b], [r0, r0 if r1 is None else r1], mat, sides)

    def blob(self, c, r, mat, rng):
        c = Vector(c)
        rings = []
        for z, k, turn in ((0.05, 0.85, 0.0), (0.6, 0.8, 0.5)):
            rings.append([c + Vector((math.cos(a) * r * k, math.sin(a) * r * k, z * r)) * rng.uniform(0.85, 1.15)
                          for a in (TAU * (i + turn) / 5 for i in range(5))])
        low, high = c + Vector((0, 0, -0.45 * r)), c + Vector((0, 0, 1.05 * r))
        for i in range(5):
            j = (i + 1) % 5
            self.face((rings[0][i], low, rings[0][j]), mat)
            self.face((rings[0][i], rings[0][j], rings[1][i]), mat)
            self.face((rings[0][j], rings[1][j], rings[1][i]), mat)
            self.face((rings[1][i], rings[1][j], high), mat)

    def garden(self, z, rx, ry, count, size, rng, cx=0.0, cy=0.0, inner=0.55):
        for _ in range(count):
            a, k = rng.uniform(0, TAU), rng.uniform(inner, 0.96)
            r = size * rng.uniform(0.5, 1.3)
            self.blob((cx + rx * k * math.cos(a), cy + ry * k * math.sin(a), z + r * 0.45), r,
                      "leaf2" if rng.random() < 0.2 else "leaf", rng)

    def tone(self, rgb, level):
        """A flat glowing surface: `level` of linear colour `rgb`, as if washed by a hidden light."""
        if level < 0.006:
            return "glass"
        level = 0.008 * 2 ** (round(math.log2(level / 0.008) * 3) / 3)
        hex_ = "#" + "".join(f"{_srgb(min(c * level / 4, 1.0)):02x}" for c in rgb)
        key = "accent_t" + hex_
        if key not in self.materials:
            self.materials[key] = mats.neon(hex_)
        return key

    def shade(self, quad, n, rgb, low, high):
        """A quad (bottom left, bottom right, top right, top left) graded from low to high."""
        a, b, c, d = (Vector(p) for p in quad)
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            level = low + (high - low) * (i + 0.5) / n
            self.face((a.lerp(d, t0), b.lerp(c, t0), b.lerp(c, t1), a.lerp(d, t1)), self.tone(rgb, level))

    def shade_tri(self, a, b, apex, n, rgb, low, high):
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            mat = self.tone(rgb, low * (high / low) ** ((i + 0.5) / n))
            if i == n - 1:
                self.face((a.lerp(apex, t0), b.lerp(apex, t0), apex), mat)
            else:
                self.face((a.lerp(apex, t0), b.lerp(apex, t0), b.lerp(apex, t1), a.lerp(apex, t1)), mat)

    def prism(self, poly, y0, y1, mat, cap):
        """An (x, z) polygon drawn out along y."""
        front = [Vector((x, y0, z)) for x, z in poly]
        rear = [Vector((x, y1, z)) for x, z in poly]
        self.face(front, mat)
        self.face(rear[::-1], mat)
        for i in range(len(poly)):
            j = (i + 1) % len(poly)
            sloped = poly[i][1] != poly[j][1] and abs(poly[i][0] - poly[j][0]) < 1e-6
            self.face((front[i], rear[i], rear[j], front[j]), mat if sloped else cap)

    def speck(self, c, r, mat):
        c = Vector(c)
        p = [c + Vector(v) * r for v in ((1, 0, -0.3), (-0.5, 0.87, -0.3), (-0.5, -0.87, -0.3), (0, 0, 1))]
        for tri in ((0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)):
            self.face([p[i] for i in tri], mat)

    def extent(self):
        a = np.array([p for f in self.faces for p in f[0]], dtype=float)
        return a.min(0), a.max(0)

    def objects(self, name, group, move=lambda p: p, uscale=1.0):
        parts = []
        for accent in (False, True):
            faces = [f for f in self.faces if f[1].startswith("accent") == accent]
            if not faces and accent:
                continue
            keys = sorted({f[1] for f in faces})
            verts, polys, uvs = [], [], []
            for pts, mat, u in faces:
                q = [Vector(move(p)) for p in pts]
                polys.append(range(len(verts), len(verts) + len(q)))
                verts += q
                if u is None:
                    n = Vector()
                    for i in range(len(q)):
                        n += (q[i - 1] - q[0]).cross(q[i] - q[0])
                    t = Vector((-n.y, n.x, 0))
                    t = t.normalized() if t.length > 1e-9 else Vector((1, 0, 0))
                    for p in q:
                        uvs += (p.dot(t), p.z)
                else:
                    for p, x in zip(q, u):
                        uvs += (x * uscale, p.z)
            label = f"{name}_accent" if accent else name
            me = bpy.data.meshes.new(label)
            me.from_pydata(verts, [], [list(p) for p in polys])
            me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs)
            for k in keys:
                me.materials.append(self.materials[k])
            me.polygons.foreach_set("material_index", [keys.index(f[1]) for f in faces])
            me.update()
            ob = bpy.data.objects.new(label, me)
            ob.lightgroup = "accent" if accent else group
            if parts:
                ob.parent = parts[0]
            parts.append(ob)
        return parts[0]


class Spec:
    def __init__(self, b, w, h, d, variant, rng, lod, body="glass", tint=(1.0, 1.0, 1.0)):
        self.b, self.w, self.h, self.d, self.variant, self.rng, self.lod = b, w, h, d, variant, rng, lod
        self.body, self.tint = body, tint

    def by_lod(self, near, middle, far):
        return (near, middle, far)[self.lod]


def _bands(s, ring, z0, z1, mat="trim", out=1.035, thick=0.7, step=16.0):
    """Floor ledges; `ring(z)` gives the footprint at height z."""
    if s.lod == 2:
        return
    step = max(4.0 if s.lod == 0 else step, (z1 - z0) / (60 if s.lod == 0 else 24))
    z = z0 + step
    while z < z1 - step * 0.5:
        r = ring(z)
        c = sum(r, Vector()) / len(r)
        lo = [c + (p - c) * out for p in r]
        s.b.loft([lo, [p + Vector((0, 0, thick)) for p in lo]], mat, cap=mat)
        z += step


def _mast(s, x, y, z0, z1, r):
    s.b.beam((x, y, z0), (x, y, z1), r, "trim", r1=r * 0.15, sides=3)
    if s.lod < 2:
        s.b.box((x, y, z1), (r * 1.4, r * 1.4, r * 1.4), "beacon")


def dome(s):
    b, w, h, d, v = s.b, s.w, s.h, s.d, s.variant % 3
    n, levels = s.by_lod(48, 36, 12), s.by_lod(14, 11, 4)
    base = h * 0.17
    dh = h * 0.72
    loop = lambda k, z, c=n: oval(z, w / 2 * k, d / 2 * k, c)
    b.loft([loop(1.0, 0), loop(1.0, h * 0.02)], "trim", cap="trim")
    b.loft([loop(0.95, h * 0.02), loop(0.95, base)], "wall")
    b.loft([loop(0.99, base), loop(0.99, base + h * 0.025)], "trim", cap="trim", bottom="trim")
    curve = lambda t: (math.cos(t * math.pi / 2 * 0.9) ** (1, 0.75, 1.25)[v] * 0.91,
                       base + h * 0.025 + dh * math.sin(t * math.pi / 2 * 0.9) / math.sin(math.pi * 0.45))
    b.loft([loop(*curve(i / levels)) for i in range(levels + 1)], "shard", cap="trim")
    ribs = s.by_lod(24, 20, 0)
    for i in range(ribs):
        for sense in (-1, 1) if i % 2 == 0 else (1,):
            pts = []
            for j in range(levels + 1):
                t = j / levels
                a = TAU * i / ribs + sense * t * 1.1
                k, z = curve(t)
                pts.append(Vector((w / 2 * k * 1.008 * math.cos(a), d / 2 * k * 1.008 * math.sin(a), z)))
            b.path(pts, w * 0.0042, "trim", sides=3, caps=False)
    if s.lod < 2:
        for i in range(8):
            a = TAU * (i + 0.5) / 8 - math.pi / 2
            pts = [Vector((w / 2 * curve(t / 12)[0] * 1.02 * math.cos(a), d / 2 * curve(t / 12)[0] * 1.02 * math.sin(a),
                           curve(t / 12)[1])) for t in range(13)]
            b.path(pts, w * 0.007, "trim", sides=4)
            b.path([p * 1.012 for p in pts], w * 0.0022, "accent", sides=3)
        for t in (0.34, 0.66):
            k, z = curve(t)
            pts = loop(k * 1.015, z)
            b.path(pts + pts[:2], w * 0.004, "lamp", sides=3, caps=False)
        for i in range(36):
            a = TAU * i / 36
            b.beam((w * 0.485 * math.cos(a), d * 0.485 * math.sin(a), h * 0.02), (w * 0.485 * math.cos(a), d * 0.485 * math.sin(a), base),
                   w * 0.006, "trim")
    k, z = curve(1.0)
    b.loft([loop(k * 1.25, z), loop(k * 1.25, z + h * 0.012)], "accent", cap="trim", bottom="trim")
    b.loft([loop(k * 0.8, z), loop(k * 0.8, z + h * 0.035)], "wall")
    b.loft([loop(k * 0.95, z + h * 0.035), loop(k * 0.15, z + h * 0.075)], "trim", cap="trim")
    _mast(s, 0, 0, z + h * 0.06, h, w * 0.012)


# ---- tower variants
def tower(s):
    (_setback_tower, _twin_tower, _collar_tower)[s.variant % 3](s)


def _setback_tower(s):
    b, w, h, d = s.b, s.w, s.h, s.d
    levels = (0, 0.42, 0.66, 0.82, 0.9) if s.lod < 2 else (0, 0.6, 0.9)
    scale = (1, 0.86, 0.68, 0.48)
    for i in range(len(levels) - 1):
        k, z0, z1 = scale[i], h * levels[i], h * levels[i + 1]
        ring = lambda z, k=k: chamfer(z, w / 2 * k, d / 2 * k, min(w, d) * 0.11 * k)
        b.loft([ring(z0), ring(z1)], "wall", cap="trim")
        _bands(s, ring, z0, z1, step=28)
        if s.lod == 2:
            continue
        b.loft([ring(z1), [p + Vector((0, 0, h * 0.006)) for p in ring(z1)]], "lamp")
        for f in (-0.34, 0.34):
            x = w / 2 * k * f
            b.beam((x, -d / 2 * k * 1.02, z0), (x, -d / 2 * k * 1.02, z1 + h * 0.018), w * 0.016, "trim")
        b.loft([ring(z1 - h * 0.012), ring(z1 - h * 0.004)], b.tone(s.tint, 0.1))
    b.box((0, 0, h * 0.925), (w * 0.22, d * 0.22, h * 0.05), "wall")
    _mast(s, 0, 0, h * 0.94, h, w * 0.025)


def _twin_tower(s):
    b, w, h, d = s.b, s.w, s.h, s.d
    for sx, top in ((-1, 0.93), (1, 0.82)):
        cx = sx * w * 0.29
        ring = lambda z, cx=cx: chamfer(z, w * 0.21, d / 2, w * 0.06, cx=cx)
        b.loft([ring(0), ring(h * top)], "wall", cap="trim")
        _bands(s, ring, 0, h * top, step=24)
        crown = lambda z: chamfer(z, w * 0.15, d * 0.36, w * 0.05, cx=cx)
        b.loft([crown(h * top), crown(h * (top + 0.04))], "rooms", cap="trim")
        b.loft([crown(h * (top + 0.04)), crown(h * (top + 0.046))], "lamp", cap="trim")
        _mast(s, cx, 0, h * (top + 0.04), h if sx < 0 else h * 0.92, w * 0.018)
        if s.lod < 2:
            b.beam((cx, -d * 0.52, 0), (cx, -d * 0.52, h * top), w * 0.02, "trim")
    b.box((0, d * 0.15, h * 0.4), (w * 0.2, d * 0.45, h * 0.8), "rooms")
    for z in (0.3, 0.55, 0.76):
        b.box((0, 0, h * z), (w * 0.2, d * 0.7, h * 0.035), "rooms")
        b.box((0, 0, h * (z - 0.022)), (w * 0.22, d * 0.74, h * 0.008), "trim")
        b.shade([(-w * 0.08, -d * 0.36, h * (z - 0.034)), (w * 0.08, -d * 0.36, h * (z - 0.034)),
                 (w * 0.08, -d * 0.36, h * (z - 0.026)), (-w * 0.08, -d * 0.36, h * (z - 0.026))], 1, s.tint, 0.4, 0.4)


def _collar_tower(s):
    b, w, h, d = s.b, s.w, s.h, s.d
    n = s.by_lod(32, 24, 10)
    ring = lambda z, k: oval(z, w / 2 * k, d / 2 * k, n)
    b.loft([ring(0, 0.82), ring(h * 0.55, 0.72), ring(h * 0.88, 0.6)], "wall", cap="trim")
    collars = (0.18, 0.37, 0.55, 0.72, 0.88) if s.lod < 2 else (0.55, 0.88)
    for i, t in enumerate(collars):
        k = 1.0 - 0.28 * t
        b.loft([ring(h * (t - 0.022), k * 0.74), ring(h * t, k)], s.b.tone(s.tint, 0.09))
        b.loft([ring(h * t, k), ring(h * (t + 0.008), k)], "trim", cap="trim")
        if s.lod < 2:
            b.garden(h * (t + 0.008), w / 2 * k, d / 2 * k, 14, w * 0.035, s.rng, inner=0.85)
    for i in range(5):
        a, z = 1 - (i / 5) ** 2, h * (0.88 + 0.06 * i / 5)
        b.loft([ring(z, 0.5 * a), ring(z + h * 0.012, 0.5 * (1 - ((i + 1) / 5.3) ** 2))], "shard", cap="trim")
    _mast(s, 0, 0, h * 0.93, h, w * 0.02)


# ---- twist
def twist_tower(s):
    b, w, h, d, lod = s.b, s.w, s.h, s.d, s.lod
    turn = math.radians((110, 150, 190)[s.variant % 3]) * (-1 if s.variant >= 3 else 1)
    n = s.by_lod(32, 24, 10)
    profile = lambda t: 1.0 - 0.52 * math.sin(math.pi * min(t / 1.3, 1.0)) ** 2 - 0.12 * t
    top = h * 0.93

    def ring(z, grow=1.0, count=n):
        t = z / h
        return oval(z, w / 2 * profile(t) * grow, d / 2 * profile(t) * grow, count, rot=turn * t, power=0.72)

    levels = s.by_lod(48, 36, 7)
    b.loft([ring(top * i / levels, 0.8) for i in range(levels + 1)], "shard", cap="trim")
    cols, steps = s.by_lod(16, 14, 5), s.by_lod(36, 30, 5)
    cells = (0.93, 0.95, 1.0)

    def helix(start, sense):
        out = []
        for i in range(steps + 1):
            t = i / steps
            a = TAU * start / cols + sense * math.radians(210) * t
            c, sn = math.cos(a), math.sin(a)
            rx, ry = w / 2 * profile(t * 0.93), d / 2 * profile(t * 0.93)
            x, y = rx * math.copysign(abs(c) ** 0.72, c), ry * math.copysign(abs(sn) ** 0.72, sn)
            q = turn * t * 0.93
            out.append(Vector((x * math.cos(q) - y * math.sin(q), x * math.sin(q) + y * math.cos(q), t * top)))
        return out

    white = (0.86, 0.92, 1.0)
    for k in range(cols):
        for sense in (-1, 1):
            pts = helix(k, sense)
            if lod == 2:
                b.path(pts, w * 0.018, b.tone(white, 0.2), sides=3, caps=False)
                continue
            for i in range(steps):
                t = i / steps
                level = 0.22 + 0.45 * math.exp(-t * 4) + 0.3 * math.exp(-(1 - t) * 6)
                level *= 1.0 if pts[i].y < 0 else 0.5
                b.path(pts[i:i + 2], w * 0.021, b.tone(white, level * cells[(i + k) % 3]), sides=3, caps=False)
    if lod < 2:
        for z in (top, h * 0.012):
            b.loft([ring(z, 1.02), ring(z + h * 0.008, 1.02)], b.tone(white, 0.25), cap="trim")
        for k in range(12):
            p = ring(top, 0.98, 12)[k]
            b.beam(p, (p.x * 0.8, p.y * 0.8, h * (0.965 + 0.035 * ((k * 5) % 12) / 12)), w * 0.012,
                   b.tone(white, 0.12), r1=w * 0.003)
    _mast(s, 0, 0, top, h, w * 0.02)


# ---- portal
def frame_tower(s):
    b, w, h, d, v = s.b, s.w, s.h, s.d, s.variant % 3
    leg = w * (0.24, 0.19, 0.28)[v]
    lo, hi = h * (0.40, 0.28, 0.52)[v], h * (0.81, 0.79, 0.84)[v]
    roof, cut = h * 0.93, w * 0.1
    inner = w / 2 - leg
    for sx in (-1, 1):
        poly = [(sx * w / 2, 0), (sx * inner, 0), (sx * inner, roof), (sx * (w / 2 - cut), roof), (sx * w / 2, roof - cut)]
        b.prism(poly if sx > 0 else poly[::-1], -d / 2, d / 2, "wall", "trim")
        if s.lod < 2:
            for x in (inner + leg * 0.12, inner + leg * 0.55, w / 2 - leg * 0.08):
                top = roof - max(x - (w / 2 - cut), 0)
                b.box((sx * x, -d * 0.515, top / 2), (w * 0.012, d * 0.04, top), "trim")
            _mast(s, sx * (inner + leg * 0.5), 0, roof, h * (1.0 if sx > 0 else 0.975), w * 0.012)
    b.box((0, 0, lo / 2), (inner * 2, d * 0.9, lo), "wall")
    b.box((0, 0, (hi + roof) / 2), (inner * 2, d * 0.98, roof - hi), "wall")
    for z in (roof,):
        b.box((0, 0, z), ((w / 2 - cut) * 2, d * 1.02, h * 0.008), "trim")
    # the reveal: a funnel lining the hole, lit from the sill
    warm = (1.0, 0.56, 0.22)
    bev, back = w * 0.06, d * 0.22
    front = [(-inner, lo), (inner, lo), (inner, hi), (-inner, hi)]
    deep = [(-inner + bev, lo + bev), (inner - bev, lo + bev), (inner - bev, hi - bev), (-inner + bev, hi - bev)]
    steps = s.by_lod(8, 6, 2)
    for i in range(4):
        j = (i + 1) % 4
        for k in range(steps):
            t0, t1 = k / steps, (k + 1) / steps
            quad = []
            for p, t in ((i, t0), (j, t0), (j, t1), (i, t1)):
                a = Vector((front[p][0], -d * 0.53, front[p][1]))
                c = Vector((deep[p][0], back, deep[p][1]))
                quad.append(a.lerp(c, t))
            sill = (1.7, 1.0, 0.5, 1.0)[i]
            b.face(quad, b.tone(warm, sill * (0.4 + 0.6 * t1 ** 2)))
    for i in range(4):
        a, c = front[i], front[(i + 1) % 4]
        b.beam((a[0], -d * 0.54, a[1]), (c[0], -d * 0.54, c[1]), w * 0.008, b.tone(warm, 0.2))
    outer = [(-w / 2, 0), (-w / 2, roof - cut), (-w / 2 + cut, roof), (w / 2 - cut, roof), (w / 2, roof - cut), (w / 2, 0)]
    for a, c in zip(outer, outer[1:]):
        b.beam((a[0], -d * 0.53, a[1]), (c[0], -d * 0.53, c[1]), w * 0.009, b.tone((0.8, 0.86, 1.0), 0.06))
    if s.lod == 2:
        _mast(s, 0, 0, roof, h, w * 0.02)
        return
    mid = lo + (hi - lo) * (0.36, 0.55, 0.45)[v]
    bh = max(h * 0.03, 7.0)
    b.box((0, d * 0.05, mid), (inner * 2, d * 0.3, bh), "rooms")
    for z in (mid - bh / 2, mid + bh / 2):
        b.box((0, d * 0.05, z), (inner * 2, d * 0.36, bh * 0.16), "trim")
    b.shade([(-inner, -d * 0.13, mid - bh * 0.72), (inner, -d * 0.13, mid - bh * 0.72),
             (inner, -d * 0.13, mid - bh * 0.6), (-inner, -d * 0.13, mid - bh * 0.6)], 1, warm, 0.3, 0.3)
    for i in range(7):
        b.box((-inner * 0.8 + i * inner * 0.27, 0, roof + h * 0.008), (inner * 0.14, d * 0.4, h * 0.016), "solid")


# ---- split tower
SILVER = (0.66, 0.76, 0.9)


def split_tower(s):
    b, w, h, d, rng, v = s.b, s.w, s.h, s.d, s.rng, s.variant % 3
    # centre at base and top, half width at base and top (x w), height (x h), depth offset (x d)
    shards = [(-0.28, -0.20, 0.215, 0.085, 1.0, -0.05), (0.29, 0.21, 0.215, 0.08, 0.92, -0.03),
              (-0.15, -0.09, 0.16, 0.05, 0.84, 0.27), (0.16, 0.10, 0.16, 0.045, 0.77, 0.24),
              (-0.38, -0.35, 0.12, 0.055, 0.62, -0.16), (0.385, 0.36, 0.115, 0.045, 0.54, -0.13)]
    shards = shards[:(6, 4, 5)[v]] if s.lod < 2 else shards[:4]
    levels, strips = s.by_lod(7, 6, 2), s.by_lod(4, 3, 1)
    base = [(-1.0, -0.2), (-0.3, -1.0), (0.6, -0.85), (1.0, 0.3), (0.0, 1.0)]
    for k, (x0, x1, r0, r1, top, yo) in enumerate(shards):
        rings = []
        for i in range(levels + 1):
            t = i / levels
            cx, r = (x0 + (x1 - x0) * t) * w, (r0 + (r1 - r0) * t ** 1.3) * (1 + 0.34 * math.sin(math.pi * t) ** 1.3) * w
            cx *= 1 + 0.16 * math.sin(math.pi * t)
            twist = (0.3 if x0 < 0 else -0.3) * math.sin(t * 2.8 + k)
            ring = []
            for j, (px, py) in enumerate(base):
                q = 1 + (rng.uniform(-0.2, 0.2) if 0 < i < levels else 0)
                x = px * math.cos(twist) - py * math.sin(twist)
                y = px * math.sin(twist) + py * math.cos(twist)
                z = h * top * t
                if i == levels:
                    z += h * (0.09, -0.11, -0.06, 0.02, -0.08)[(j + k) % 5] * (1 if x0 < 0 else 0.8)
                elif i:
                    z += h * top / levels * rng.uniform(-0.3, 0.3)
                ring.append(Vector((cx + x * r * q, yo * d + y * d * 0.3 * (1 - 0.4 * t) * q, z)))
            rings.append(ring)
        for i in range(levels):
            for j in range(5):
                a, c = rings[i][j], rings[i][(j + 1) % 5]
                e, f = rings[i + 1][(j + 1) % 5], rings[i + 1][j]
                for side, (p, q, apex) in enumerate(((a, c, e), (e, f, a))):
                    pick = rng.random()
                    if pick < 0.24:
                        b.face((p, q, apex), "shard")
                        continue
                    face_light = (0.55, 1.0, 0.7, 0.3, 0.25)[j]
                    level = face_light * rng.choice((0.018, 0.04, 0.075, 0.14, 0.4))
                    glow = (1.0, 0.78, 0.5) if i == 0 or (i == 1 and side == 0) else SILVER
                    level *= 2.0 if i == 0 else 1.0
                    b.shade_tri(p, q, apex, strips, glow, level * (1.8 if side == 0 else 0.35),
                                level * (0.3 if side == 0 else 1.4))
        b.face(rings[-1], b.tone(SILVER, 0.04))
        if s.lod < 2 and k < 4:
            for _ in range(9):
                i, j = rng.randrange(0, levels - 1), rng.choice((0, 1))
                a, c = rings[i][j], rings[i][j + 1]
                e, f = rings[i + 1][j + 1], rings[i + 1][j]
                out = Vector((0, -d * 0.012, 0))
                u0, u1 = rng.uniform(0.1, 0.35), rng.uniform(0.6, 0.9)
                v0, v1 = rng.uniform(0.15, 0.35), rng.uniform(0.6, 0.85)
                b.face([a.lerp(c, u).lerp(f.lerp(e, u), t) + out for u, t in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))], "rooms")
                for row in range(2):
                    t = v0 + (v1 - v0) * (row * 0.5 + 0.2)
                    b.beam(a.lerp(c, u0).lerp(f.lerp(e, u0), t) + out * 1.3, a.lerp(c, u1).lerp(f.lerp(e, u1), t) + out * 1.3,
                           w * 0.0026, b.tone((1.0, 0.66, 0.32), 0.35), sides=3)
        if s.lod == 2:
            continue
        for j in range(5):
            b.path([r[j] for r in rings], w * (0.0065 if j < 2 else 0.004), b.tone(SILVER, 0.6 if j in (0, 1) else 0.25 if j == 2 else 0.05), sides=3, caps=False)
        for i in range(1, levels):
            for j in range(3):
                b.beam(rings[i][j], rings[i][j + 1], w * 0.0022, b.tone(SILVER, 0.045), sides=3)
    zs = [h * t for t in (0.0, 0.25, 0.5, 0.75, 0.98)]
    half = [0.12, 0.155, 0.15, 0.115, 0.038]
    cols, rows = s.by_lod(15, 13, 3), s.by_lod(30, 24, 3)
    for r_i in range(rows):
        z0, z1 = zs[-1] * r_i / rows, zs[-1] * (r_i + 1) / rows
        flick = rng.uniform(0.75, 1.2) * (1.0 - 0.55 * max(r_i / rows - 0.6, 0) / 0.4)
        for c_i in range(cols):
            off = (c_i + 0.5) / cols * 2 - 1
            level = (0.04 + 1.8 * math.exp(-(off / 0.6) ** 2)) * flick * rng.choice((0.45, 0.75, 1.0, 1.0, 1.2))
            mix = math.exp(-(off / 0.3) ** 2) * 0.45
            colour = tuple(a * (1 - mix) + mix for a in s.tint)
            quad = []
            for zz, edge in ((z0, 0), (z0, 1), (z1, 1), (z1, 0)):
                half_w = np.interp(zz, zs, half) * w * 1.12
                quad.append((((c_i + edge) / cols * 2 - 1) * half_w, d * 0.04 + off * off * d * 0.08, zz))
            b.face(quad, b.tone(colour, level))
    _mast(s, 0, d * 0.06, zs[-1], h, w * 0.008)
    if s.lod == 2:
        return
    # broad slivers of the shards reach in from both sides and break up the light
    for i in range(13):
        z = h * (0.01 + 0.066 * i + rng.uniform(-0.015, 0.015))
        r = np.interp(z, zs, half) * w * 1.3
        side = 1 if i % 2 else -1
        reach = -side * r * rng.uniform(-0.2, 0.75)
        tri = ((side * r, -d * 0.07, z), (reach, -d * 0.075, z + h * rng.uniform(0.02, 0.09)),
               (side * r, -d * 0.07, z + h * rng.uniform(0.035, 0.08)))
        b.face(tri, b.tone(SILVER, rng.choice((0.008, 0.016, 0.035))))
        b.beam(tri[0], tri[1], w * 0.0016, b.tone(SILVER, 0.06), sides=3)
    decks = ((0.17, -0.27, 0.16), (0.27, 0.22, 0.14), (0.40, -0.13, 0.15), (0.50, 0.21, 0.165), (0.63, -0.2, 0.13),
             (0.72, 0.10, 0.11), (0.33, 0.05, 0.095), (0.82, -0.08, 0.085))
    for i, (t, cx, rx) in enumerate(decks):
        cx, rx, z = cx * w, rx * w, h * t
        ry, cy = d * 0.2, -d * (0.27 if abs(cx) > 0.1 * w else 0.18)
        loop = lambda k, zz: oval(zz, rx * k, ry * k, s.by_lod(32, 24, 8), cx, cy)
        b.loft([loop(0.25, z - h * 0.03), loop(0.6, z - h * 0.017)], "trim")
        b.loft([loop(0.6, z - h * 0.017), loop(0.97, z - h * 0.006)], b.tone((1.0, 0.72, 0.42), 0.2))
        b.loft([loop(0.97, z - h * 0.006), loop(1.0, z), loop(1.0, z + h * 0.002)], "trim", cap="leaf_floor")
        b.path(loop(0.99, z - h * 0.003) + loop(0.99, z - h * 0.003)[:1], w * 0.0022, "lamp", sides=3, caps=False)
        b.loft([loop(0.45, z), loop(0.45, z + h * 0.018)], "rooms")
        b.loft([loop(0.55, z + h * 0.018), loop(0.55, z + h * 0.022)], "trim", cap="solid", bottom="trim")
        b.garden(z + h * 0.002, rx, ry, 14, w * 0.014, rng, cx, cy, inner=0.66)


# ---- cantilever
STONE = (0.8, 0.74, 0.68)


def _leg(s, a, c, ta, tc, y, depth, lit=0.26):
    """A thick concrete member in the x-z plane, its front face washed from below."""
    b = s.b
    a, c = Vector((a[0], 0, a[1])), Vector((c[0], 0, c[1]))
    u = (c - a).normalized()
    side = Vector((u.z, 0, -u.x))
    if side.x < 0:
        side = -side
    n = s.by_lod(10, 8, 1)
    front, back = Vector((0, y, 0)), Vector((0, y + depth, 0))
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        p0, p1 = a.lerp(c, t0), a.lerp(c, t1)
        w0, w1 = ta + (tc - ta) * t0, ta + (tc - ta) * t1
        level = lit * (0.16 + 0.84 * math.exp(-t0 * 3.0))
        for e0, e1, k, lift in ((-1.0, -0.45, 1.5, 0.0), (-0.45, 0.45, 0.75, 0.12), (0.45, 1.0, 0.45, 0.0)):
            push = Vector((0, -lift * depth, 0))
            b.face((p0 + side * w0 * e0 + front + push, p0 + side * w0 * e1 + front + push,
                    p1 + side * w1 * e1 + front + push, p1 + side * w1 * e0 + front + push), b.tone(STONE, level * k))
        for e, k in ((-1.0, 0.9), (1.0, 0.25)):
            b.face((p0 + side * w0 * e + front, p0 + side * w0 * e + back, p1 + side * w1 * e + back,
                    p1 + side * w1 * e + front), b.tone(STONE, level * k))
    for e in (-1.0, 1.0):
        b.beam(a + side * ta * e + Vector((0, y - 0.2, 0)), c + side * tc * e + Vector((0, y - 0.2, 0)), tc * 0.05,
               b.tone(STONE, 0.085))
    b.face((c - side * tc + front, c + side * tc + front, c + side * tc + back, c - side * tc + back), "leg")


def cantilever(s):
    b, w, h, d, rng, v = s.b, s.w, s.h, s.d, s.rng, s.variant % 2
    lo, hi = h * 0.27, h * 0.86
    yf, back = -d * 0.24, d * 0.42
    floors = s.by_lod(14, 12, 3)
    fh = (hi - lo) / floors
    # a deep wedge: it hangs far out to the left, less to the right
    left = lambda t: -w * (0.09 + 0.41 * t)
    right = lambda t: w * (0.13 + 0.31 * t)
    rows = []
    for i in range(floors):
        t = (i + 0.5) / floors
        z = lo + i * fh
        xl, xr = left(t) - (w * 0.035 if i % 3 == 2 else 0), right(t) + (w * 0.02 if i % 4 == 3 else 0)
        rows.append((z, xl, xr))
    for i, (z, xl, xr) in enumerate(rows):
        b.box(((xl + xr) / 2, (yf + d * 0.05 + back) / 2, z + fh * 0.5), (xr - xl - w * 0.015, back - yf - d * 0.05, fh * 0.98),
              "wall")
        if s.lod == 2:
            b.box(((xl + xr) / 2, yf, z + fh * 0.5), (xr - xl, d * 0.04, fh * 0.55), "rooms")
            continue
        x = xl
        while x < xr - 1.0:
            bw = min(rng.uniform(0.04, 0.12) * w, xr - x)
            if xr - x - bw < 0.03 * w:
                bw = xr - x
            cx = x + bw / 2
            kind = rng.choice(("room", "room", "room", "room", "dark", "balcony", "balcony", "garden"))
            y = yf + d * rng.uniform(-0.045, 0.02) + (d * 0.07 if kind in ("balcony", "garden") else 0)
            if kind == "dark":
                b.box((cx, y + d * 0.03, z + fh * 0.46), (bw * 0.96, d * 0.06, fh * 0.72), "shard")
            else:
                b.box((cx, y + d * 0.03, z + fh * 0.46), (bw * 0.94, d * 0.06, fh * 0.7), "rooms")
                if rng.random() < 0.6:
                    lit = b.tone((1.0, 0.6, 0.27), rng.choice((0.18, 0.35, 0.6, 1.0)))
                    b.face([(cx + i_ * bw * 0.42, y - 0.05, z + fh * zz) for i_, zz in ((-1, 0.2), (1, 0.2), (1, 0.7), (-1, 0.7))], lit)
                for j in range(1, int(bw / 3.2) + 1):
                    b.box((x + j * bw / (int(bw / 3.2) + 1), y - 0.1, z + fh * 0.46), (0.3, 0.3, fh * 0.72), "solid")
            # each bay has its own slab, so no floor line runs straight across
            front = yf - d * rng.choice((0.02, 0.05, 0.05, 0.1))
            lift = fh * rng.choice((0.0, 0.0, 0.08))
            b.box((cx, (front + yf + d * 0.1) / 2, z + fh * 0.9 + lift), (bw * 1.01, yf + d * 0.1 - front, fh * 0.17), "solid")
            if rng.random() < 0.45:
                b.box((cx, front - 0.1, z + fh * 0.9 + lift), (bw * 0.9, 0.15, fh * 0.09), b.tone(STONE, rng.choice((0.02, 0.04))))
            if kind in ("balcony", "garden"):
                under = z + fh * 0.07
                b.box((cx, front + 0.2, under + 1.15), (bw * 0.95, 0.12, 0.12), "trim")
                b.box((cx, y - 0.25, z + fh * 0.75), (bw * 0.8, 0.2, fh * 0.07), "lamp")
                if kind == "garden":
                    for _ in range(int(bw / 2.5) + 2):
                        b.blob((x + rng.uniform(0.1, 0.9) * bw, front + 1.0, under + 0.6), rng.uniform(0.7, 1.6), "leaf", rng)
                else:
                    for _ in range(rng.randint(1, 3)):
                        b.box((x + rng.uniform(0.1, 0.9) * bw, front + 0.9, under + 0.9), (0.55, 0.4, 1.8), "solid")
            b.box((x, (yf + front) / 2, z + fh * 0.5), (w * 0.006, yf - front + d * 0.04, fh), "trim")
            x += bw
    r0, r1 = rows[-1][1], rows[-1][2]
    deck = hi + h * 0.025
    b.box(((r0 + r1) / 2, (yf - d * 0.1 + back) / 2, hi + h * 0.012), (r1 - r0 + w * 0.025, back - yf + d * 0.1, h * 0.028), "leg")
    b.box(((r0 + r1) / 2, yf - d * 0.105, hi + h * 0.016), (r1 - r0, 0.4, h * 0.006), b.tone(STONE, 0.07))
    # the frame lies in the facade, on the piers
    y, depth = yf - d * 0.13, d * 0.09
    t = w * 0.022
    knee = lo + h * 0.015
    if v == 0:
        for sx, edge in ((-1, left(0.93)), (1, right(0.93))):
            _leg(s, (sx * w * 0.035, knee), (edge * 0.96, deck), t * 1.25, t, y, depth, lit=0.11)
        _leg(s, (-w * 0.06, knee), (w * 0.06, knee), t * 1.1, t * 1.1, y - 0.3, depth, lit=0.06)
    else:
        for sx, edge in ((-1, left(0.93)), (1, right(0.93))):
            _leg(s, (0, knee), (edge * 0.96, deck), t * 1.4, t, y, depth, lit=0.07)
            _leg(s, (0, lo + (hi - lo) * 0.45), (edge * 0.3, deck), t * 0.7, t * 0.6, y + 0.4, depth * 0.8, lit=0.05)
    _leg(s, (w * 0.17, lo + (hi - lo) * 0.16), (right(0.93) * 0.72, deck), t * 0.6, t * 0.55, y + 0.6, depth * 0.7, lit=0.05)
    # splayed concrete piers under the point of the wedge
    for x0, x1, a, c, yy in ((-0.2, -0.06, 1.3, 0.9, y - d * 0.04), (0.2, 0.08, 1.7, 1.1, y - d * 0.02),
                             (-0.045, -0.03, 1.2, 0.8, y + d * 0.08), (0.13, 0.1, 1.1, 0.8, d * 0.3),
                             (-0.14, -0.08, 1.1, 0.8, d * 0.3)):
        _leg(s, (x0 * w, 0), (x1 * w, knee), t * a * 1.3, t * c, yy, depth * 1.3, lit=0.1)
    b.box((0, d * 0.1, lo - h * 0.02), (w * 0.2, d * 0.5, h * 0.05), "leg")
    core = lambda z: chamfer(z, w * 0.07, d * 0.18, w * 0.02, cy=d * 0.16)
    b.loft([core(0), core(lo)], "wall", cap="trim")
    count = s.by_lod(46, 38, 5)
    for i in range(count):
        x = r0 + (r1 - r0) * (0.03 + 0.94 * i / (count - 1))
        th = (h - deck) * rng.uniform(0.18, 0.8)
        if i == count * 2 // 3:
            th = h - deck
        tw, ty = (r1 - r0) / count * rng.uniform(0.8, 1.35), rng.uniform(-0.2, 0.3) * d
        b.box((x, ty, deck + th * 0.4), (tw, tw, th * 0.8), "wall")
        if s.lod < 2:
            b.box((x, ty, deck + th * 0.81), (tw * 1.08, tw * 1.08, th * 0.025), "lamp" if i % 3 == 0 else "trim")
            b.box((x, ty, deck + th * 0.86), (tw * 0.55, tw * 0.55, th * 0.1), "solid")
        _mast(s, x, ty, deck + th * 0.85, deck + th, tw * 0.09)
    if s.lod < 2:
        for i in range(s.by_lod(70, 55, 0)):
            b.blob((rng.uniform(r0, r1), yf - d * rng.uniform(0.02, 0.09), deck + 0.8), rng.uniform(0.8, 2.0), "leaf", rng)


# ---- spires
def spire_tower(s):
    (_gothic_spire, _mast_slab, _collar_spire)[s.variant % 3](s)


def _gothic_spire(s):
    b, w, h, d = s.b, s.w, s.h, s.d
    n = s.by_lod(16, 16, 8)

    def star(z, k):
        ring = oval(z, w / 2 * k, d / 2 * k, n)
        return [Vector((p.x * (1 if i % 2 else 0.76), p.y * (1 if i % 2 else 0.76), z)) for i, p in enumerate(ring)]

    tiers = ((0, 0.34, 0.86, 0.78), (0.34, 0.54, 0.72, 0.63), (0.54, 0.68, 0.57, 0.47), (0.68, 0.78, 0.41, 0.31),
             (0.78, 0.84, 0.25, 0.13))
    if s.lod == 2:
        tiers = ((0, 0.45, 0.84, 0.62), (0.45, 0.84, 0.46, 0.14))
    for z0, z1, k0, k1 in tiers:
        ring = lambda z, z0=z0, z1=z1, k0=k0, k1=k1: star(z, k0 + (k1 - k0) * (z / h - z0) / (z1 - z0))
        b.loft([ring(z0 * h), ring(z1 * h)], "wall", cap="trim")
        _bands(s, ring, z0 * h, z1 * h, out=1.025, step=24)
        if s.lod == 2:
            continue
        b.loft([star(z1 * h - h * 0.02, k1 * 1.012), star(z1 * h, k1 * 1.015)], b.tone(s.tint, 0.14))
        for a in (-math.pi / 2, 0, math.pi / 2, math.pi):
            c, sn = math.cos(a), math.sin(a)
            foot = Vector((w / 2 * k0 * 1.17 * c, d / 2 * k0 * 1.17 * sn, z0 * h))
            tip = Vector((w / 2 * k1 * 1.08 * c, d / 2 * k1 * 1.08 * sn, (z1 + 0.055) * h))
            knee = Vector((foot.x * 0.95, foot.y * 0.95, z1 * h))
            pts = [bezier(foot, knee, tip, j / 7) for j in range(8)]
            for j in range(7):
                b.path(pts[j:j + 2], w * 0.022 * (1 - 0.8 * j / 7), b.tone(SILVER, 0.16 * (1 - j / 9)), caps=False)
    b.loft([oval(h * 0.84, w * 0.045, d * 0.045, 8), oval(h * 0.93, w * 0.016, d * 0.016, 8),
            oval(h, w * 0.002, d * 0.002, 8)], "trim", cap="trim")
    if s.lod < 2:
        for t, k in ((0.865, 0.11), (0.895, 0.075), (0.925, 0.045)):
            b.loft([oval(h * t, w * k, d * k, 14), oval(h * t + h * 0.004, w * k, d * k, 14)], "accent", cap="trim",
                   bottom="trim")


def _mast_slab(s):
    b, w, h, d = s.b, s.w, s.h, s.d
    for x0, x1, top, depth in ((-0.5, 0.06, 0.8, 1.0), (0.06, 0.5, 0.72, 0.86), (-0.3, 0.26, 0.86, 0.7)):
        cx, half = (x0 + x1) / 2 * w, (x1 - x0) / 2 * w
        ring = lambda z, cx=cx, half=half, depth=depth: chamfer(z, half, d / 2 * depth, w * 0.03, cx=cx)
        b.loft([ring(0), ring(h * top)], "wall", cap="trim")
        _bands(s, ring, 0, h * top, step=22)
        if s.lod < 2:
            b.loft([ring(h * top), ring(h * (top + 0.006))], "lamp")
    for x, top, r in ((-0.22, 1.0, 0.03), (0.05, 0.95, 0.022), (0.3, 0.9, 0.018)):
        _mast(s, x * w, 0, h * 0.72, h * top, w * r)
        if s.lod < 2:
            for k in (0.4, 0.65):
                b.box((x * w, 0, h * (0.8 + (top - 0.8) * k)), (w * 0.14, w * 0.03, h * 0.004), "trim")
    if s.lod < 2:
        for x in (-0.42, -0.08, 0.16, 0.42):
            b.box((x * w, -d * 0.52, h * 0.36), (w * 0.022, d * 0.04, h * 0.72), "trim")


def _collar_spire(s):
    b, w, h, d = s.b, s.w, s.h, s.d
    n = s.by_lod(24, 16, 8)
    tiers = s.by_lod(9, 8, 3)
    for i in range(tiers):
        z0, z1 = h * 0.86 * i / tiers, h * 0.86 * (i + 1) / tiers
        k = 0.82 - 0.68 * (i / tiers) ** 1.3
        ring = lambda z, k: oval(z, w / 2 * k, d / 2 * k, n)
        b.loft([ring(z0, k), ring(z1, k * 0.9)], "wall", cap="trim")
        if s.lod < 2:
            b.loft([ring(z1 - h * 0.012, k * 0.9), ring(z1, k * 1.2)], b.tone(s.tint, 0.1))
            b.loft([ring(z1, k * 1.2), ring(z1 + h * 0.004, k * 1.2)], "trim", cap="trim")
    b.beam((0, 0, h * 0.86), (0, 0, h), w * 0.06, "trim", r1=w * 0.004, sides=6)


# ---- leaf towers
def _half_leaf(t):
    return max(math.sin(math.pi * (0.14 + 0.86 * t)), 0.0) ** 0.75


def leaf_tower(s):
    (_ribbon_leaf, _petal_leaf, _sail_leaf)[s.variant % 3](s)


def _core(s, k):
    b, w, h, d = s.b, s.w, s.h, s.d
    n, levels = s.by_lod(32, 24, 10), s.by_lod(40, 30, 6)
    ring = lambda z, g=1.0: oval(z, w * 0.38 * k * _half_leaf(z / h) * g, d * 0.38 * k * _half_leaf(z / h) * g, n)
    b.loft([ring(h * 0.95 * i / levels) for i in range(levels + 1)], "wall", cap="trim")
    _bands(s, ring, 0, h * 0.89, out=1.04, step=18)
    return ring


def _ribbon_leaf(s):
    b, w, h, d = s.b, s.w, s.h, s.d
    ring = _core(s, 1.0)
    steps = s.by_lod(64, 48, 8)

    def ribbon(phase, grow):
        out = []
        for i in range(steps + 1):
            t = i / steps
            a = phase + TAU * 1.0 * t
            k = _half_leaf(t * 0.985) * grow + 0.02 * (1 - t)
            out.append(Vector((w * 0.47 * k * math.cos(a), d * 0.47 * k * math.sin(a), t * h * 0.985)))
        return out

    for phase in (math.pi * 0.95, math.pi * 1.95):
        line = ribbon(phase, 1.0)
        width = [w * 0.055 * (0.35 + math.sin(math.pi * i / steps) * 0.65) for i in range(steps + 1)]
        for i in range(0, steps, 2):
            level = 0.04 + 0.22 * math.exp(-i / steps * 3) + 0.08 * (line[i].y < 0)
            b.path(line[i:i + 3], width[i:i + 3], b.tone((0.95, 0.9, 0.82), level), flat=1.7, caps=False)
        if s.lod < 2:
            b.path(ribbon(phase, 1.08), [x * 0.07 for x in width], "accent_dim", sides=3)
    if s.lod < 2:
        for t in (0.3, 0.62):
            b.loft([ring(h * t, 1.22), ring(h * t + h * 0.006, 1.22)], "trim", cap="leaf_floor",
                   bottom=b.tone((1.0, 0.7, 0.4), 0.18))
            b.garden(h * t + h * 0.006, w * 0.38 * _half_leaf(t) * 1.2, d * 0.38 * _half_leaf(t) * 1.2, 16, w * 0.025,
                     s.rng, inner=0.85)
    _mast(s, 0, 0, h * 0.95, h, w * 0.012)


def _blade(s, angle, top, reach, spread, level):
    """A curved petal standing round the core, lit from its foot."""
    b, w, h, d = s.b, s.w, s.h, s.d
    m = s.by_lod(20, 14, 3)
    rows = []
    for off in (-1, 0, 1):
        row = []
        for i in range(m + 1):
            t = i / m
            r = reach * (0.45 + 0.55 * math.sin(math.pi * min(t * 1.15, 1.0))) * (1 - 0.6 * t ** 4)
            a = angle + off * spread * math.sin(math.pi * (0.12 + 0.88 * t))
            k = r * (1.0 if off == 0 else 0.9)
            row.append(Vector((w / 2 * k * math.cos(a), d / 2 * k * math.sin(a), h * top * t)))
        rows.append(row)
    for j in range(2):
        for i in range(m):
            t = i / m
            b.face((rows[j][i], rows[j + 1][i], rows[j + 1][i + 1], rows[j][i + 1]),
                   b.tone((0.88, 0.86, 0.94), level * (0.45 + 1.4 * math.exp(-t * 2.5)) * (1.0, 0.55)[j]))
    if s.lod < 2:
        for row in (rows[0], rows[2]):
            b.path(row, w * 0.008, "trim", sides=3)
        b.path(rows[1], w * 0.003, "accent_dim", sides=3)


def _petal_leaf(s):
    _core(s, 0.72)
    for i in range(6 if s.lod < 2 else 3):
        a = TAU * i / (6 if s.lod < 2 else 3) - math.pi / 2 + 0.52
        _blade(s, a, 0.9 if i % 2 else 0.64, 0.98, 0.34, 0.24 if math.sin(a) < 0 else 0.1)
    _mast(s, 0, 0, s.h * 0.95, s.h, s.w * 0.012)


def _sail_leaf(s):
    b, w, h, d = s.b, s.w, s.h, s.d
    m = s.by_lod(30, 24, 6)
    for sx, top in ((-1, 1.0), (1, 0.93)):
        outer, inner = [], []
        for i in range(m + 1):
            t = i / m
            bulge = math.sin(math.pi * (0.1 + 0.9 * t)) ** 0.8
            outer.append(Vector((sx * w * (0.04 + 0.46 * bulge), 0, h * top * t)))
            inner.append(Vector((sx * w * (0.03 + 0.16 * bulge), 0, h * top * t)))
        for side in (-1, 1):
            ridge = [Vector(((o.x + n.x) / 2, side * d * 0.42 * _half_leaf(i / m * 0.98), o.z))
                     for i, (o, n) in enumerate(zip(outer, inner))]
            b.loft([outer, ridge] if side < 0 else [ridge, outer], "wall", closed=False)
            b.loft([ridge, inner] if side < 0 else [inner, ridge], "shard", closed=False)
            if s.lod < 2:
                b.path(ridge, w * 0.007, "trim", sides=3)
        for row in (outer, inner):
            b.path(row, w * 0.012, b.tone((0.95, 0.9, 0.82), 0.1), sides=4)
    for t in (0.2, 0.42, 0.66) if s.lod < 2 else ():
        half = w * (0.04 + 0.18 * math.sin(math.pi * (0.1 + 0.9 * t)) ** 0.8)
        b.box((0, 0, h * t), (half * 2, d * 0.3, h * 0.012), "rooms")
        b.box((0, 0, h * t - h * 0.008), (half * 2, d * 0.34, h * 0.004), "lamp")
    _mast(s, -w * 0.04, 0, h * 0.95, h, w * 0.012)


# ---- ring
GLOW = (1.0, 0.64, 0.3)


def _lit(s, low, high, levels, gap=0.16, closed=True):
    """A band of rooms between two rings: one warm pane per bay, each with its own brightness."""
    for i in range(len(low) - (0 if closed else 1)):
        j = (i + 1) % len(low)
        a, b_, c, d = low[i], low[j], high[j], high[i]
        s.b.face((a, a.lerp(b_, 1 - gap), d.lerp(c, 1 - gap), d), s.b.tone(GLOW, s.rng.choice(levels)))
        s.b.face((a.lerp(b_, 1 - gap), b_, c, d.lerp(c, 1 - gap)), "solid")


def ring(s):
    b, w, h, d, rng, v = s.b, s.w, s.h, s.d, s.rng, s.variant % 3
    n = s.by_lod(96, 72, 14)
    R, ry = w / 2, d / 2
    z = h * (0.57, 0.49, 0.64)[v]
    th = max(h * 0.085, 5.0)
    warm, pale = (1.0, 0.66, 0.34), (0.8, 0.9, 1.0)

    def hoop(k, th_, zz, z_, count=n, scale=1.0):
        return oval(z_ + zz * th_, R * (1 - (1 - k) * 0.62) * scale, ry * (1 - (1 - k) * 0.62) * scale, count)

    def station(z_, th_, scale, detail):
        profile = [(0.62, -0.44, b.tone(pale, 0.035)), (0.74, -0.5, b.tone(warm, 0.34)), (0.80, -0.56, "trim"),
                   (0.86, -0.72, b.tone(warm, 0.5)), (0.91, -0.72, "trim"), (0.95, -0.58, b.tone(pale, 0.26)),
                   (0.985, -0.40, "trim"), (0.985, -0.30, "rooms"), (0.985, 0.28, "trim"), (1.0, 0.32, "trim"),
                   (1.0, 0.44, "trim"), (0.95, 0.5, "solid"), (0.80, 0.5, "trim"), (0.78, 0.36, "rooms"),
                   (0.76, -0.25, "trim"), (0.62, -0.44, None)]
        if not detail:
            profile = [(0.7, -0.5, b.tone(warm, 0.3)), (0.99, -0.45, "rooms"), (1.0, 0.45, "trim"),
                       (0.8, 0.45, "rooms"), (0.7, -0.5, None)]
        for (k0, z0, mat), (k1, z1, _) in zip(profile, profile[1:]):
            low, high = hoop(k0, th_, z0, z_, scale=scale), hoop(k1, th_, z1, z_, scale=scale)
            if detail and mat.startswith("accent_t") and z0 < 0:
                _lit(s, low, high, (0.25, 0.6, 1.0, 1.0, 1.6))
            else:
                b.loft([low, high], mat)
        if detail:
            for k, zz, mat in ((0.63, -0.46, "lamp"), (0.83, -0.66, "lamp"), (0.94, -0.66, "lamp")):
                pts = hoop(k, th_, zz, z_, scale=scale)
                b.path(pts + pts[:2], th_ * 0.035, mat, sides=3, caps=False)

    station(z, th, 1.0, s.lod < 2)
    for k, zz in ((1.003, 0.40), (1.003, -0.36))[:s.by_lod(2, 2, 1)]:
        pts = hoop(k, th, zz, z)
        b.path(pts + pts[:2], th * 0.022, "accent_dim", sides=3, caps=False)
    if s.lod < 2:
        station(z - th * 2.3, th * 0.6, 0.46, True)
        # soft glowing name boards on the front of the band
        for a in (math.pi * 1.5 - 0.62, math.pi * 1.5 + 0.62):
            seg = [a + (i / 8 - 0.5) * 0.52 for i in range(9)]
            rows = [[Vector((R * 1.012 * math.cos(q), ry * 1.012 * math.sin(q), z + zz * th)) for q in seg]
                    for zz in (-0.34, -0.11, 0.12, 0.36)]
            for j in range(3):
                b.loft(rows[j:j + 2], b.tone(s.tint, (0.05, 0.11, 0.07)[j]), closed=False)
            b.path(rows[0], th * 0.025, "trim", sides=3)
            b.path(rows[-1], th * 0.025, "trim", sides=3)
            for i in range(1, 8):
                lift = Vector((0, -ry * 0.012, 0))
                b.beam(rows[1][i] + lift, rows[2][i] + lift, R * 0.007, "lamp")
    core = lambda zz, k: oval(zz, w * 0.08 * k, d * 0.11 * k, s.by_lod(16, 12, 6))
    b.loft([core(0, 1.25), core(z, 0.9), core(h * 0.9, 0.3)], "wall", cap="trim")
    _mast(s, 0, 0, h * 0.9, h, w * 0.012)
    for tx, ty, top in ((-0.2, 0.1, 0.9), (0.17, -0.12, 0.84), (-0.08, -0.22, 0.7), (0.3, 0.16, 0.66)) if s.lod < 2 else ():
        x, y, r = tx * w, ty * d, w * 0.028
        rings = [oval(h * top * f, r * k, r * k, 10, x, y) for f, k in ((0, 1.2), (0.55, 1.0), (0.85, 0.75), (1.0, 0.1))]
        for j in range(3):
            b.loft(rings[j:j + 2], "rooms" if j < 2 else "shell")
        for i in (0, 3, 5, 8):
            b.path([ring_[i] for ring_ in rings], w * 0.0028, b.tone((0.85, 0.93, 1.0), 0.35), sides=3)
    sails = ((-1, 0.97, 0.11, 0.0), (1, 0.92, 0.12, 0.05), (-1, 0.82, 0.2, -0.2), (1, 0.86, 0.18, -0.18),
             (-1, 0.55, 0.22, 0.1), (1, 0.5, 0.21, 0.12))
    for sx, top, reach, y in sails if s.lod < 2 else sails[:2]:
        base = Vector((sx * w * reach * 0.7, y * d, 0))
        bow = Vector((sx * w * reach * 1.25, y * d, h * top * 0.78))
        tip = Vector((sx * w * reach * 0.2, y * d * 0.6, h * top))
        m = s.by_lod(14, 14, 4)
        outer = [bezier(base, bow, tip, i / m) for i in range(m + 1)]
        inner = [bezier(base * 0.3, Vector((sx * w * reach * 0.12, y * d, h * top * 0.5)), tip, i / m) for i in range(m + 1)]
        b.loft([inner, outer], "shard", closed=False)
        for row, r in ((outer, 0.016), (inner, 0.009)):
            for i in range(m):
                level = 0.05 + 0.26 * math.exp(-i / m * 2.2) + 0.1 * (i / m) ** 3
                b.path(row[i:i + 2], w * r * (1 - 0.75 * i / m), b.tone((0.9, 0.93, 1.0), level), caps=False)
        if s.lod < 2:
            for i in range(3, 13, 3):
                b.beam(inner[i], outer[i + 1], w * 0.0035, "shell")
    for a in (0.25, 0.75, 1.25, 1.75):
        q = a * math.pi
        x, y = R * 0.86 * math.cos(q), ry * 0.86 * math.sin(q)
        foot = Vector((x * 0.6, y * 0.6, 0))
        head = Vector((x, y, z - th * 0.62))
        for i in range(s.by_lod(5, 4, 1)):
            t0, t1 = i / s.by_lod(5, 4, 1), (i + 1) / s.by_lod(5, 4, 1)
            b.beam(foot.lerp(head, t0), foot.lerp(head, t1), w * (0.02 - 0.008 * t0),
                   b.tone((0.9, 0.9, 0.95), 0.03 + 0.12 * (1 - t0)), r1=w * (0.02 - 0.008 * t1), sides=6)
    if s.lod < 2:
        b.garden(z + th * 0.48, R * 0.93, ry * 0.93, s.by_lod(190, 130, 0), th * 0.18, rng, inner=0.9)
        for i in range(10):
            q = TAU * (i + 0.3) / 10
            x, y = R * 0.89 * math.cos(q), ry * 0.89 * math.sin(q)
            b.loft([oval(z + th * 0.5, w * 0.018, w * 0.018, 8, x, y), oval(z + th * 1.0, w * 0.014, w * 0.014, 8, x, y)],
                   "rooms", cap="trim")


# ---- floating islands
def disc(s):
    b, w, h, d, rng, v = s.b, s.w, s.h, s.d, s.rng, s.variant % 3
    n = s.by_lod(64, 48, 12)
    R, ry = w / 2, d / 2
    deck = h * (0.62, 0.56, 0.6)[v]
    loop = lambda k, z, c=n: oval(z, R * k, ry * k, c)
    warm, violet = (1.0, 0.66, 0.36), (0.66, 0.68, 1.0)
    profile = [(0.012, 0.0, "trim"), (0.07, 0.14, b.tone(warm, 0.2)), (0.16, 0.24, "trim"), (0.30, 0.34, b.tone(warm, 0.55)),
               (0.36, 0.37, b.tone(violet, 0.035)), (0.55, 0.52, "trim"), (0.62, 0.56, b.tone(warm, 0.4)),
               (0.68, 0.59, b.tone(violet, 0.045)), (0.90, 0.76, "trim"), (0.95, 0.79, "rooms"), (0.95, 0.90, "trim"),
               (1.0, 0.91, b.tone((0.85, 0.9, 1.0), 0.09)), (1.0, 0.97, "solid"), (0.93, 1.0, None)]
    if s.lod == 2:
        profile = [(0.012, 0.0, "solid"), (0.3, 0.45, b.tone(warm, 0.6)), (0.95, 0.75, b.tone(warm, 0.3)), (1.0, 1.0, None)]
    for (k0, z0, mat), (k1, z1, _) in zip(profile, profile[1:]):
        low, high = loop(k0, z0 * deck), loop(k1, z1 * deck)
        if s.lod < 2 and (mat.startswith("accent_t") and k1 < 0.99 or mat == "rooms"):
            _lit(s, low, high, (0.25, 0.6, 1.0, 1.0, 1.6))
        else:
            b.loft([low, high], mat)
    if s.lod < 2:
        for k, z, tall in ((0.45, 0.40, 0.07), (0.76, 0.615, 0.075), (0.96, 0.805, 0.08)):
            _lit(s, loop(k, z * deck), loop(k, (z + tall) * deck), (0.3, 0.6, 1.0, 1.6))
            for kk, zz in ((k + 0.015, z - 0.005), (k + 0.015, z + tall)):
                pts = loop(kk, zz * deck)
                b.loft([pts, loop(kk + 0.012, zz * deck + h * 0.008)], "trim")
            for p in loop(k + 0.04, (z - 0.012) * deck, s.by_lod(40, 30, 0)):
                b.speck(p, w * 0.0045, "lamp")
        for k, z, r in ((0.23, 0.22, 0.009), (0.56, 0.45, 0.007)):
            pts = loop(k, z * deck)
            b.path(pts + pts[:2], h * r, b.tone((1.0, 0.82, 0.55), 1.1), sides=4, caps=False)
    if v == 2 and s.lod < 2:
        for i, (k0, k1, mat) in enumerate(((0.93, 0.5, "leaf_floor"), (0.5, 0.44, "trim"))):
            b.loft([loop(k0, deck), loop(k1, deck)], mat)
        b.loft([loop(0.44, deck), loop(0.40, deck * 0.9)], b.tone((0.3, 0.45, 1.0), 0.9))
        b.face(loop(0.40, deck * 0.9), "solid")
    else:
        b.face(loop(profile[-1][0], deck), "leaf_floor")
    for k, z in ((0.305, 0.345), (0.625, 0.565), (1.004, 0.97)):
        pts = loop(k, z * deck)
        b.path(pts + pts[:2], h * 0.004, "lamp", sides=3, caps=False)
    if s.lod == 2:
        b.box((0, 0, deck + (h - deck) * 0.3), (w * 0.3, d * 0.3, (h - deck) * 0.6), "rooms")
        _mast(s, 0, 0, deck, h, w * 0.015)
        return
    for i in range(12):
        a = TAU * i / 12
        c, sn = math.cos(a), math.sin(a)
        pts = [Vector((R * k * c, ry * k * sn, z * deck)) for k, z in ((0.07, 0.13), (0.31, 0.33), (0.62, 0.54), (0.94, 0.78))]
        b.path(pts, w * 0.0065, "trim", sides=4)
    b.garden(deck, R, ry, s.by_lod(240, 170, 0), w * 0.028, rng, inner=0.55 if v == 2 else 0.3)
    b.garden(deck * 0.955, R * 1.02, ry * 1.02, s.by_lod(90, 70, 0), w * 0.012, rng, inner=0.96)
    rise = h - deck
    if v == 0:
        for x, y, rx, t in ((-0.3, -0.1, 0.17, 0.55), (0.04, 0.12, 0.2, 1.0), (0.38, 0.0, 0.14, 0.45), (-0.55, 0.1, 0.09, 0.34)):
            x, y, rx = x * R, y * ry, rx * R
            zt = deck + rise * t * 0.82
            b.loft([oval(deck, rx * 0.7, rx * 0.7, 20, x, y), oval(zt, rx * 0.6, rx * 0.6, 20, x, y)], "rooms", cap="trim")
            b.loft([oval(zt, rx, rx, 20, x, y), oval(zt + h * 0.012, rx * 1.04, rx * 1.04, 20, x, y),
                    oval(zt + h * 0.035, rx * 0.35, rx * 0.35, 20, x, y)], "trim", cap="trim", bottom=b.tone(warm, 0.3))
            if t == 1.0:
                _mast(s, x, y, zt, h, w * 0.01)
        for x, y in ((-0.68, -0.3), (0.64, -0.35)):
            p, top = Vector((x * R, y * ry, deck)), deck + rise * 0.5
            b.beam(p, (p.x, p.y, top), w * 0.008, "trim")
            rim = oval(top + h * 0.035, w * 0.085, w * 0.085, 14, p.x, p.y)
            for q in rim:
                b.beam((p.x, p.y, top - h * 0.02), q, w * 0.0025, "trim", sides=3)
            b.path(rim + rim[:2], w * 0.003, "lamp", sides=3, caps=False)
    elif v == 1:
        # a lotus pavilion: two rings of petals round a glowing core
        for count, reach, height, turn in ((9, 0.52, 0.55, 0.0), (7, 0.34, 0.92, 0.4)):
            for i in range(count):
                a = TAU * i / count + turn
                out = Vector((math.cos(a), math.sin(a) * ry / R, 0))
                side = Vector((-math.sin(a), math.cos(a) * ry / R, 0))
                rows = []
                for k in range(9):
                    t = k / 8
                    c = out * R * reach * (0.3 + 0.8 * t - 0.25 * t * t) + Vector((0, 0, deck + rise * height * t ** 0.8))
                    wide = R * reach * 0.34 * math.sin(math.pi * (0.1 + 0.9 * t))
                    rows.append((c - side * wide, c - out * wide * 0.35, c + side * wide))
                for k in range(8):
                    for j in (0, 1):
                        b.face((rows[k][j], rows[k][j + 1], rows[k + 1][j + 1], rows[k + 1][j]),
                               b.tone((0.95, 0.85, 1.0), 0.6 * math.exp(-k / 3) + 0.1 + 0.08 * j))
        b.loft([oval(deck, R * 0.15, ry * 0.15, 20), oval(deck + rise * 0.6, R * 0.11, ry * 0.11, 20)], "rooms", cap="trim")
        _mast(s, 0, 0, deck + rise * 0.6, h, w * 0.008)
    else:
        # a terminal: an upper ring on struts over the open middle
        top = deck + rise * 0.62
        for k0, k1, z0, z1, mat in ((0.5, 0.82, 0.0, 0.0, b.tone(warm, 0.22)), (0.82, 0.84, 0.0, 0.16, "rooms"),
                                    (0.84, 0.66, 0.16, 0.2, "solid"), (0.66, 0.5, 0.2, 0.0, "rooms")):
            b.loft([loop(k0, top + z0 * rise), loop(k1, top + z1 * rise)], mat)
        for i in range(8):
            a = TAU * (i + 0.5) / 8
            c, sn = math.cos(a), math.sin(a)
            b.beam((R * 0.82 * c, ry * 0.82 * sn, deck), (R * 0.58 * c, ry * 0.58 * sn, top + rise * 0.1), w * 0.011, "trim")
        b.garden(top + rise * 0.19, R * 0.8, ry * 0.8, 60, w * 0.016, rng, inner=0.8)
        for x in (-0.36, 0.36):
            _mast(s, x * R, ry * 0.4, top, h, w * 0.012)
    for i in range(s.by_lod(70, 50, 0)):
        x = rng.uniform(-0.2, -0.02)
        y = -ry * math.sqrt(1 - x * x) * 1.008
        end = rng.uniform(0.0, 0.5) * deck
        b.beam((x * R, y, deck * 0.99), (x * R * 1.01, y - 2, end), w * rng.uniform(0.0006, 0.0022),
               b.tone((0.6, 0.7, 1.0), rng.choice((0.04, 0.09, 0.18))), r1=w * 0.0005)


# ---- shell hall
def shell_hall(s):
    (_station if s.body == "glass" else _shells)(s)


def _station(s):
    """A ribbed glass vault over a platform: a sky train station."""
    b, w, h, d, rng = s.b, s.w, s.h, s.d, s.rng
    bays, arc = s.by_lod(22, 16, 4), s.by_lod(14, 12, 5)
    plinth = h * 0.14

    def vault(x, grow=1.0):
        t = abs(2 * x / w)
        k = (1.0 - 0.45 * t ** 4) * grow
        return [Vector((x, -d / 2 * k * math.cos(math.pi * i / arc), plinth + (h - plinth) * 0.98 * k
                        * math.sin(math.pi * i / arc))) for i in range(arc + 1)]

    xs = [-w / 2 + w * i / bays for i in range(bays + 1)]
    b.box((0, 0, plinth / 2), (w, d, plinth), "solid")
    b.shade([(-w / 2, -d / 2 - 0.05, plinth * 0.15), (w / 2, -d / 2 - 0.05, plinth * 0.15),
             (w / 2, -d / 2 - 0.05, plinth * 0.5), (-w / 2, -d / 2 - 0.05, plinth * 0.5)], 1, (1.0, 0.66, 0.35), 0.25, 0.25)
    b.face([(x, d * 0.12, plinth) for x in (-w * 0.47, w * 0.47)] + [(x, d * 0.12, h * 0.62) for x in (w * 0.4, -w * 0.4)],
           "rooms")
    for k in range(bays):
        a, c = vault(xs[k]), vault(xs[k + 1])
        for i in range(arc):
            up = i / arc
            if up < 0.22:
                continue
            if 0.4 <= up < 0.62:
                mat = b.tone(s.tint, rng.choice((0.035, 0.07, 0.13)))
            else:
                mat = "glass" if up < 0.78 else b.tone(s.tint, 0.025)
            b.face((a[i], c[i], c[i + 1], a[i + 1]), mat)
        b.face((a[0], c[0], c[0] + Vector((0, 0.3, 0)), a[0] + Vector((0, 0.3, 0))), "trim")
    for x in xs:
        b.path(vault(x, 1.012), h * 0.022, b.tone((0.85, 0.92, 1.0), 0.09), sides=4)
    for i in (arc * 2 // 9 + 1, arc // 2, arc * 3 // 4):
        b.path([vault(x, 1.018)[i] for x in xs], h * 0.014, "trim", sides=3)
    for _ in range(s.by_lod(90, 60, 0)):
        x = rng.uniform(-w * 0.45, w * 0.45)
        b.box((x, -rng.uniform(0.2, 0.44) * d, plinth + 0.9), (0.5, 0.4, 1.8), "solid")
    b.box((0, -d * 0.1, h * 0.66), (w * 0.8, d * 0.02, h * 0.012), "lamp")


def _shells(s):
    b, w, h, d, v = s.b, s.w, s.h, s.d, s.variant % 3
    plinth = h * 0.09
    for i, k in enumerate((1.0, 0.95, 0.9)):
        r = oval(plinth * i / 3, w / 2 * k, d / 2 * k, s.by_lod(48, 36, 10), power=0.75)
        b.loft([r, [p + Vector((0, 0, plinth / 3)) for p in r]], "trim", cap="solid")
        if s.lod < 2:
            b.path(r + r[:2], h * 0.003, "lamp", sides=3, caps=False)
    n, m = s.by_lod(20, 16, 4), s.by_lod(8, 6, 1)
    flood = (1.0, 0.87, 0.68)
    shells = [(-0.03, -0.47, 0.62, -0.30, 0.10, 0.26), (0.08, -0.30, 1.0, -0.13, 0.02, 0.36),
              (-0.06, 0.22, 0.82, 0.10, -0.04, 0.33), (0.12, 0.40, 0.56, 0.30, -0.10, 0.27), (0.27, 0.485, 0.36, 0.41, -0.16, 0.2)]
    if v == 1:
        shells = [(-a, -t, z, -f, y, q) for a, t, z, f, y, q in shells]
    if v == 2:
        shells = shells[:4]
    for bx, tx, th, fx, yo, q in shells:
        yo, q = yo * d, q * d
        back = Vector((bx * w, yo, plinth))
        tip = Vector((tx * w, yo, h * th))
        ridge_c = Vector((bx * w * 0.75 + tx * w * 0.25, yo, h * th * 1.08))
        ridge = [bezier(back, ridge_c, tip, i / n) for i in range(n + 1)]
        for side in (-1, 1):
            ctrl = Vector((fx * w, yo + side * q * 1.7, plinth * 0.4))
            mouth = [bezier(back, ctrl, tip, i / n) for i in range(n + 1)]
            grid = []
            for j in range(m + 1):
                t = j / m
                grid.append([r.lerp(e, t) + Vector((0, side * q * 0.34 * math.sin(math.pi * t) * math.sin(math.pi * i / n), 0))
                             for i, (r, e) in enumerate(zip(ridge, mouth))])
            for j in range(m):
                for i in range(n):
                    quad = (grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])
                    up = (quad[0].z + quad[2].z) / 2 / h
                    level = 0.3 + 1.2 * math.exp(-up * 2.6)
                    b.face(quad if side < 0 else quad[::-1],
                           b.tone(flood, level * (1.0 if j % 2 else 0.68) * (1.0 if side < 0 else 0.6)))
            if s.lod < 2:
                b.path(mouth, w * 0.0045, "shell", sides=4)
                b.path([p + Vector((0, side * w * 0.006, 0)) for p in mouth], w * 0.0012, "accent_dim", sides=3)
        if s.lod < 2:
            b.path(ridge, w * 0.004, "shell", sides=4)
        inner = [[bezier(back, Vector((fx * w, yo + side * q * 1.45, plinth * 0.4)), tip, i / n) for i in range(n + 1)]
                 for side in (-1, 1)]
        for j in range(n):
            quad = (inner[0][j], inner[0][j + 1], inner[1][j + 1], inner[1][j])
            b.face(quad, b.tone(GLOW, 0.9 * math.exp(-j / n * 1.6)))
        if s.lod < 2:
            for i in range(1, n, 2):
                b.beam(inner[0][i], inner[1][i], w * 0.0018, "rib", sides=3)
    count = s.by_lod(36, 28, 6)
    arc = [(-0.36 + 0.72 * i / count, math.sin(math.pi * i / count)) for i in range(count + 1)]
    foot = [Vector((x * w, -d * (0.22 + 0.21 * k), plinth)) for x, k in arc]
    eave = [Vector((x * w, -d * (0.2 + 0.23 * k), plinth + h * (0.07 + 0.2 * k))) for x, k in arc]
    _lit(s, foot, eave, (0.7, 1.0, 1.3), gap=0.08, closed=False)
    b.loft([eave, [Vector((x * w * 0.8, -d * 0.1, plinth + h * (0.1 + 0.27 * k))) for x, k in arc]], b.tone(flood, 0.09),
           closed=False)
    b.path(eave, h * 0.012, "trim", sides=4)
    for i in range(0, count + 1, 2) if s.lod < 2 else ():
        b.beam(foot[i] + Vector((0, -d * 0.006, 0)), eave[i] + Vector((0, -d * 0.006, 0)), w * 0.0022, "shell", sides=3)


# ---- waterfall
def waterfall_deck(s):
    b, w, h, d, rng, v = s.b, s.w, s.h, s.d, s.rng, s.variant % 3
    n = s.by_lod(64, 48, 12)
    R, ry = w / 2, d / 2
    deck = h * 0.77
    power = (1.0, 0.8, 0.9)[v]
    loop = lambda k, z, c=n: oval(z, R * k, ry * k, c, power=power)
    warm, spray = (1.0, 0.68, 0.38), (0.62, 0.95, 1.0)
    profile = [(0.45, -0.085, b.tone(warm, 0.04)), (0.66, -0.08, b.tone(warm, 0.2)), (0.72, -0.075, "trim"),
               (0.86, -0.062, b.tone(warm, 0.09)), (0.945, -0.042, "trim"), (1.0, 0.0, "trim"), (1.0, 0.02, "solid"),
               (0.965, 0.022, None)]
    for (k0, z0, mat), (k1, z1, _) in zip(profile, profile[1:]):
        low, high = loop(k0, deck + z0 * h), loop(k1, deck + z1 * h)
        if s.lod < 2 and mat.startswith("accent_t"):
            _lit(s, low, high, (0.25, 0.6, 1.0, 1.6))
        else:
            b.loft([low, high], mat)
    if s.lod < 2:
        for k, z in ((0.62, -0.125), (0.86, -0.105)):
            _lit(s, loop(k, deck + z * h), loop(k, deck + (z + 0.038) * h), (0.3, 0.6, 1.0, 1.6))
            b.loft([loop(k * 0.6, deck + z * h), loop(k + 0.02, deck + z * h)], "trim")
            pts = loop(k + 0.025, deck + z * h)
            b.path(pts + pts[:2], h * 0.0045, "lamp", sides=3, caps=False)
    b.face(loop(0.45, deck - 0.085 * h)[::-1], "solid")
    b.face(loop(0.965, deck + 0.022 * h), "leaf_floor")
    pts = loop(1.004, deck + 0.01 * h)
    b.path(pts + pts[:2], h * 0.0035, "lamp", sides=3, caps=False)
    legs = [(-0.66, 0.05, 1.0), (-0.1, 0.3, 1.15), (0.2, -0.2, 0.9), (0.72, 0.15, 0.85)]
    for lx, ly, k in legs if s.lod < 2 else legs[::2]:
        x, y = lx * R, ly * ry
        flare = [(0.085, 0.0), (0.05, 0.12), (0.036, 0.4), (0.042, 0.55), (0.08, 0.65), (0.19, 0.705)]
        rings = [oval(z * h, w * r * k * 0.8, w * r * k * 0.8, s.by_lod(20, 16, 8), x, y) for r, z in flare]
        for j in range(len(rings) - 1):
            b.loft(rings[j:j + 2], b.tone((0.95, 0.9, 0.82), (0.45, 0.24, 0.13, 0.15, 0.3)[j]))
        if s.lod < 2:
            for i in range(1, 16, 2):
                b.path([ring_[i] for ring_ in rings], w * 0.0032, "shell", sides=3)
    # the falling sheet: one continuous curtain, streaked by column, bright at lip and foot
    for x0, x1 in ((0.02, 0.66), (-0.54, -0.36)):
        cols = max(int((x1 - x0) * s.by_lod(150, 120, 6)), 2)
        rows = s.by_lod(10, 8, 1)
        streak = [rng.choice((0.14, 0.24, 0.34, 0.34, 0.5, 0.75, 1.15)) for _ in range(cols + 1)]

        def at(i, j):
            x = (x0 + (x1 - x0) * i / cols) * R
            t = j / rows
            y = -ry * max(1 - abs(x / R) ** (2 / power), 0.0) ** (power / 2) * 1.015 - ry * 0.05 * t ** 0.5
            return Vector((x, y - (i % 2) * ry * 0.006, deck * (1 - t) + h * 0.008 * t))

        for i in range(cols):
            for j in range(rows):
                t = (j + 0.5) / rows
                level = streak[i] * (0.75 + 1.3 * math.exp(-t * 8) + 1.1 * math.exp(-(1 - t) * 4)) * rng.uniform(0.8, 1.2)
                b.face((at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)), b.tone(spray, level))
        cx = (x0 + x1) / 2 * R
        cy = -ry * max(1 - abs(cx / R) ** (2 / power), 0.0) ** (power / 2)
        for i in range(s.by_lod(int((x1 - x0) * 620), int((x1 - x0) * 440), 0)):
            off = rng.gauss(0, 0.36)
            z = h * abs(rng.gauss(0, 0.05))
            p = (cx + off * (x1 - x0) * R * 1.25, cy - ry * rng.uniform(-0.04, 0.16), z + h * 0.008)
            b.speck(p, w * rng.uniform(0.0018, 0.0048), b.tone(spray, 0.2 + 0.8 * math.exp(-z / h * 14)))
    b.loft([loop(1.0, 0), loop(1.0, h * 0.008)], "trim", cap="water")
    if s.lod == 2:
        b.box((0, 0, deck + (h - deck) * 0.5), (w * 0.2, d * 0.2, h - deck), "leaf")
        return
    b.garden(deck + h * 0.02, R * 0.96, ry * 0.96, s.by_lod(300, 210, 0), w * 0.022, rng, inner=0.15)
    b.garden(deck + h * 0.028, R * 0.98, ry * 0.98, s.by_lod(50, 40, 0), w * 0.016, rng, inner=0.95)
    for i in range(70):
        a = rng.uniform(0, TAU)
        p = loop(0.985, deck)[int(a / TAU * n) % n]
        if p.y < 0 and 0.0 < p.x < 0.68 * R:
            continue
        b.path([p, p + Vector((rng.uniform(-1, 1), -0.5, -h * rng.uniform(0.04, 0.1)))], [w * 0.006, w * 0.001], "leaf", sides=3)
    for x, k in ((-0.35, 1.0), (0.45, 0.7)):
        cx, z = x * R, deck + h * 0.02
        top = z + (h - z) * k * 0.62
        b.loft([oval(z, w * 0.07, w * 0.05, 14, cx), oval(top, w * 0.065, w * 0.045, 14, cx)], "hall")
        b.loft([oval(top, w * 0.11, w * 0.08, 14, cx), oval(top + h * 0.02, w * 0.11, w * 0.08, 14, cx),
                oval(top + (h - z) * k * 0.3, w * 0.01, w * 0.01, 14, cx)], "trim", cap="trim", bottom="lamp")
    _mast(s, -0.35 * R, 0, deck + (h - deck) * 0.75, h, w * 0.006)


def pagoda(s):
    b, w, h, d, v = s.b, s.w, s.h, s.d, s.variant
    tiers = (5, 7, 4, 9, 6, 3)[v % 6]
    sides = 8 if v % 2 and s.lod < 2 else 4
    tiers = tiers if s.lod < 2 else min(tiers, 5)
    base = h * 0.075
    top = h * 0.82

    def plan(z, k, lift=0.0, per=6):
        corners = oval(z, w / 2 * k, d / 2 * k, sides, power=1.0)
        if sides == 4:
            corners = [Vector((math.copysign(w / 2 * k, p.x), math.copysign(d / 2 * k, p.y), z)) for p in corners]
        out = []
        for i in range(sides):
            for j in range(per):
                t = j / per
                p = corners[i].lerp(corners[(i + 1) % sides], t)
                e = abs(2 * t - 1) ** 3
                out.append(Vector((p.x * (1 - 0.08 * (1 - e) * bool(lift)), p.y * (1 - 0.08 * (1 - e) * bool(lift)), z + lift * e)))
        return out

    per = s.by_lod(10, 8, 1)
    for i, k in enumerate((1.0, 0.93)):
        r = plan(base * i / 2, k, per=1)
        b.loft([r, [p + Vector((0, 0, base / 2)) for p in r]], "solid", cap="trim")
    th = (top - base) / tiers
    for i in range(tiers):
        k = 0.64 - 0.34 * i / tiers
        z = base + i * th
        b.loft([plan(z, k, per=per), plan(z + th * 0.62, k, per=per)], "hall")
        if s.lod < 2:
            for p in plan(z, k * 1.02, per=3):
                b.beam(p, (p.x, p.y, z + th * 0.62), w * 0.008, "wood")
            r = plan(z + th * 0.12, k * 1.17, per=per)
            b.loft([r, [p + Vector((0, 0, th * 0.05)) for p in r]], "wood", cap="wood", bottom="wood")
            b.loft([[p + Vector((0, 0, th * 0.05)) for p in r], [p + Vector((0, 0, th * 0.085)) for p in r]], "lamp")
        eave = k + 0.34 - 0.1 * i / tiers
        lift = th * 0.2
        outer = plan(z + th * 0.55, eave, lift, per)
        mid = plan(z + th * 0.74, (eave + k) / 2, lift * 0.25, per)
        inner = plan(z + th, k * 0.9, 0, per)
        b.loft([plan(z + th * 0.62, k, per=per), outer], "wood")
        b.loft([outer, [p + Vector((0, 0, th * 0.05)) for p in outer]], "lamp")
        b.loft([[p + Vector((0, 0, th * 0.05)) for p in outer], mid, inner], "tile", cap="tile")
        if s.lod < 2:
            for j in range(sides):
                c = j * per
                line = [outer[c] + Vector((0, 0, th * 0.1)), mid[c] + Vector((0, 0, th * 0.04)), inner[c]]
                b.path(line, w * 0.008, "trim", sides=4)
                p = outer[c]
                b.blob((p.x * 0.97, p.y * 0.97, p.z - th * 0.13), w * 0.016, "lantern", s.rng)
            for j in range(per * sides):
                if j % 2 == 0:
                    b.path([outer[j] + Vector((0, 0, th * 0.06)), mid[j] + Vector((0, 0, th * 0.012)), inner[j]],
                           w * 0.0028, "wood", sides=3)
    b.loft([plan(top, 0.27, per=1), plan(top + h * 0.035, 0.05, per=1)], "tile", cap="trim")
    b.beam((0, 0, top), (0, 0, h), w * 0.012, "trim", r1=w * 0.002)
    for i in range(s.by_lod(7, 6, 2)):
        z, k = top + h * 0.05 + i * h * 0.018, 0.07 - i * 0.008
        b.loft([oval(z, w * k, w * k, 10), oval(z + h * 0.006, w * k, w * k, 10)], "accent", cap="trim", bottom="trim")


def orbital(s):
    b, w, h, d, v = s.b, s.w, s.h, s.d, s.variant % 3
    n = s.by_lod(10, 8, 5)
    zs = [0, 0.05, 0.3, 0.7, 1.0]
    b.loft([oval(h * z, w * r, d * r, n) for z, r in zip(zs, (0.15, 0.11, 0.085, 0.05, 0.012))], "accent", cap="accent")
    for i in range(3 + (v == 2)):
        a = TAU * i / (3 + (v == 2)) - math.pi / 2 + 0.4
        c, sn = math.cos(a), math.sin(a)
        pts = [Vector((w * r * c, d * r * sn, h * z)) for r, z in
               ((0.5, 0), (0.3, 0.035), (0.2, 0.09), (0.15, 0.2), (0.11, 0.45), (0.07, 0.72), (0.012, 0.93))]
        b.path(pts, [w * k for k in (0.065, 0.052, 0.04, 0.033, 0.026, 0.018, 0.006)], "trim", sides=3)
    for i in range(s.by_lod(26, 22, 4)):
        t = (i + 1) / (s.by_lod(26, 22, 4) + 1)
        z = h * t ** 1.15 * 0.92
        r = float(np.interp(z / h, [0, 0.05, 0.2, 0.45, 0.72, 0.93], [0.5, 0.34, 0.26, 0.2, 0.13, 0.03]))
        big = i % 4 == 1
        k = r * (1.9 if big else 1.0)
        rim = oval(z, w * k, d * k, s.by_lod(16, 12, 6))
        b.loft([rim, [p + Vector((0, 0, h * (0.0035 if big else 0.0012))) for p in rim]], "lamp" if big else "trim",
               cap="trim", bottom="trim")
    for z, k in ((0.0, 0.5), (0.012, 0.34), (0.026, 0.2)):
        b.loft([oval(h * z, w * k, d * k, s.by_lod(24, 20, 8)), oval(h * (z + 0.01), w * k, d * k, s.by_lod(24, 20, 8))],
               "wall", cap="solid")
    b.box((0, -d * 0.09, h * 0.58), (w * 0.1, d * 0.06, h * 0.022), "lamp")


KINDS = {f.__name__: f for f in (tower, twist_tower, frame_tower, split_tower, spire_tower, cantilever, leaf_tower,
                                 ring, disc, dome, shell_hall, pagoda, waterfall_deck, orbital)}


def _materials(body, window, accent):
    trim = "concrete" if body == "white" else "white"
    wall = mats.facade(body, window, 0.5)
    return {
        "wall": wall, "solid": mats.body("dark" if body == "glass" else body), "trim": mats.body(trim),
        "leg": mats.body("concrete"), "glass": mats.glass(), "shard": mats.facade("glass", window, 0.3),
        "hall": mats.facade("wood" if body == "wood" else "dark", window, 0.85), "shell": mats.body("white"),
        "rib": mats.body("concrete"), "foyer": mats.facade("glass", window, 1.0),
        "silver": mats.body("white"), "silver_dim": mats.body("concrete"), "wood": mats.body("wood"), "tile": mats.body("dark"),
        "lamp": mats.lamp(window, 0.12), "lantern": mats.neon("#a04424"), "beacon": mats.neon("#b02418"),
        "rooms": mats.facade("glass", window, 0.85),
        "leaf": mats.leaf("#2f6b34"), "leaf2": mats.leaf("#8a5a9a"), "leaf_floor": mats.leaf("#1c3d22"),
        "water": mats.water(), "accent": mats.neon(dim(accent, 0.3)), "accent_dim": mats.neon(dim(accent, 0.2)),
    }


def landmark(kind, width, height, depth, body="glass", window="warm", accent="#8ff4ff", lean=0.0, variant=0,
             seed=0, lod=1):
    """One mesh whose bounding box is width x depth x height, origin at the bottom centre, front -Y."""
    make = KINDS[kind]
    b = Builder(_materials(body, window, accent))
    shear = math.tan(math.radians(lean))
    inner = max(width - height * abs(shear), width * 0.3)
    make(Spec(b, inner, height, depth, int(variant), random.Random(f"{kind}/{seed}/{variant}"), int(lod), body,
              _linear(accent)))
    lo, hi = b.extent()
    sz = height / (hi[2] - lo[2])
    pts = np.array([p for f in b.faces for p in f[0]], dtype=float)
    x = pts[:, 0] + shear * (pts[:, 2] - lo[2]) * sz
    x0, x1 = x.min(), x.max()
    sx, sy = width / (x1 - x0), depth / (hi[1] - lo[1])

    def move(p):
        z = (p[2] - lo[2]) * sz
        return ((p[0] + shear * z - (x0 + x1) / 2) * sx, (p[1] - (lo[1] + hi[1]) / 2) * sy, z)

    return b.objects(kind, "windows", move, uscale=(sx + sy) / 2)

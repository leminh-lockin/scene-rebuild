"""Towers and houses: tower(family, ...) -> one joined mesh object.

The bounding box is exactly width x depth x floors * mats.FLOOR (crown and antennas included),
origin at the bottom centre, front towards -Y. UV is in metres: u along the wall, v = height.
"""
from __future__ import annotations

import math
import random

import bpy

from city.kit import mats

FAMILIES = ("slab", "glass", "deco", "stepped", "twist", "spire", "block", "podium", "old_roof")
CROWNS = ("auto", "flat", "spire", "slope", "frame", "fins", "garden", "helipad", "none")
SHOP = ("#ff2a4d", "#21d9ff", "#ffb23e", "#7dffb0", "#ff4fd8", "#f4f1ff")
PINNACLE = {"slab": "flat", "glass": "slope", "deco": "spire", "stepped": "fins",
            "twist": "frame", "spire": "spire", "block": "flat", "podium": "flat",
            "old_roof": "none"}


# ---------------------------------------------------------------- plans (counter-clockwise)

def rect(w, d, x=0.0, y=0.0):
    a, b = w / 2, d / 2
    return [(x - a, y - b), (x + a, y - b), (x + a, y + b), (x - a, y + b)]


def chamfer(w, d, c):
    a, b = w / 2, d / 2
    return [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c),
            (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]


def notched(w, d, c):
    """Rectangle with recessed corners."""
    a, b = w / 2, d / 2
    return [(-a + c, -b), (a - c, -b), (a - c, -b + c), (a, -b + c), (a, b - c), (a - c, b - c),
            (a - c, b), (-a + c, b), (-a + c, b - c), (-a, b - c), (-a, -b + c), (-a + c, -b + c)]


def slotted(w, d, sw, sd):
    """Rectangle with a vertical slot in the front and in the back."""
    a, b, s = w / 2, d / 2, sw / 2
    return [(-a, -b), (-s, -b), (-s, -b + sd), (s, -b + sd), (s, -b), (a, -b),
            (a, b), (s, b), (s, b - sd), (-s, b - sd), (-s, b), (-a, b)]


def bounds(plan):
    xs, ys = [p[0] for p in plan], [p[1] for p in plan]
    return min(xs), min(ys), max(xs), max(ys)


def fit(plan, w, d, x=0.0, y=0.0):
    """The same plan stretched to w x d around (x, y)."""
    x0, y0, x1, y1 = bounds(plan)
    return [((px - (x0 + x1) / 2) * w / (x1 - x0) + x, (py - (y0 + y1) / 2) * d / (y1 - y0) + y)
            for px, py in plan]


def grow(plan, e):
    x0, y0, x1, y1 = bounds(plan)
    return fit(plan, x1 - x0 + 2 * e, y1 - y0 + 2 * e, (x0 + x1) / 2, (y0 + y1) / 2)


def edges(plan):
    """(start, unit tangent, outward normal, length) of every side."""
    for i, p in enumerate(plan):
        q = plan[(i + 1) % len(plan)]
        dx, dy = q[0] - p[0], q[1] - p[1]
        n = math.hypot(dx, dy)
        if n > 1e-6:
            yield p, (dx / n, dy / n), (dy / n, -dx / n), n


# ---------------------------------------------------------------- mesh

class Mesh:
    def __init__(self, bay):
        self.v, self.f, self.uv, self.m, self.mats = [], [], [], [], []
        self.bay = bay

    def mat(self, material):
        if material not in self.mats:
            self.mats.append(material)
        return self.mats.index(material)

    def face(self, pts, material, uv=None):
        if uv is None:
            a, b, c = pts[0], pts[1], pts[2]
            nz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            flat = abs(b[2] - a[2]) < 1e-6 and abs(c[2] - a[2]) < 1e-6 and nz != 0
            uv = [(p[0], p[1]) if flat else (p[0] + p[1], p[2]) for p in pts]
        n = len(self.v)
        self.v.extend(pts)
        self.f.append(list(range(n, n + len(pts))))
        self.uv.extend(uv)
        self.m.append(self.mat(material))

    def loft(self, a, za, b, zb, wall, cap=None, bottom=None, u_from_first=False):
        """Sides between ring a at height za and ring b at zb, with optional caps."""
        n, run = len(a), 0.0
        for i in range(n):
            j = (i + 1) % n
            la, lb = math.dist(a[i], a[j]), math.dist(b[i], b[j])
            if la < 1e-6 and lb < 1e-6:
                continue
            if u_from_first:                      # one continuous wall around a curved plan
                u = [run, run + la, run + lb, run]
                run += la
            else:                                 # window grid centred on every side
                mid = (math.ceil(max(la, lb) / self.bay) / 2 + 31 * i) * self.bay
                u = [mid - la / 2, mid + la / 2, mid + lb / 2, mid - lb / 2]
            pts = [(*a[i], za), (*a[j], za), (*b[j], zb), (*b[i], zb)]
            self.face(pts, wall, list(zip(u, (za, za, zb, zb))))
        if cap:
            self.face([(*p, zb) for p in b], cap)
        if bottom:
            self.face([(*p, za) for p in reversed(a)], bottom)

    def prism(self, plan, z0, z1, wall, cap=None, bottom=None):
        self.loft(plan, z0, plan, z1, wall, cap, bottom)

    def box(self, x, y, z0, w, d, h, material, cap=None):
        self.prism(rect(w, d, x, y), z0, z0 + h, material, cap or material)

    def beam(self, p, q, r, material, sides=3):
        """A strut between two points in space."""
        ax = [q[i] - p[i] for i in range(3)]
        ref = (0, 0, 1) if math.hypot(ax[0], ax[1]) > 1e-3 else (1, 0, 0)
        s = (ax[1] * ref[2] - ax[2] * ref[1], ax[2] * ref[0] - ax[0] * ref[2],
             ax[0] * ref[1] - ax[1] * ref[0])
        t = (ax[1] * s[2] - ax[2] * s[1], ax[2] * s[0] - ax[0] * s[2],
             ax[0] * s[1] - ax[1] * s[0])
        ls, lt = math.hypot(*s), math.hypot(*t)
        ring = []
        for k in range(sides):
            c, sn = math.cos(k * math.tau / sides), math.sin(k * math.tau / sides)
            ring.append([r * (c * s[i] / ls + sn * t[i] / lt) for i in range(3)])
        for k in range(sides):
            a, b = ring[k], ring[(k + 1) % sides]
            self.face([tuple(p[i] + a[i] for i in range(3)), tuple(p[i] + b[i] for i in range(3)),
                       tuple(q[i] + b[i] for i in range(3)), tuple(q[i] + a[i] for i in range(3))],
                      material)

    def object(self, name):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", [c for uv in self.uv for c in uv])
        me.update()
        ob = bpy.data.objects.new(name, me)
        ob.lightgroup = "windows"
        return ob


# ---------------------------------------------------------------- shared details

class Ctx:
    def __init__(self, family, floors, width, depth, body, window, lit, crown, seed, lod, neon):
        self.W, self.D, self.H = float(width), float(depth), floors * mats.FLOOR
        self.floors, self.lod, self.body, self.window = floors, lod, body, window
        self.rng = random.Random(f"{family}/{seed}")
        self.crown = PINNACLE[family] if crown == "auto" else crown
        self.lit, self.neon = lit, neon
        self.m = Mesh(mats.BAY[body])
        self.wall = mats.facade(body, window, lit)
        self.trim = mats.body(body)
        self.pale = mats.body("white" if body == "white" else "concrete")
        self.roof = mats.body("dark")
        self.lamp = mats.lamp(window)
        self.soft = mats.lamp(window, 0.28)
        self.red = mats.neon("#ff2418")
        self.accent = mats.neon(self.rng.choice(("#39e6ff", "#ff3d7a", "#ffc061", "#dfefff")))
        self.leaf = mats.leaf(self.rng.choice(("#2f6b2a", "#3d7d33", "#2a5b30")))
        self.glazing = mats.glass()

    def z(self, floor):
        return floor * mats.FLOOR

    def ledge(self, plan, z, out, thick=0.45, material=None, glow=False):
        ring = grow(plan, out)
        self.m.prism(ring, z - thick, z, material or self.trim, material or self.trim,
                     self.soft if glow else (material or self.trim))

    def bands(self, plan, z0, z1, out, every, glow_every=0):
        """Horizontal ledges; at LOD 0 one slab per floor."""
        if self.lod == 2:
            return
        step = 1 if self.lod == 0 else every
        first = int(round(z0 / mats.FLOOR)) + step
        for k, floor in enumerate(range(first, int(z1 / mats.FLOOR), step)):
            strong = floor % every == 0
            self.ledge(plan, self.z(floor), out if strong else out * 0.6,
                       0.5 if strong else 0.22,
                       glow=bool(self.neon and strong and glow_every
                                 and (k // max(1, every // step)) % glow_every == 0))

    def mullions(self, plan, z0, z1, deep=0.18, every=1):
        if self.lod:
            return
        bay = self.m.bay
        for p, t, n, length in edges(plan):
            if length < bay:
                continue
            start = -(math.ceil(length / bay) * bay - length) / 2
            for k in range(1, math.ceil(length / bay), every):
                s = start + k * bay
                if not 0.1 < s < length - 0.1:
                    continue
                c = (p[0] + t[0] * s + n[0] * deep / 2, p[1] + t[1] * s + n[1] * deep / 2)
                half = (abs(t[0]) * 0.11 + abs(n[0]) * deep, abs(t[1]) * 0.11 + abs(n[1]) * deep)
                self.m.box(c[0], c[1], z0, half[0], half[1], z1 - z0, self.trim)

    def piers(self, plan, z0, z1, pitch, width, deep, material=None, lit_tip=0.0):
        """Vertical fins standing on every side."""
        for p, t, n, length in edges(plan):
            count = max(1, int(length / pitch))
            for k in range(count + 1):
                s = min(max(length * k / count, width / 2), length - width / 2)
                c = (p[0] + t[0] * s + n[0] * deep / 2, p[1] + t[1] * s + n[1] * deep / 2)
                sx = abs(t[0]) * width + abs(n[0]) * deep
                sy = abs(t[1]) * width + abs(n[1]) * deep
                self.m.box(c[0], c[1], z0, sx, sy, z1 - z0, material or self.pale)
                if lit_tip and k % 2 == 0:
                    q = (c[0] + n[0] * deep * 0.55, c[1] + n[1] * deep * 0.55)
                    self.m.box(q[0], q[1], z1 - lit_tip, max(sx * 0.3, 0.12), max(sy * 0.3, 0.12),
                               lit_tip, self.lamp)

    def detail(self, plan, z0, z1):
        """Fins, ledges, balcony stacks and air units, so that no side is a plain box."""
        if self.lod == 2 or z1 - z0 < 8:
            return
        rng, m = self.rng, self.m
        if self.dress:
            self.close_up(plan, z0, z1)
        for p, t, n, length in edges(plan):
            if length < 7:
                continue
            at = lambda s, o: (p[0] + t[0] * s + n[0] * o, p[1] + t[1] * s + n[1] * o)
            size = lambda a, o: (abs(t[0]) * a + abs(n[0]) * o, abs(t[1]) * a + abs(n[1]) * o)
            for k in range(int(length / 11) + 1):               # fins and pipes
                s = rng.uniform(0.6, length - 0.6)
                m.box(*at(s, 0.2), z0, *size(rng.choice((0.25, 0.5, 1.1)), 0.4), (z1 - z0) * rng.uniform(0.7, 1.0),
                      rng.choice((self.pale, self.trim)))
            s, wide = rng.uniform(0.25, 0.75) * length, rng.uniform(3.0, min(7.0, length * 0.5))
            s = min(max(s, wide / 2 + 0.2), length - wide / 2 - 0.2)
            z = z0 + 8.0
            while z < z1 - 2 and rng.random() < 0.97:           # one stack of balconies
                m.box(*at(s, 0.28), z, *size(wide, 0.56), 0.22, self.pale)
                z += max(mats.FLOOR * 2, (z1 - z0) / 11)
            for _ in range(int(length * (z1 - z0) / 520) + 1):  # air units and vents
                m.box(*at(rng.uniform(0.8, length - 0.8), 0.25), rng.uniform(z0 + 4, z1 - 2),
                      *size(rng.uniform(0.7, 1.8), 0.5), rng.uniform(0.5, 1.1), self.pale)
        z = z0 + rng.uniform(14, 30)
        while z < z1 - 4:
            self.ledge(plan, z, 0.5, rng.choice((0.35, 1.4)), self.trim)
            z += rng.uniform(16, 34)

    def close_up(self, plan, z0, z1):
        """For towers seen from near: a ledge every second floor, wall panels and framed lit rooms."""
        rng, m = self.rng, self.m
        z = z0 + mats.FLOOR * 2
        while z < z1 - 1:
            self.ledge(plan, z, 0.3, 0.2, self.pale)
            z += mats.FLOOR * 2
        warm, white = mats.lamp("warm", 0.55), mats.lamp("white", 0.45)
        floors = int((z1 - z0) / mats.FLOOR)
        for p, t, n, length in edges(plan):
            if length < 4 or floors < 2 or self.dress == "host" and n[1] < -0.5:   # the signs' side
                continue
            at = lambda s, o: (p[0] + t[0] * s + n[0] * o, p[1] + t[1] * s + n[1] * o)
            size = lambda a, o: (abs(t[0]) * a + abs(n[0]) * o, abs(t[1]) * a + abs(n[1]) * o)
            for _ in range(min(14, int(length * floors / 30) + 2)):
                wide = min(rng.uniform(1.8, 4.2), length - 1.0)
                s = rng.uniform(wide / 2 + 0.4, length - wide / 2 - 0.4)
                z = z0 + rng.randrange(floors) * mats.FLOOR + 0.5
                m.box(*at(s, 0.04), z, *size(wide, 0.08), 2.3, rng.choice((warm, warm, white)))
                for side in (-wide / 2, 0.0, wide / 2):                      # jambs stand proud of the glass
                    m.box(*at(s + side, 0.22), z, *size(0.14, 0.44), 2.3, self.trim)
                m.box(*at(s, 0.28), z - 0.2, *size(wide + 0.3, 0.56), 0.2, self.pale)
                m.box(*at(s, 0.28), z + 2.3, *size(wide + 0.3, 0.56), 0.2, self.trim)
            for _ in range(int(length * floors / 60) + 1):                   # cladding panels
                wide = min(rng.uniform(1.2, 3.0), length - 1.0)
                m.box(*at(rng.uniform(wide / 2 + 0.2, length - wide / 2 - 0.2), 0.08),
                      rng.uniform(z0, max(z0, z1 - 7)), *size(wide, 0.16), rng.uniform(2.0, 6.0),
                      rng.choice((self.pale, self.roof, self.trim)))

    def clutter(self, plan, z, high):
        """Tanks, ducts and antennas on a flat roof."""
        x0, y0, x1, y1 = bounds(plan)
        rng = self.rng
        spot = lambda: (rng.uniform(x0 + 2, x1 - 2), rng.uniform(y0 + 2, y1 - 2))
        for _ in range(2 if self.lod < 2 else 0):
            x, y = spot()
            r = rng.uniform(1.0, 1.8)
            tank = [(x + r * math.cos(i * math.tau / 7), y + r * math.sin(i * math.tau / 7)) for i in range(7)]
            self.m.prism(tank, z, z + min(high, rng.uniform(1.8, 3.2)), self.pale, self.trim)
        for _ in range(3 if self.lod < 2 else 1):
            x, y = spot()
            self.m.beam((x, y, z), (x, y, z + high * rng.uniform(0.5, 1.0)), 0.12, self.pale)

    def lobby(self, plan):
        """A glowing two-storey entrance with a canopy, so towers meet the street."""
        high = min(2, self.floors - 1) * mats.FLOOR
        if high <= 0:
            return
        self.m.prism(grow(plan, 0.12), 0.8, high, mats.facade("glass", "mixed", 0.95))
        self.m.prism(grow(plan, 0.3), high, high + 0.45, self.pale, self.pale, self.soft)
        if self.lod < 2:
            self.piers(grow(plan, 0.1), 0.8, high, 6.0, 0.4, 0.2, self.trim)
            self.shop_signs(grow(plan, 0.12), high)

    def shop_signs(self, plan, z):
        """Boards of several colours over the shops and a few upright ones above them."""
        for p, t, n, length in edges(plan):
            count = int(length / 6.0)
            for k in range(count):
                s = (k + 0.5) * length / count
                c = (p[0] + t[0] * s + n[0] * 0.12, p[1] + t[1] * s + n[1] * 0.12)
                along = lambda a: (abs(t[0]) * a + abs(n[0]) * 0.16, abs(t[1]) * a + abs(n[1]) * 0.16)
                colour = mats.neon(self.rng.choice(SHOP))
                self.m.box(*c, 3.4, *along(length / count * self.rng.uniform(0.4, 0.8)), 1.1, colour)
                if self.rng.random() < 0.22:
                    self.m.box(*c, z + 1.0, *along(1.1), self.rng.uniform(3.0, 9.0),
                               mats.neon(self.rng.choice(SHOP)))

    def helipad(self, plan, z):
        x0, y0, x1, y1 = bounds(plan)
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, min(x1 - x0, y1 - y0) * 0.4
        deck = [(cx + r * math.cos(i * math.tau / 8), cy + r * math.sin(i * math.tau / 8))
                for i in range(8)]
        self.m.prism(deck, z + 0.6, z + 1.2, self.pale, self.roof)
        for p, q in zip(deck, deck[1:] + deck[:1]):
            self.m.beam((*p, z + 1.25), (*q, z + 1.25), 0.22, self.lamp)
        for dx, w, d in ((-0.22, 0.09, 0.8), (0.22, 0.09, 0.8), (0.0, 0.4, 0.09)):
            self.m.box(cx + dx * r, cy, z + 1.2, w * r, d * r, 0.08, self.soft)

    def roof_lamps(self, plan, z):
        x0, y0, x1, y1 = bounds(plan)
        for x, y in rect(x1 - x0 - 1.6, y1 - y0 - 1.6, (x0 + x1) / 2, (y0 + y1) / 2):
            self.m.box(x, y, z, 0.8, 0.8, 1.0, self.lamp)

    def sky_garden(self, plan, z, height):
        """An open planted storey: recessed core, columns, trees and a lit ceiling."""
        x0, y0, x1, y1 = bounds(plan)
        inset = min(x1 - x0, y1 - y0) * 0.16
        core = grow(plan, -inset)
        self.m.prism(core, z, z + height, mats.facade("glass", self.window, 0.9))
        self.m.prism(plan, z - 0.4, z, self.pale, self.leaf, self.trim)
        self.m.prism(plan, z + height, z + height + 0.4, self.pale, self.trim, self.soft)
        for p in grow(plan, -0.5):
            self.m.beam((*p, z), (*p, z + height), 0.3, self.pale)
        for p, t, n, length in edges(plan):
            count = int(length / (2.2 if self.lod == 0 else 4.0))
            for k in range(count):
                s = (k + 0.5) * length / count
                r = self.rng.uniform(0.8, 1.3)
                self.bush(p[0] + t[0] * s - n[0] * r, p[1] + t[1] * s - n[1] * r, z, r,
                          min(height - 0.5, r * self.rng.uniform(1.4, 2.6)))

    def mechanical(self, plan, z):
        """A dark louvred floor with a lit slit."""
        inner = grow(plan, -0.5)
        self.m.prism(inner, z, z + mats.FLOOR, self.roof, self.roof)
        self.m.prism(grow(plan, -0.4), z + 1.5, z + 1.75, self.soft)
        self.ledge(plan, z + 0.25, 0.15)
        self.ledge(plan, z + mats.FLOOR + 0.25, 0.15)
        if self.lod < 2:
            self.piers(inner, z, z + mats.FLOOR, 4.0, 0.35, 0.45, self.trim)

    def plant(self, plan, z, height, garden=False):
        """Things on a flat roof inside the plan: parapet, machines or greenery."""
        x0, y0, x1, y1 = bounds(plan)
        w, d, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
        rng = self.rng
        if self.lod < 2:
            for p, t, n, length in edges(plan):
                c = (p[0] + t[0] * length / 2 - n[0] * 0.15, p[1] + t[1] * length / 2 - n[1] * 0.15)
                sx, sy = abs(t[0]) * length + abs(n[0]) * 0.3, abs(t[1]) * length + abs(n[1]) * 0.3
                self.m.box(c[0], c[1], z, sx, sy, min(1.1, height), self.trim)
                if self.neon:
                    self.m.box(c[0], c[1], z + min(1.1, height), sx * 0.96, sy * 0.96, 0.14, self.soft)
        if garden:
            for _ in range({0: 60, 1: 22, 2: 1}[self.lod]):
                r = min(rng.uniform(0.6, 1.7) * (2.2 if self.lod == 2 else 1), w / 2, d / 2)
                x = cx + rng.uniform(-0.5, 0.5) * max(w - 2 * r, 0.1)
                y = cy + rng.uniform(-0.5, 0.5) * max(d - 2 * r, 0.1)
                self.bush(x, y, z, r, min(height, r * rng.uniform(1.1, 2.2)))
            return
        for _ in range({0: 9, 1: 5, 2: 1}[self.lod]):
            bw, bd = w * rng.uniform(0.12, 0.34), d * rng.uniform(0.12, 0.34)
            x = cx + rng.uniform(-0.5, 0.5) * (w - bw - 1.0)
            y = cy + rng.uniform(-0.5, 0.5) * (d - bd - 1.0)
            h = height * rng.uniform(0.35, 1.0)
            self.m.box(x, y, z, bw, bd, h, self.roof, self.trim)
            if self.lod < 2 and rng.random() < 0.5:
                self.m.box(x, y - bd / 2 - 0.04, z + h * 0.45, bw * 0.6, 0.08, 0.3, self.lamp)

    def bush(self, x, y, z, r, h):
        def ring(s, turn):
            k = 6 if self.lod < 2 else 4
            return [(x + r * s * math.cos(turn + i * math.tau / k),
                     y + r * s * math.sin(turn + i * math.tau / k)) for i in range(k)]
        turn = self.rng.uniform(0, 1)
        self.m.loft(ring(0.6, turn), z, ring(1.0, turn + 0.4), z + h * 0.5, self.leaf)
        self.m.loft(ring(1.0, turn + 0.4), z + h * 0.5, ring(0.35, turn + 0.9), z + h, self.leaf,
                    self.leaf)

    def antenna(self, x, y, z, top, r=0.45):
        if top - z < 0.5:
            return
        mid = z + (top - z) * 0.6
        self.m.beam((x, y, z), (x, y, mid), r, self.trim, 4)
        self.m.beam((x, y, mid), (x, y, top - 0.8), r * 0.4, self.trim, 3)
        self.m.box(x, y, top - 0.9, 0.9, 0.9, 0.9, self.red)
        if self.lod < 2:
            self.m.box(x, y, mid, r * 3, r * 3, 0.5, self.red)

    def finish_top(self, plan, z):
        """Everything between the last floor at z and the full height H."""
        x0, y0, x1, y1 = bounds(plan)
        w, d, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
        room, H, rng = self.H - z, self.H, self.rng
        self.ledge(plan, z + 0.5, 0.0, 0.5, glow=self.neon)
        kind = self.crown
        if kind == "helipad":
            self.plant(plan, z + 0.5, min(1.0, room * 0.1))
            self.helipad(plan, z + 0.5)
            self.roof_lamps(plan, z + 0.5)
            self.antenna(x0 + 1.0, y1 - 1.0, z, H, 0.25)
        elif kind == "garden":
            self.plant(plan, z + 0.5, min(4.0, room * 0.4), garden=True)
            self.m.box(cx, cy + d * 0.25, z, w * 0.3, d * 0.3, room * 0.6, self.roof, self.trim)
            self.roof_lamps(plan, z + 0.5)
            self.antenna(cx, cy + d * 0.25, z + room * 0.6, H, 0.25)
        elif kind == "flat":
            self.clutter(plan, z + 0.5, room * 0.8)
            self.roof_lamps(plan, z + 0.5)
            self.plant(plan, z + 0.5, room * 0.45)
            self.m.box(cx, cy, z, w * 0.4, d * 0.4, room * 0.5, self.roof)
            self.antenna(cx + w * rng.uniform(-0.18, 0.18), cy, z + room * 0.5, H)
            if self.lod < 2:
                self.antenna(cx - w * 0.3, cy + d * 0.25, z, z + room * 0.7, 0.2)
        elif kind == "spire":
            step, base = plan, z + 0.5
            for k, f in enumerate((0.74, 0.52, 0.32)):
                step = fit(plan, w * f, d * f, cx, cy)
                top = base + room * (0.16, 0.13, 0.11)[k]
                self.m.prism(step, base, top, self.wall, self.trim)
                self.m.prism(grow(step, 0.12), top - 0.35, top, self.lamp, self.trim)
                if self.lod < 2:
                    self.piers(step, base, top + 1.2, 5.0, 0.4, 0.5, self.pale)
                base = top
            tip = fit(plan, w * 0.04, d * 0.04, cx, cy)
            end = base + (H - base) * 0.6
            self.m.loft(fit(plan, w * 0.18, d * 0.18, cx, cy), base, tip, end, self.pale, self.trim)
            self.antenna(cx, cy, end, H, 0.3)
        elif kind == "slope":
            inner = grow(plan, -0.35)
            low = z + room * 0.12
            slope = [(*p, low + room * 0.66 * (p[0] - x0) / w) for p in inner]
            for i, p in enumerate(slope):
                q = slope[(i + 1) % len(slope)]
                self.m.face([(p[0], p[1], z), (q[0], q[1], z), q, p], self.wall,
                            [(p[0] + p[1], z), (q[0] + q[1], z), (q[0] + q[1], q[2]),
                             (p[0] + p[1], p[2])])
                if self.lod < 2:
                    self.m.beam(p, q, 0.28, self.lamp)
            self.m.face(slope, self.glazing)
            self.antenna(cx + w * 0.3, cy, low + room * 0.4, H, 0.35)
        elif kind == "frame":
            self.plant(plan, z + 0.5, room * 0.3)
            posts = fit(rect(w, d), w - 1.2, d - 1.2, cx, cy)
            for p in posts:
                self.m.beam((*p, z), (*p, H - 0.6), 0.5, self.pale, 4)
                self.m.box(p[0], p[1], H - 0.6, 0.6, 0.6, 0.6, self.red)
            for i, p in enumerate(posts):
                q = posts[(i + 1) % 4]
                for level in (H - 1.0, z + room * 0.55):
                    self.m.beam((*p, level), (*q, level), 0.35, self.pale)
                self.m.beam((*p, H - 1.6), (*q, H - 1.6), 0.18, self.lamp)
        elif kind == "fins":
            self.plant(plan, z + 0.5, room * 0.3, garden=True)
            count = max(3, int(w / 3.5))
            for k in range(count):
                x = x0 + 0.3 + (w - 0.6) * k / (count - 1)
                h = room * (0.45 + 0.55 * k / (count - 1))
                self.m.box(x, cy + d * 0.2, z, 0.5, d * 0.45, h, self.pale)
                self.m.box(x, cy + d * 0.2 - d * 0.225 - 0.05, z, 0.16, 0.1, h, self.soft)
            self.antenna(x1 - 0.3, cy + d * 0.2, z + room * 0.9, H, 0.2)
        else:
            self.plant(plan, z + 0.5, room * 0.6)
            self.antenna(cx, cy, z, H, 0.25)


# ---------------------------------------------------------------- families

def _slab(c, taper, twist, setbacks):
    W, D, m = c.W, c.D, c.m
    sw, sd = max(W * 0.1, 2.0), D * 0.14
    plan = slotted(W - 1.4, D - 1.4, sw, sd) if c.lod < 2 else rect(W - 1.4, D - 1.4)
    top = c.z(max(1, c.floors - max(2, round(c.floors * 0.07))))
    mech = [c.z(f) for f in range(16, c.floors - 8, 17)] if c.lod < 2 else []
    z = 0.0
    for i, stop in enumerate(mech + [top]):
        m.prism(plan, z, stop, c.wall)
        c.bands(plan, z, stop, 0.4, 5, glow_every=3)
        c.mullions(plan, z, stop)
        if stop < top and i % 2:
            c.mechanical(plan, stop)
        elif stop < top:
            c.sky_garden(rect(W - 1.4, D - 1.4), stop + 0.4, mats.FLOOR * 2 - 0.8)
        z = stop + mats.FLOOR * (1 if i % 2 else 2)
    if c.lod < 2:
        x = W / 2 - 0.45
        for sx in (-x, x):                              # blade walls at both ends, ribbed
            m.box(sx, 0, 0, 0.6, D - 0.3, top + 2.0, c.trim)
            for y in (-D / 2 + 0.3, -D / 6, D / 6, D / 2 - 0.3):
                m.box(sx + math.copysign(0.3, sx), y, 0, 0.3, 0.5, top + 2.0, c.pale)
            for f in range(3, int(top / mats.FLOOR), 4):
                m.box(sx + math.copysign(0.33, sx), 0, c.z(f), 0.24, D, 0.3, c.pale)
                if c.rng.random() < 0.6:
                    m.box(sx + math.copysign(0.31, sx), c.rng.uniform(-0.3, 0.3) * D, c.z(f) + 1.0, 0.04, 2.4, 1.6, c.soft)
        for sx in (-sw / 2, sw / 2) if c.neon else ():   # light lines in the slot
            m.box(sx, -D / 2 + 0.7 + sd / 2, 0, 0.18, 0.18, top, c.accent)
        for f in range(6, c.floors - 6, 9):             # sky bridges over the slot
            m.box(0, -D / 2 + 0.9, c.z(f), sw + 0.4, 0.5, 0.4, c.trim)
    else:
        m.box(0, 0, 0, W, D, 1.0, c.trim)
        for sx in (-W / 2 + 0.45, W / 2 - 0.45):
            m.box(sx, 0, 0, 0.9, D, top, c.pale)
        c.shop_signs(rect(W - 1.4, D - 1.4), 7.2)
        c.detail(rect(W - 1.4, D - 1.4), 7.2, top)
    c.lobby(rect(W - 1.4, D - 1.4))
    c.finish_top(rect(W - 1.4, D - 1.4), top)


def _glass(c, taper, twist, setbacks):
    W, D, m = c.W, c.D, c.m
    cut = min(W, D) * 0.2
    base = chamfer(W - 0.6, D - 0.6, cut)
    top = c.z(max(1, c.floors - max(2, round(c.floors * 0.09))))
    small = fit(base, (W - 0.6) * (1 - taper), (D - 0.6) * (1 - taper))
    ring = lambda z: [(a[0] + (b[0] - a[0]) * z / top, a[1] + (b[1] - a[1]) * z / top)
                      for a, b in zip(base, small)]
    floors = int(round(top / mats.FLOOR))
    cut_at = c.z(int(floors * c.rng.uniform(0.55, 0.75)))
    if c.lod < 2 and floors > 16:
        m.loft(base, 0, ring(cut_at), cut_at, c.wall)
        c.sky_garden(ring(cut_at), cut_at + 0.4, mats.FLOOR * 2 - 0.8)
        m.loft(ring(cut_at + 2 * mats.FLOOR), cut_at + 2 * mats.FLOOR, small, top, c.wall)
    else:
        m.loft(base, 0, small, top, c.wall)
    if c.lod < 2:
        step = 1 if c.lod == 0 else 6
        for f in range(step, int(top / mats.FLOOR), step):
            z = c.z(f)
            c.ledge(ring(z), z, 0.3 if f % 6 == 0 else 0.1, 0.25, c.pale if f % 12 == 0 else None,
                    glow=f % 18 == 0)
        for i in range(8):                               # fins on the eight edges
            a, b = base[i], small[i]
            m.beam((a[0], a[1], 0), (b[0], b[1], top + 1.5), 0.3, c.pale, 3)
        for i in (0, 4) if c.neon else ():                   # LED edges
            for j in (i, i + 1):
                a, b = base[j % 8], small[j % 8]
                m.beam((a[0] * 1.025, a[1] * 1.025, 0), (b[0] * 1.025, b[1] * 1.025, top), 0.16,
                       c.accent)
        for k in (-1, 0, 1):                             # front fins
            x = k * W * 0.13
            m.beam((x, -D / 2 + 0.25, 0), (x * (1 - taper), -(D - 0.6) * (1 - taper) / 2 - 0.05,
                                           top + 2.5), 0.22, c.trim)
    else:
        for i in range(8):
            a, b = base[i], small[i]
            if i % 2 == 0:
                m.beam((a[0], a[1], 0), (b[0], b[1], top), 0.3, c.pale)
    m.box(0, 0, 0, W, D, 0.8, c.trim)
    c.lobby(base)
    c.finish_top(small, top)


def _deco(c, taper, twist, setbacks):
    W, D, m, H = c.W, c.D, c.m, c.H
    tiers = max(1, setbacks + 1)
    top = c.z(max(tiers, round(c.floors * 0.82)))
    heights = [0.0]
    for k in range(tiers):
        heights.append(c.z(round(top / mats.FLOOR * ((k + 1) / tiers) ** 0.72)))
    for k in range(tiers):
        f = 1 - (0.5 + taper) * k / tiers
        w, d = W * f - 1.4, D * f - 1.4
        plan = notched(w, d, min(w, d) * 0.14) if c.lod < 2 else rect(w, d)
        z0, z1 = heights[k], heights[k + 1]
        if z1 <= z0:
            continue
        m.prism(plan, z0, z1, c.wall, c.roof)
        c.mullions(plan, z0, z1)
        c.detail(rect(w, d), max(z0, 7.2), z1)
        c.ledge(plan, z1 + 0.3, 0.6, 0.9, c.pale, glow=c.neon)
        if c.lod < 2:
            c.piers(rect(w, d), z0, z1 + 1.8, 3.6 if c.lod == 0 else max(4.2, w / 6), 0.55, 0.7,
                    c.pale, lit_tip=min(9.0, (z1 - z0) * 0.3))
            c.bands(plan, z0, z1, 0.2, 8)
        else:
            c.piers(rect(w, d), z0, z1 + 1.0, w, 0.9, 0.7)
    f = 1 - (0.5 + taper) * (tiers - 1) / tiers
    c.lobby(rect(W - 1.4, D - 1.4))
    m.box(0, 0, 0, W, D, 0.8, c.trim)
    c.finish_top(rect(W * f - 1.4, D * f - 1.4), top)


def _stepped(c, taper, twist, setbacks):
    W, D, m = c.W, c.D, c.m
    tiers = max(1, setbacks + 1)
    top = c.z(max(tiers, round(c.floors * 0.9)))
    left = c.rng.choice((-1, 1))
    z0 = 0.0
    for k in range(tiers):
        z1 = c.z(round(top / mats.FLOOR * (k + 1) / tiers))
        if z1 <= z0:
            continue
        w = (W - 1.6) * (1 - (0.35 + taper) * k / tiers)
        d = (D - 1.6) * (1 - 0.55 * k / tiers)
        x, y = left * ((W - 1.6) - w) / 2, ((D - 1.6) - d) / 2
        plan = [(px + x, py + y) for px, py in (notched(w, d, 1.6) if c.lod < 2 else rect(w, d))]
        m.prism(plan, z0, z1, c.wall, c.roof)
        c.bands(plan, z0, z1, 0.55, 3, glow_every=3)
        c.mullions(plan, z0, z1)
        c.detail([(px + x, py + y) for px, py in rect(w, d)], max(z0, 7.2), z1)
        if k:                                            # planted terrace on the tier below
            px = (W - 1.6) * (1 - (0.35 + taper) * (k - 1) / tiers)
            pd = (D - 1.6) * (1 - 0.55 * (k - 1) / tiers)
            prev_x, prev_y = left * ((W - 1.6) - px) / 2, ((D - 1.6) - pd) / 2
            front = rect(px - 1.0, max(y - d / 2 - (prev_y - pd / 2), 1.2), prev_x)
            front = [(a, b + (y - d / 2 + prev_y - pd / 2) / 2) for a, b in front]
            c.plant(front, z0, 3.0, garden=True)
            c.ledge(plan, z0 + 3.6, 0.15, 0.3, c.pale, glow=c.neon)
        z0 = z1
        last = plan
    m.box(0, 0, 0, W, D, 0.8, c.trim)
    if c.lod < 2:
        for sx in (-W / 2 + 0.3, W / 2 - 0.3):           # frame the podium floors
            m.box(sx, -D / 2 + 0.3, 0, 0.6, 0.6, c.z(min(3, c.floors)), c.pale)
    c.lobby(rect(W - 1.6, D - 1.6))
    c.finish_top(last, top)


def _twist(c, taper, twist, setbacks):
    m, H, lod = c.m, c.H, c.lod
    n = {0: 32, 1: 24, 2: 10}[lod]
    top = c.z(max(1, c.floors - max(2, round(c.floors * 0.08))))

    def point(angle, t, out=0.0):
        waist = 1.0 - 0.34 * math.sin(math.pi * min(t / 1.28, 1.0)) ** 2 - taper * t
        ca, sa = math.cos(angle), math.sin(angle)
        r = (abs(ca) ** 3.2 + abs(sa) ** 3.2) ** (-1 / 3.2) * waist
        a = angle + math.radians(twist) * t
        return (r * math.cos(a) * (1 + out), r * math.sin(a) * (1 + out))

    # one scale for the whole tower so that its widest ring fills the footprint
    probe = [point(i * math.tau / 96, k / 40, 0.09) for i in range(96) for k in range(41)]
    sx = (c.W / 2 - 0.4) / max(abs(p[0]) for p in probe)
    sy = (c.D / 2 - 0.4) / max(abs(p[1]) for p in probe)
    at = lambda a, t, out=0.0: (point(a, t, out)[0] * sx, point(a, t, out)[1] * sy)
    ring = lambda t, out=0.0: [at((i + 0.5) * math.tau / n, t, out) for i in range(n)]

    segments = {0: 36, 1: 22, 2: 7}[lod]
    for k in range(segments):
        z0, z1 = top * k / segments, top * (k + 1) / segments
        m.loft(ring(z0 / top), z0, ring(z1 / top), z1, c.wall, u_from_first=True)
    if lod < 2:
        for f in range(6, int(top / mats.FLOOR), 6 if lod == 1 else 1):
            t = c.z(f) / top
            c.m.loft(ring(t, 0.04), c.z(f) - 0.3, ring(t, 0.04), c.z(f),
                     c.pale if f % 6 == 0 else c.trim, c.trim, c.trim)

    # the diagrid skin
    count = {0: 18, 1: 15, 2: 5}[lod]
    steps = {0: 48, 1: 26, 2: 8}[lod]
    skin = mats.lamp("white", 0.16)
    wide = min(c.W, c.D) * {0: 0.008, 1: 0.011, 2: 0.022}[lod]
    for k in range(count):
        for direction in (1, -1):
            pts = []
            for s in range(steps + 1):
                t = s / steps
                a = k * math.tau / count + direction * t * math.tau * 0.6
                p = at(a, t, 0.075)
                pts.append((p, (-math.sin(a + math.radians(twist) * t),
                                math.cos(a + math.radians(twist) * t)), t * (top + 1.0)))
            for (p, tp, zp), (q, tq, zq) in zip(pts, pts[1:]):
                m.face([(p[0] - tp[0] * wide, p[1] - tp[1] * wide, zp),
                        (p[0] + tp[0] * wide, p[1] + tp[1] * wide, zp),
                        (q[0] + tq[0] * wide, q[1] + tq[1] * wide, zq),
                        (q[0] - tq[0] * wide, q[1] - tq[1] * wide, zq)],
                       skin if direction > 0 else c.pale)
    m.box(0, 0, 0, c.W, c.D, 0.8, c.trim)
    c.lobby(ring(0.0, 0.02))
    crown = ring(1.0, 0.05)
    m.loft(crown, top, crown, top + 0.8, c.lamp, c.roof)
    if c.crown == "frame":
        high = ring(1.0, 0.0)
        lip = top + (H - top) * 0.6
        for i in range(0, n, 1 if lod < 2 else 2):
            p, q = high[i], crown[(i + 1) % n]
            m.beam((*p, top), (*q, lip), 0.25, c.pale)
            m.beam((*high[(i + 1) % n], top), (*crown[i], lip), 0.25, c.pale)
        for i in range(n):
            m.beam((*crown[i], lip), (*crown[(i + 1) % n], lip), 0.3, c.lamp)
        c.antenna(0, 0, top, H, 0.5)
    else:
        c.finish_top(fit(ring(1.0), c.W * 0.5, c.D * 0.5), top)


def _spire(c, taper, twist, setbacks):
    W, D, m, H = c.W, c.D, c.m, c.H
    top = c.z(max(1, round(c.floors * 0.74)))
    shrink = min(0.35 + taper, 0.85)
    base = notched(W - 1.0, D - 1.0, min(W, D) * 0.22) if c.lod < 2 else rect(W - 1.0, D - 1.0)
    tiers = max(1, setbacks + 1)
    z0 = 0.0
    for k in range(tiers):
        z1 = c.z(round(top / mats.FLOOR * (k + 1) / tiers))
        f0 = 1 - shrink * k / tiers
        f1 = f0 - shrink / tiers * 0.35
        a = fit(base, (W - 1.0) * f0, (D - 1.0) * f0)
        b = fit(base, (W - 1.0) * f1, (D - 1.0) * f1)
        m.loft(a, z0, b, z1, c.wall, c.roof)
        if c.lod < 2:
            for i in range(len(a)):
                if i % 3 != 2:
                    m.beam((*a[i], z0), (*b[i], z1 + 4.0), 0.24, c.pale)
            c.bands(b, z0, z1, 0.3, 7)
            if k < tiers - 1:                            # lit ring platform
                deck = fit(chamfer(1, 1, 0.3), (W - 1.0) * f1 + 1.0, (D - 1.0) * f1 + 1.0)
                m.prism(deck, z1 - 0.4, z1 + 0.1, c.pale, c.roof, c.lamp)
        c.ledge(b, z1 + 0.2, 0.3, 0.6, glow=c.neon)
        z0 = z1
        last = b
    m.box(0, 0, 0, W, D, 0.8, c.trim)
    c.lobby(rect(W - 1.0, D - 1.0))
    x0, y0, x1, y1 = bounds(last)
    w, d = x1 - x0, y1 - y0
    needle = top + (H - top) * 0.66
    tip = fit(rect(1, 1), w * 0.06, d * 0.06)
    m.loft(rect(w * 0.55, d * 0.55), top, tip, needle, c.pale, c.trim)
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):  # blades around the needle
        m.beam((sx * w * 0.46, sy * d * 0.46, top), (sx * w * 0.07, sy * d * 0.07,
               top + (needle - top) * 0.8), 0.4, c.pale)
    for side in (-1, 1):
        m.beam((side * w * 0.29, -d * 0.29, top), (side * w * 0.04, -d * 0.04, needle), 0.22, c.soft)
    if c.lod < 2:
        if c.neon:
            m.beam((0, -d * 0.29, top), (0, -d * 0.05, needle), 0.2, c.accent)
        for s in (0.3, 0.55):
            size = 0.55 - 0.49 * s
            ring = rect(w * size + 1.2, d * size + 1.2)
            z = top + (needle - top) * s
            m.prism(ring, z, z + 0.4, c.lamp, c.trim, c.trim)
    c.antenna(0, 0, needle, H, max(0.3, w * 0.03))


def _block(c, taper, twist, setbacks):
    W, D, m, H, rng = c.W, c.D, c.m, c.H, c.rng
    out = 1.3
    top = c.z(max(1, c.floors - 1))
    w, d = W - 2 * out, D - 2 * out
    plan = rect(w, d)
    m.prism(plan, 0, top, c.wall, c.roof)
    c.mullions(plan, 0, top)
    if c.lod < 2:
        step = 1 if c.lod == 0 else max(1, math.ceil(c.floors / 14))   # face budget
        bays = max(1, int(w / 5.2))
        for f in range(3, int(top / mats.FLOOR), step):   # balconies on the front and back
            z = c.z(f)
            for k in range(bays):
                if rng.random() < 0.14:
                    continue
                x = -w / 2 + (k + 0.5) * w / bays
                for side in (-1, 1):
                    y = side * (d / 2 + out / 2)
                    m.box(x, y, z - 0.18, w / bays * 0.82, out, 0.18, c.pale)
                    m.box(x, side * (d / 2 + out - 0.04), z, w / bays * 0.82, 0.08, 1.0,
                          c.trim if c.lod else c.glazing)
                    if rng.random() < 0.06:
                        c.bush(x, side * (d / 2 + out * 0.55), z, 0.55, 1.1)
                    elif rng.random() < 0.12:
                        m.box(x, side * (d / 2 + 0.1), z + 2.7, w / bays * 0.5, 0.15, 0.12, c.lamp)
        for sx in (-W / 2 + out / 2, W / 2 - out / 2):    # service shafts and air units
            m.box(sx, 0, 0, out - 0.1, d * 0.3, top + 2.0, c.trim)
            face = sx + math.copysign(out / 2, sx)
            for f in range(1, int(top / mats.FLOOR), step if c.lod else 1):
                if rng.random() < 0.7:
                    m.box(face, -d * 0.07, c.z(f) + 1.0, 0.06, 0.9, 1.5, c.soft)
                m.box(sx, 0, c.z(f) - 0.15, out + 0.05, d * 0.3 + 0.3, 0.2, c.pale)
            for f in range(2, int(top / mats.FLOOR), 1 if c.lod == 0 else step + 2):
                y = rng.uniform(0.2, 0.42) * d * rng.choice((-1, 1))
                m.box(sx, y, c.z(f) - 1.2, out * 0.6, 1.2, 0.8, c.pale)
        if c.neon:
            m.box(-w / 2 - 0.15, -d / 2 - 0.15, 0, 0.3, 0.3, top, c.accent)
    else:
        for sx in (-W / 2 + out / 2, W / 2 - out / 2):
            m.box(sx, 0, 0, out, d * 0.3, top, c.trim)
    c.lobby(plan)
    c.detail(plan, 10.0, top)
    m.box(0, 0, 7.2, W, D, 0.5, c.pale)
    m.box(0, 0, 7.05, W - 0.4, D - 0.4, 0.15, c.soft)
    c.finish_top(plan, top)
    if c.lod < 2:                                          # water tanks
        for sx in (-0.24, 0.27):
            r = min(w, d) * 0.09
            tank = [(sx * w + r * math.cos(i * math.tau / 8), d * 0.2 + r * math.sin(i * math.tau / 8))
                    for i in range(8)]
            z = top + 0.5
            for p in tank[::2]:
                m.beam((*p, z), (*p, z + (H - z) * 0.25), 0.12, c.trim)
            m.prism(tank, z + (H - z) * 0.25, z + (H - z) * 0.75, c.pale, c.roof)


def _podium(c, taper, twist, setbacks):
    W, D, m, H, rng = c.W, c.D, c.m, c.H, c.rng
    shop_floors = max(1, min(4, c.floors - 1))
    base_top = c.z(shop_floors)
    out = min(1.2, D * 0.05)
    inner = rect(W - 2 * out, D - 2 * out)
    glow = mats.facade("glass", "mixed", 0.95)
    m.prism(inner, 0, mats.FLOOR * 1.5, glow)
    m.prism(inner, mats.FLOOR * 1.5, base_top, mats.facade("dark", c.window, max(c.lit, 0.75)),
            c.roof)
    m.box(0, 0, mats.FLOOR * 1.5 - 0.3, W, D, 0.6, c.pale)          # canopy
    m.box(0, 0, mats.FLOOR * 1.5 - 0.42, W - 0.3, D - 0.3, 0.12, c.soft)
    colours = ("#ff2a4d", "#21d9ff", "#ffb23e", "#7dffb0", "#ff4fd8", "#f4f1ff")
    for p, t, n, length in edges(inner):
        count = max(1, int(length / 4.5))
        for k in range(count):
            s = (k + 0.5) * length / count
            at = lambda s, o: (p[0] + t[0] * s + n[0] * o, p[1] + t[1] * s + n[1] * o)
            size = lambda along, deep: (abs(t[0]) * along + abs(n[0]) * deep,
                                        abs(t[1]) * along + abs(n[1]) * deep)
            if c.lod == 2:
                if k % 2 == 0:
                    a = at(s, 0.1)
                    m.box(*a, 3.6, *size(length / count * 0.8, 0.2), 0.8,
                          mats.neon(rng.choice(colours)))
                continue
            a = at(s, 0.12)                              # shop sign over the door
            m.box(*a, 3.5, *size(length / count * rng.uniform(0.55, 0.85), 0.24), 0.75,
                  mats.neon(rng.choice(colours)))
            a = at(s - length / count / 2, 0.25)         # column between shops
            m.box(*a, 0, *size(0.5, 0.5), base_top, c.pale)
            if rng.random() < 0.3 and base_top > 9:      # blade sign
                a = at(s, out * 0.55)
                m.box(*a, 6.0, *size(0.25, out * 0.8), min(base_top - 6.5, 6.0),
                      mats.neon(rng.choice(colours)))
    m.box(0, 0, base_top - 0.2, W, D, 0.6, c.pale)
    deck = base_top + 0.4
    upper = c.z(max(shop_floors + 1, round(c.floors * 0.86)))
    tw, td = W * c.rng.uniform(0.45, 0.6), D * 0.55
    x = c.rng.uniform(-0.5, 0.5) * (W - tw - 3)
    garden = [(px - (W - tw) / 2 * (1 if x > 0 else -1) / 1.4, py)
              for px, py in rect(W - tw - 2, D - 3)]
    if upper > deck + mats.FLOOR and c.floors > shop_floors + 2:
        plan = [(px + x, py + D * 0.14) for px, py in
                (notched(tw, td, 1.5) if c.lod < 2 else rect(tw, td))]
        m.prism(plan, deck, upper, c.wall, c.roof)
        c.bands(plan, deck, upper, 0.45, 4, glow_every=2)
        c.mullions(plan, deck, upper)
        c.plant(garden, deck, min(3.0, H - deck), garden=True)
        c.finish_top(plan, upper)
    else:
        c.finish_top(rect(W - 2 * out, D - 2 * out), deck)
    if c.lod < 2:
        c.plant(rect(W - 0.6, D * 0.18, 0, -D * 0.38), deck, min(2.2, H - deck), garden=True)


def _old_roof(c, taper, twist, setbacks):
    W, D, m, H, lod = c.W, c.D, c.m, c.H, c.lod
    storeys = max(1, min(c.floors, 5))
    tile = mats.body("dark")
    rib = mats.body("concrete")
    wood = mats.body("wood")
    paper = mats.lamp("warm", 0.22 + 0.25 * c.lit)
    lantern = mats.neon("#ff3a20")
    each = H * 0.93 / storeys
    z = 0.0
    for s in range(storeys):
        f = 1 - 0.36 * s / storeys
        ew, ed = W * f, D * f                             # eaves
        last = s == storeys - 1
        wall_h = each * (0.60 if last else 0.72)
        roof_h = (H * 0.93 - z - wall_h) if last else each * 0.28
        w, d = ew * 0.82, ed * 0.78
        eave = z + wall_h
        m.prism(rect(w, d), z, eave, paper)
        if lod < 2:
            c.piers(rect(w, d), z, eave, 2.6, 0.32, 0.3, wood)
            c.piers(rect(w, d), z, eave, 0.65 if lod == 0 else 1.3, 0.09, 0.08, wood)   # lattice
            m.box(0, 0, z + wall_h * 0.62, w + 0.16, d + 0.16, 0.12, wood)
            m.box(0, 0, z, w + 1.2, d + 1.2, 0.35, wood)                # floor deck
            m.box(0, 0, eave - 0.55, w + 0.8, d + 0.8, 0.3, wood)       # beam
            for side in (-1, 1):                                        # balcony rails
                m.box(0, side * (d / 2 + 0.55), z + 1.0, w + 1.2, 0.1, 0.12, wood)
                for k in range(int(w / 1.1) + 1):
                    if s:
                        m.box(-w / 2 + k * 1.1, side * (d / 2 + 0.55), z + 0.35, 0.1, 0.1, 0.7,
                              wood)
            for k in range(max(2, int(ew / 3.2))):                      # lanterns
                x = -ew * 0.34 + ew * 0.68 * k / max(1, int(ew / 3.2) - 1)
                m.box(x, -ed / 2 + 0.55, eave - 0.95, 0.45, 0.45, 0.6, lantern)
        m.box(0, 0, eave - 0.2, w + 0.2, d + 0.2, 0.2, c.soft)
        # curved roof: rings from the eaves in to the ridge, corners turned up
        profile = ((1.0, 0.00), (0.80, 0.14), (0.58, 0.38), (0.36, 0.68), (0.16, 1.0))
        if lod == 2:
            profile = ((1.0, 0.0), (0.55, 0.4), (0.16, 1.0))
        ridge = max(ew - ed, ew * 0.3)

        def ring(k):
            a, rise = profile[k]
            t = (a - 0.16) / 0.84
            rw, rd = ridge + (ew - ridge) * t, 0.5 + (ed - 0.5) * t
            lift = roof_h * 0.34 * t ** 3
            pts = []
            for p, q in zip(rect(rw, rd), rect(rw, rd)[1:] + rect(rw, rd)[:1]):
                for u, up in ((0.0, 1.0), (0.14, 0.3), (0.5, 0.0), (0.86, 0.3)):
                    pts.append((p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u,
                                eave + roof_h * rise + lift * up))
            return pts

        rings = [ring(k) for k in range(len(profile))]
        for k, (a, b) in enumerate(zip(rings, rings[1:])):
            for i in range(16):
                j = (i + 1) % 16
                m.face([a[i], a[j], b[j], b[i]], tile)
        for i in range(16):                               # eave board and its underside
            j = (i + 1) % 16
            a, b = rings[0][i], rings[0][j]
            m.face([(a[0], a[1], a[2] - 0.25), (b[0], b[1], b[2] - 0.25), b, a], wood)
            if lod < 2:
                m.beam(a, b, 0.09, c.soft)
        if lod < 2:
            for i in (0, 4, 8, 12):                       # hip ridges
                for a, b in zip(rings, rings[1:]):
                    m.beam(a[i], b[i], 0.22, c.pale)
            for i in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15):   # tile ribs
                for a, b in zip(rings, rings[1:]):
                    m.beam(a[i], b[i], 0.09, rib)
                    mid = lambda r: tuple((r[i][t] + r[(i + 1) % 16][t]) / 2 for t in range(3))
                    m.beam(mid(a), mid(b), 0.09, rib)
        m.face(rings[-1], tile)
        z = eave + roof_h
    m.box(0, 0, z - 0.1, ridge, 0.45, min(0.7, H - z), c.pale)
    for sx in (-ridge / 2, ridge / 2):                    # ridge ends
        m.box(sx, 0, z - 0.1, 0.5, 0.6, H - z + 0.1, c.pale)


BUILDERS = dict(zip(FAMILIES, (_slab, _glass, _deco, _stepped, _twist, _spire, _block, _podium,
                               _old_roof)))
TAPER = {"glass": 0.14, "spire": 0.3}
TWIST = {"twist": 150.0}
SETBACKS = {"deco": 3, "stepped": 4, "spire": 3}


def tower(family="slab", floors=30, width=26.0, depth=22.0, body="dark", window="warm", lit=0.5,
          crown="auto", taper=None, twist=None, setbacks=None, seed=0, lod=1, neon=False, dress=False):
    """One building as one joined mesh object, not linked to any scene.

    taper is the share of width lost towards the top, twist is in degrees; None takes the
    family's own value. crown is one of CROWNS.
    """
    if family not in BUILDERS or crown not in CROWNS:
        raise ValueError(f"unknown family {family!r} or crown {crown!r}")
    c = Ctx(family, max(1, int(floors)), width, depth, body, window, lit, crown, seed, lod, neon)
    c.dress = dress
    BUILDERS[family](c,
                     TAPER.get(family, 0.0) if taper is None else taper,
                     TWIST.get(family, 0.0) if twist is None else twist,
                     SETBACKS.get(family, 0) if setbacks is None else setbacks)
    return c.m.object(f"tower_{family}_{seed}_lod{lod}")

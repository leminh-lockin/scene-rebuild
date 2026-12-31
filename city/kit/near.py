"""The near frame: the pieces of architecture close to the camera.

`near(kind, side, width, height, depth, ...)` returns one mesh with real floors, rooms and rails.

Axes are the world's (the camera looks along +Y, +X is right), so the builder places it with yaw 0:
origin at the bottom centre; X spans `width` (across the picture), Y spans `depth` (away from the
camera, -depth/2 is the near end), Z spans `height`. Small things (lanterns, leaves, balconies,
awnings) may stick out of that box by about 2 m.

side = left:  the piece stands left of the view; its open, city-facing edge is +X.
side = right: the mirror image; the open edge is -X.
side = bottom: under the view; terrace and railing open towards +Y (the far edge).

Custom properties of the object:
  floor      terrace, market, railing: height of the walking surface above the origin.
             The builder passes floor = the deck's world height, so the origin is on the ground.
  sign_wall  facade, corner: [x0, x1, y, z0, z1] in object coordinates, an empty dark panel with a
             lit frame facing -Y; put signs with host near at y. near() writes no big sign text
             itself; only the small market banners carry generic shop words, picked by seed.

kinds: terrace, facade, market, railing, branches, corner. branches hang from the outer top corner
of their width x height box.
"""
import math
import random

from mathutils import Vector

from . import life, signs
from .life import at, glow, mat, paint

KINDS = ("terrace", "facade", "market", "railing", "branches", "corner")
UP = Vector((0, 0, 1))


class Wall:
    """Coordinates on a wall: u along it, v up (world z), n out of it."""

    def __init__(self, M, origin, along, out):
        self.M, self.o = M, Vector(origin)
        self.u, self.n = Vector(along).normalized(), Vector(out).normalized()

    def p(self, u, v, n=0.0):
        return self.o + self.u * u + UP * v + self.n * n

    def box(self, u0, u1, v0, v1, n0, n1, material):
        q = [self.p(u, v, n) for v in (v0, v1) for n in (n0, n1) for u in (u0, u1)]
        flip = self.u.cross(self.n).z > 0
        for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            self.M.face([q[i] for i in (f if not flip else f[::-1])], material)

    def quad(self, u0, u1, v0, v1, n, material):
        self.M.face([self.p(u0, v0, n), self.p(u1, v0, n), self.p(u1, v1, n), self.p(u0, v1, n)], material)

    def person(self, u, v, n, rng, lod=1, pose=None, yaw=None):
        base = self.M.T.copy()
        p = self.p(u, v, n)
        self.M.T = base @ at(p.x, p.y, p.z, rng.uniform(0, life.TAU) if yaw is None else yaw)
        life.add_person(self.M, rng, lod, pose)
        self.M.T = base


def _frame():
    return mat("body", "dark")


def _metal():
    return paint("#3a3f48", 0.35, 0.8)


def rooms(M, wall, length, z0, z1, rng, light, floor_h=3.8, bay=2.0, deep=3.4, lit=0.75, folk=0.25, out=0.25,
          shop=1.0):
    """Floors of rooms behind glass: slabs, mullions, ceiling lamps, back walls, furniture, people."""
    if length < 1.0 or z1 - z0 < 2.0:
        return
    floors = max(1, round((z1 - z0) / floor_h))
    fh = (z1 - z0) / floors
    bays = max(1, round(length / bay))
    bw = length / bays
    dark, frame, metal = paint("#15161a", 0.8), _frame(), _metal()
    for k in range(floors):
        z = z0 + k * fh
        wall.box(0, length, z - 0.18, z + 0.12, -deep, out, frame)
        wall.box(0, length, z - 0.06, z - 0.01, out, out + 0.02, metal)
        i = 0
        while i < bays:
            run = min(rng.choice((1, 1, 1, 2, 2, 3)), bays - i)
            a, b = i * bw, (i + run) * bw
            on = rng.random() < lit
            colour = life.window_hex(light, rng)
            top = z + fh - 0.18
            wall.quad(a, b, z, top, -deep + 0.02, glow(colour, rng.choice((0.1, 0.18, 0.3, 0.46)) * shop) if on else dark)
            if on:
                wall.quad(a, b, z, z + 0.95, -deep + 0.03, glow("#7a4a2c", rng.choice((0.05, 0.1))))
                wall.box(a, b, z + 0.95, z + 1.0, -deep + 0.03, -deep + 0.08, _frame())
                door = rng.uniform(a + 0.2, b - 1.1) if b - a > 1.4 else a
                wall.quad(door, door + 0.9, z + 0.13, z + 2.3, -deep + 0.04,
                          glow(colour, 0.65) if rng.random() < 0.4 else paint("#2a1c14", 0.5))
                u = a + 0.45
                while u < b - 0.2:
                    wall.box(u - 0.03, u + 0.03, z + 1.0, top, -deep + 0.03, -deep + 0.09, paint("#3a2a20", 0.7))
                    u += rng.uniform(0.9, 1.7)
                if rng.random() < 0.4:
                    u, v = rng.uniform(a + 0.3, b - 0.3), top - rng.uniform(0.5, 0.9)
                    wall.box(u - 0.01, u + 0.01, v, top, -1.21, -1.19, dark)
                    M.ball(wall.p(u, v - 0.1, -1.2), (0.17, 0.17, 0.13), glow(colour, 1.3), 8, 4)
            wall.M.face([wall.p(a, z + 0.13, -deep), wall.p(b, z + 0.13, -deep), wall.p(b, z + 0.13, 0),
                         wall.p(a, z + 0.13, 0)], paint("#8a6444", 0.3))
            wall.box(b - 0.05, b + 0.05, z, top, -deep, -0.15, glow("#8a5c38", 0.08))
            for j in range(run):
                u = a + (j + 0.5) * bw
                if on:
                    wall.box(u - bw * 0.22, u + bw * 0.22, top - 0.05, top - 0.01, -deep * 0.65, -deep * 0.35,
                             glow(colour, 0.9 * shop))
                    wall.box(u - 0.05, u + 0.05, top - 0.04, top, -0.55, -0.45, glow(colour, 1.8))
                thing = rng.randrange(6)
                wood = paint(rng.choice(("#2a1a10", "#1b1b20", "#43301f", "#22303a")), 0.6)
                if thing == 0:
                    n = -deep * rng.uniform(0.35, 0.65)
                    wall.box(u - 0.55, u + 0.55, z + 0.82, z + 0.9, n - 0.4, n + 0.4, wood)
                    wall.box(u - 0.04, u + 0.04, z + 0.1, z + 0.82, n - 0.04, n + 0.04, wood)
                    for s in (-0.75, 0.75):
                        wall.box(u + s - 0.22, u + s + 0.22, z + 0.45, z + 0.55, n - 0.22, n + 0.22, wood)
                        wall.box(u + s * 1.28 - 0.04, u + s * 1.28 + 0.04, z + 0.1, z + 1.1, n - 0.22, n + 0.22, wood)
                elif thing == 1:
                    for level in range(4):
                        v = z + 0.3 + level * 0.55
                        wall.box(u - bw * 0.4, u + bw * 0.4, v, v + 0.06, -deep + 0.03, -deep + 0.4, wood)
                        x = u - bw * 0.36
                        while x < u + bw * 0.3:
                            s = rng.uniform(0.08, 0.24)
                            wall.box(x, x + s, v + 0.06, v + rng.uniform(0.2, 0.45), -deep + 0.1, -deep + 0.3,
                                     paint(rng.choice(life.CLOTH), 0.6))
                            x += s + rng.uniform(0.02, 0.2)
                elif thing == 2:
                    wall.box(u - 0.8, u + 0.8, z + 0.13, z + 0.55, -deep * 0.8, -deep * 0.55, wood)
                    wall.box(u - 0.8, u + 0.8, z + 0.55, z + 1.0, -deep * 0.8, -deep * 0.74, wood)
                    if on:
                        wall.box(u - 0.6, u + 0.6, z + 1.5, z + 2.3, -deep + 0.03, -deep + 0.07,
                                 glow(life.window_hex("mixed", rng), 0.4))
                elif thing == 3:
                    wall.box(u - 0.2, u + 0.2, z + 0.13, z + 0.6, -0.9, -0.5, paint("#3b2a20", 0.7))
                    for _ in range(28):
                        p = wall.p(u + rng.uniform(-0.35, 0.35), z + rng.uniform(0.6, 1.4), -0.7 + rng.uniform(-0.2, 0.2))
                        life.add_leaf(M, p, 0.16, rng, life.leaf_mats("green")[rng.randrange(3)])
                if rng.random() < folk:
                    wall.person(u + rng.uniform(-0.5, 0.5), z + 0.13, -rng.uniform(0.6, deep - 0.8), rng, 1, "stand")
                if on and rng.random() < 0.2:
                    drop = rng.uniform(0.4, 1.3)
                    wall.quad(u - bw / 2 + 0.06, u + bw / 2 - 0.06, top - drop, top, -0.12,
                              glow(colour, 0.45))
            wall.quad(a, b, z + 0.12, top, -0.05, life.pane() if on else paint("#0a1420", 0.05, 0.8))
            i += run
        for i in range(bays + 1):
            wall.box(i * bw - 0.04, i * bw + 0.04, z, z + fh, -0.1, 0.08, frame)
        wall.box(0, length, z + 1.0, z + 1.06, -0.08, 0.02, frame)
        wall.box(0, length, z + fh - 0.75, z + fh - 0.7, -0.08, 0.02, frame)
    wall.box(0, length, z1 - 0.18, z1 + 0.12, -deep, out, frame)


def cladding(wall, u0, u1, z0, z1, rng, body="dark", pw=1.9, ph=1.25, windows=0.0, light="warm"):
    """Panels with open joints on a dark backing; some may be slit windows."""
    if u1 - u0 < 0.3 or z1 - z0 < 0.3:
        return
    base = mat("body", body)
    shades = [base, paint("#1d2128", 0.3, 0.6), paint("#272b33", 0.45, 0.5)] if body == "dark" else [base]
    wall.box(u0, u1, z0, z1, -0.35, -0.09, paint("#08090b", 0.9))
    nu, nv = max(1, round((u1 - u0) / pw)), max(1, round((z1 - z0) / ph))
    du, dv = (u1 - u0) / nu, (z1 - z0) / nv
    for j in range(nv):
        for i in range(nu):
            a, b = u0 + i * du + 0.025, u0 + (i + 1) * du - 0.025
            c, d = z0 + j * dv + 0.025, z0 + (j + 1) * dv - 0.025
            if rng.random() < windows:
                wall.box(a, b, c, d, -0.09, -0.06, glow(life.window_hex(light, rng), rng.choice((0.15, 0.35))))
                wall.box((a + b) / 2 - 0.03, (a + b) / 2 + 0.03, c, d, -0.06, 0.02, _frame())
                wall.box(a, b, d - 0.12, d, -0.06, 0.06, _frame())
            else:
                wall.box(a, b, c, d, -0.09, rng.choice((0.0, 0.0, 0.03)), shades[rng.randrange(len(shades))])


def rail(M, wall, length, z, rng, neon="#ffb767", step=1.6):
    """Glass balustrade 1.1 m high with posts and a lit handrail; u along the wall, at n = 0."""
    frame, metal = _frame(), _metal()
    bays = max(1, round(length / step))
    bw = length / bays
    wall.box(0, length, z, z + 0.14, -0.09, 0.09, frame)
    wall.box(0, length, z + 0.14, z + 0.17, -0.03, 0.03, glow(neon, 0.45))
    wall.box(0, length, z + 1.04, z + 1.11, -0.06, 0.06, metal)
    wall.box(0, length, z + 1.01, z + 1.035, -0.035, 0.035, glow(neon, 0.7))
    for i in range(bays + 1):
        u = i * bw
        wall.box(u - 0.035, u + 0.035, z, z + 1.05, -0.05, 0.05, metal)
    for i in range(bays):
        wall.quad(i * bw + 0.06, (i + 1) * bw - 0.06, z + 0.2, z + 0.97, 0, life.pane())


def blank_panel(wall, u0, u1, v0, v1, n, colour):
    """An empty dark sign panel with a lit frame, its face about 0.1 m out from n. No words of its own."""
    wall.box(u0, u1, v0, v1, n, n + 0.06, paint("#0a0b10", 0.3, 0.4))
    for a, b, c, d in ((u0, u1, v0, v0 + 0.14), (u0, u1, v1 - 0.14, v1), (u0, u0 + 0.14, v0, v1),
                       (u1 - 0.14, u1, v0, v1)):
        wall.box(a, b, c, d, n + 0.06, n + 0.1, _metal())
        inset = 0.045
        wall.box(a + inset, b - inset, c + inset, d - inset, n + 0.1, n + 0.11, glow(colour, 1.6))


def lantern(M, p, r, colour="#ff3a22", strength=0.7):
    p = Vector(p)
    M.ball(p, (r, r, r * 1.15), glow(colour, strength), 10, 6)
    for z, k in ((-0.55, 0.9), (0.0, 1.02), (0.55, 0.9)):
        M.loft([[(p.x + r * k * math.cos(life.TAU * j / 10), p.y + r * k * math.sin(life.TAU * j / 10),
                  p.z + r * 1.15 * z + s) for j in range(10)] for s in (-0.008, 0.008)],
               glow("#ffb040", 0.45), False)
    for s in (-1, 1):
        M.tube(p + Vector((0, 0, s * r * 1.05)), p + Vector((0, 0, s * r * 1.35)), r * 0.45, r * 0.4,
               paint("#b8862c", 0.35, 0.8), 8, True)
    M.tube(p - Vector((0, 0, r * 1.35)), p - Vector((0, 0, r * 2.3)), r * 0.1, r * 0.22, paint("#c01f18", 0.7), 4)


def bollard(M, x, y, z, light):
    frame, warm = _frame(), glow(life.WINDOW.get(light, life.WINDOW["warm"]), 0.9)
    M.box((x, y, z + 0.06), (0.36, 0.36, 0.12), frame)
    M.box((x, y, z + 0.36), (0.24, 0.24, 0.46), warm)
    for dx in (-0.14, 0.14):
        for dy in (-0.14, 0.14):
            M.box((x + dx, y + dy, z + 0.36), (0.035, 0.035, 0.5), frame)
    M.box((x, y, z + 0.64), (0.4, 0.4, 0.08), frame)


def planter(M, x, y, z, sx, sy, rng):
    M.box((x, y, z + 0.28), (sx, sy, 0.56), mat("body", "concrete"))
    M.box((x, y, z + 0.57), (sx - 0.12, sy - 0.12, 0.04), paint("#181008", 0.9))
    shades = life.leaf_mats("green")
    along = max(1, int(max(sx, sy) / 0.45))
    for i in range(along):
        t = (i + 0.5) / along - 0.5
        c = (x + (t * sx if sx > sy else 0), y + (t * sy if sy >= sx else 0), z + 0.82 + rng.uniform(-0.08, 0.14))
        life.add_clump(M, c, (0.34, 0.34, 0.3), 90, 0.085, rng, shades)
        if rng.random() < 0.3:
            for _ in range(14):
                p = Vector(c) + Vector((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0.15, 0.32)))
                life.add_flower(M, p, 0.055, rng, glow("#ff5c8a", 0.25), Vector((0, -0.5, 1)))


def chair(M, x, y, z, yaw, wood):
    base = M.T.copy()
    M.T = base @ at(x, y, z, yaw)
    M.box((0, 0, 0.45), (0.46, 0.46, 0.06), wood)
    for dx in (-0.2, 0.2):
        for dy in (-0.2, 0.2):
            M.box((dx, dy, 0.22), (0.045, 0.045, 0.44), wood)
        M.box((dx, 0.21, 0.74), (0.045, 0.045, 0.55), wood)
    for v in (0.72, 0.98):
        M.box((0, 0.21, v), (0.46, 0.04, 0.07), wood)
    M.T = base


def table(M, x, y, z, rng, light, guests):
    """A round table with a candle lamp, chairs, and up to `guests` seated people."""
    wood = paint("#3a2214", 0.3)
    M.tube((x, y, z), (x, y, z + 0.04), 0.3, 0.28, _frame(), 10, True)
    M.tube((x, y, z + 0.04), (x, y, z + 0.72), 0.045, 0.045, _metal(), 6)
    M.tube((x, y, z + 0.72), (x, y, z + 0.77), 0.55, 0.55, wood, 16, True)
    M.tube((x, y, z + 0.77), (x, y, z + 0.9), 0.055, 0.05, glow(life.WINDOW["warm"], 1.2), 8, True)
    for _ in range(3):
        a, r = rng.uniform(0, life.TAU), rng.uniform(0.2, 0.42)
        M.tube((x + r * math.cos(a), y + r * math.sin(a), z + 0.77),
               (x + r * math.cos(a), y + r * math.sin(a), z + 0.85), 0.045, 0.055, paint("#d8d4ca", 0.2), 8, True)
    seated = 0
    for i, a in enumerate((math.pi / 2, -math.pi / 2, 0.0)[:2 + (rng.random() < 0.4)]):
        cx, cy = x + 0.85 * math.sin(a), y - 0.85 * math.cos(a)
        chair(M, cx, cy, z, a + math.pi, wood)
        if seated < guests:
            base = M.T.copy()
            M.T = base @ at(cx, cy, z, a + math.pi)
            life.add_person(M, rng, 0, "sit")
            M.T = base
            seated += 1
    return seated


def _walkers(M, rng, count, x0, x1, y0, y1, z, lod=0):
    for i in range(count):
        base = M.T.copy()
        y = y0 + (y1 - y0) * (i + rng.random()) / max(count, 1)
        heading = rng.choice((0.0, math.pi)) + rng.uniform(-0.4, 0.4)
        M.T = base @ at(rng.uniform(x0, x1), y, z, heading)
        life.add_person(M, rng, lod if y < y0 + 30 else 1)
        M.T = base


def tiles(M, x0, x1, y0, y1, z, sx=1.1, sy=1.6):
    """Wet paving: glossy slabs with narrow dark joints."""
    wet = [paint("#181b22", 0.07, 0.45), paint("#1d2028", 0.12, 0.4), paint("#14161c", 0.05, 0.5)]
    M.box(((x0 + x1) / 2, (y0 + y1) / 2, z - 0.02), (x1 - x0, y1 - y0, 0.02), paint("#050506", 0.9))
    nx, ny = max(1, round((x1 - x0) / sx)), max(1, round((y1 - y0) / sy))
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    for i in range(nx):
        for j in range(ny):
            a, c = x0 + i * dx + 0.012, y0 + j * dy + 0.012
            b, d = a + dx - 0.024, c + dy - 0.024
            M.face([(a, c, z), (b, c, z), (b, d, z), (a, d, z)], wet[(i * 7 + j * 3) % 3])


def shaft(M, x0, x1, y0, y1, z1, light):
    """The building below the detailed floors, down to the ground: a shader facade, windows in metres."""
    if z1 < 0.3:
        return
    skin = mat("facade", "dark", light if light in life.WINDOW else "warm", 0.3)
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        M.face([(*a, 0), (*b, 0), (*b, z1), (*a, z1)], skin)
    M.face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], _frame())


def _balcony(M, wall, length, z, rng, out, folk):
    """A ledge in front of a floor: rail, downlights underneath, greenery spilling over."""
    wall.box(0, length, z - 0.22, z + 0.02, 0.0, out, _frame())
    u = 0.6
    while u < length:
        wall.box(u - 0.09, u + 0.09, z - 0.25, z - 0.22, out * 0.55, out * 0.55 + 0.18, glow("#ffc88a", 2.2))
        u += 1.8
    edge = Wall(M, wall.p(0, 0, out - 0.08), wall.u, wall.n)
    rail(M, edge, length, z + 0.02, rng)
    u = rng.uniform(0, 3)
    while u < length - 1.5:
        base = M.T.copy()
        p = wall.p(u + 0.8, z - 1.1, out + 0.06)
        M.T = base @ at(p.x, p.y, p.z, math.atan2(wall.n.x, -wall.n.y))
        life.add_hanging(M, rng, 1, rng.uniform(1.0, 2.2), 1.2)
        M.T = base
        u += rng.uniform(3.5, 8.0)
    for _ in range(folk):
        wall.person(rng.uniform(0.5, length - 0.5), z + 0.02, out - 0.55, rng, 1)


def _deck_edge(w, d):
    """x of the curved outer edge of a deck at y: it swings in a little on the way."""
    sweep = min(0.8, 0.1 * w)

    def x(y):
        t = min(max(y / d + 0.5, 0.0), 1.0)
        return w / 2 - 0.15 - sweep * math.sin(math.pi * t) - 0.3 * sweep * math.sin(2 * math.pi * t)

    return x


def _room_for(sight, y, z):
    """May something z metres over the deck stand at y? sight is [allowed at y = 0, loss per metre]."""
    return sight is None or z <= sight[0] - sight[1] * y + 0.05


def _deck(M, side, w, d, floor, light, rng, under=True):
    """A walkable deck at z = floor with its wet paving and rail, and the storeys under it.
    Returns the function giving the rail's x (side bottom: the rail runs along the far edge)."""
    x0, y0, y1 = -w / 2, -d / 2, d / 2
    low = max(0.0, floor - 0.45 - 3 * 3.8)
    # wet stone: it holds the warm light around it, more in long reflections towards the far shops
    wet = [life._material(f"prop_wet_{c}_{e}", c, r, 0.35, e) for c, r, e in
           (("#6a5a50", 0.07, 0.6), ("#74645a", 0.12, 0.85), ("#52463f", 0.04, 0.4))]
    streak = life._material("prop_streak", "#d8a070", 0.03, 0.3, 0.55)
    if side == "bottom":
        if under:
            shaft(M, x0 + 0.5, w / 2 - 0.5, y0 + 0.5, y1 - 1.0, low, light)
            if floor - low > 2.5:
                rooms(M, Wall(M, (w / 2, y1 - 0.8, 0), (-1, 0, 0), (0, 1, 0)), w, low, floor - 0.45, rng,
                      light, deep=2.6, folk=0.3, lit=0.5, shop=0.65)
        M.box((0, 0, floor - 0.3), (w, d, 0.5), _frame())
        for i in range(max(1, round(w / 1.3))):
            a = x0 + w * i / max(1, round(w / 1.3))
            M.face([(a + 0.015, y0, floor), (a + w / max(1, round(w / 1.3)) - 0.015, y0, floor),
                    (a + w / max(1, round(w / 1.3)) - 0.015, y1, floor), (a + 0.015, y1, floor)], wet[(i * 5) % 3])
        edge = Wall(M, (w / 2, y1 - 0.14, 0), (-1, 0, 0), (0, 1, 0))
        rail(M, edge, w, floor, rng)
        edge.box(0, w, floor - 0.38, floor - 0.34, 0.14, 0.17, glow("#ffb767", 0.8))
        return None
    edge = _deck_edge(w, d)
    if under:
        face = min(edge(-d / 2 + d * i / 40) for i in range(41)) - 0.25
        shaft(M, x0, face - 0.6, y0 + 0.4, y1 - 0.4, low, light)
        if floor - low > 2.5:
            rooms(M, Wall(M, (face, y0, 0), (0, 1, 0), (1, 0, 0)), d, low, floor - 0.45, rng, light,
                  deep=3.0, folk=0.3, lit=0.5, shop=0.65)
            cladding(Wall(M, (x0, y0, 0), (1, 0, 0), (0, -1, 0)), 0, face - x0, low, floor - 0.45, rng)
    count = max(1, round(d / 2.0))
    for i in range(count):
        a, b = y0 + d * i / count, y0 + d * (i + 1) / count
        xa, xb = edge(a), edge(b)
        M.loft([[(x0, y, floor - 0.5), (x + 0.1, y, floor - 0.5), (x + 0.1, y, floor - 0.02),
                 (x0, y, floor - 0.02)] for y, x in ((a, xa), (b, xb))], _frame())
        strips = max(2, round((max(xa, xb) - x0) / 1.3))
        for k in range(strips):
            u0, u1 = k / strips, (k + 1) / strips - 0.01
            M.face([(x0 + (xa - x0) * u0, a + 0.012, floor), (x0 + (xa - x0) * u1, a + 0.012, floor),
                    (x0 + (xb - x0) * u1, b - 0.012, floor), (x0 + (xb - x0) * u0, b - 0.012, floor)],
                   wet[(i * 5 + k * 3) % 3])
    for _ in range(int(w * d / 14)):
        x, y = rng.uniform(x0 + 0.3, w / 2 - 1.6), rng.uniform(y0, y1 - 2.5)
        width, length = rng.uniform(0.05, 0.16), rng.uniform(0.8, 2.4)
        if x + width < min(edge(y), edge(y + length)) - 0.2:
            M.face([(x, y, floor + 0.004), (x + width, y, floor + 0.004), (x + width, y + length, floor + 0.004),
                    (x, y + length, floor + 0.004)], streak)
    pieces = max(1, round(d / 3.0))
    for i in range(pieces):
        a, b = y0 + d * i / pieces, y0 + d * (i + 1) / pieces
        along = Vector((edge(b) - edge(a), b - a, 0))
        wall = Wall(M, (edge(a), a, 0), along, (along.y, -along.x, 0))
        rail(M, wall, along.length, floor, rng, step=1.4)
        wall.box(0, along.length, floor - 0.42, floor - 0.37, 0.1, 0.13, glow("#ffb767", 0.9))
    return edge


def _side_building(M, wx, x0, d, floor, h, light, body, people, rng):
    """The building that runs beside a deck: rooms face +X, a lit canopy over the walkway."""
    y0 = -d / 2
    front = Wall(M, (wx, y0, 0), (0, 1, 0), (1, 0, 0))
    deep = max(1.0, min(3.4, wx - x0 - 0.2))
    M.box(((x0 + wx - deep) / 2, 0, (floor + h) / 2), (max(0.1, wx - deep - x0), d - 0.2, h - floor), _frame())
    floors = max(1, round((h - floor) / 3.8))
    fh = (h - floor) / floors
    rooms(M, front, d, floor + 0.05, floor + fh, rng, light, floor_h=fh, bay=1.8, deep=deep, folk=0.6, lit=0.95,
          shop=2.0, out=0.1)
    for k in range(1, floors):
        storey(M, front, d, floor + 0.05 + k * fh, fh, rng, light, deep)
    front.box(0, d, h - 0.25, h - 0.02, -deep, 0.1, _frame())
    u = 0.8
    while u < d - 1.8:
        front.box(u, u + 1.8, floor + fh - 0.24, floor + fh - 0.2, 0.1, 0.6, glow("#ffd0a0", 3.0))
        u += 2.6


def _lamp_post(M, x, y, floor, tall=3.0):
    M.tube((x, y, floor), (x, y, floor + tall), 0.07, 0.05, _metal(), 6)
    M.box((x, y, floor + tall + 0.15), (0.34, 0.34, 0.36), glow("#ffc88a", 4.0))
    M.box((x, y, floor + tall + 0.37), (0.48, 0.48, 0.08), _frame())


def _crowd(M, rng, count, edge, wx, d, floor):
    """People on the walkway, thicker near the rail and towards the far end, where the picture shows them."""
    for i in range(count):
        base = M.T.copy()
        t = (i + rng.random()) / count
        y = -d / 2 + 1.0 + (d - 2.0) * t ** 0.65           # the near end is mostly out of the picture
        room = max(0.3, edge(y) - 0.7 - (wx + 0.9))
        x = edge(y) - 0.7 - room * rng.random() ** 1.6
        M.T = base @ at(x, y, floor, rng.choice((0.0, math.pi)) + rng.uniform(-0.5, 0.5))
        life.add_person(M, rng, 0 if i < 30 else 1)
        M.T = base


def _terrace(M, side, w, h, d, light, body, people, rng, floor=None, bd=None, under=True, sight=None):
    floor = min(3.5, 0.2 * h) if floor is None else floor
    x0, y0, y1 = -w / 2, -d / 2, d / 2
    if side == "bottom":
        _deck(M, side, w, d, floor, light, rng, under)
        x, i = x0 + 1.6, 0
        seats = people // 3
        while x < w / 2 - 1.0:
            seats -= table(M, x, y1 - 2.2 - (i % 2) * min(2.2, d * 0.25), floor, rng, light, max(seats, 0))
            planter(M, x + 1.55, y1 - 0.75, floor, 1.3, 0.55, rng)
            bollard(M, x - 1.45, y1 - 0.65, floor, light)
            x += 3.2
            i += 1
        _walkers(M, rng, max(people - people // 3, int(w / 2)), x0 + 0.5, w / 2 - 0.5, max(y0 + 0.5, y1 - 14),
                 max(y0 + 1, y1 - 4), floor)
        return floor
    edge = _deck(M, side, w, d, floor, light, rng, under)
    bd = min(4.0, 0.35 * w) if bd is None else bd
    wx = x0 + bd
    if h - floor > 2.8 and bd > 0:
        _side_building(M, wx, x0, d, floor, h, light, body, people, rng)
    y = y0 + 1.5
    while y < y1 - 0.5:
        bollard(M, edge(y) - 0.45, y, floor, light)
        if bd > 0:
            planter(M, wx + 0.55, y + 1.6, floor, 0.6, rng.uniform(1.4, 2.2), rng)
        x = wx + (edge(y) - wx) * (0.35 if int(y) % 2 else 0.6)
        if _room_for(sight, y + 1.0, 3.5) and rng.random() < 0.6:
            _lamp_post(M, x, y + 1.0, floor)
        y += 4.5
    if body == "wood":          # tea tables under small lamps
        y, i = y0 + 2.0, 0
        while y < min(y1 - 2.0, y0 + 26):
            x = edge(y) - 1.5 - (i % 2) * 1.9
            if x - 1.0 > (wx if bd > 0 else x0):
                table(M, x, y, floor, rng, light, 2)
                if _room_for(sight, y, 2.3):
                    lantern(M, (x, y, floor + 2.0), 0.22, "#ffa040", 3.0)
                    M.tube((x, y, floor + 0.8), (x, y, floor + 1.75), 0.02, 0.02, _frame(), 5)
            y += 2.4
            i += 1
    # a row of low lit stalls along the far end: the crowd stands out against them
    x = wx + 0.4
    while x < edge(y1 - 0.5) - 1.2:
        tall = 2.2
        while tall > 0.6 and not _room_for(sight, y1 - 0.4, tall):
            tall -= 0.2
        M.box((x + 0.9, y1 - 0.25, floor + tall / 2), (1.6, 0.12, tall), glow("#ffc48a", rng.choice((0.8, 1.2, 1.6))))
        M.box((x + 0.9, y1 - 0.45, floor + min(0.45, tall / 3)), (1.7, 0.3, min(0.9, tall * 0.6)), _frame())
        M.box((x + 1.8, y1 - 0.3, floor + tall / 2), (0.14, 0.2, tall), _frame())
        x += 1.9
    _crowd(M, rng, max(int(1.8 * people), 48, int(d * 1.5)), edge, wx if bd > 0 else max(x0, w / 2 - 12), d, floor)
    return floor


def _lights(wall, u0, u1, v, n, rng, light, every=0.9, chance=0.6):
    """Many small warm lamps in a row."""
    colour = life.window_hex(light, rng)
    u = u0 + every / 2
    while u < u1:
        if rng.random() < chance:
            wall.box(u - 0.07, u + 0.07, v - 0.05, v, n - 0.07, n + 0.07, glow(colour, rng.choice((1.6, 2.6, 4.0))))
        u += every


def storey(M, wall, length, z, fh, rng, light, deep):
    """One floor of a near tower: a panelled spandrel, a narrow window band over many small dim rooms
    with lamps in them, thin mullions, solid bays between."""
    if length < 0.8:
        return
    concrete, frame, metal = mat("body", "concrete"), _frame(), _metal()
    sill, head = z + 1.05, z + fh - 0.55
    wall.box(0, length, z - 0.14, z + 0.14, -deep, 0.3, concrete if rng.random() < 0.4 else frame)
    wall.box(0, length, z + 0.14, z + 0.17, 0.27, 0.3, metal)
    for v0, v1 in ((z + 0.14, sill), (head, z + fh - 0.14)):
        u = 0.0
        while u < length - 0.05:
            end = min(length, u + rng.uniform(0.9, 2.4))
            wall.box(u + 0.02, end - 0.02, v0 + 0.02, v1 - 0.02, -0.14, rng.choice((0.0, 0.03, 0.06)),
                     concrete if rng.random() < 0.18 else paint(rng.choice(("#1b1e25", "#252932", "#14161b")), 0.35, 0.65))
            u = end
    wall.box(0, length, sill, sill + 0.06, -0.1, 0.12, metal)
    u = 0.0
    while u < length - 0.4:
        end = min(length, u + rng.uniform(1.1, 1.9))
        if length - end < 0.6:
            end = length
        kind = rng.random()
        if kind < 0.16:          # a solid bay with louvres
            wall.box(u, end, sill, head, -0.3, -0.02, frame)
            v = sill + 0.1
            while v < head - 0.05:
                wall.box(u + 0.08, end - 0.08, v, v + 0.05, -0.02, 0.07, metal)
                v += 0.2
        else:
            on = kind < 0.85
            colour = life.window_hex(light, rng)
            back = -min(deep, rng.uniform(1.0, 2.6))
            wall.quad(u, end, sill - 0.6, head + 0.3, back,
                      glow(colour, rng.choice((0.04, 0.07, 0.12, 0.2))) if on else paint("#101216", 0.8))
            wall.box(end - 0.04, end + 0.04, sill - 0.6, head + 0.3, back, -0.12, paint("#2a211c", 0.8))
            if on:
                for _ in range(rng.randint(1, 4)):
                    x, v = rng.uniform(u + 0.15, end - 0.15), rng.uniform(sill + 0.1, head - 0.1)
                    n = rng.uniform(back + 0.1, -0.2)
                    wall.box(x - 0.04, x + 0.04, v - 0.04, v + 0.04, n - 0.04, n + 0.04, glow(colour, 3.0))
                wall.box(u + 0.25, end - 0.25, head + 0.02, head + 0.05, back / 2 - 0.12, back / 2 + 0.12,
                         glow(colour, 1.1))
                for _ in range(rng.randint(1, 3)):
                    x = rng.uniform(u + 0.2, end - 0.3)
                    wall.box(x, x + rng.uniform(0.15, 0.5), sill - 0.5, sill + rng.uniform(0.05, 0.6), back + 0.05,
                             back + 0.4, paint("#17100c", 0.7))
                if rng.random() < 0.18:
                    wall.person((u + end) / 2, z + 0.15, back / 2, rng, 1, "stand")
            wall.quad(u, end, sill, head, -0.08, life.pane() if on else paint("#0b121c", 0.05, 0.85))
            wall.box((u + end) / 2 - 0.015, (u + end) / 2 + 0.015, sill, head, -0.09, -0.05, frame)
        wall.box(u - 0.035, u + 0.035, z + 0.14, z + fh - 0.14, -0.1, 0.1, frame)
        u = end
    wall.box(0, length, head - 0.02, head + 0.03, -0.1, 0.1, frame)


def _ledge(M, wall, length, z, rng, out, folk, light):
    """A slab that hangs over: lamps under it, a thin rail, planters with small trees."""
    u = rng.uniform(0, max(0.1, length * 0.25))
    end = min(length, u + rng.uniform(0.45, 0.85) * length)
    if end - u < 1.2:
        return
    wall.box(u, end, z - 0.3, z + 0.02, 0.0, out, _frame())
    wall.box(u, end, z - 0.18, z - 0.1, out, out + 0.03, _metal())
    _lights(wall, u + 0.2, end - 0.2, z - 0.3, out - 0.3, rng, light, 1.1, 0.8)
    for v in (z + 0.55, z + 1.0):
        wall.box(u, end, v, v + 0.05, out - 0.09, out - 0.04, _metal())
    x = u + 0.1
    while x < end:
        wall.box(x - 0.025, x + 0.025, z, z + 1.0, out - 0.09, out - 0.04, _metal())
        x += 1.1
    x = u + rng.uniform(0.6, 2.0)
    while x < end - 0.6:
        p = wall.p(x, z + 0.02, out * 0.55)
        M.box((p.x, p.y, p.z + 0.2), (0.6, 0.6, 0.4), mat("body", "concrete"))
        base = M.T.copy()
        M.T = base @ at(p.x, p.y, p.z + 0.4)
        life.add_tree(M, rng, 1, "green", rng.uniform(1.4, 2.3))
        M.T = base
        x += rng.uniform(2.4, 5.0)
    for _ in range(folk):
        wall.person(rng.uniform(u + 0.3, end - 0.3), z + 0.02, out - 0.45, rng, 1)


def _facade(M, side, w, h, d, light, body, people, rng, floor=None, panels=()):
    """floor: where the lowest rooms start (below is a pier at the outer side, so a deck can pass under).
    panels: [u0, u1, z0, z1] on the front face kept as dark wall for signs."""
    base = max(0.0, h - 14 * 3.8) if floor is None else floor
    x0, x1, y0, y1 = -w / 2, w / 2, -d / 2, d / 2
    detail = max(base, h - 13 * 3.8)          # what lies lower is out of sight of the picture
    deep = min(2.8, w * 0.35, d * 0.6)
    if not panels:
        pw = min(max(0.34 * w, 2.0), w - 0.5)
        panels = [[x1 - pw - 0.4, x1 - 0.4, detail + 0.3 * (h - detail), detail + 0.85 * (h - detail)]]
        empty = True
    else:
        empty = False
    pa = max(x0, min(p[0] for p in panels) - 0.35)
    pb = min(x1, max(p[1] for p in panels) + 0.35)
    pc = max(detail, min(p[2] for p in panels) - 0.3)
    pd = min(h, max(p[3] for p in panels) + 0.3)
    shaft(M, x0, x1 - 0.3, y0 + 0.3, y1 - 0.3, detail if floor is None or floor < 0.5 else 0.0, light)
    if detail > 0.5:        # it stands on a slim pier at the outer side, out of the picture: nothing floats
        shaft(M, x0, x0 + min(2.0, 0.12 * w), y0 + 0.3, y1 - 0.3, detail, light)
    M.box(((x0 + x1 - deep) / 2, (y0 + deep + y1) / 2, (detail + h) / 2),
          (w - deep - 0.02, max(0.1, d - deep - 0.02), h - detail), _frame())
    floors = max(1, round((h - detail) / 3.8))
    fh = (h - detail) / floors
    inner = Wall(M, (x1, y0, 0), (0, 1, 0), (1, 0, 0))
    front = Wall(M, (x0, y0, 0), (1, 0, 0), (0, -1, 0))
    level = wood_storey if body == "wood" else storey
    for k in range(floors):
        z = detail + k * fh
        if k == 0 and base > 0.5:          # the lobby where a deck arrives
            rooms(M, inner, d, z, z + fh, rng, light, floor_h=fh, bay=1.6, deep=deep, folk=0.6, lit=0.95,
                  shop=2.4, out=0.2)
        else:
            level(M, inner, d, z, fh, rng, light, deep)
        for a, b in () if body == "wood" else ((x0, pa), (pb, x1)):
            if b - a > 1.6 and k == 0 and base > 0.5:
                rooms(M, Wall(M, (a, y0, 0), (1, 0, 0), (0, -1, 0)), b - a, z, z + fh, rng, light, floor_h=fh,
                      bay=1.4, deep=deep, folk=0.5, lit=1.0, shop=2.6, out=0.0)
            elif b - a > 0.8:
                level(M, Wall(M, (a, y0, 0), (1, 0, 0), (0, -1, 0)), b - a, z, fh, rng, light, deep)
            elif b - a > 0.05:
                cladding(front, a - x0, b - x0, z, z + fh, rng, body)
        for a, b in () if body == "wood" else ((detail, pc), (pd, h)):
            if min(b, z + fh) - max(a, z) > 0.3:
                front.box(pa - x0, pb - x0, max(a, z) + 0.05, min(b, z + fh) - 0.05, -0.2, 0.02, _frame())
                _lights(front, pa - x0, pb - x0, min(b, z + fh) - 0.3, 0.05, rng, light, 0.8, 0.35)
    if body == "wood":          # carved screens all over; only a dark board behind each sign, nothing in front
        for k in range(floors):
            wood_storey(M, front, w, detail + k * fh, fh, rng, light, 1.0)
        for u0, u1, v0, v1 in panels:
            front.box(u0 - x0 - 0.1, u1 - x0 + 0.1, v0 - 0.1, v1 + 0.1, 0.0, 0.29,
                      life._material("prop_wood_board", "#3a2012", 0.5, 0.0, 0.3))
        for k in range(1, floors + 1):
            u = 1.0
            while u < w - 0.6:
                if not pa - x0 - 0.3 < u < pb - x0 + 0.3:
                    lantern(M, front.p(u, detail + k * fh - 0.95, 0.8), 0.3, "#ff8a30", 2.5)
                u += 2.6
    else:
        cladding(front, pa - x0, pb - x0, pc, pd, rng, "dark", pw=1.6, ph=1.1)
    if empty:
        u0, u1, v0, v1 = panels[0]
        blank_panel(front, u0 - x0, u1 - x0, v0, v1, 0.02, "#ffc890")
    cladding(Wall(M, (x0, y1, 0), (0, -1, 0), (-1, 0, 0)), 0, d, detail, h, rng, body, pw=3, ph=3.8)
    cladding(Wall(M, (x1, y1, 0), (-1, 0, 0), (0, 1, 0)), 0, w, detail, h, rng, body, pw=3, ph=3.8)
    for k in range(1, floors):
        z = detail + k * fh
        out = rng.uniform(0.7, 1.15)
        if rng.random() < 0.6:
            _ledge(M, inner, d, z, rng, out, min(people // 4, 3), light)
        if rng.random() < 0.5 and pa - x0 > 2 and body != "wood":
            _ledge(M, Wall(M, (x0, y0, 0), (1, 0, 0), (0, -1, 0)), pa - x0 - 0.2, z, rng, out, 0, light)
    # pipes and ducts
    for wall, length in ((inner, d), (front, w)):
        u = rng.uniform(0.3, 1.5)
        while u < length:
            if wall is inner or not pa - x0 - 0.1 < u < pb - x0 + 0.1:
                r = rng.choice((0.05, 0.08, 0.12))
                wall.M.tube(wall.p(u, detail, 0.34 + r), wall.p(u, h, 0.34 + r), r, r, _metal(), 5)
                v = detail + rng.uniform(0.5, 2)
                while v < h:
                    wall.box(u - r - 0.04, u + r + 0.04, v, v + 0.12, 0.0, 0.36 + 2 * r, _frame())
                    v += 2.6
            u += rng.uniform(2.2, 4.5)
    if base > 0.5:
        # the lobby at the foot, where a deck arrives, and its lit soffit
        M.box((0, 0, base - 0.25), (w, d, 0.4), _frame())
        M.box((0, y0 - 0.02, base - 0.2), (w, 0.04, 0.07), glow("#ffb767", 0.9))
    for wall, length in ((inner, d), (front, w)):
        wall.box(-0.1, length + 0.1, h - 0.45, h, -0.4, 0.45, _frame())
        _lights(wall, 0, length, h - 0.45, 0.3, rng, light, 0.9, 0.7)
    u0, u1, v0, v1 = panels[0]
    return (u0, u1, y0 - 0.15, v0, v1)


def _eave(M, wall, length, z, rng, out=1.2):
    """A tiled roof edge: sloped sheet, tile ridges, end caps, upturned corners."""
    tile = paint("#1c2128", 0.35, 0.3)
    n = 0.0
    M.face([wall.p(0, z + 0.55, n), wall.p(length, z + 0.55, n), wall.p(length, z, out), wall.p(0, z, out)], tile)
    u = 0.15
    while u < length:
        M.tube(wall.p(u, z + 0.58, 0.02), wall.p(u, z + 0.03, out), 0.055, 0.06, tile, 5)
        M.tube(wall.p(u, z + 0.03, out), wall.p(u, z + 0.02, out + 0.06), 0.075, 0.075, _metal(), 6, True)
        u += 0.36
    wall.box(0, length, z - 0.12, z - 0.02, out - 0.18, out - 0.02, paint("#5a1c14", 0.45))
    wall.box(0, length, z - 0.14, z - 0.12, out - 0.14, out - 0.06, glow("#ffb45a", 0.8))
    wall.box(0, length, z + 0.52, z + 0.68, -0.05, 0.14, tile)
    for end, s in ((0.0, -1), (length, 1)):
        M.path([wall.p(end, z + 0.05, out), wall.p(end + 0.25 * s, z + 0.14, out + 0.18),
                wall.p(end + 0.38 * s, z + 0.42, out + 0.28)], [0.09, 0.07, 0.03], tile, 5)


SHOP_WORDS = ("咖啡", "Cà Phê", "コーヒー", "커피", "COFFEE", "茶", "Trà", "お茶", "차", "TEA",
              "麵", "Mì", "ラーメン", "국수", "NOODLES", "夜市", "Chợ Đêm", "夜宵", "야시장", "NIGHT MARKET")


def _stall(M, wall, u0, width, z, rng, light, index, word):
    """A night market stall in front of the wall (n = 0): counter, food, cook, awning, lanterns."""
    wood = paint("#4a2614", 0.45)
    u1 = u0 + width - 0.25
    wall.box(u0, u1, z, z + 0.95, 1.65, 2.25, wood)
    wall.box(u0 - 0.05, u1 + 0.05, z + 0.95, z + 1.02, 1.55, 2.35, paint("#8a6a48", 0.2))
    u = u0 + 0.12
    while u < u1:
        wall.box(u - 0.02, u + 0.02, z + 0.1, z + 0.88, 2.25, 2.27, glow("#ffae5c", 0.35))
        u += 0.28
    u = u0 + 0.2
    while u < u1 - 0.2:
        base = wall.p(u, z + 1.02, rng.uniform(1.75, 2.15))
        if rng.random() < 0.6:
            M.tube(base, base + Vector((0, 0, 0.09)), 0.13, 0.17, paint("#d9d2c4", 0.25), 8, True)
            M.ball(base + Vector((0, 0, 0.1)), (0.14, 0.14, 0.07),
                   glow(rng.choice(("#e08a28", "#c84a1c", "#d8b23a", "#7a9a30")), 0.45), 8, 3)
        else:
            for k in range(rng.randint(1, 3)):
                M.tube(base + Vector((0, 0, k * 0.1)), base + Vector((0, 0, k * 0.1 + 0.09)), 0.16, 0.16,
                       paint("#a67c42", 0.7), 10, True)
        u += rng.uniform(0.34, 0.46)
    for u in (u0, u1):
        for n, top in ((2.3, 2.62), (0.15, 3.2)):
            wall.box(u - 0.05, u + 0.05, z, z + top, n - 0.05, n + 0.05, wood)
    warm = life.WINDOW.get(light, life.WINDOW["warm"])
    wall.quad(u0 + 0.05, u1 - 0.05, z + 0.3, z + 2.5, 0.06, glow(warm, 0.16))
    for level in (1.3, 1.85):
        wall.box(u0 + 0.1, u1 - 0.1, z + level, z + level + 0.04, 0.08, 0.4, wood)
        u = u0 + 0.22
        while u < u1 - 0.2:
            p = wall.p(u, z + level + 0.04, 0.24)
            M.tube(p, p + Vector((0, 0, rng.uniform(0.14, 0.32))), 0.07, 0.05,
                   paint(rng.choice(("#2f6a4a", "#8a3a20", "#d8d0b8", "#a87a20", "#30405a")), 0.2), 6, True)
            u += 0.24
    wall.person(u0 + width * rng.uniform(0.3, 0.65), z, 1.15, rng, 0, "stand",
                math.atan2(wall.n.x, -wall.n.y))
    colours = rng.choice((("#8e1a16", "#8e1a16"), ("#7c1512", "#c9a66b"), ("#1f2f4a", "#1f2f4a"),
                          ("#8e1a16", "#d8cdb8")))
    stripes = max(4, int(width / 0.4))
    sw = (u1 - u0 + 0.3) / stripes
    for i in range(stripes):
        a, b = u0 - 0.15 + i * sw, u0 - 0.15 + (i + 1) * sw
        cloth = paint(colours[i % 2], 0.85)
        M.face([wall.p(a, z + 3.2, 0.05), wall.p(b, z + 3.2, 0.05), wall.p(b, z + 2.62, 2.75),
                wall.p(a, z + 2.62, 2.75)], cloth)
        M.face([wall.p(a, z + 2.62, 2.75), wall.p(b, z + 2.62, 2.75), wall.p(b, z + 2.4, 2.75),
                wall.p((a + b) / 2, z + 2.34, 2.75), wall.p(a, z + 2.4, 2.75)], cloth)
    wall.box(u0, u1, z + 2.58, z + 2.62, 2.1, 2.16, glow("#ffd29a", 1.4))
    wall.box(u0 + 0.2, u1 - 0.2, z + 2.66, z + 2.7, 1.0, 1.5, glow("#ffc88a", 1.3))
    noren = paint(rng.choice(("#20305a", "#8e1a16", "#d8cdb8", "#1f4438")), 0.9)
    u = u0 + 0.06
    while u + 0.34 < u1:
        wall.box(u, u + 0.34, z + 2.05 + rng.uniform(-0.04, 0.04), z + 2.56, 2.2, 2.215, noren)
        u += 0.37
    u = u0 + 0.3
    while u < u1:
        lantern(M, wall.p(u, z + 2.13, 2.82), 0.16)
        u += 0.55
    if index % 2 == 0:
        p = wall.p(u1 + 0.1, z + 2.0 if len(word) < 2 else z + 1.55, 2.85)
        base = M.T.copy()
        M.T = base @ at(p.x, p.y, p.z + 0.9)
        plate = rng.choice(("red", "red", "dark"))
        signs.add_sign(M, word, 0.62, 1.9, "vertical", "#ffe9c4" if plate == "red" else "#ffc27a", plate, index)
        M.T = base


def _market(M, side, w, h, d, light, body, people, rng, floor=None, bd=None, under=True, sight=None, lane=None):
    """A night market street: tiled shophouses with red lanterns and lit stalls along a paved lane that
    runs into the depth, people walking away along it under their own lamps."""
    floor = min(2.4, 0.12 * h) if floor is None else floor
    x0, x1, y0, y1 = -w / 2, w / 2, -d / 2, d / 2
    near_x, far_x, wide = lane or [x1 - 0.2, x1 - 0.2, min(5.5, w - 4)]

    def edge(y):
        return near_x + (far_x - near_x) * (y - y0) / d

    a, b = Vector((near_x - wide, y0, 0)), Vector((far_x - wide, y1, 0))
    along = b - a
    length = along.length
    along /= length
    out = Vector((along.y, -along.x, 0))
    wall = Wall(M, a, along, out)
    thick = wide / 6.0                  # stalls are shallower in a narrow lane
    stalls_at = Wall(M, a, along, out * thick)
    stone = [life._material(f"prop_street_{c}", c, r, 0.2, e) for c, r, e in
             (("#9a8070", 0.12, 0.5), ("#ae9482", 0.2, 0.6), ("#7e685c", 0.08, 0.4))]
    low = max(0.0, floor - 0.45 - 3 * 3.8)
    # the lane: stone slabs, a curb, the rail and the storeys under it
    for i in range(max(1, round(d / 1.2))):
        ya, yb = y0 + d * i / max(1, round(d / 1.2)), y0 + d * (i + 1) / max(1, round(d / 1.2))
        M.loft([[(x0, y, floor - 0.5), (edge(y) + 0.1, y, floor - 0.5), (edge(y) + 0.1, y, floor - 0.03),
                 (x0, y, floor - 0.03)] for y in (ya, yb)], _frame())
        for k in range(4):
            u0, u1 = k / 4, (k + 1) / 4 - 0.008
            pa, pb = edge(ya) - wide, edge(yb) - wide
            M.face([(pa + wide * u0, ya + 0.015, floor), (pa + wide * u1, ya + 0.015, floor),
                    (pb + wide * u1, yb - 0.015, floor), (pb + wide * u0, yb - 0.015, floor)],
                   stone[(i * 3 + k * 5 + i // 3) % 3])
    side_a, side_b = Vector((near_x, y0, 0)), Vector((far_x, y1, 0))
    run = side_b - side_a
    kerb = Wall(M, side_a, run, (run.y, -run.x, 0))
    rail(M, kerb, run.length, floor, rng, step=1.4)
    kerb.box(0, run.length, floor - 0.42, floor - 0.36, 0.1, 0.13, glow("#ffb767", 1.2))
    if under and floor - low > 2.5:
        face = Wall(M, kerb.p(0, 0, -0.3), kerb.u, kerb.n)
        rooms(M, face, run.length, low, floor - 0.5, rng, light, deep=2.4, folk=0.25, lit=0.8, shop=1.2)
        shaft(M, x0, min(near_x, far_x) - 3.0, y0 + 0.4, y1 - 0.4, low, light)
    # shop fronts: stalls below, tiled roofs, screened windows and lanterns above
    roof = h if _room_for(sight, 0, h - floor) else floor + 7.0
    words = rng.sample(SHOP_WORDS, len(SHOP_WORDS))
    count = max(1, round(length / 3.6))
    sw = length / count
    for i in range(count):
        _stall(M, stalls_at, i * sw + 0.1, sw, floor, rng, light, i, words[(i // 2) % len(words)])
    z = floor + 3.5
    back = Wall(M, wall.p(0, 0, -1.6), along, out)
    M.loft([[tuple(wall.p(u, v, n)) for u, n in ((0, -3.0), (length, -3.0), (length, -1.6), (0, -1.6))]
            for v in (floor, max(z, roof - 0.7))], paint("#241610", 0.8))
    back.quad(0, length, floor + 0.2, z - 0.2, 0.05, glow(life.WINDOW["warm"], 0.18))
    while z + 2.4 <= roof:
        up = min(z + 3.3, roof - 0.5)
        wood_storey(M, wall, length, z, up - z, rng, light, 1.4)
        _eave(M, wall, length, z, rng, 1.25 * thick)
        u = 1.0
        while u < length - 0.6:
            lantern(M, wall.p(u, z - 0.45, 1.15 * thick), 0.24, strength=2.2)
            u += 2.2
        z = up
    _eave(M, wall, length, z, rng, 1.5 * thick)
    # their own lamps: low posts along the rail, so that nothing hangs between the camera and the lane
    y = y0 + 1.5
    while y < y1 - 1:
        M.tube((edge(y) - 0.15, y, floor), (edge(y) - 0.15, y, floor + 2.2), 0.05, 0.04, _metal(), 6)
        lantern(M, (edge(y) - 0.15, y, floor + 2.35), 0.2, "#ff9a40", 3.0)
        y += 4.5
    # people, most of them walking away from the camera
    for i in range(min(max(people, 36, int(d * 1.2)), 90)):
        t = (i + rng.random()) / min(max(people, 36, int(d * 1.2)), 90)
        y = y0 + 0.6 + (d - 1.2) * t
        base = M.T.copy()
        heading = math.atan2(-along.x, along.y) + math.pi + rng.uniform(-0.2, 0.2)
        if rng.random() < 0.15:
            heading += math.pi
        M.T = base @ at(edge(y) - rng.uniform(0.6, max(0.7, wide - 1.9 * thick - 0.2)), y, floor, heading)
        life.add_person(M, rng, 0 if i < 40 else 1, "walk")
        M.T = base
    return floor


def wood_storey(M, wall, length, z, fh, rng, light, deep):
    """A floor of a wooden house: warm paper light behind carved screens, posts, a beam with brackets."""
    if length < 0.8:
        return
    wood = life._material("prop_wood_warm", "#9a5e2e", 0.45, 0.0, 0.45)
    dark = life._material("prop_wood_dark", "#5a321a", 0.5, 0.0, 0.3)
    wall.box(0, length, z - 0.16, z + 0.16, -deep, 0.25, dark)
    wall.box(0, length, z + 0.16, z + 0.22, 0.2, 0.28, wood)
    sill, head = z + 0.4, z + fh - 0.45
    n = max(1, round(length / 2.2))
    bay = length / n
    for i in range(n):
        u0, u1 = i * bay + 0.12, (i + 1) * bay - 0.12
        on = rng.random() < 0.85
        wall.quad(u0, u1, sill, head, -0.35,
                  glow(rng.choice(("#ffb45e", "#ffc880", "#ff9c48")), rng.choice((0.55, 0.85, 1.3))) if on
                  else paint("#1a100a", 0.8))
        cu, cv, r = (u0 + u1) / 2, (sill + head) / 2, min(u1 - u0, head - sill) * 0.36
        kind = rng.randrange(3)
        if kind == 0:                   # a round window in a square lattice
            ring = [wall.p(cu + r * math.cos(life.TAU * k / 16), cv + r * math.sin(life.TAU * k / 16), -0.08)
                    for k in range(17)]
            M.path(ring, [0.06] * 17, wood, 4)
        step = (0.42, 0.3, 0.55)[kind]
        u = u0 + step / 2
        while u < u1:
            wall.box(u - 0.022, u + 0.022, sill, head, -0.16, -0.11, wood)
            u += step
        v = sill + step / 2
        while v < head:
            if kind != 1 or v < sill + 0.5 or v > head - 0.5:
                wall.box(u0, u1, v - 0.022, v + 0.022, -0.17, -0.12, wood)
            v += step
        for a, c in ((u0, 1), (u1, -1)):        # carved corners
            M.tube(wall.p(a, head - 0.5, -0.05), wall.p(a + 0.5 * c, head, -0.05), 0.04, 0.04, wood, 4)
    for i in range(n + 1):
        u = min(max(i * bay, 0.1), length - 0.1)
        wall.box(u - 0.09, u + 0.09, z + 0.16, z + fh - 0.16, -0.1, 0.16, wood)
        wall.box(u - 0.07, u + 0.07, z + fh - 0.5, z + fh - 0.3, 0.1, 0.24, dark)
    wall.box(0, length, head, head + 0.14, -0.1, 0.12, dark)
    u = 0.2
    while u < length:
        wall.box(u - 0.04, u + 0.04, head + 0.16, head + 0.26, 0.05, 0.2, wood)
        u += 0.35


def _low_rail(M, w, h, d, floor, light, body, ends):
    """One rail on the camera's own deck: thin posts and a handrail with a warm line under it, no frame."""
    xa, ya, xb, yb = ends or (-w / 2, d / 2 - 0.1, w / 2, d / 2 - 0.1)
    top = max(floor + 0.5, h)
    wood = mat("body", "wood") if body == "wood" else paint("#2a2e37", 0.3, 0.7)
    a, b = Vector((xa, ya, top - 0.03)), Vector((xb, yb, top - 0.03))
    M.tube(a, b, 0.03, 0.03, wood, 8, True)
    low = Vector((0, 0, 0.045))
    M.tube(a - low, b - low, 0.008, 0.008, glow("#ffb767", 1.6), 4)
    n = max(4, round((b - a).length / 0.9))
    for i in range(n + 1):
        p = a.lerp(b, i / n)
        M.tube((p.x, p.y, floor), (p.x, p.y, top - 0.03), 0.018, 0.018, wood, 6)


def _railing(M, side, w, h, d, light, body, people, rng, floor=None, bd=None, under=True, sight=None, lane=None):
    floor = max(0.0, h - 1.1) if floor is None else floor
    if side == "bottom":
        _low_rail(M, w, h, d, floor, light, body, lane)
        return floor
    edge = _deck(M, side, w, d, floor, light, rng, under)
    for i in range(min(max(people, 12), 60)):
        base = M.T.copy()
        y = rng.uniform(-d / 2, d / 2 - 0.8)
        x = rng.uniform(-w / 2 + 0.3, max(-w / 2 + 0.4, (edge(y) if edge else w / 2) - 0.6))
        M.T = base @ at(x, y, floor, rng.uniform(0, life.TAU))
        life.add_person(M, rng, 0 if i < 12 else 1)
        M.T = base
    return floor


def _branches(M, side, w, h, d, light, body, people, rng):
    colour = "green" if body == "green" and light not in ("pink", "mixed") else \
        {"pink": "pink", "warm": "pink", "mixed": "purple", "teal": "purple", "cool": "purple"}.get(light, "white")
    s = min(w, h)
    bark = paint("#24140e", 0.8)
    shades = [glow(c, k) for c, k in zip(life.LEAVES[colour], (0.5, 0.3, 0.9))] if colour != "green" else None
    leaves = life.leaf_mats("green")
    white = glow(life.LEAVES["white"][0], 0.8)
    r = min(max(s * 0.017, 0.035), 0.3)
    spread_y = min(d / 2, s * 0.14)

    def cluster(c, size, count):
        for _ in range(count):
            q = life.rand_dir(rng) * rng.random() ** 0.5
            p = c + Vector((q.x * size, q.y * min(size, spread_y), q.z * size * 0.75))
            if shades:
                life.add_flower(M, p, r * rng.uniform(0.75, 1.2), rng, shades[rng.randrange(3)],
                                Vector((0, -1.1, 0.2)))
                if rng.random() < 0.05:
                    M.ball(p + Vector((0, -r * 0.2, 0)), (r * 0.3,) * 3, glow("#ffd27a", 3.0), 4, 2)
            if not shades and light in ("white", "cool") and rng.random() < 0.14:
                life.add_flower(M, p - Vector((0, r, 0)), r * 1.1, rng, white, Vector((0, -1.1, 0.2)))
            if not shades or rng.random() < 0.09:
                life.add_leaf(M, p + Vector((0, 0.03, 0)), r * (2.2 if not shades else 1.3), rng,
                              leaves[rng.randrange(3)], Vector((0, -1, 0.3)))

    def limb(start, end, radius, steps, droop):
        pts = [Vector(start)]
        for i in range(1, steps + 1):
            t = i / steps
            p = Vector(start).lerp(Vector(end), t)
            p += Vector((rng.uniform(-1, 1) * s * 0.035, rng.uniform(-1, 1) * spread_y * 0.3,
                         math.sin(math.pi * t) * droop + rng.uniform(-1, 1) * s * 0.03))
            pts.append(p)
        M.path(pts, [radius * (1 - 0.8 * i / steps) for i in range(steps + 1)], bark, 6)
        return pts

    root = Vector((-w / 2, 0, h))
    targets = [(0.5 * w, 0.78), (0.18 * w, 0.56), (-0.2 * w, 0.28), (0.12 * w, 0.9), (-0.45 * w, 0.02)]
    for i, (tx, tz) in enumerate(targets):
        end = (tx - rng.uniform(0, 0.08) * w, rng.uniform(-0.5, 0.5) * spread_y, h * tz)
        pts = limb(root + Vector((0, 0, -rng.uniform(0, 0.12) * h)), end, s * (0.04 if i < 3 else 0.028), 8, s * 0.07)
        for k in range(2, 9):
            cluster(pts[k], s * rng.uniform(0.055, 0.1) * (1.25 - k / 16), int(rng.uniform(45, 85)))
            if k % 2 == 0 and k < 8:
                tip = pts[k] + Vector((rng.uniform(-0.08, 0.2) * w, rng.uniform(-1, 1) * spread_y * 0.6,
                                       rng.uniform(-0.2, 0.12) * h))
                sub = limb(pts[k], tip, s * 0.009, 4, s * 0.02)
                for q in sub[2:]:
                    cluster(q, s * rng.uniform(0.04, 0.07), int(rng.uniform(30, 60)))
    for _ in range(14):
        cluster(root + Vector((rng.uniform(0, 0.3) * w, 0, -rng.uniform(0, 0.22) * h)), s * 0.09, 70)


def _metal_plate(colour, self_light):
    return life._material(f"prop_armour_{colour}", colour, 0.3, 0.7, self_light)


def armour(M, wall, u0, u1, z0, z1, rng):
    """Layered armour: rows of slanted plates, each lapping over the one below, a thin rim of light
    caught on many lower edges."""
    if u1 - u0 < 0.3 or z1 - z0 < 0.3:
        return
    metals = [_metal_plate("#222833", 0.22), _metal_plate("#2e3440", 0.38), _metal_plate("#171a21", 0.12),
              _metal_plate("#3a3f4c", 0.5)]
    rims = [glow("#9fb4dc", 0.45), glow("#d8b090", 0.55)]
    wall.box(u0, u1, z0, z1, -0.4, -0.12, paint("#050506", 0.9))
    z, row = z0, 0
    while z < z1 - 0.05:
        top = min(z1, z + rng.uniform(1.2, 2.6))
        if z1 - top < 0.8:
            top = z1
        u, lean = u0, 0.0
        while u < u1 - 0.05:
            end = min(u1, u + rng.uniform(1.0, 3.2))
            if u1 - end < 0.7:
                end = u1
            slant = 0.0 if end >= u1 else rng.uniform(-0.45, 0.45)
            a, b, c = u + 0.035, end - 0.035, z - (0.18 if row else 0.0)
            proud, low = rng.uniform(0.16, 0.42), rng.uniform(0.02, 0.1)
            q = [(a, c, proud), (b, c, proud), (b + slant, top, low), (a + lean, top, low)]
            out = [wall.p(min(max(x, u0), u1), y, n) for x, y, n in q]
            back = [wall.p(min(max(x, u0), u1), y, -0.12) for x, y, _ in q]
            M.loft([back, out], metals[rng.randrange(4)])
            if rng.random() < 0.55:
                M.tube(out[0], out[1], 0.022, 0.022, rims[rng.random() < 0.3], 4)
            if rng.random() < 0.12:
                M.tube(out[1], out[2], 0.018, 0.018, rims[0], 4)
            u, lean = end, slant
        z, row = top, row + 1


def _corner(M, side, w, h, d, light, body, people, rng, floor=None, panels=()):
    """Nothing rises above h. floor: top of the warm shop storeys; three of them sit under it and the tower
    goes to the ground. panels: [u0, u1, z0, z1] on the front face that carry signs."""
    roof = h - 2.3                       # the rail, the plant and the lamps stand on the roof, under h
    shops = min(max(3.8, 0.45 * h) if floor is None else floor, roof - 2.0)
    x0, x1, y0, y1 = -w / 2, w / 2, -d / 2, d / 2
    c = min(0.2 * w, 0.3 * d, 3.0)
    low = max(0.0, shops - 3 * 3.8)
    foot = [(x0, y1), (x0, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1)]
    deep = min(2.6, 0.3 * d)
    core = [(x0 + 0.2, y1 - 0.2), (x0 + 0.2, y0 + deep), (x1 - c - 0.6, y0 + deep), (x1 - deep, y0 + c + 0.6),
            (x1 - deep, y1 - 0.2)]
    M.loft([[(x, y, z) for x, y in core] for z in (low, roof)], paint("#0a0b0e", 0.9))
    shaft(M, x0 + 0.3, x1 - c, y0 + 0.4, y1 - 0.3, low, light)
    walls = []
    for i in range(5):
        a, b = Vector((*foot[i], 0)), Vector((*foot[(i + 1) % 5], 0))
        u = (b - a).normalized()
        walls.append((Wall(M, a, u, u.cross(UP)), (b - a).length))
    for i, (wall, length) in enumerate(walls):
        if i in (1, 2, 3):
            rooms(M, wall, length, low, shops, rng, light, floor_h=3.8, bay=1.6, deep=deep, lit=0.95, folk=0.45,
                  shop=2.2, out=0.15)
        else:
            armour(M, wall, 0, length, low, shops, rng)
        armour(M, wall, 0, length, shops + 0.7, roof - 0.7, rng)
        wall.box(-0.1, length + 0.1, shops, shops + 0.7, -0.5, 0.45, _frame())
        wall.box(0, length, shops + 0.3, shops + 0.37, 0.45, 0.48, glow("#ff5a2c", 0.9))
        wall.box(-0.2, length + 0.2, roof - 0.7, roof - 0.3, -0.8, 0.45, mat("body", "dark"))
        wall.box(-0.35, length + 0.35, roof - 0.3, roof, -0.8, 0.75, paint("#14171d", 0.3, 0.7))
        wall.box(0, length, roof - 0.33, roof - 0.28, 0.6, 0.72, glow("#ff7a3a", 0.9))
        _lights(wall, 0, length, roof - 0.3, 0.55, rng, light, 1.3, 0.6)
        rail(M, Wall(M, wall.p(0, 0, 0.6), wall.u, wall.n), length, roof, rng)
    front, length = walls[1]
    for wall, span in (walls[2], walls[0]):
        M.tube(wall.p(0.1, shops + 0.8, 0.45), wall.p(span - 0.1, roof - 0.8, 0.45), 0.16, 0.16, _metal(), 4)
    for u in (0.0, length):
        front.box(u - 0.18, u + 0.18, low, roof - 0.7, 0.1, 0.55, paint("#1d2129", 0.3, 0.75))
    if panels:
        u0 = min(p[0] for p in panels) - x0 - 0.25
        u1 = max(p[1] for p in panels) - x0 + 0.25
        v0 = max(shops + 0.8, min(p[2] for p in panels) - 0.2)
        v1 = max(v0 + 1.0, max(p[3] for p in panels) + 0.2)
        front.box(u0, u1, v0, v1, 0.0, 0.5, paint("#0a0b10", 0.3, 0.4))
        front.box(u0, u1, v1, v1 + 0.06, 0.45, 0.56, glow("#ff6a34", 0.8))
    else:
        u0, u1 = length * 0.12, length * 0.9
        v0 = shops + 1.1
        v1 = max(v0 + 0.8, roof - 1.3)
        blank_panel(front, u0, u1, v0, v1, 0.45, "#ff6a34")
    # the plant on the roof: units with fans, ducts, pipes, masts with red lamps, lamp posts
    for _ in range(int(w * d / 9) + 4):
        x, y = rng.uniform(x0 + 0.6, max(x0 + 0.7, x1 - c - 0.6)), rng.uniform(y0 + 1.0, max(y0 + 1.1, y1 - 0.6))
        sx, sy, sz = rng.uniform(0.6, 2.0), rng.uniform(0.6, 2.0), rng.uniform(0.3, 1.5)
        M.box((x, y, roof + sz / 2), (sx, sy, sz), _metal_plate(rng.choice(("#2e3440", "#3a3f4c")), 0.3))
        M.tube((x, y, roof + sz), (x, y, roof + sz + 0.14), min(sx, sy) * 0.33, min(sx, sy) * 0.3, _frame(), 9, True)
        if rng.random() < 0.4:
            M.tube((x, y, roof + 0.25), (x + rng.uniform(-2.5, 2.5), y, roof + 0.25), 0.13, 0.13, _metal(), 6, True)
        if rng.random() < 0.25:
            M.tube((x, y, roof + sz), (x, y, roof + 1.95), 0.05, 0.02, _metal(), 5)
            M.ball((x, y, roof + 2.05), (0.09, 0.09, 0.09), glow("#ff3020", 3.0), 6, 3)
        if rng.random() < 0.35:
            _lamp_post(M, x + sx / 2 + 0.3, y, roof, 1.5)
    for i in range(int(w // 4)):
        planter(M, x0 + 1.6 + i * 3.2, y0 + 0.6, roof, 1.6, 0.6, rng)
    _walkers(M, rng, min(people, 30), x1 - c - 2.0, max(x1 - c - 1.9, x1 - 1.0), y0 + c, y1 - 0.5, roof, 1)
    return (x0 + u0 + 0.2, x0 + u1 - 0.2, y0 - 0.6, v0 + 0.2, v1 - 0.2)


def _sign_board(M, u0, u1, z0, z1, y, wall_x, floor):
    """Backing for a sign that stands over a deck, held by an arm from the wall (and a post if low)."""
    M.box(((u0 + u1) / 2, y + 0.3, (z0 + z1) / 2), (u1 - u0 + 0.2, 0.1, z1 - z0 + 0.2), _frame())
    if wall_x < u0:
        M.box(((wall_x + u0) / 2, y + 0.3, z1 + 0.05), (u0 - wall_x, 0.1, 0.1), _metal())
    if z0 - floor < 3.0:
        M.box((u0 - 0.05, y + 0.3, (floor + z0) / 2), (0.1, 0.1, max(0.05, z0 - floor)), _metal())


def near(kind, side="left", width=10.0, height=12.0, depth=20.0, light="warm", body="dark", people=8, seed=0,
         floor=None, panels=None, bd=None, under=True, sight=None, lane=None):
    """One near-frame piece at true size; see the module docstring for axes, sides and properties.

    floor: terrace, market, railing: deck height above the origin (the building under it reaches the
    origin). facade: lowest room floor. corner: top of the shop storeys. Default: a small piece.
    panels: rectangles (object coordinates) where signs will hang: [u0, u1, z0, z1] on the front wall of a
    facade or corner; [u0, u1, z0, z1, y] a free board over the deck of a terrace or market.
    Decks (local coordinates): bd = depth of the building at the outer side (0 none); under = storeys under
    the deck; sight = [height allowed over the deck at y = 0, loss per metre of y], None for no limit.
    lane (market) = [x of the rail at the near end, at the far end, width of the lane to the shop fronts];
    lane (railing, side bottom) = [x, y of one end of the rail, x, y of the other].
    """
    build = {"terrace": _terrace, "facade": _facade, "market": _market, "railing": _railing,
             "branches": _branches, "corner": _corner}[kind]
    M, rng = life.Mesh(), random.Random(f"{kind}:{seed}")
    args = [M, side, float(width), float(height), float(depth), light, body, int(people), rng]
    if kind != "branches":
        args.append(floor)
    if kind in ("terrace", "market", "railing"):
        args += [bd, under, list(sight) if sight else None]
        if kind in ("market", "railing"):
            args.append(list(lane) if lane else None)
    boxes = [list(map(float, p)) for p in panels or []]
    if side == "right":
        boxes = [[-p[1], -p[0], *p[2:]] for p in boxes]
    if kind in ("facade", "corner"):
        args.append(boxes)
    result = build(*args)
    if kind in ("terrace", "market"):
        for u0, u1, z0, z1, y in boxes:
            _sign_board(M, u0, u1, z0, z1, y, -float(width) / 2 + (min(3.5, 0.3 * width) if bd is None else bd), result)
    if side == "right":
        M.mirror_x()
    ob = M.obj(f"near_{kind}_{seed}", "windows" if kind in ("facade", "corner") else "street")
    if kind in ("terrace", "market", "railing"):
        ob["floor"] = result
    elif result:
        x0, x1, y, z0, z1 = result
        ob["sign_wall"] = [-x1, -x0, y, z0, z1] if side == "right" else [x0, x1, y, z0, z1]
    return ob

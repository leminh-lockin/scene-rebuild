"""People, trees, plants, flyers, boats, airships, plus the mesh builder of the props modules.

Every part: origin at the bottom centre, Z up, front (nose, face) towards -Y, metres.
"""
import math
import random

import bpy
from mathutils import Matrix, Vector

try:
    from . import mats
except ImportError:
    mats = None

TAU = math.tau
WINDOW = {"warm": "#ffbc74", "cool": "#9fc4ff", "white": "#ffeeda", "teal": "#5ce6d6", "pink": "#ff7ec2"}


def window_hex(light, rng):
    return WINDOW.get(light) or rng.choice(list(WINDOW.values()))


def _linear(hex_):
    h = hex_.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def _material(name, color, rough=0.6, metal=0.0, emit=0.0, alpha=1.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    rgba = (*_linear(color), 1)
    b.inputs["Base Color"].default_value = rgba
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Emission Color"].default_value = rgba
    b.inputs["Emission Strength"].default_value = emit
    return m


def paint(hex_, rough=0.6, metal=0.0):
    """Plain surface colour: cloth, paint, wet paving. mats.py has no call for these."""
    return _material(f"prop_paint_{hex_}_{rough}_{metal}", hex_, rough, metal)


def glow(hex_, strength):
    """Dim or strong self-light: room walls, ceiling panels, flowers. 1.0 is a lamp."""
    return _material(f"prop_glow_{hex_}_{strength}", hex_, 0.8, 0.0, strength)


def _stand_in(fn, args):
    if fn == "body":
        c, r, mt = {"dark": ("#15181d", 0.35, 0.4), "concrete": ("#55565a", 0.8, 0),
                    "glass": ("#1b2836", 0.08, 0.6), "white": ("#b9bcc2", 0.45, 0.1),
                    "wood": ("#4a2a18", 0.55, 0), "green": ("#24361f", 0.8, 0)}.get(args[0], ("#202328", 0.5, 0))
        return _material(f"prop_body_{args[0]}", c, r, mt)
    if fn == "neon":
        return glow(args[0], 1.0)
    if fn == "lamp":
        return glow(WINDOW.get(args[0], WINDOW["warm"]), 1.0)
    if fn == "water":
        return _material("prop_water", "#06101c", 0.06, 0.35)
    if fn == "ground":
        return _material(f"prop_ground_{args[0]}", {"park": "#14200f"}.get(args[0], "#0e1014"),
                         0.85 if args[0] == "park" else 0.22)
    if fn == "leaf":
        return _material(f"prop_leaf_{args[0]}", args[0], 0.7, 0.0, 0.06)
    return _material("prop_skin", "#a8765a", 0.6)


def pane():
    """Clear window and balustrade glass. Our own: a facade glass would hide the rooms behind it."""
    return _material("prop_pane", "#6c88a8", 0.02, 0.0, 0.0, 0.07)


def mat(fn, *args):
    f = getattr(mats, fn, None)
    return f(*args) if f else _stand_in(fn, args)


def rz(a):
    return Matrix.Rotation(a, 4, "Z")


def at(x, y, z, yaw=0.0, scale=1.0):
    return Matrix.Translation((x, y, z)) @ rz(yaw) @ Matrix.Scale(scale, 4)


class Mesh:
    """Collects faces with materials; `T` places everything added after it is set."""

    def __init__(self):
        self.v, self.f, self.m, self.mats, self.slot = [], [], [], [], {}
        self.T = Matrix.Identity(4)

    def face(self, pts, material):
        n = len(self.v)
        T = self.T
        self.v += [tuple(T @ Vector(p)) for p in pts]
        self._index(range(n, n + len(pts)), material)

    def _index(self, idx, material):
        if material.name not in self.slot:
            self.slot[material.name] = len(self.mats)
            self.mats.append(material)
        self.f.append(tuple(idx))
        self.m.append(self.slot[material.name])

    def box(self, c, s, material, skip=()):
        """Centre and size; skip takes face names out of '-x +x -y +y -z +z'."""
        (x, y, z), (a, b, d) = c, (s[0] / 2, s[1] / 2, s[2] / 2)
        p = [(x + i * a, y + j * b, z + k * d) for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)]
        n = len(self.v)
        self.v += [tuple(self.T @ Vector(q)) for q in p]
        for name, idx in (("-z", (0, 2, 3, 1)), ("+z", (4, 5, 7, 6)), ("-y", (0, 1, 5, 4)),
                          ("+y", (2, 6, 7, 3)), ("-x", (0, 4, 6, 2)), ("+x", (1, 3, 7, 5))):
            if name not in skip:
                self._index([n + i for i in idx], material)

    def loft(self, rings, material, caps=True):
        """Rings of equal point count, joined into a skin."""
        n, k = len(self.v), len(rings[0])
        self.v += [tuple(self.T @ Vector(p)) for r in rings for p in r]
        for i in range(len(rings) - 1):
            a, b = n + i * k, n + (i + 1) * k
            for j in range(k):
                q = (j + 1) % k
                self._index((a + j, a + q, b + q, b + j), material)
        if caps:
            self._index([n + j for j in range(k)][::-1], material)
            self._index([n + (len(rings) - 1) * k + j for j in range(k)], material)

    def tube(self, p0, p1, r0, r1, material, n=6, caps=False):
        p0, p1 = Vector(p0), Vector(p1)
        axis = (p1 - p0).normalized()
        a = axis.orthogonal().normalized()
        b = axis.cross(a)
        self.loft([[p + (a * math.cos(TAU * j / n) + b * math.sin(TAU * j / n)) * r for j in range(n)]
                   for p, r in ((p0, r0), (p1, r1))], material, caps)

    def path(self, pts, radii, material, n=5):
        for i in range(len(pts) - 1):
            self.tube(pts[i], pts[i + 1], radii[i], radii[i + 1], material, n)

    def ball(self, c, r, material, nu=8, nv=5):
        """Ellipsoid with radii r."""
        rings = []
        for i in range(nv + 1):
            t = math.pi * (0.04 + 0.92 * i / nv) - math.pi / 2
            rings.append([(c[0] + r[0] * math.cos(t) * math.cos(TAU * j / nu),
                           c[1] + r[1] * math.cos(t) * math.sin(TAU * j / nu),
                           c[2] + r[2] * math.sin(t)) for j in range(nu)])
        self.loft(rings, material)

    def mirror_x(self):
        self.v = [(-x, y, z) for x, y, z in self.v]
        self.f = [f[::-1] for f in self.f]

    def obj(self, name, group=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        uv = []
        for f in self.f:
            p = [Vector(self.v[i]) for i in f]
            nx, ny, nz = map(abs, (p[1] - p[0]).cross(p[-1] - p[0]))
            a, b = (0, 1) if nz >= max(nx, ny) else ((1, 2) if nx > ny else (0, 2))
            for q in p:
                uv += (q[a], q[b])
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv)
        me.update()
        ob = bpy.data.objects.new(name, me)
        if group:
            ob.lightgroup = group
        return ob


CLOTH = ["#1c1f27", "#2b2f3a", "#4a4f5c", "#6d6a66", "#b8b2a8", "#7a2e2c", "#263f5e", "#5b4632", "#8c8f99", "#3d5245"]
HAIR = ["#0d0b0a", "#1a120d", "#2e1d12", "#444246"]


def add_person(M, rng, lod=1, pose=None):
    """A figure about 1.7 m tall facing -Y, feet at z = 0 of M.T. pose: walk, stand or sit."""
    pose = pose or ("walk" if rng.random() < 0.65 else "stand")
    top, legs = paint(rng.choice(CLOTH), 0.8), paint(rng.choice(CLOTH[:5]), 0.8)
    skin, hair = mat("skin"), paint(rng.choice(HAIR), 0.5)
    base, k = M.T.copy(), rng.uniform(0.92, 1.07)
    M.T = base @ Matrix.Scale(k, 4)
    if lod >= 2:
        h = 0.5 if pose == "sit" else 0.86
        for x in (-0.09, 0.09):
            M.tube((x, 0, h), (x * 1.2, 0, h - 0.86 if pose != "sit" else 0), 0.08, 0.06, legs, 3)
        M.tube((0, 0, h), (0, 0, h + 0.62), 0.14, 0.2, top, 4, True)
        M.ball((0, 0, h + 0.78), (0.11, 0.11, 0.13), skin, 4, 3)
        M.T = base
        return
    n = 8 if lod == 0 else 5
    hip = 0.52 if pose == "sit" else 0.9
    swing = rng.uniform(0.3, 0.45) * rng.choice((-1, 1)) if pose == "walk" else 0.04
    for side in (-1, 1):
        x = 0.095 * side
        if pose == "sit":
            knee, ankle = Vector((x, -0.42, hip)), Vector((x, -0.46, 0.08))
        else:
            a = swing * side
            knee = Vector((x, -math.sin(a) * 0.43, hip - math.cos(a) * 0.43))
            b = a - (0.35 if a < 0 else 0.05)
            ankle = knee + Vector((0, -math.sin(b) * 0.42, -math.cos(b) * 0.42))
        M.tube((x, 0, hip), knee, 0.085, 0.06, legs, n)
        M.tube(knee, ankle, 0.063, 0.045, legs, n)
        M.box((ankle.x, ankle.y - 0.05, max(ankle.z - 0.045, 0.035)), (0.1, 0.25, 0.07), paint("#101012", 0.4))

    def ring(z, w, d, y=0.0):
        return [(w * math.cos(TAU * j / n), y + d * math.sin(TAU * j / n), z) for j in range(n)]

    lean = -0.04 if pose == "walk" else 0.0
    style = rng.randrange(4)
    body = [ring(hip - 0.04, 0.155, 0.105), ring(hip + 0.18, 0.135, 0.092, lean / 2),
            ring(hip + 0.42, 0.19, 0.115, lean), ring(hip + 0.54, 0.2, 0.095, lean), ring(hip + 0.6, 0.075, 0.065, lean)]
    if style == 0 and pose != "sit":
        body[0:1] = [ring(hip - 0.38, 0.2, 0.15), ring(hip, 0.165, 0.11)]
    elif style == 1 and pose != "sit":
        M.loft([ring(hip - 0.32, 0.22, 0.17), ring(hip + 0.08, 0.14, 0.095)], legs)
    M.loft(body, top)
    neck = Vector((0, lean, hip + 0.6))
    M.tube(neck, neck + Vector((0, 0, 0.09)), 0.045, 0.042, skin, n)
    head = neck + Vector((0, -0.005, 0.19))
    M.ball(head, (0.092, 0.105, 0.12), skin, n, 5)
    M.ball(head + Vector((0, 0.022, 0.028)), (0.104, 0.108, 0.11 if style % 2 == 0 else 0.135), hair, n, 4)
    for side in (-1, 1):
        a = -swing * side * 0.8
        sh = Vector((0.215 * side, lean, hip + 0.52))
        el = sh + Vector((0.035 * side, -math.sin(a) * 0.29, -math.cos(a) * 0.29))
        if pose == "sit":
            hand = el + Vector((-0.05 * side, -0.27, 0.0))
        else:
            hand = el + Vector((0, -math.sin(a + 0.25) * 0.27, -math.cos(a + 0.25) * 0.27))
        M.tube(sh, el, 0.058, 0.044, top, n)
        M.tube(el, hand, 0.044, 0.032, top, n)
        M.ball(hand, (0.035, 0.035, 0.05), skin, 4, 2)
        if side > 0 and style == 3 and pose != "sit":
            M.box(hand + Vector((0.02, 0, -0.14)), (0.09, 0.3, 0.24), paint(rng.choice(CLOTH), 0.5))
    M.T = base


def person(seed=0, lod=1):
    M, rng = Mesh(), random.Random(seed)
    add_person(M, rng, lod)
    return M.obj(f"person_{seed}_{lod}")


LEAVES = {"green": ["#2f5a24", "#3f7030", "#1f4420"], "pink": ["#eeb0c6", "#dc98b6", "#f8d8e2"],
          "purple": ["#a262dd", "#8447c4", "#c493f0"], "white": ["#f2efe4", "#ffffff", "#d8e4c8"]}
LEAVES["blossom"] = LEAVES["pink"]


def leaf_mats(color):
    if color in ("blossom", "pink", "purple", "white"):
        return [glow(c, 0.14) for c in LEAVES[color]]
    return [mat("leaf", c) for c in LEAVES.get(color, [color])]


def rand_dir(rng):
    z, a = rng.uniform(-1, 1), rng.uniform(0, TAU)
    s = math.sqrt(1 - z * z)
    return Vector((s * math.cos(a), s * math.sin(a), z))


def add_leaf(M, p, size, rng, material, facing=None):
    n = (rand_dir(rng) + (facing or Vector((0, 0, 0.6)))).normalized()
    a = n.orthogonal().normalized()
    a.rotate(Matrix.Rotation(rng.uniform(0, TAU), 3, n))
    b = n.cross(a)
    M.face([p + a * size, p + b * size * 0.5, p - a * size, p - b * size * 0.5], material)


def add_flower(M, p, r, rng, material, facing):
    n = (rand_dir(rng) * 0.8 + facing).normalized()
    a = n.orthogonal().normalized()
    a.rotate(Matrix.Rotation(rng.uniform(0, TAU), 3, n))
    b = n.cross(a)
    M.face([p + (a * math.cos(TAU * i / 5 + t) + b * math.sin(TAU * i / 5 + t)) * r * k
            for i in range(5) for t, k in ((-0.36, 0.9), (0.0, 1.0), (0.36, 0.9), (0.63, 0.4))], material)


def add_clump(M, c, r, count, size, rng, shades):
    c = Vector(c)
    for _ in range(count):
        d = rand_dir(rng) * rng.uniform(0.55, 1.0)
        light = 0 if d.z > -0.2 else len(shades) - 1
        m = shades[light if rng.random() < 0.7 else rng.randrange(len(shades))]
        add_leaf(M, c + Vector((d.x * r[0], d.y * r[1], d.z * r[2])), size * rng.uniform(0.7, 1.3), rng, m)


def add_tree(M, rng, lod=1, color="green", height=None):
    h = height or rng.uniform(5.5, 9.0)
    shades, wood = leaf_mats(color), mat("body", "wood")
    top = Vector((rng.uniform(-0.04, 0.04) * h, rng.uniform(-0.04, 0.04) * h, h * 0.42))
    M.tube((0, 0, 0), top, h * 0.035, h * 0.022, wood, 4 if lod else 8)
    crown = []
    for i in range(7):
        a = TAU * i / 6 + rng.uniform(-0.4, 0.4)
        rad = h * (rng.uniform(0.17, 0.3) if i < 6 else 0.0)
        c = Vector((top.x + rad * math.cos(a), top.y + rad * math.sin(a),
                    h * (rng.uniform(0.55, 0.72) if i < 6 else 0.83)))
        r = h * rng.uniform(0.14, 0.2)
        crown.append((c, (r, r, r * 0.75)))
        if lod < 2:
            M.tube(top, c, h * 0.014, h * 0.004, wood, 4)
    if lod >= 2:
        for c, r in crown:
            M.ball(c, r, shades[rng.randrange(len(shades))], 6, 3)
        return
    flowers = color in ("blossom", "pink", "purple", "white")
    for c, r in crown:
        if not flowers:
            add_clump(M, c, r, 460 if lod == 0 else 120, h * (0.022 if lod == 0 else 0.042), rng, shades)
            continue
        for _ in range(420 if lod == 0 else 130):
            d = rand_dir(rng) * rng.uniform(0.55, 1.05)
            add_flower(M, c + Vector((d.x * r[0], d.y * r[1], d.z * r[2])), h * (0.02 if lod == 0 else 0.032), rng,
                       shades[rng.randrange(len(shades))], Vector((d.x, d.y - 0.3, d.z)))


def tree(seed=0, lod=1, color="green"):
    """About 5.5 to 9 m tall. color: green, blossom, pink, purple, white or a hex colour."""
    M = Mesh()
    add_tree(M, random.Random(seed), lod, color)
    return M.obj(f"tree_{seed}_{lod}_{color}")


def add_hanging(M, rng, lod, width, drop, color="green"):
    """Greens hanging from a ledge at z = drop, along x over `width`, falling to about z = 0."""
    shades = leaf_mats(color)
    strands = max(2, int(width * (10, 5, 2)[lod]))
    for i in range(strands):
        x = -width / 2 + width * (i + rng.random()) / strands
        length = drop * rng.uniform(0.3, 1.0)
        y, steps = rng.uniform(-0.15, 0.1), max(2, int(length * (14, 6, 2)[lod]))
        for j in range(steps):
            t = j / steps
            for _ in range((2, 1, 1)[lod]):
                p = Vector((x + math.sin(t * 5 + i) * 0.08 + rng.uniform(-0.08, 0.08), y - 0.12 * t,
                            drop - length * t + rng.uniform(-0.05, 0.05)))
                add_leaf(M, p, (0.09, 0.14, 0.24)[lod] * (1 - 0.4 * t), rng, shades[rng.randrange(len(shades))],
                         Vector((0, -0.9, 0.3)))
    for i in range(max(1, int(width * (2, 1.2, 0.8)[lod]))):
        add_clump(M, (rng.uniform(-width / 2, width / 2), rng.uniform(-0.1, 0.15), drop), (0.35, 0.28, 0.24),
                  (60, 24, 8)[lod], (0.09, 0.13, 0.2)[lod], rng, shades)


def plant(seed=0, lod=1):
    """Hanging greens, 1.5 to 3 m wide; strands fall from the ledge line at the top."""
    M, rng = Mesh(), random.Random(seed)
    add_hanging(M, rng, lod, rng.uniform(1.5, 3.0), rng.uniform(1.2, 2.6))
    low = min(v[2] for v in M.v)
    M.v = [(x, y, z - low) for x, y, z in M.v]
    return M.obj(f"plant_{seed}_{lod}")


def _section(y, w, z0, z1, n=10, power=0.6):
    """A rounded cross section in the XZ plane at y."""
    cz, hz = (z0 + z1) / 2, (z1 - z0) / 2
    out = []
    for j in range(n):
        a = TAU * j / n
        c, s = math.cos(a), math.sin(a)
        out.append((w / 2 * math.copysign(abs(c) ** power, c), y, cz + hz * math.copysign(abs(s) ** power, s)))
    return out


def flyer(seed=0, lod=1):
    """Flying car or four-rotor drone taxi, 4 to 6.5 m long, nose towards -Y."""
    M, rng = Mesh(), random.Random(seed)
    L = rng.uniform(4.2, 6.5)
    paint_ = paint(rng.choice(["#2a2f38", "#c9ccd4", "#10131a", "#8a2b2b", "#c9a13a"]), 0.25, 0.7)
    n = (16, 10, 6)[lod]
    hull = [(-0.5, 0.12, 0.45, 0.6), (-0.4, 0.3, 0.3, 0.75), (-0.15, 0.4, 0.24, 0.92), (0.2, 0.4, 0.26, 0.95),
            (0.42, 0.34, 0.35, 0.88), (0.5, 0.24, 0.45, 0.78)]
    M.loft([_section(y * L, w * L, a, b, n) for y, w, a, b in hull], paint_)
    cab = [(-0.24, 0.16, 0.8, 0.9), (-0.1, 0.28, 0.82, 1.32), (0.12, 0.27, 0.85, 1.3), (0.28, 0.14, 0.85, 0.98)]
    M.loft([_section(y * L, w * L, a, b, n) for y, w, a, b in cab], paint("#0b1420", 0.05, 0.8))
    for side in (-1, 1):
        M.box((side * 0.136 * L, 0.01 * L, 1.07), (0.03, 0.2 * L, 0.2), glow(WINDOW["warm"], 0.8))
    blue = mat("neon", rng.choice(["#4fd8ff", "#8fe8ff", "#ffb45a"]))
    for x in (-0.13, 0.13):
        M.box((x * L, -0.485 * L, 0.55), (0.06 * L, 0.04 * L, 0.05), glow("#fff4e0", 14.0))
        M.box((x * L, 0.495 * L, 0.63), (0.1 * L, 0.04 * L, 0.11), glow("#ff3028", 9.0))
    for side in (-1, 1):
        M.box((side * 0.197 * L, 0.03 * L, 0.44), (0.02, 0.55 * L, 0.06), blue)
    if rng.random() < 0.5:
        for x in (-0.3, 0.3):
            for y in (-0.3, 0.3):
                c = Vector((x * L, y * L, 0.62))
                M.tube((x * L * 0.4, y * L * 0.6, 0.62), c, 0.08, 0.06, paint_, 4)
                k = (14, 10, 6)[lod]
                for j in range(k):
                    a, b = TAU * j / k, TAU * (j + 1) / k
                    M.tube(c + Vector((math.cos(a), math.sin(a), 0)) * 0.11 * L,
                           c + Vector((math.cos(b), math.sin(b), 0)) * 0.11 * L, 0.07, 0.07, paint_, 4)
                M.ball(c - Vector((0, 0, 0.06)), (0.07 * L, 0.07 * L, 0.03), blue, 6, 2)
    else:
        for side in (-1, 1):
            base = M.T.copy()
            M.T = base @ at(side * 0.27 * L, 0, 0)
            M.loft([_section(y * L, w * L, a, b, 8) for y, w, a, b in
                    ((0.0, 0.05, 0.3, 0.48), (0.15, 0.12, 0.22, 0.6), (0.5, 0.1, 0.26, 0.56))], paint_)
            M.box((0, 0.505 * L, 0.41), (0.07 * L, 0.03, 0.2), blue)
            M.T = base
            M.box((side * 0.2 * L, 0.25 * L, 0.45), (0.12 * L, 0.2 * L, 0.08), paint_)
            M.box((side * 0.16 * L, 0.42 * L, 0.98), (0.05, 0.14 * L, 0.45), paint_)
    M.ball((0, 0, 0.22), (0.16 * L, 0.4 * L, 0.07), glow("#70d8ff", 6.0), 8, 2)
    low = min(v[2] for v in M.v)
    M.v = [(x, y, z - low) for x, y, z in M.v]
    return M.obj(f"flyer_{seed}_{lod}", "street")


def boat(seed=0, lod=1):
    """Lit river boat 16 to 30 m long, bow towards -Y, z = 0 at the waterline."""
    M, rng = Mesh(), random.Random(seed)
    L = rng.uniform(16, 30)
    W = L * 0.24
    white, dark = mat("body", "white"), paint("#1a2430", 0.3, 0.3)
    warm = glow(WINDOW["warm"], 1.8)
    n = (14, 10, 6)[lod]
    hull = [(-0.5, 0.06, 0.9, 1.7), (-0.38, 0.6, 0.1, 1.55), (-0.15, 1.0, 0.0, 1.4), (0.35, 1.0, 0.0, 1.4),
            (0.48, 0.85, 0.3, 1.45)]
    M.loft([_section(y * L, w * W, a, b, n, 0.45) for y, w, a, b in hull], white)
    M.box((0, 0.1 * L, 0.25), (W * 1.02, 0.55 * L, 0.3), dark)
    decks = 1 if L < 21 else 2
    z = 1.4
    for k in range(decks):
        a, b, w = -0.25 * L + k * 0.08 * L, 0.38 * L - k * 0.04 * L, W * (0.82 - 0.14 * k)
        M.box((0, (a + b) / 2, z + 1.1), (w * 0.9, b - a - 0.3, 1.9), warm)
        M.box((0, (a + b) / 2, z + 0.25), (w, b - a, 0.5), white)
        M.box((0, (a + b) / 2, z + 2.2), (w * 1.12, b - a + 1.2, 0.22), white)
        step = 1.4 if lod == 0 else (2.8 if lod == 1 else 0)
        if step:
            y = a + 0.1
            while y <= b:
                for x in (-w / 2, w / 2):
                    M.box((x, y, z + 1.3), (0.1, 0.14, 1.7), dark)
                y += step
            for x in (-0.3, 0, 0.3):
                M.box((x * w, a + 0.1, z + 1.3), (0.12, 0.1, 1.7), dark)
        if lod == 0:
            for _ in range(10):
                base = M.T.copy()
                M.T = base @ at(rng.choice((-1, 1)) * w * 0.47, rng.uniform(a + 1, b - 1), z + 0.3,
                                rng.uniform(0, TAU))
                add_person(M, rng, 2, "stand")
                M.T = base
        z += 2.3
    M.box((0, 0, z + 0.55), (W * 0.35, L * 0.12, 1.0), white)
    M.box((0, -0.061 * L, z + 0.65), (W * 0.3, 0.05, 0.45), warm)
    M.tube((0, 0.1 * L, z), (0, 0.1 * L, z + 2.4), 0.07, 0.04, white, 4)
    M.ball((0, 0.1 * L, z + 2.5), (0.15, 0.15, 0.15), mat("neon", "#ff5040"), 6, 3)
    for x in (-W * 0.5, W * 0.5):
        M.box((x * 0.99, 0.08 * L, 1.38), (0.08, 0.66 * L, 0.09), glow("#ffc070", 2.5))
    ob = M.obj(f"boat_{seed}_{lod}", "street")
    # the wake: two arms opening behind the stern and foam between, a child so the hull keeps its size
    W_, foam = Mesh(), _material("prop_wake", "#b8d4ec", 0.3, 0.0, 0.5, 0.55)
    faint = _material("prop_wake_faint", "#98b8d4", 0.3, 0.0, 0.25, 0.3)
    for side in (-1, 1):
        a, b = 0.35, 0.5
        for k in range(5):
            y0, y1 = L * (a + k * 0.34), L * (a + (k + 1) * 0.34)
            x0, x1 = side * W * (b + k * 0.28), side * W * (b + (k + 1) * 0.28)
            t = W * (0.16 - k * 0.022)
            W_.face([(x0 - t, y0, 0.06), (x0 + t, y0, 0.06), (x1 + t * 0.8, y1, 0.06), (x1 - t * 0.8, y1, 0.06)],
                    foam if k < 2 else faint)
    W_.face([(-W * 0.3, L * 0.45, 0.05), (W * 0.3, L * 0.45, 0.05), (W * 0.12, L * 1.3, 0.05),
             (-W * 0.12, L * 1.3, 0.05)], faint)
    wake = W_.obj(f"wake_{seed}_{lod}", "street")
    wake.parent = ob
    return ob


def airship(seed=0, lod=1):
    """Passenger airship 40 to 75 m long, nose towards -Y."""
    M, rng = Mesh(), random.Random(seed)
    L = rng.uniform(40, 75)
    R = L * rng.uniform(0.11, 0.14)
    hull_colour = rng.choice(["#b9bfca", "#8f9bb0", "#c7bba4"])
    skin = _material(f"prop_hull_{hull_colour}", hull_colour, 0.3, 0.5, 0.16)
    n, k = (32, 20, 10)[lod], (24, 14, 8)[lod]
    zc = R + L * 0.055

    def radius(t):
        return R * max(math.sin(math.pi * min(max(t, 0.015), 0.985)), 0) ** 0.62 * (1.08 - 0.3 * t)

    def ring(t, grow=1.0):
        r = radius(t) * grow
        return [(r * math.cos(TAU * j / n), (t - 0.5) * L, zc + r * math.sin(TAU * j / n)) for j in range(n)]

    M.loft([ring(i / k) for i in range(k + 1)], skin)
    for t in (0.22, 0.78):
        M.loft([ring(t - 0.008, 1.012), ring(t + 0.008, 1.012)], mat("neon", "#59d8ff"), False)
    for side in (-1, 1):
        for i in range(12 if lod < 2 else 4):
            t = 0.32 + 0.36 * i / (11 if lod < 2 else 3)
            M.box((side * radius(t) * 0.97, (t - 0.5) * L, zc - R * 0.2), (0.5, L * 0.018, R * 0.09),
                  glow(WINDOW["warm"], 1.6))
    for a in (0, math.pi / 2, math.pi, -math.pi / 2):
        base = M.T.copy()
        M.T = base @ Matrix.Translation((0, 0, zc)) @ Matrix.Rotation(a, 4, "Y")
        pts = [(R * 0.3, 0.3 * L), (R * 1.15, 0.43 * L), (R * 1.15, 0.5 * L), (R * 0.15, 0.47 * L)]
        M.loft([[(x, y, -0.2) for x, y in pts], [(x, y, 0.2) for x, y in pts]], skin)
        M.box((R * 1.16, 0.465 * L, 0), (0.3, 0.06 * L, 0.3), mat("neon", "#ff4038"))
        M.T = base
    gz = zc - R
    M.loft([_section(y * L, w * L, gz - 0.045 * L, gz + 0.015 * L, (12, 10, 6)[lod]) for y, w in
            ((-0.22, 0.02), (-0.17, 0.07), (0.1, 0.07), (0.16, 0.03))], skin)
    for side in (-1, 1):
        step = L * (0.012, 0.025, 0.07)[lod]
        y = -0.16 * L
        while y < 0.1 * L:
            M.box((side * 0.035 * L, y, gz - 0.012 * L), (0.15, step * 0.7, 0.016 * L), glow(WINDOW["warm"], 2.0))
            y += step
    M.box((0, -0.03 * L, gz - 0.047 * L), (0.5, 0.3 * L, 0.2), mat("neon", "#ffc070"))
    low = min(v[2] for v in M.v)
    M.v = [(x, y, z - low) for x, y, z in M.v]
    return M.obj(f"airship_{seed}_{lod}", "accent")


# ------------------------------------------------------------- parks: small shared meshes, instanced by ground

CROWNS = {"green": ("#3f7234", "#c4ac3c"), "deep": ("#2a5a44", "#94a044"), "lime": ("#5c8030", "#eeb844"),
          "pink": ("#b892a0", "#f0c8cc"), "purple": ("#76609c", "#c0a4e0"), "white": ("#aab4a0", "#f4ecd8")}


def park_tree(kind="green", seed=0, shape="round"):
    """About 8 m, a few hundred faces: dim crown above, leaves lit warm from the lamps underneath."""
    M, rng = Mesh(), random.Random(f"{kind}:{seed}:{shape}")
    top, under = CROWNS[kind]
    bloom = kind in ("pink", "purple", "white")
    dim = _material(f"prop_crown_{kind}", top, 0.7, 0.0, 0.08 if bloom else 0.14)
    lit = glow(under, 0.55 if bloom else 1.35)
    wood = mat("body", "wood")
    M.tube((0, 0, 0), (0, 0, 3.4), 0.28, 0.16, wood, 4)
    if shape == "tall":
        blobs = [((0, 0, 3.6), 2.0), ((0.3, 0, 5.4), 1.8), ((-0.2, 0.2, 7.0), 1.4), ((0, 0, 8.3), 0.8)]
    elif shape == "wide":
        blobs = [((2.4, 0.4, 4.6), 1.9), ((-2.3, -0.6, 4.9), 2.0), ((0.2, 2.1, 5.0), 1.8), ((0, -2.0, 4.4), 1.7),
                 ((0, 0, 6.0), 2.1)]
    else:
        blobs = [((1.6, 0.2, 4.6), 1.9), ((-1.5, -0.5, 4.8), 1.9), ((0, 1.4, 5.2), 1.8), ((0, -0.3, 6.4), 2.0)]
    for c, r in blobs:
        c = Vector(c)
        M.ball(c, (r * 0.62, r * 0.62, r * 0.5), dim, 6, 3)
        for _ in range(int(16 * r)):
            d = rand_dir(rng)
            p = c + Vector((d.x * r, d.y * r, d.z * r * 0.75)) * rng.uniform(0.75, 1.1)
            add_leaf(M, p, 0.5 * rng.uniform(0.7, 1.3), rng, lit if d.z < -0.05 or rng.random() < 0.08 else dim, d)
    return M.obj(f"parktree_{kind}_{shape}", "street").data


def _roof(M, z, w, d, rise, tile, eave):
    """Hipped tiled roof with upturned corners and a warm line under the eaves."""
    def ring(w_, d_, z_, lift=0.0):
        pts = []
        for x, y in ((-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)):
            pts.append((x * w_ / 2, y * d_ / 2, z_ + (lift if x and y else 0.0)))
        return pts

    M.loft([ring(w + 2.0, d + 2.0, z, 0.55), ring(w * 0.72, d * 0.66, z + rise * 0.42),
            ring(w * 0.5, 0.3, z + rise)], tile, False)
    M.loft([ring(w + 1.7, d + 1.7, z - 0.02, 0.5), ring(w + 1.7, d + 1.7, z + 0.14, 0.5)], eave, False)
    M.box((0, 0, z + rise + 0.12), (w * 0.56, 0.35, 0.3), tile)


def house(seed=0):
    """A small tiled-roof house with lit windows, 7 to 11 m long."""
    M, rng = Mesh(), random.Random(seed)
    w, d, h = rng.uniform(7, 11), rng.uniform(5, 7), rng.uniform(3.0, 3.6)
    wall = paint(("#5a3428", "#6b5a48", "#4a3a34")[seed % 3], 0.8)
    tile = _material(f"prop_tile_{seed % 2}", ("#2e4a52", "#4a3a3a")[seed % 2], 0.35, 0.1, 0.06)
    warm, eave, frame = glow("#ffb45c", 6.0), glow("#ffa850", 3.0), paint("#20140e", 0.6)
    storeys = 1 + (seed % 3 == 2)
    z = 0.0
    for k in range(storeys):
        M.box((0, 0, z + h / 2), (w, d, h), wall, skip=("-z",))
        for side in (-1, 1):
            x = -w / 2 + 1.0
            while x < w / 2 - 0.8:
                M.box((x, side * (d / 2 + 0.03), z + h * 0.45), (0.95, 0.06, h * 0.55), warm)
                M.box((x, side * (d / 2 + 0.08), z + h * 0.45), (0.07, 0.04, h * 0.55), frame)
                x += 1.7
            M.box((side * (w / 2 + 0.03), 0, z + h * 0.45), (0.06, d * 0.4, h * 0.5), warm)
        _roof(M, z + h, w, d, 2.2 if k == storeys - 1 else 1.2, tile, eave)
        z += h + 0.7
        w, d = w * 0.72, d * 0.72
    return M.obj(f"house_{seed}", "street").data


def pavilion(seed=0):
    """Open two-roofed pavilion on a stone plinth, lit from inside."""
    M = Mesh()
    stone, red = paint("#8a8070", 0.5), paint("#7a2420", 0.5)
    tile = _material("prop_tile_0", "#2e4a52", 0.35, 0.1, 0.06)
    M.box((0, 0, 0.4), (9, 9, 0.8), stone, skip=("-z",))
    for x in (-3.2, 0, 3.2):
        for y in (-3.2, 3.2):
            M.tube((x, y, 0.8), (x, y, 4.4), 0.22, 0.2, red, 5)
    M.box((0, 0, 2.2), (3.4, 3.4, 2.4), glow("#ffc068", 4.5))
    _roof(M, 4.4, 7.4, 7.4, 1.8, tile, glow("#ffb050", 4.5))
    M.box((0, 0, 6.0), (3.6, 3.6, 1.6), glow("#ffb45c", 4.0), skip=("-z",))
    _roof(M, 6.8, 4.2, 4.2, 2.4, tile, glow("#ffb050", 4.5))
    return M.obj(f"pavilion_{seed}", "street").data


def scatter(mesh, places, name="park"):
    """Many instances of one mesh at (xyz, yaw, scale), as two objects: a sheet with a small square for
    each place and the mesh object as its child (face instancing), so building stays fast."""
    verts, faces = [], []
    for (x, y, z), yaw, scale in places:
        c, s = math.cos(yaw) * scale / 2, math.sin(yaw) * scale / 2
        faces.append(tuple(range(len(verts), len(verts) + 4)))
        verts += [(x - c + s, y - s - c, z), (x + c + s, y + s - c, z), (x + c - s, y + s + c, z),
                  (x - c - s, y - s + c, z)]
    sheet = bpy.data.meshes.new(name)
    sheet.from_pydata(verts, [], faces)
    holder = bpy.data.objects.new(name, sheet)
    holder.instance_type, holder.use_instance_faces_scale = "FACES", True
    holder.show_instancer_for_render = holder.show_instancer_for_viewport = False
    ob = bpy.data.objects.new(mesh.name, mesh)
    ob.parent, ob.lightgroup = holder, "street"
    return holder, ob


# ------------------------------------------------------------- greens on landmarks and decks

def drape(scene, amount, seed=0):
    """Hang greens from the front rims of landmarks and decks and set bushes on their flat tops.
    Called after the scene is built; `amount` is life.plants, nothing below 0.3."""
    if amount < 0.3 or not scene.camera:
        return
    rng = random.Random(seed)
    eye = scene.camera.location
    bpy.context.view_layer.update()
    rims, tops = [], []
    for root in [o for o in scene.objects if str(o.get("city_role", "")).startswith(("landmark", "link"))]:
        deck = str(root["city_role"]).startswith("link")
        for ob in [root, *root.children_recursive]:
            if ob.type != "MESH":
                continue
            M = ob.matrix_world
            turn = M.to_3x3().inverted_safe().transposed()
            verts = [M @ v.co for v in ob.data.vertices]
            for f in ob.data.polygons:
                pts = [verts[i] for i in f.vertices]
                n = (turn @ f.normal).normalized()
                lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
                hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
                size = hi - lo
                wide = math.hypot(size.x, size.y)
                c = (lo + hi) / 2
                far = (c - eye).length
                if not 60 < far < 1200 or c.z < 6:
                    continue
                if abs(n.z) < 0.35 and n.dot(eye - c) > 0 and 0.15 < size.z < 4.5 and wide > 2.5:
                    rims.append((min(wide, 40.0) * (0.4 if deck else 1.0), lo, hi, n))
                elif n.z > 0.9 and size.x > 6 and size.y > 6 and not deck:
                    tops.append((size.x * size.y, lo, hi, n))
    root = bpy.data.objects.new("city_greens", None)
    scene.collection.objects.link(root)
    greens = []
    for k in range(4):
        M, r = Mesh(), random.Random(100 + k)
        add_hanging(M, r, 1, 3.0, 2.6 + k * 0.5, "green")
        low = 2.6 + k * 0.5
        M.v = [(x, y, z - low) for x, y, z in M.v]
        warm = glow("#a8c840", 0.75)
        M.mats = [m if i else warm for i, m in enumerate(M.mats)]
        greens.append(M.obj(f"drape_{k}", "street").data)
    bushes = [park_tree(kind, 3, "wide") for kind in ("green", "lime", "deep", "pink")]

    places = {}

    def put(mesh, xyz, yaw, scale):
        places.setdefault(mesh, []).append((xyz, yaw, scale))

    budget = int(800 * amount)
    if rims:
        for w, lo, hi, n in rng.choices(rims, [r[0] for r in rims], k=budget):
            # along the face: across its normal
            side = Vector((-n.y, n.x, 0)).normalized()
            half = (abs(side.x) * (hi.x - lo.x) + abs(side.y) * (hi.y - lo.y)) / 2
            c = (lo + hi) / 2 + side * rng.uniform(-half, half) + n * 0.3
            scale = min(3.0, max(0.8, (c - eye).length / 130))
            put(greens[rng.randrange(4)], (c.x, c.y, hi.z + 0.1), math.atan2(n.x, -n.y), scale)
    if tops:
        for area, lo, hi, n in rng.choices(tops, [t[0] for t in tops], k=budget // 3):
            p = (rng.uniform(lo.x + 1, hi.x - 1), rng.uniform(lo.y + 1, hi.y - 1), hi.z)
            put(bushes[rng.choice((0, 0, 1, 2, 2, 3))], p, rng.uniform(0, TAU), rng.uniform(0.45, 1.0))
    for mesh, where in places.items():
        holder, ob = scatter(mesh, where, "greens")
        holder.parent = root
        for o in (holder, ob):
            o["city_role"] = "greens"
            scene.collection.objects.link(o)

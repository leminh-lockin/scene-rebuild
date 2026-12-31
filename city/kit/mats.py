"""All materials of the kit, cached by their arguments (the material name is the key).

Every emitting material has exactly one Emission node, named EMIT, with strength 1.0 at reference.
"""
from __future__ import annotations

import bpy

EMIT = "EMIT"
FLOOR = 3.6
BAY = {"dark": 2.3, "glass": 1.9, "concrete": 2.6, "white": 2.4, "wood": 2.2, "green": 2.5}
WINDOW = {"warm": (1.0, 0.56, 0.23), "cool": (0.50, 0.72, 1.0), "white": (1.0, 0.90, 0.76),
          "teal": (0.20, 0.92, 0.80), "pink": (1.0, 0.30, 0.58), "mixed": (1.0, 0.68, 0.40)}
# base colour, roughness, metallic, window width, window bottom, window top (fractions of a cell)
BODY = {"dark": ((0.022, 0.026, 0.034), 0.38, 0.5, 0.64, 0.24, 0.86),
        "glass": ((0.040, 0.062, 0.090), 0.20, 0.8, 0.78, 0.20, 0.88),
        "concrete": ((0.14, 0.135, 0.13), 0.80, 0.0, 0.54, 0.28, 0.82),
        "white": ((0.45, 0.46, 0.50), 0.45, 0.1, 0.68, 0.30, 0.84),
        "wood": ((0.13, 0.058, 0.024), 0.55, 0.0, 0.66, 0.24, 0.84),
        "green": ((0.10, 0.11, 0.09), 0.70, 0.0, 0.68, 0.30, 0.90)}


class _S:
    """A float socket with arithmetic."""

    def __init__(self, tree, out):
        self.t, self.o = tree, out

    def _op(self, op, *others):
        n = self.t.nodes.new("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((self, *others)):
            if isinstance(v, _S):
                self.t.links.new(v.o, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        return _S(self.t, n.outputs[0])

    def __add__(self, b): return self._op("ADD", b)
    def __radd__(self, b): return self._op("ADD", b)
    def __sub__(self, b): return self._op("SUBTRACT", b)
    def __rsub__(self, b): return (self * -1.0) + b
    def __mul__(self, b): return self._op("MULTIPLY", b)
    def __rmul__(self, b): return self._op("MULTIPLY", b)
    def __truediv__(self, b): return self._op("DIVIDE", b)
    def __lt__(self, b): return self._op("LESS_THAN", b)
    def __gt__(self, b): return self._op("GREATER_THAN", b)
    def floor(self): return self._op("FLOOR")
    def frac(self): return self._op("FRACT")
    def abs(self): return self._op("ABSOLUTE")
    def min(self, b): return self._op("MINIMUM", b)
    def max(self, b): return self._op("MAXIMUM", b)

    def step(self, a, b):
        """0 below a, 1 above b, smooth between."""
        n = self.t.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        self.t.links.new(self.o, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = a, b
        return _S(self.t, n.outputs[0])


class _Tree:
    def __init__(self, mat):
        self.t = mat.node_tree
        self.t.nodes.clear()

    def node(self, kind, **inputs):
        n = self.t.nodes.new(kind)
        for k, v in inputs.items():
            self.put(n.inputs[k.replace("_", " ")], v)
        return n

    def put(self, socket, v):
        if isinstance(v, _S):
            self.t.links.new(v.o, socket)
        elif isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, socket)
        elif isinstance(v, (tuple, list)) and socket.type == "RGBA":
            socket.default_value = (*v[:3], 1.0)
        else:
            socket.default_value = v

    def out(self, node, i=0):
        return _S(self.t, node.outputs[i])

    def xyz(self, vector):
        n = self.node("ShaderNodeSeparateXYZ")
        self.put(n.inputs[0], vector)
        return self.out(n, 0), self.out(n, 1), self.out(n, 2)

    def vec(self, x, y=0.0, z=0.0):
        n = self.node("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def rand(self, x, y, seed):
        """Three independent uniform numbers per integer cell."""
        n = self.t.nodes.new("ShaderNodeTexWhiteNoise")
        n.noise_dimensions = "3D"
        self.put(n.inputs["Vector"], self.vec(x, y, seed))
        r, g, b = self.xyz(n.outputs["Color"])
        return r, g, b

    def noise(self, vector, scale, detail=2.0):
        n = self.node("ShaderNodeTexNoise", Scale=scale, Detail=detail)
        self.put(n.inputs["Vector"], vector)
        return self.out(n, 0)

    def mix(self, fac, a, b):
        """Colour mix; a and b are RGB tuples or colour sockets."""
        n = self.t.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        self.put(n.inputs[0], fac)
        self.put(n.inputs[6], a)
        self.put(n.inputs[7], b)
        return n.outputs[2]

    def scale(self, colour, f):
        n = self.node("ShaderNodeVectorMath")
        n.operation = "SCALE"
        self.put(n.inputs[0], colour)
        self.put(n.inputs["Scale"], f)
        return n.outputs[0]

    def finish(self, base, rough=0.5, metal=0.0, emit=None, normal=None, spec=0.5):
        bsdf = self.node("ShaderNodeBsdfPrincipled", Base_Color=base, Roughness=rough,
                         Metallic=metal)
        bsdf.inputs["Specular IOR Level"].default_value = spec
        if normal is not None:
            self.put(bsdf.inputs["Normal"], normal)
        shader = bsdf.outputs[0]
        if emit is not None:
            e = self.node("ShaderNodeEmission", Strength=1.0, Color=emit)
            e.name = e.label = EMIT
            add = self.node("ShaderNodeAddShader")
            self.put(add.inputs[0], shader)
            self.put(add.inputs[1], e.outputs[0])
            shader = add.outputs[0]
        out = self.node("ShaderNodeOutputMaterial")
        self.put(out.inputs[0], shader)


def _cached(name, build):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        build(_Tree(m))
        # Surfaces that only glow weakly need no light sampling of their own.
        m.cycles.emission_sampling = "NONE" if name.startswith(("facade", "ground")) else "AUTO"
    return m


def _linear(hex_colour):
    h = hex_colour.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def facade(body="dark", window="warm", lit=0.5):
    """Window grid on a UV in metres (u along the wall, v up from the ground)."""
    lit = round(min(max(float(lit), 0.0), 1.0), 3)
    base, rough, metal, ww, wb, wt = BODY[body]
    bay = BAY[body]

    name = f"facade|{body}|{window}|{lit}"
    # a new tree of this size takes Blender 0.4 s: copy a sibling and change its share of lit windows
    twin = next((m for m in bpy.data.materials if m.name.startswith(f"facade|{body}|{window}|")), None)
    if twin and name not in bpy.data.materials:
        copy = twin.copy()
        copy.name = name
        copy.node_tree.nodes["LIT"].outputs[0].default_value = lit

    def build(g):
        value = g.node("ShaderNodeValue")
        value.name = value.label = "LIT"
        value.outputs[0].default_value = lit
        share_lit = g.out(value)
        u, v, _ = g.xyz(g.node("ShaderNodeUVMap").outputs[0])
        # the mesh may be scaled: keep windows and floors in metres of the world
        size = g.node("ShaderNodeAttribute")
        size.attribute_type, size.attribute_name = "OBJECT", "scale"
        sx, sy, sz = g.xyz(size.outputs["Vector"])
        local = g.node("ShaderNodeVectorTransform")
        local.vector_type, local.convert_from, local.convert_to = "NORMAL", "WORLD", "OBJECT"
        g.put(local.inputs[0], g.node("ShaderNodeNewGeometry").outputs["True Normal"])
        nx, ny, _ = g.xyz(local.outputs[0])
        across = ny.abs() > nx.abs()
        u, v = u * (sy + (sx - sy) * across), v * sz
        house = g.out(g.node("ShaderNodeObjectInfo"), 5) * 917.0
        dist = g.out(g.node("ShaderNodeCameraData"), 2)
        cu, cv = u / bay, v / FLOOR
        iu, iv = cu.floor(), cv.floor()
        fu, fv = cu.frac(), cv.frac()

        # rooms are 1 to 4 windows wide, chosen per floor
        f1, f2, f3 = g.rand(iv, 3.0, house)
        span = 1.0 + (f1 * f1 * 3.6).floor()
        room = ((iu + (f2 * 7.0).floor()) / span).floor()
        r1, r2, r3 = g.rand(room, iv, house + 11.0)
        w1, w2, w3 = g.rand(iu, iv, house + 23.0)
        b1, b2, b3 = g.rand(1.0, 5.0, house)

        # share of lit windows: per building x per floor, some floors fully on or off
        share = (share_lit * (0.6 + b1 * 0.8)) * (0.35 + f3 * 1.3)
        full = (f2 > 1.0 - share_lit * 0.09)
        dead = (f2 < (1.0 - share_lit) * 0.18)
        # most of a facade is dark; light comes in groups of rooms and floors
        k1, _, _ = g.rand(((iu + (iv / 3.0).floor() * 2.0) / 5.0).floor(), (iv / 3.0).floor(),
                          house + 57.0)
        cluster = 0.08 + (k1 > 0.52) * 0.82 + (k1 > 0.83) * 1.2
        low = 1.0 - v.step(25.0, 90.0)
        on = ((r1 < share * (cluster + low * 0.35)).max(full)) * (1.0 - dead)

        # relief drawn in the wall: blind fin columns, dark service storeys
        step = 3.0 + (b2 * 4.0).floor()
        fin = (((iu + (b3 * 9.0).floor()) / step).frac() * step < 0.5) * (b1 > 0.3)
        service = ((iv + (b1 * 11.0).floor()) / 11.0).frac() < 0.085
        side = (fu - 0.5).abs() < ww * 0.5
        glassy = side * (fv > wb) * (fv < wt) * (1.0 - fin) * (1.0 - service)

        # inside one window
        h = (fv - wb) / (wt - wb)
        level = 0.10 + r2 * r2 * 1.5 + (r3 > 0.93) * 1.4
        zone = g.noise(g.vec(u * 0.012, v * 0.035, house), 1.0, 1.0).step(0.36, 0.66)
        level = level * (0.75 + w1 * 0.5) * (0.35 + zone * 0.95) * (0.55 + f3 * 0.7)
        ceiling = 0.55 + h.step(0.0, 1.0) * 0.5 + (h > 0.80) * 0.75
        desk = 1.0 - (h < 0.18 + w2 * 0.22) * (w3 > 0.45) * 0.55
        drawn = (w2 < 0.30) * (((fu - 0.5) * ((w3 > 0.5) - 0.5) * 2.0) > (w1 * 0.3 - 0.15))
        inner = ceiling * desk * (1.0 - drawn * 0.6)
        mullion = 1.0 - (((fu - 0.5).abs() < 0.022) * (w1 > 0.15)).max(
            ((fu * 4.0).frac() < 0.06) * (w3 > 0.6)) * 0.85

        warm = WINDOW[window]
        if window == "mixed":
            tone = g.mix(b2 > 0.42, WINDOW["warm"], WINDOW["white"])
            tone = g.mix(f1 > 0.82, tone, WINDOW["cool"])
            tone = g.mix(r3 < 0.035, tone, WINDOW["teal"])
            tone = g.mix((r3 > 0.04) * (r3 < 0.06), tone, WINDOW["pink"])
        else:
            tone = g.mix(f1 > 0.86, warm, WINDOW["white"] if window != "white" else WINDOW["cool"])
            tone = g.mix((b3 - 0.5) * 0.5 + 0.12, tone, WINDOW["white"])
        tone = g.mix(r2.step(0.2, 0.9) * (w2 > 0.45) * 0.7, tone, (1.0, 0.42, 0.13))
        tone = g.mix(drawn * 0.7, tone, (0.9, 0.42, 0.22))

        near = g.scale(tone, on * level * inner * mullion * glassy * 1.9)
        # middle distance: whole windows without their insides
        cell = g.scale(tone, on * level * glassy * 1.7)
        # far: groups of windows and floors, still uneven from building to building
        q1, q2, _ = g.rand((cu / 2.0).floor(), iv, house + 41.0)
        area = ww * (wt - wb)
        flat = g.scale(tone, (q1 < share_lit * (0.25 + b1 * 0.6)) * (0.3 + q2 * 1.6) * area * 1.7)
        emit = g.mix(dist.step(450.0, 1000.0), near, cell)
        emit = g.mix(dist.step(1900.0, 4200.0), emit, flat)

        # thin lit slab edge on some floors and a soft glow of the street at the bottom
        band = (fv < 0.045) * (f1 > 0.90) * (b2 > 0.45)
        emit = g.mix(band * (1.0 - dist.step(700.0, 1500.0) * 0.6), emit,
                     g.scale(warm, 0.9))

        # small crisp glints: single panes, white and warm, mostly in the lower city
        p1, p2, p3 = g.rand((cu * 2.0).floor(), iv, house + 71.0)
        pane = (((cu * 2.0).frac() - 0.5).abs() < 0.3) * (fv > wb + 0.08) * (fv < wt - 0.08)
        glint = (p1 < 0.025 + low * 0.075) * pane * (1.0 - service) * (1.0 - dist.step(1300.0, 2800.0))
        emit = g.mix(glint, emit, g.scale(g.mix(p2 > 0.5, (1.0, 0.62, 0.30), (0.95, 0.97, 1.0)), 1.6 + p3 * p3 * 3.5))
        # three floors of shops above the street
        t1, t2, t3 = g.rand((u / 4.5).floor(), iv, house + 83.0)
        shop = (v < FLOOR * 3.0) * (((u / 4.5).frac() - 0.5).abs() < 0.44) * (fv > 0.16) * (fv < 0.80)
        sill = ((u / 0.9).frac() > 0.08) * (0.55 + (fv > 0.6) * 0.6)
        front = g.mix(t2 > 0.5, (1.0, 0.66, 0.34), (0.92, 0.95, 1.0))
        front = g.mix(t2 > 0.93, front, (0.35, 0.85, 1.0))
        emit = g.mix(shop, emit, g.scale(front, (t1 > 0.12) * (0.7 + t3 * 1.8) * sill))

        wall = g.node("ShaderNodeVectorMath")
        wall.operation = "SCALE"
        dirt = g.noise(g.vec(u, v * 0.25, house), 0.11, 4.0)
        streak = g.noise(g.vec(u * 6.0, v * 0.15, house), 0.25)
        panel = 1.0 - ((u / (bay * 0.5)).frac() < 0.02).max((v / 1.2).frac() < 0.025) * 0.35
        keep = 1.0 - dist.step(250.0, 600.0)
        shade = 0.62 + dirt * 0.55 + streak * 0.22
        g.put(wall.inputs[0], base)
        g.put(wall.inputs["Scale"], shade * (1.0 - (1.0 - panel) * keep) * (0.75 + b3 * 0.5))
        wall = wall.outputs[0]
        if body == "green":
            leaves = g.noise(g.vec(u, v, house), 1.7, 3.0)
            planted = (fv < wb) * leaves.step(0.42, 0.55)
            wall = g.mix(planted, wall, g.scale((0.03, 0.14, 0.025), 0.4 + leaves * 1.4))
            emit = g.mix(planted * (leaves > 0.62) * (f3 > 0.45), emit, (0.10, 0.16, 0.035))

        # ledges and fins catch the light; air units hang under some windows
        relief = 1.0 - dist.step(900.0, 2200.0)
        ledge = (fv > 0.93) * relief
        unit = (fv < wb * 0.85) * (fv > 0.05) * ((fu - 0.7).abs() < 0.13) * (w2 < 0.16) * relief
        wall = g.mix(ledge.max(fin * ((fu - 0.5).abs() < 0.14) * relief), wall,
                     g.scale(wall, 2.6))
        wall = g.mix(unit, wall, (0.16, 0.17, 0.19))
        wall = g.mix(service * relief, wall, g.scale(wall, 0.45))
        dark = g.scale((0.045, 0.072, 0.115), 0.45 + w1 * 0.9 + b2 * 0.5)
        dark = g.mix(on * glassy, dark, (0.02, 0.016, 0.012))
        base_colour = g.mix(glassy, wall, dark)
        # dark panes mirror the sky and the city
        roughness = rough - glassy * (rough - 0.06)
        metallic = metal + glassy * (0.85 - metal)
        # panes are never perfectly flat, so their reflections differ
        coords = g.node("ShaderNodeNewGeometry")
        tilt = g.node("ShaderNodeVectorMath")
        tilt.operation = "ADD"
        g.put(tilt.inputs[0], coords.outputs["Normal"])
        g.put(tilt.inputs[1], g.scale(g.vec(w1 - 0.5, w2 - 0.5, w3 - 0.5),
                                      glassy * 0.14 * keep))
        norm = g.node("ShaderNodeVectorMath")
        norm.operation = "NORMALIZE"
        g.put(norm.inputs[0], tilt.outputs[0])
        # the glow of the street climbs the lowest storeys
        rise = (v * -0.045)._op("EXPONENT")
        uplight = g.node("ShaderNodeVectorMath")
        uplight.operation = "MULTIPLY_ADD"
        g.put(uplight.inputs[0], wall)
        g.put(uplight.inputs[1], (2.2, 1.1, 0.55))
        g.put(uplight.inputs[2], (0.035, 0.022, 0.012))
        total = g.node("ShaderNodeVectorMath")
        total.operation = "ADD"
        g.put(total.inputs[0], emit)
        g.put(total.inputs[1], g.scale(uplight.outputs[0], rise * (1.0 - glassy * 0.6)))
        g.finish(base_colour, roughness, metallic, total.outputs[0], norm.outputs[0])

    return _cached(name, build)


def body(body="dark"):
    """The plain material of a body kind: ledges, fins, roofs."""
    base, rough, metal = BODY[body][:3]
    if body == "green":
        base = (0.035, 0.085, 0.030)

    def build(g):
        pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
        dirt = g.noise(pos, 0.18, 5.0)
        g.finish(g.scale(base, 0.55 + dirt * 0.95), rough, metal)

    return _cached(f"body|{body}", build)


def neon(hex="#ff2a6d"):
    colour = _linear(hex)

    def build(g):
        g.finish(tuple(c * 0.15 for c in colour), 0.4, 0.0, tuple(c * 4.0 for c in colour))

    return _cached(f"neon|{hex.lower().lstrip('#')}", build)


def lamp(window="warm", level=1.0):
    """A glowing strip or lantern; level dims it (soffits, floodlit structure)."""
    colour = WINDOW[window]
    level = round(float(level), 3)

    def build(g):
        g.finish(tuple(c * 0.3 for c in colour), 0.5, 0.0, tuple(c * 3.0 * level for c in colour))

    return _cached(f"lamp|{window}|{level}", build)


def glass():
    """Dark clear glass for railings, crowns and canopies."""

    def build(g):
        g.finish((0.10, 0.17, 0.23), 0.04, 0.9)

    return _cached("glass", build)


def _ripples(g, pos, strength, scales):
    height = None
    for scale, amp in scales:
        n = g.noise(pos, scale, 1.0) * amp
        height = n if height is None else height + n
    bump = g.node("ShaderNodeBump", Strength=strength, Distance=1.0, Height=height)
    return bump.outputs[0]


def water():
    def build(g):
        pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
        x, y, _ = g.xyz(pos)
        stretched = g.vec(x * 0.55, y)
        normal = _ripples(g, stretched, 0.5, ((0.9, 0.12), (0.23, 0.45), (0.05, 1.2)))
        bsdf_colour = (0.004, 0.012, 0.022)
        g.finish(bsdf_colour, 0.05, 0.0, None, normal, spec=1.0)

    return _cached("water", build)


def ground(kind="street"):
    """Wet ground in world metres. Streets 9 m wide run at x = k * 56 and y = j * 54 (the canyons of
    city/layout.py), full of warm white light, cars and shop fronts. street, park, water, mixed."""
    if kind == "water":
        return water()

    def build(g):
        pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
        x, y, _ = g.xyz(pos)
        dist = g.out(g.node("ShaderNodeCameraData"), 2)
        grain = g.noise(pos, 0.9, 4.0)
        puddle = g.noise(pos, 0.045, 3.0).step(0.46, 0.60)
        emit = (0.0, 0.0, 0.0)
        ax, ay = ((x / 56.0 + 0.5).frac() - 0.5).abs() * 56.0, ((y / 54.0 + 0.5).frac() - 0.5).abs() * 54.0
        for across, along, seed in ((ax, y, 3.0), (ay, x, 8.0)):
            road = across < 4.5
            # light smeared along the traffic
            streak = g.noise(g.vec(across * 1.6, along * 0.05, seed), 1.0, 2.0).step(0.40, 0.72)
            lane = ((across - 3.9).abs() < 0.18).max(across < 0.12)
            c1, c2, _ = g.rand((along / 6.5).floor(), (across / 2.0).floor(), seed)
            car = (c1 < 0.34) * road * (((along / 6.5).frac() - 0.5).abs() < 0.30) * (
                ((across / 2.0).frac() - 0.5).abs() < 0.24)
            s1, s2, _ = g.rand((along / 4.0).floor(), 1.0, seed + 5.0)
            shop = (across > 4.5) * (across < 7.5) * (s1 > 0.35)
            emit = g.mix(road * (0.3 + streak * 0.7), emit, (2.6, 2.2, 1.7))
            emit = g.mix(lane * 0.8, emit, (4.5, 3.7, 2.6))
            emit = g.mix(shop, emit, g.mix(s2 > 0.7, (1.3, 0.85, 0.45), g.mix(s2 > 0.9, (1.5, 1.4, 1.2),
                                                                               (0.5, 0.9, 1.3))))
            emit = g.mix(car, emit, g.mix(c2 > 0.45, (6.0, 5.4, 4.4), (4.0, 0.35, 0.12)))
        near_only = 1.0 - dist.step(1200.0, 2600.0)
        emit = g.mix(near_only, (0.28, 0.22, 0.16), emit)
        dry = (0.018, 0.020, 0.025)
        if kind in ("park", "mixed"):
            green = g.noise(pos, 0.03, 3.0).step(0.48, 0.54) if kind == "mixed" else 1.0
            dry = g.mix(green, dry, g.scale((0.016, 0.050, 0.018), 0.4 + grain * 1.3))
            path = (g.noise(pos, 0.02, 1.0) - 0.5).abs() < 0.008
            emit = g.mix(green, emit, g.mix(path, (0.0, 0.0, 0.0), (0.8, 0.55, 0.25)))
            puddle = puddle * (1.0 - green)
        colour = g.scale(dry, 0.5 + grain)
        normal = _ripples(g, pos, 0.25, ((2.5, 0.03),))
        g.finish(colour, 0.55 - puddle * 0.50, 0.0, emit, normal)

    return _cached(f"ground|{kind}", build)


def leaf(color="#2f6b2a"):
    colour = _linear(color)

    def build(g):
        pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
        n = g.noise(pos, 1.3, 3.0)
        tone = g.scale(colour, 0.15 + n * 1.5)
        # a little of its own light, so planted terraces do not turn black at night
        g.finish(tone, 0.6, 0.0, g.scale(tone, n.step(0.45, 0.75) * 0.22))

    return _cached(f"leaf|{color.lower().lstrip('#')}", build)


def skin():
    def build(g):
        g.finish((0.45, 0.24, 0.15), 0.55)

    return _cached("skin", build)

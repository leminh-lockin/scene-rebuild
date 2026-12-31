"""The barbershop in metres, in the supplied camera's world coordinates.

Right wall x=3.06, tiled left wall x=-1.29, window wall y=9.96, floor z=0.
The camera stands near (0, 0, 1.66) and looks toward +y.
"""
from math import atan2, cos, pi, radians, sin, tau
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector
from production.kit import (
    attach, ball, box, cyl, glass, lathe, light, linear, material, mesh,
    partition_shell, pbr, ring, root, tube,
)

LEFT, RIGHT, BACK, REAR, HEIGHT = -1.29, 3.06, 9.96, -0.80, 2.84
WALL = .2
DADO = 1.05
SIDE = (0, pi/2, 0)
FRONT = (pi/2, 0, 0)


# ------------------------------------------------------------------ survey
class Survey:
    def __init__(self, ctx):
        pose = np.asarray(ctx.camera['cam_to_world'])
        self.eye = pose[:3, 3]
        self.rays = np.linalg.inv(np.asarray(ctx.camera['K'])).T @ pose[:3, :3].T
        self.dir = ctx.dir
        self.items = {o['id']: o for o in ctx.scene['objects']}
        self.cache = {}

    def at(self, u, v, axis, value):
        ray = np.array([u, v, 1.]) @ self.rays
        return self.eye + ray * ((value - self.eye[axis]) / ray[axis])

    def mask(self, key):
        if key not in self.cache:
            im = bpy.data.images.load(str(self.dir / self.items[key]['mask']), check_existing=False)
            px = np.empty(len(im.pixels), dtype=np.float32)
            im.pixels.foreach_get(px)
            self.cache[key] = px.reshape(im.size[1], im.size[0], 4)[::-1, :, 0] > .5
            bpy.data.images.remove(im)
        return self.cache[key]

    def columns(self, key, step, lo=None, hi=None):
        """(u0, u1, vtop, vbottom) for column strips of a mask."""
        m = self.mask(key)
        us = np.nonzero(m.any(0))[0]
        a, b = (lo or us.min()), (hi or us.max()+1)
        out = []
        for u in range(a, b, step):
            v = np.nonzero(m[:, u:min(u+step, b)])[0]
            if len(v) > 3:
                out.append((u, min(u+step, b), np.percentile(v, 2), np.percentile(v, 98)))
        return out

    def span(self, key, axis, value):
        """World bounds of a mask seen on a plane (robust percentiles)."""
        v, u = np.nonzero(self.mask(key))
        rays = np.c_[u+.5, v+.5, np.ones(len(u))] @ self.rays
        p = self.eye + rays * ((value - self.eye[axis]) / rays[:, axis])[:, None]
        return np.percentile(p, 1.2, axis=0), np.percentile(p, 98.8, axis=0)


# ------------------------------------------------------------------ helpers
def obj(ctx, key, at=(0, 0, 0), inferred=False):
    g = root(ctx, key, tuple(float(v) for v in at), inferred=inferred)
    return g


def L(g, p):
    return Vector([float(v) for v in p]) - g.location


def bx(g, name, lo, hi, mat, b=0, rot=None):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return box(g, name, L(g, (lo+hi)/2), [float(v) for v in np.abs(hi-lo)], mat, b, rot, 2)


def cy(g, name, c, r, h, mat, rot=None, b=0, n=20):
    return cyl(g, name, L(g, c), r, h, mat, rot, b, n)


def la(g, name, c, profile, mat, n=20, rot=None):
    return lathe(g, name, L(g, c), profile, mat, n, rot)


def bl(g, name, c, dims, mat, rot=None, n=16, rings=10):
    return ball(g, name, L(g, c), dims, mat, rot, n, rings)


def tb(g, name, pts, r, mat, n=8, closed=False):
    return tube(g, name, [L(g, p) for p in pts], r, mat, n, closed)


def beam(g, name, a, b, width, depth, mat, bevel=.004):
    """A rectangular bar from a to b."""
    a, b = Vector([float(v) for v in a]), Vector([float(v) for v in b])
    d = b - a
    return box(g, name, L(g, (a+b)/2), (width, depth, d.length), mat, bevel,
               d.to_track_quat('Z', 'Y').to_euler(), 2)


def extrude(g, name, pts, vec, mat, bevel=0, smooth=False):
    """Closed prism from a planar world polygon swept along vec."""
    pts = [Vector([float(v) for v in p]) for p in pts]
    vec = Vector(vec)
    n = Vector((0, 0, 0))
    for p, q in zip(pts, pts[1:]+pts[:1]):
        n += (p - pts[0]).cross(q - pts[0])
    if n.dot(vec) < 0:
        pts.reverse()
    k = len(pts)
    verts = [L(g, p) for p in pts] + [L(g, p+vec) for p in pts]
    faces = [tuple(reversed(range(k))), tuple(range(k, 2*k))]
    faces += [(i, (i+1) % k, (i+1) % k + k, i+k) for i in range(k)]
    ob = mesh(g, name, [tuple(v) for v in verts], faces, mat,
              bevel=bevel, seg=2)
    return ob


def pix(g, name, S, pts, axis, value, vec, mat, bevel=0):
    return extrude(g, name, [S.at(u, v, axis, value) for u, v in pts], vec, mat, bevel)


def instance(g, source, at=None, rot=None):
    """A linked duplicate of one asset part under another group."""
    ob = source.copy()
    g.users_collection[0].objects.link(ob)
    ob.parent = g
    if at is not None:
        ob.location = at
    if rot is not None:
        ob.rotation_euler = rot
    return ob


# ------------------------------------------------------------------ materials
def palette(ctx):
    m = {}
    for key, name, rgb, rough, metal in [
        ('brass', 'Aged brass', (160, 125, 70), .34, .85),
        ('nickel', 'Dull nickel', (150, 146, 136), .34, .85),
        ('chrome', 'Polished chrome', (190, 186, 176), .16, .95),
        ('black', 'Black enamel', (28, 26, 24), .38, .3),
        ('iron', 'Brown cast iron', (76, 62, 50), .48, .5),
        ('enamel', 'White enamel', (206, 198, 180), .24, 0),
        ('cream', 'Cream paint', (190, 182, 160), .5, 0),
        ('inlay', 'Tan encaustic tile', (168, 138, 108), .5, 0),
        ('inlaydark', 'Brown encaustic figure', (84, 58, 44), .5, 0),
        ('tile', 'Glazed cream tile', (206, 200, 186), .17, 0),
        ('grout', 'Tile grout', (120, 112, 100), .85, 0),
        ('blue', 'Blue glazed border', (40, 66, 104), .2, 0),
        ('trim', 'Sage joinery paint', (140, 145, 112), .5, 0),
        ('dado', 'Deep green wainscot', (55, 62, 43), .48, 0),
        ('rail', 'Dark green moulding', (38, 44, 30), .45, 0),
        ('wall', 'Sage wall paint', (128, 128, 108), .75, 0),
        ('wallback', 'Pale sage wall paint', (162, 166, 150), .75, 0),
        ('ceil', 'Warm grey ceiling', (142, 132, 128), .85, 0),
        ('beam', 'Taupe painted beam', (116, 102, 88), .7, 0),
        ('door', 'Grey olive door paint', (128, 123, 98), .46, 0),
        ('doorpanel', 'Lighter door panel', (142, 137, 110), .46, 0),
        ('blind', 'Ivory blind slat', (225, 219, 198), .5, 0),
        ('paper', 'Aged paper', (178, 170, 148), .8, 0),
        ('ink', 'Printed ink', (78, 72, 64), .8, 0),
        ('green', 'Green card', (70, 122, 74), .55, 0),
        ('teal', 'Teal tin', (58, 108, 96), .4, .2),
        ('ochre', 'Ochre carton', (156, 112, 52), .6, 0),
        ('red', 'Red carton', (130, 52, 38), .5, 0),
        ('white', 'White glazed pottery', (178, 172, 158), .2, 0),
        ('stripe', 'Blue rim glaze', (48, 66, 102), .2, 0),
        ('amber', 'Amber bottle glass', (66, 36, 14), .08, .1),
        ('dkglass', 'Dark green bottle glass', (22, 34, 26), .07, .1),
        ('clear', 'Pale bottle glass', (132, 146, 140), .08, .35),
        ('tin', 'Tinplate', (140, 134, 120), .3, .8),
        ('register', 'Antique bronze casting', (140, 122, 94), .46, .45),
        ('regdark', 'Register dark casting', (60, 46, 32), .4, .6),
        ('regface', 'Polished register casting', (142, 122, 94), .42, .55),
        ('globe', 'Tarnished globe', (70, 72, 56), .3, .6),
        ('gold', 'Gilded figurine', (188, 140, 52), .28, .9),
        ('trolley', 'Pale blue grey enamel', (138, 150, 138), .34, .35),
        ('rubber', 'Black rubber mat', (34, 30, 26), .9, 0),
        ('straw', 'Broom bristle', (132, 102, 58), .9, 0),
        ('mirror', 'Silvered mirror', (210, 208, 204), .025, 1.),
    ]:
        m[key] = material(name, rgb, rough, metal)
    m['wood'] = pbr(ctx, 'Dark walnut joinery', (72, 46, 32), 'dark_wood', .7, .043, .55, .25, .1)
    m['woodlt'] = pbr(ctx, 'Red brown drawer fronts', (98, 62, 40), 'dark_wood', .5, .043, .5, .25, .1)
    m['crest'] = pbr(ctx, 'Weathered brown crest', (94, 70, 55), 'plaster_grey_04', .6, .278, .8, .4)
    m['chest'] = pbr(ctx, 'Rosy oak chest', (92, 62, 48), 'oak_veneer_01', .6, .235, .55, .2)
    m['frame'] = pbr(ctx, 'Mahogany frame moulding', (96, 52, 36), 'dark_wood', .4, .043, .42, .15, .15)
    m['floor'] = [pbr(ctx, 'Worn oak board %d' % i, c, 'sapele_veneer', .7, .284, .45, .35)
                  for i, c in enumerate([(146, 112, 90), (122, 90, 72), (166, 132, 108), (108, 80, 64),
                                         (136, 104, 86)])]
    m['marble'] = pbr(ctx, 'Veined grey marble', (122, 112, 100), 'marble_01', .9, .35, .35, .15, .1)
    m['redleather'] = pbr(ctx, 'Oxblood red leather', (160, 46, 34), 'leather_white', .45, .289, .34, .3, .2)
    m['sofa'] = pbr(ctx, 'Peach orange leather', (184, 118, 80), 'leather_white', .7, .289, .5, .35, .05)
    m['brownfab'] = pbr(ctx, 'Tobacco brown upholstery', (112, 66, 36), 'fabric_leather_02', .5, .105, .8, .5)
    m['towel'] = pbr(ctx, 'Oat towel cloth', (164, 156, 138), 'rough_linen', .3, .4, .95, .6)
    m['plaster'] = pbr(ctx, 'Old lime plaster', (175, 168, 148), 'plastered_wall_04', 2., .257, .9, .25)
    m['glass'] = glass('Cabinet pane', (225, 232, 228), .1, .05)
    m['thinglass'] = material('Thin cabinet glass', (28, 34, 32), .03)
    m['thinglass'].node_tree.nodes.get('Principled BSDF').inputs['Alpha'].default_value = .09
    return m


# ------------------------------------------------------------------ shell
def wainscot(g, m, axis, face, a, b, sign, panel=.62):
    """Green boarding on a wall. axis: wall normal axis; sign: into the room."""
    def put(name, u0, u1, z0, z1, d, mat, bevel=.002):
        lo = [0, 0, z0]
        hi = [0, 0, z1]
        lo[axis], hi[axis] = face, face+sign*d
        lo[1-axis], hi[1-axis] = u0, u1
        bx(g, name, np.minimum(lo, hi), np.maximum(lo, hi), mat, bevel)
    put('Dado field', a, b, 0, DADO, .012, m['dado'])
    put('Dado cap rail', a, b, DADO, DADO+.045, .035, m['rail'], .008)
    put('Skirting', a, b, 0, .13, .026, m['rail'], .004)
    n = max(1, round((b-a)/panel))
    for i in range(n+1):
        u = a+(b-a)*i/n
        put('Panel stile', max(a, u-.022), min(b, u+.022), .13, DADO, .022, m['dado'], .003)


def shell(ctx, m, S):
    rnd = random.Random(4)
    floor = obj(ctx, 'floor')
    bx(floor, 'Sub floor slab', (LEFT-WALL, REAR-WALL, -.2), (RIGHT+WALL, BACK+WALL, -.012), m['floor'][3])
    y = REAR
    row = 0
    while y < BACK-.01:
        w = .112
        x = LEFT - rnd.random()*.8
        while x < RIGHT:
            length = rnd.uniform(.7, 1.6)
            x0, x1 = max(LEFT, x), min(RIGHT, x+length)
            if x1-x0 > .05:
                bx(floor, 'Floor board', (x0+.002, y+.002, -.013), (x1-.002, min(BACK, y+w)-.002, 0),
                   m['floor'][rnd.choice((0, 0, 1, 2, 4))], .0012)
            x += length
        y += w
        row += 1
    for yy in (1.95, 3.55, 5.2, 7.0, 8.55):     # cross boards of the parquet pattern
        bx(floor, 'Cross band', (.85, yy, -.01), (RIGHT, yy+.11, .0012), m['floor'][1], .0012)
    for xx in (.82, 2.0):
        bx(floor, 'Long band', (xx, 1.9, -.01), (xx+.09, BACK, .0016), m['floor'][1], .0012)

    right = obj(ctx, 'wall_right')
    bx(right, 'Right wall masonry', (RIGHT, REAR-WALL, 0), (RIGHT+WALL, BACK+WALL, HEIGHT), m['wall'])
    wainscot(right, m, 0, RIGHT, REAR, BACK, -1)

    back = obj(ctx, 'wall_back')
    wx0, wx1, wz0, wz1 = -.14, 1.70, .99, 2.31
    dx0, dx1, dz1 = 1.93, 2.985, 2.235
    y0, y1 = BACK, BACK+WALL
    for name, lo, hi in [
            ('Back wall left pier', (LEFT-WALL, 0), (wx0, HEIGHT)),
            ('Back wall under window', (wx0, 0), (wx1, wz0)),
            ('Back wall over window', (wx0, wz1), (wx1, HEIGHT)),
            ('Back wall mullion', (wx1, 0), (dx0, HEIGHT)),
            ('Back wall over door', (dx0, dz1), (dx1, HEIGHT)),
            ('Back wall right pier', (dx1, 0), (RIGHT+WALL, HEIGHT))]:
        bx(back, name, (lo[0], y0, lo[1]), (hi[0], y1, hi[1]), m['wallback'])
    for a, b in ((LEFT, dx0-.07), (dx1+.07, RIGHT)):
        if b-a > .05:
            bx(back, 'Back dado', (a, BACK-.014, 0), (b, BACK, DADO), m['dado'], .002)
            bx(back, 'Back dado cap', (a, BACK-.035, DADO-.02), (b, BACK, DADO+.03), m['rail'], .006)
            bx(back, 'Back skirting', (a, BACK-.028, 0), (b, BACK, .12), m['rail'], .003)
    for x in (-.28, 1.82):
        bx(back, 'Painted pilaster', (x-.04, BACK-.028, DADO), (x+.04, BACK, 2.62), m['trim'], .006)
    bx(back, 'Back picture rail', (LEFT, BACK-.04, 2.56), (RIGHT, BACK, 2.63), m['trim'], .008)

    left = obj(ctx, 'wall_tiled_left')
    bx(left, 'Left wall masonry', (LEFT-WALL, REAR-WALL, 0), (LEFT-.006, BACK+WALL, HEIGHT), m['grout'])
    tile = .148
    z = .012
    k = 0
    while z < 2.66:
        stripe = 2.33 < z+tile*.5 < 2.47
        y = REAR
        while y < BACK-.01:
            if stripe:
                bx(left, 'Blue border tile', (LEFT-.008, y+.002, z+.015), (LEFT+.002, y+.072, z+.095),
                   m['blue'], .002)
                bx(left, 'Blue border tile', (LEFT-.008, y+.076, z+.015), (LEFT+.002, y+.146, z+.095),
                   m['blue'], .002)
                bx(left, 'Border bed', (LEFT-.008, y+.002, z+.1), (LEFT, y+.146, z+tile-.004), m['tile'])
            else:
                bx(left, 'Wall tile', (LEFT-.008, y+.0025, z+.0025),
                   (LEFT+.001*rnd.random(), y+tile-.0025, z+tile-.0025), m['tile'], .002)
            y += tile
        z += tile
        k += 1
    bx(left, 'Green dado behind pillar', (LEFT, 6.95, 0), (LEFT+.014, BACK, DADO), m['dado'])

    bx(left, 'Plaster return', (LEFT, 6.71, 0), (-.66, 6.98, HEIGHT), m['plaster'], .006)
    pillar = obj(ctx, 'pillar_left', (-.57, 6.82, 0))
    bx(pillar, 'Pillar green corner', (-.66, 6.69, 0), (-.46, 7.0, 2.62), m['dado'], .012)
    bx(pillar, 'Pillar capital', (-.70, 6.66, 2.6), (-.43, 7.02, 2.73), m['trim'], .02)
    bx(left, 'Pillar dado', (LEFT, 6.69, 0), (-.66, 6.72, DADO), m['dado'], .003)
    bx(pillar, 'Pillar head', (-.66, 6.69, 2.72), (-.46, 7.0, HEIGHT), m['dado'], .006)
    bx(pillar, 'Pillar dado rail', (-.68, 6.67, DADO-.02), (-.45, 7.01, DADO+.03), m['rail'], .005)
    bx(left, 'Pillar blue band', (LEFT, 6.70, 2.36), (-.66, 6.715, 2.43), m['blue'], .002)

    ceiling = obj(ctx, 'ceiling')
    bx(ceiling, 'Ceiling slab', (LEFT-WALL, REAR-WALL, HEIGHT), (RIGHT+WALL, BACK+WALL, HEIGHT+.18), m['ceil'])
    for yy, deep in ((1.28, .27), (2.98, .27), (4.68, .29), (6.40, .22), (8.03, .26)):   # read off the depth map
        bx(ceiling, 'Ceiling joist', (LEFT, yy, 2.728), (RIGHT, yy+deep, HEIGHT), m['beam'], .012)
    bx(ceiling, 'Back cornice', (LEFT, BACK-.09, 2.66), (RIGHT, BACK, HEIGHT), m['beam'], .02)
    bx(ceiling, 'Right cornice', (RIGHT-.05, REAR, 2.73), (RIGHT, BACK, HEIGHT), m['trim'], .012)

    for name, profile in (('Left cornice bed', [(0, 2.615), (.05, 2.62), (.055, 2.665), (0, 2.665)]),
                          ('Left cornice', [(0, 2.66), (.07, 2.665), (.12, 2.69), (.19, 2.77), (.215, 2.80),
                                            (.23, HEIGHT), (0, HEIGHT)])):
        extrude(ceiling, name, [(LEFT-.006+x, REAR, z) for x, z in profile], (0, BACK-REAR, 0), m['trim'], .006)
    pipe = obj(ctx, 'ceiling_pipe')
    tb(pipe, 'Painted pipe', [(2.93, 1.6, 2.712), (2.93, 9.5, 2.69), (2.93, 9.83, 2.62), (2.93, 9.91, 2.45)],
       .066, m['cream'], 16)
    for yy in (2.2, 3.9, 5.6, 7.3, 9.0):
        bx(pipe, 'Pipe saddle', (2.92, yy, 2.68), (RIGHT, yy+.05, 2.75), m['trim'], .006)
    return floor, right, back, left, pillar, ceiling


def window_door(ctx, m, S, back):
    g = obj(ctx, 'window', (.78, BACK, .99))
    wx0, wx1, wz0, wz1 = -.14, 1.70, .99, 2.31
    for lo, hi in [((wx0, wz0), (wx1, wz0+.1)), ((wx0, wz1-.075), (wx1, wz1)),
                   ((wx0, wz0+.1), (wx0+.085, wz1-.075)), ((wx1-.085, wz0+.1), (wx1, wz1-.075))]:
        bx(g, 'Window casing', (lo[0], BACK-.045, lo[1]), (hi[0], BACK+.1, hi[1]), m['trim'], .008)
    bx(g, 'Window sill', (wx0-.04, BACK-.075, wz0-.02), (wx1+.04, BACK+.05, wz0+.025), m['trim'], .006)
    bx(g, 'Glazing', (wx0+.08, BACK+.12, wz0+.09), (wx1-.08, BACK+.128, wz1-.07), m['glass'])
    z = 1.33
    while z < wz1-.1:
        bx(g, 'Blind slat', (-.05, BACK+.035, z-.0125), (1.61, BACK+.039, z+.0125), m['blind'],
           0, (radians(40), 0, 0))
        z += .034
    for x in (.22, .78, 1.34):
        bx(g, 'Blind ladder tape', (x-.012, BACK+.012, 1.30), (x+.012, BACK+.015, wz1-.1), m['paper'])
    bx(g, 'Blind bottom rail', (-.05, BACK+.015, 1.285), (1.61, BACK+.055, 1.32), m['blind'], .004)
    bx(g, 'Blind head box', (-.055, BACK+.0, wz1-.11), (1.615, BACK+.07, wz1-.07), m['blind'], .004)
    for x in (.13, 1.43):
        cy(g, 'Blind cord', (x, BACK+.02, 1.79), .004, .98, m['paper'], n=6)

    sign = obj(ctx, 'sign_closed', (1.4, BACK, 1.29))
    lo, hi = S.span('sign_closed', 1, BACK-.01)
    bx(sign, 'Sign board', (lo[0], BACK+.006, lo[2]), (hi[0], BACK+.022, hi[2]), m['red'], .003)
    glyphs = {'C': [[(1, .85), (.7, 1), (.25, 1), (0, .75), (0, .25), (.25, 0), (.7, 0), (1, .15)]],
              'L': [[(0, 1), (0, 0), (1, 0)]],
              'O': [[(.25, 0), (0, .25), (0, .75), (.25, 1), (.75, 1), (1, .75), (1, .25), (.75, 0), (.25, 0)]],
              'S': [[(1, .85), (.7, 1), (.2, 1), (0, .78), (.2, .55), (.8, .45), (1, .22), (.8, 0), (.25, 0), (0, .15)]],
              'E': [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, .5), (.75, .5)]],
              'D': [[(0, 0), (0, 1), (.6, 1), (1, .7), (1, .3), (.6, 0), (0, 0)]]}
    width, tall = hi[0]-lo[0], hi[2]-lo[2]
    step = width*.86/6
    for i, ch in enumerate('CLOSED'):
        x0 = lo[0]+width*.075+i*step
        for stroke in glyphs[ch]:
            tb(sign, 'Painted letter', [(x0+u*step*.68, BACK+.003, lo[2]+tall*(.2+.6*v)) for u, v in stroke],
               .0055, m['paper'], 6)
    attach(sign, g)

    out = obj(ctx, 'Daylit street beyond the blind', inferred=True)
    sky = material('Overcast street glow', (232, 228, 210), .9, glow=1.0)
    bx(out, 'Outside backdrop', (wx0-.15, BACK+.24, wz0-.15), (wx1+.15, BACK+.26, wz1+.15), sky)

    d = obj(ctx, 'door', (2.457, BACK, 0))
    x0, x1, top = 1.93, 2.985, 2.235
    bx(d, 'Door casing left', (x0-.07, BACK-.035, 0), (x0+.02, BACK+.08, top+.02), m['dado'], .006)
    bx(d, 'Door casing right', (x1-.02, BACK-.035, 0), (x1+.06, BACK+.08, top+.02), m['dado'], .006)
    bx(d, 'Door casing head', (x0-.07, BACK-.038, top-.02), (x1+.06, BACK+.08, top+.08), m['dado'], .006)
    bx(d, 'Door leaf', (x0+.02, BACK+.0, .005), (x1-.02, BACK+.05, top-.02), m['door'], .003)
    cx = (x0+x1)/2
    for zz0, zz1 in ((.2, .78), (1.02, 1.98)):
        for lo, hi in [((-.31, zz0), (.31, zz0+.05)), ((-.31, zz1-.05), (.31, zz1)),
                       ((-.31, zz0+.05), (-.26, zz1-.05)), ((.26, zz0+.05), (.31, zz1-.05))]:
            bx(d, 'Raised moulding', (cx+lo[0], BACK-.022, lo[1]), (cx+hi[0], BACK+.002, hi[1]),
               m['doorpanel'], .009)
        bx(d, 'Raised field', (cx-.22, BACK-.01, zz0+.1), (cx+.22, BACK+.002, zz1-.1), m['doorpanel'], .006)
    frost = material('Frosted door light', (205, 210, 200), .5, glow=.45)
    bx(d, 'Door vision light', (cx-.12, BACK-.016, 1.18), (cx+.12, BACK-.008, 1.83), frost, .002)
    for i in range(5):
        x = cx-.1+i*.05
        bx(d, 'Grille upright', (x-.004, BACK-.026, 1.18), (x+.004, BACK-.014, 1.83), m['iron'])
    for i in range(10):
        z = 1.2+i*.067
        ring(d, 'Grille scroll', L(d, (cx-.05 if i % 2 else cx+.05, BACK-.02, z)), .032, .0035, m['iron'], 1, 20, 6)
    bx(d, 'Letter slot', (cx-.13, BACK-.016, .9), (cx+.13, BACK-.002, .945), m['brass'], .003)
    cy(d, 'Knob rose', (x0+.13, BACK-.012, .98), .035, .02, m['brass'], FRONT, .003)
    bl(d, 'Door knob', (x0+.13, BACK-.06, .98), (.065, .065, .065), m['brass'])
    cy(d, 'Knob spindle', (x0+.13, BACK-.035, .98), .012, .05, m['brass'], FRONT)


# ------------------------------------------------------------------ flat things
def rectify(image, corners, size):
    design = []
    for (u, v), (x, y) in zip([(0, 0), (1, 0), (1, 1), (0, 1)], corners):
        design.extend([[u, v, 1, 0, 0, 0, -u*x, -v*x], [0, 0, 0, u, v, 1, -u*y, -v*y]])
    H = np.r_[np.linalg.solve(design, np.ravel(corners)), 1].reshape(3, 3)
    u, v = np.meshgrid((np.arange(size[0])+.5)/size[0], (np.arange(size[1])+.5)/size[1])
    f = np.stack([u, v, np.ones_like(u)], axis=-1) @ H.T
    x = np.clip(f[..., 0]/f[..., 2], 0, image.shape[1]-1.001)
    y = np.clip(f[..., 1]/f[..., 2], 0, image.shape[0]-1.001)
    ix, iy = x.astype(int), y.astype(int)
    a, b = (x-ix)[..., None], (y-iy)[..., None]
    return ((1-b)*((1-a)*image[iy, ix]+a*image[iy, ix+1])
            + b*((1-a)*image[iy+1, ix]+a*image[iy+1, ix+1]))


def artwork(name, rgb, gain):
    """Printed face from a straightened crop; gain lifts the photographed exposure."""
    rgb = np.clip(rgb*gain*np.power(ALBEDO_FIT.get(name, (1, 1, 1)), 1/2.2), 0, .93).astype(np.float32)
    h, w = rgb.shape[:2]
    data = bpy.data.images.new(name, w, h, alpha=False)
    px = np.ones((h, w, 4), dtype=np.float32)
    px[..., :3] = rgb[::-1]
    data.pixels.foreach_set(px.ravel())
    data.update()
    data.pack()
    mat = material(name, (128, 128, 128), .55)
    mat['sr_photo'] = 1
    nt = mat.node_tree
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image, tex.extension = data, 'EXTEND'
    nt.links.new(tex.outputs[0], nt.nodes.get('Principled BSDF').inputs['Base Color'])
    return mat


def framed(g, m, S, photo, axis, face, sign, u0, u1, z0, z1, gain=1.15, moulding=None,
           depth=.028, name='Picture'):
    """One parametric frame: backing, printed face, four mouldings.

    axis: wall normal; sign: into the room; (u0,u1) along the wall."""
    def P(u, z, d):
        p = [0, 0, z]
        p[axis], p[1-axis] = face+sign*d, u
        return p
    def block(label, ua, ub, za, zb, d0, d1, mat, bevel=.003):
        a, b = np.array(P(ua, za, d0)), np.array(P(ub, zb, d1))
        bx(g, label, np.minimum(a, b), np.maximum(a, b), mat, bevel)
    w = min(.034, .16*min(u1-u0, z1-z0))+.004
    mat = moulding or m['frame']
    block(name+' backing', u0+.004, u1-.004, z0+.004, z1-.004, 0, depth*.45, m['wood'], 0)
    block(name+' top rail', u0, u1, z1-w, z1, 0, depth, mat)
    block(name+' bottom rail', u0, u1, z0, z0+w, 0, depth, mat)
    block(name+' left stile', u0, u0+w, z0+w, z1-w, 0, depth, mat)
    block(name+' right stile', u1-w, u1, z0+w, z1-w, 0, depth, mat)
    # which wall coordinate runs left-to-right for a viewer inside the room
    flip = (axis == 0 and sign > 0) or (axis == 1 and sign > 0)
    ul, ur = (u1-w, u0+w) if flip else (u0+w, u1-w)
    corners = [P(ul, z1-w, depth*.55), P(ur, z1-w, depth*.55), P(ur, z0+w, depth*.55), P(ul, z0+w, depth*.55)]
    # where those corners fall in the photograph
    inv = np.linalg.inv(S.rays)
    pts = []
    for c in corners:
        q = (np.array(c)-S.eye) @ inv
        pts.append((q[0]/q[2], q[1]/q[2]))
    size = (max(24, min(220, int(np.hypot(*(np.subtract(pts[1], pts[0])))*2))),
            max(24, min(220, int(np.hypot(*(np.subtract(pts[3], pts[0])))*2))))
    art = artwork(g.name+' '+name+' print', rectify(photo, pts, size), gain)
    verts = [L(g, c) for c in corners]
    normal = (verts[1]-verts[0]).cross(verts[3]-verts[0]).normalized()
    into = Vector([sign if i == axis else 0 for i in range(3)])
    step = into*.004
    all_v = [tuple(v) for v in verts] + [tuple(v+step) for v in verts]
    uv = [(0, 1), (1, 1), (1, 0), (0, 0)]*2
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    if normal.dot(into) < 0:
        faces = [tuple(reversed(f)) for f in faces]
    mesh(g, name+' print', all_v, faces, art, uvs=uv)


def wall_art(ctx, m, S, supports):
    im = bpy.data.images.load(ctx.scene['photo'], check_existing=False)
    data = np.empty(len(im.pixels), dtype=np.float32)
    im.pixels.foreach_get(data)
    photo = data.reshape(im.size[1], im.size[0], 4)[::-1, :, :3].copy()
    bpy.data.images.remove(im)
    right, back, pillar = supports
    single = {
        0: ['poster_red_tall', 'sign_cream', 'frame_news_top', 'frame_tiny', 'frame_building', 'poster_tan',
            'portrait_small', 'photo_shop_1', 'photo_shop_2', 'frame_small_high', 'frame_moonlight_high',
            'frame_label_blue', 'portrait_mid', 'portrait_large', 'poster_shave', 'picture_behind_pole',
            'frame_note', 'frame_news_low', 'frame_article', 'frame_tall_mid', 'picture_board', 'photo_low_1',
            'photo_low_2', 'photo_bus', 'frame_newspaper', 'frame_moonlight_low', 'caricatures',
            'portrait_writer', 'plaque_brown', 'poster_teal', 'frame_blue_1948', 'painting_landscape',
            'frame_edge', 'photo_ship', 'sign_witloff'],
        1: ['frame_moonlight_left', 'certificate_left', 'frame_small_left'],
    }
    for axis, keys in single.items():
        face, sign, support = (RIGHT, -1, right) if axis == 0 else (6.70, -1, bpy.data.objects['wall_tiled_left'])
        for key in keys:
            lo, hi = S.span(key, axis, face-.02)
            u0, u1 = lo[1-axis], hi[1-axis]
            z0, z1 = lo[2], hi[2]
            if key == 'frame_edge':
                u0 = u1-.3
            if key == 'picture_behind_pole':
                u0, u1, z0, z1 = 3.46, 3.79, z0-.03, z1-.03
            g = obj(ctx, key, ((face if axis == 0 else (u0+u1)/2), ((u0+u1)/2 if axis == 0 else face), z0))
            framed(g, m, S, photo, axis, face, sign, u0, u1, z0, z1, (1.5 if u0 < 4.2 else 1.15) if axis == 0 else 1.2)
            attach(g, support)
    g = obj(ctx, 'plaque_mustache')
    lo, hi = S.span('plaque_mustache', 0, RIGHT-.03)
    cy_, cz_ = (lo[1]+hi[1])/2, (lo[2]+hi[2])/2
    ry, rz = (hi[1]-lo[1])/2, (hi[2]-lo[2])/2
    extrude(g, 'Wooden plaque', [(RIGHT, cy_+ry*cos(tau*i/8), cz_+rz*sin(tau*i/8)) for i in range(8)],
            (-.03, 0, 0), m['woodlt'], .005)
    for s in (-1, 1):
        tb(g, 'Carved moustache', [(RIGHT-.038, cy_, cz_), (RIGHT-.042, cy_+s*ry*.35, cz_-rz*.25),
                                   (RIGHT-.038, cy_+s*ry*.62, cz_-rz*.05), (RIGHT-.036, cy_+s*ry*.7, cz_+rz*.25)],
           .012, m['brass'])
    attach(g, right)
    # groups of several small frames, located by their own pixel rectangles
    groups = {
        'frames_far_cluster': (0, RIGHT, right, [(662, 186, 670, 207), (672, 177, 681, 215), (683, 190, 690, 209),
                                                 (690, 185, 697, 213), (699, 178, 714, 204)]),
        'frames_by_lamp': (0, RIGHT, right, [(702, 232, 713, 254), (702, 256, 715, 275)]),
        'frames_over_window': (1, BACK, back, [(423, 164, 448, 183), (451, 166, 469, 182), (470, 166, 496, 184),
                                               (502, 166, 522, 184), (524, 169, 534, 182)]),
        'frames_back_left': (1, BACK, back, [(378, 184, 397, 207), (377, 213, 402, 254), (382, 258, 397, 277),
                                             (365, 190, 375, 212), (365, 240, 373, 275)]),
    }
    for key, (axis, face, support, rects) in groups.items():
        g = obj(ctx, key)
        for i, (a, b, c, d) in enumerate(rects):
            p, q = S.at(a, b, axis, face-.02), S.at(c, d, axis, face-.02)
            r, s = S.at(c, b, axis, face-.02), S.at(a, d, axis, face-.02)
            us = sorted([(p[1-axis]+s[1-axis])/2, (q[1-axis]+r[1-axis])/2])
            z1, z0 = (p[2]+r[2])/2, (q[2]+s[2])/2
            framed(g, m, S, photo, axis, face, -1, us[0], us[1], z0, z1, 1.0 if axis == 1 else 1.2,
                   name='Frame %d' % i)
        attach(g, support)
    return photo


def newspapers(ctx, m, S, photo, support):
    """Printed sheets with columns and pictures drawn as raised ink, no photo pixels."""
    g = obj(ctx, 'newspapers', (1.72, 1.45, .93))
    rnd = random.Random(21)
    def sheet(name, quad, z):
        a, b, c, d = [S.at(u, v, 2, z) for u, v in quad]
        extrude(g, name, [a, b, c, d], (0, 0, -.006), m['paper'])
        def at(s, t):
            q = (a*(1-s)+b*s)*(1-t) + (d*(1-s)+c*s)*t
            return q+np.array([0, 0, .0006])
        def patch(s0, s1, t0, t1, mat):
            extrude(g, 'Printed block', [at(s0, t0), at(s1, t0), at(s1, t1), at(s0, t1)], (0, 0, -.0004), mat)
        patch(.08, .92, .05, .11, m['ink'])
        for col in range(4):
            s0 = .07+col*.225
            t = .17
            if col in (1, 2):
                patch(s0, s0+.19, .17, .42, m['grout'] if col == 1 else m['beam'])
                t = .47
            while t < .93:
                patch(s0, s0+.19*rnd.uniform(.7, 1), t, t+.018, m['beam'])
                t += .045
    sheet('Magazine below', [(989, 485), (1100, 462), (1180, 520), (1070, 529)], .937)
    sheet('Open newspaper', [(1003, 458), (1085, 443), (1212, 480), (1150, 522)], .948)
    attach(g, support)


# ------------------------------------------------------------------ barber chairs
def barber_chair(ctx, m, S):
    """One chair asset, facing -x toward the mirrors; two linked copies."""
    first = obj(ctx, 'barber_chair_1', (.04, 2.90, 0))
    g = first
    def P(x, y, z):
        return (first.location.x+x, first.location.y+y, z)
    e, c, r = m['enamel'], m['chrome'], m['redleather']
    la(g, 'Enamel pedestal', P(0, 0, 0), [(0, .25), (.03, .255), (.07, .21), (.12, .13), (.24, .10),
                                         (.38, .13), (.45, .19)], e, 32)
    ring(g, 'Base trim', L(g, P(0, 0, .05)), .235, .008, c)
    cy(g, 'Pump column', P(0, 0, .43), .065, .08, c)
    bx(g, 'Seat shell', P(-.23, -.245, .44), P(.23, .245, .545), e, .045)
    bx(g, 'Seat cushion', P(-.24, -.225, .53), P(.20, .225, .625), r, .035)
    lean = radians(10)
    bx(g, 'Back shell', P(.22, -.19, .57), P(.285, .19, 1.09), r, .06, (0, lean, 0))
    for yy in (-.195, .195):
        tb(g, 'Back trim', [P(.215, yy, .57), P(.245, yy, .82), P(.3, yy*.9, 1.07), P(.3, 0, 1.11)], .012, c)
    bx(g, 'Back cushion', P(.175, -.18, .57), P(.265, .18, 1.09), r, .055, (0, lean, 0))
    tb(g, 'Headrest stem', [P(.29, -.045, 1.02), P(.34, -.045, 1.11), P(.31, -.03, 1.165)], .012, c)
    tb(g, 'Headrest stem', [P(.29, .045, 1.02), P(.34, .045, 1.11), P(.31, .03, 1.165)], .012, c)
    bl(g, 'Headrest roll', P(.285, 0, 1.175), (.07, .11, .15), r, None, 20, 12)
    tb(g, 'Headrest loop', [P(.305, .07*cos(tau*i/24), 1.175+.088*sin(tau*i/24)) for i in range(24)], .008, c, 8, True)
    # chrome rim round the back cushion and a rail under the seat
    def on_back(yy, z):
        return P(.212+(z-.83)*.176-.043, yy, z)
    tb(g, 'Back rim', [on_back(yy, z) for yy, z in ((-.16, .6), (-.183, .65), (-.183, 1.02), (-.15, 1.085),
                                                    (.15, 1.085), (.183, 1.02), (.183, .65), (.16, .6))],
       .009, c, 8, True)
    tb(g, 'Seat rim', [P(-.235, -.228, .537), P(.2, -.228, .537), P(.2, .228, .537), P(-.235, .228, .537)], .009, c, 8, True)
    for s in (-1, 1):
        extrude(g, 'Cast arm bracket', [P(x_, s*.285-.008, z_) for x_, z_ in (
            (-.2, .715), (-.08, .715), (-.1, .68), (-.13, .655), (-.11, .6), (-.07, .555), (-.1, .5), (-.14, .5),
            (-.14, .575), (-.18, .635))], (0, .016, 0), m['nickel'], .003)
        y = s*.285
        cy(g, 'Arm pad', P(-.03, y, .755), .052, .27, r, SIDE, .006, 18)
        for x in (-.185, .125):
            cy(g, 'Enamel arm cap', P(x, y, .755), .054, .055, e, SIDE, .02, 18)
        tb(g, 'Arm casting', [P(-.19, y, .73), P(-.19, y, .67), P(-.13, y, .6), P(-.12, y*.88, .47)], .02, m['nickel'])
        tb(g, 'Arm casting rear', [P(.14, y, .74), P(.2, y, .73), P(.25, y*.8, .7)], .018, c)
        tb(g, 'Arm brace', [P(-.17, y, .65), P(-.02, y, .63), P(.14, y, .53), P(.2, y*.8, .5)], .016, c)
        tb(g, 'Arm rail', [P(-.19, y, .715), P(.14, y, .715)], .014, c)
    # footrest on two curved irons
    for s in (-1, 1):
        tb(g, 'Footrest iron', [P(-.18, s*.11, .44), P(-.27, s*.11, .39), P(-.31, s*.11, .28),
                                P(-.36, s*.11, .22)], .017, c)
    bx(g, 'Foot plate', P(-.41, -.14, .2), P(-.3, .14, .235), c, .012)
    bx(g, 'Calf rest', P(-.37, -.16, .34), P(-.28, .16, .42), r, .03, (0, radians(-40), 0))
    tb(g, 'Recline lever', [P(.1, -.24, .45), P(.27, -.29, .4), P(.33, -.29, .5)], .012, c)
    bl(g, 'Lever knob', P(.33, -.29, .515), (.045, .045, .045), m['black'])
    bpy.context.view_layer.update()
    parts = list(first.children)
    for i, (x, y) in enumerate([(.06, 4.13), (.09, 5.38)], 2):
        other = obj(ctx, 'barber_chair_%d' % i, (x, y, 0))
        for p in parts:
            instance(other, p)


# ------------------------------------------------------------------ counter and cabinets
def knob(g, m, p):
    cy(g, 'Knob neck', p, .008, .026, m['brass'], SIDE, n=10)
    bl(g, 'Brass knob', (p[0]+.02, p[1], p[2]), (.028, .034, .034), m['brass'], n=10, rings=7)


def drawer(g, m, x, y0, y1, z0, z1, out=0.0):
    """One drawer front facing +x, shared by the counter and cabinets."""
    bx(g, 'Drawer front', (x-.004, y0+.008, z0+.008), (x+.018+out, y1-.008, z1-.008), m['woodlt'], .004)
    if y1-y0 > .36:
        for f in (.3, .7):
            knob(g, m, (x+.022+out, y0+(y1-y0)*f, (z0+z1)/2))
    else:
        knob(g, m, (x+.022+out, (y0+y1)/2, (z0+z1)/2))


def counter(ctx, m, S):
    g = obj(ctx, 'barber_counter', (-.92, 4.4, 0))
    near, far = 2.18, 6.68
    top = [(LEFT+.01, near-.25, .87), (-.66, near-.22, .87), (-.50, near+.45, .87), (-.52, 6.4, .87),
           (-.62, far, .87), (LEFT+.01, far, .87)]
    extrude(g, 'Marble worktop', top, (0, 0, -.045), m['marble'], .008)
    bx(g, 'Back stand', (LEFT, near-.1, 0), (-1.2, far-.02, .83), m['wood'])
    for a, b in [(1.98, 2.55), (3.28, 3.72), (4.58, 4.95), (5.9, 6.64)]:
        bx(g, 'Drawer pedestal', (-1.2, a, .06), (-.60, b, .828), m['wood'], .006)
        bx(g, 'Pedestal plinth', (-1.2, a+.02, 0), (-.63, b-.02, .065), m['wood'], .004)
        for i, (z0, z1) in enumerate([(.08, .27), (.27, .45), (.45, .63), (.63, .8)]):
            drawer(g, m, -.60, a, b, z0, z1, .035 if (i == 2 and a > 5) else 0)
    for a, b in [(2.55, 3.28), (3.72, 4.58), (4.95, 5.9)]:
        bx(g, 'Apron drawer case', (-1.2, a, .66), (-.62, b, .828), m['wood'], .004)
        drawer(g, m, -.62, a+.05, b-.05, .67, .815)
        for yy, s in ((a, 1), (b, -1)):
            extrude(g, 'Scrolled bracket', [(-.64, yy, .66), (-.64, yy+s*.17, .66), (-.64, yy+s*.1, .62),
                                            (-.64, yy+s*.05, .55), (-.64, yy, .53)], (.022, 0, 0), m['wood'], .003)
    bx(g, 'Raised marble ledge', (LEFT, near-.1, .95), (-1.02, far-.04, .98), m['marble'], .005)
    bx(g, 'Ledge riser', (LEFT, near-.1, .87), (-1.12, far-.04, .95), m['wood'], .003)
    for yy in (2.35, 3.72, 4.95, 6.45):
        extrude(g, 'Marble wing', [(-1.12, yy, .87), (-.74, yy, .87), (-.78, yy, .9), (-1.1, yy, 1.0)],
                (0, .035, 0), m['marble'], .004)
    return g


def cabinet(ctx, m, S, key, y0, y1, z0, z1, drawers, support, x=-1.0, open_to=None, pane=True):
    """Parametric wall cabinet: optional drawer tower, open carcase, glazed door."""
    g = obj(ctx, key, (x, (y0+y1)/2, z0))
    b = LEFT+.004
    t = .022
    split = y0 + (drawers or 0.)
    def carcase(a, c):
        bx(g, 'Back board', (b, a, z0), (b+t, c, z1), m['wood'])
        bx(g, 'Left cheek', (b+t, a, z0), (x, a+t, z1), m['wood'], .003)
        bx(g, 'Right cheek', (b+t, c-t, z0), (x, c, z1), m['wood'], .003)
        bx(g, 'Cabinet top', (b, a, z1-t), (x+.014, c, z1+.012), m['wood'], .005)
        bx(g, 'Cabinet floor', (b, a, z0-.012), (x+.014, c, z0+t), m['wood'], .005)
    if drawers:
        # tower of small drawers reaching down to the marble ledge
        a, c = y0, split
        carcase(a, c)
        for yy in (a, c-t):   # open below, so the wall mirror shows behind the ledge
            bx(g, 'Tower bracket', (b, yy, .98), (b+.1, yy+t, z0), m['wood'], .004)
        zs = np.linspace(1.0, z1-.17, 6)
        for i in range(5):
            drawer(g, m, x-.018, a+t, c-t, zs[i], zs[i+1], .012 if i % 2 else 0)
        drawer(g, m, x-.006, a+.05, c-.05, z1-.17, z1-.03)
    mid = open_to or ((split+y1)/2 if (y1-split) > .7 else None)
    carcase(split, y1)
    door0 = mid if mid else split
    if open_to:
        for zz in (1.33, 1.57):
            bx(g, 'Open shelf', (b+t, split+t, zz), (x-.005, mid, zz+.018), m['wood'], .002)
        bx(g, 'Bottle shelf', (b+t, mid, 1.588), (x-.03, y1-t, 1.606), m['wood'], .002)
    else:
        for zz in (z0+(z1-z0)*.36, z0+(z1-z0)*.67):
            bx(g, 'Shelf', (b+t, split+t, zz), (x-.03, y1-t, zz+.018), m['wood'], .002)
    if mid:
        bx(g, 'Middle cheek', (b+t, mid-.012, z0+t), (x-.01, mid+.012, z1-t), m['wood'], .003)
    for lo, hi in [((door0, z0+t), (y1, z0+t+.025)), ((door0, z1-t-.04), (y1, z1-t)),
                   ((door0, z0+t+.025), (door0+.028, z1-t-.04)), ((y1-.04, z0+t+.025), (y1, z1-t-.04))]:
        bx(g, 'Glazed door frame', (x-.008, lo[0], lo[1]), (x+.018, hi[0], hi[1]), m['woodlt'], .005)
    if pane:  # doors over displayed wares stand unglazed
        bx(g, 'Door pane', (x+.002, door0+.028, z0+t+.025), (x+.006, y1-.04, z1-t-.04), m['thinglass'])
    knob(g, m, (x+.022, y1-.022, (z0+z1)/2))
    attach(g, support)
    return g


# ------------------------------------------------------------------ small things
def vessel_parts(kind, r, h):
    if kind == 'bottle':
        return [(0, r*.9), (.006, r), (h*.56, r), (h*.68, r*.42), (h*.86, r*.34), (h*.88, r*.45),
                (h*.9, r*.3), (h, r*.3)]
    if kind == 'jar':
        return [(0, r*.92), (.006, r), (h*.76, r), (h*.8, r*.86), (h*.84, r*.94), (h, r*.94)]
    if kind == 'bowl':
        return [(0, r*.55), (h*.35, r*.82), (h, r), (h+.004, r*.93), (h*.75, r*.8)]
    return [(0, r), (h, r)]


MATS = {'bottle': ['amber', 'dkglass', 'clear', 'amber'], 'jar': ['white', 'tin', 'clear', 'teal'],
        'tin': ['tin', 'ochre', 'teal', 'white'], 'bowl': ['white'], 'box': ['ochre', 'teal', 'paper', 'red']}
CACHE = {}
# the ledge in the picture is crowded with dark bottles and pale tins
LEDGE = {'bottle': ['dkglass', 'black', 'amber', 'black'], 'jar': ['tin', 'white', 'black', 'tin'],
         'tin': ['tin', 'tin', 'black', 'ochre'], 'bowl': ['white'], 'box': ['ochre']}


def vessel(g, m, kind, at, r, h, key):
    """Instanced bottle, jar, tin, bowl and carton assets."""
    hh = .1
    name = (kind, key)
    if name not in CACHE:
        if kind == 'box':
            ob = box(g, 'Carton', (0, 0, 0), (.1, .1, .1), m[key], .006, None, 2)
        else:
            ob = lathe(g, kind.title(), (0, 0, 0), vessel_parts(kind, .03, hh), m[key], 16)
        CACHE[name] = ob
    else:
        ob = instance(g, CACHE[name])
    if kind == 'box':
        ob.scale = (2*r/.1, 2*r/.1, h/.1)
        ob.location = L(g, (at[0], at[1], at[2]+h/2))
    else:
        ob.scale = (r/.03, r/.03, h/hh)
        ob.location = L(g, at)
    return ob


def row(ctx, m, S, key, x, floor_z, kinds, step, support, seed=1, maxr=.055, tall=.34, mats=None):
    """Fill a shelf so that the silhouette follows the object's mask."""
    rnd = random.Random(seed)
    g = obj(ctx, key)
    for u0, u1, vt, vb in S.columns(key, step):
        uc = (u0+u1)/2
        depth = x + rnd.uniform(-.035, .035)
        foot = S.at(uc, vb, 0, depth)
        zb = floor_z if floor_z is not None else foot[2]
        top = S.at(uc, vt, 0, depth)
        width = np.linalg.norm(S.at(u1, vb, 0, depth)-S.at(u0, vb, 0, depth))
        h = float(np.clip(top[2]-zb, .035, tall))
        r = float(np.clip(width*.46, .014, maxr))
        kind = kinds[rnd.randrange(len(kinds))]
        if h > .16 and 'bottle' in kinds:
            kind = 'bottle'
        vessel(g, m, kind, (depth, foot[1], zb), r, h, (mats or MATS)[kind][rnd.randrange(len((mats or MATS)[kind]))])
    if support:
        attach(g, support)
    return g


def stacks(g, m, at, r, n, h=.03):
    for i in range(n):
        vessel(g, m, 'bowl', (at[0], at[1], at[2]+i*h), r, h*1.05, 'white')
        ring(g, 'Blue rim', L(g, (at[0], at[1], at[2]+i*h+h*.9)), r*.985, .0035, m['stripe'], 2, 24, 6)


def small_things(ctx, m, S, ctr, cabs):
    top, ledge = .87, .98
    g = obj(ctx, 'bowls', (-1.0, 2.62, top))
    stacks(g, m, (-.98, 2.63, top), .105, 3, .028)
    attach(g, ctr)

    g = obj(ctx, 'hand_mirror', (-.88, 2.82, top))
    lo = S.span('hand_mirror', 2, .885)
    pts = [S.at(u, v, 2, .885) for u, v in [(125, 455), (134, 442), (156, 436), (178, 440), (186, 446),
                                           (224, 434), (228, 439), (190, 455), (184, 466), (164, 475), (138, 472)]]
    extrude(g, 'Wooden mirror back and handle', pts, (0, 0, -.015), m['woodlt'], .004)
    extrude(g, 'Mirror glass', [S.at(u, v, 2, .888) for u, v in
                               [(135, 455), (146, 444), (164, 442), (176, 449), (172, 462), (156, 468), (141, 465)]],
            (0, 0, -.005), m['mirror'])
    attach(g, ctr)

    for key, quads, z, h, mats in [
            ('tins_counter', [[(125, 432), (140, 427), (146, 437), (130, 443)],
                              [(146, 444), (160, 440), (164, 450), (150, 455)],
                              [(132, 448), (143, 445), (146, 453), (135, 456)]], top, .05, ['tin', 'paper', 'tin']),
            ('soaps_counter', [[(150, 419), (172, 411), (180, 418), (158, 427)],
                               [(172, 423), (188, 417), (191, 423), (176, 430)]], top, .03, ['ochre', 'teal']),
            ('soaps_far', [[(293, 326), (303, 320), (308, 324), (298, 331)],
                           [(309, 322), (317, 319), (323, 323), (314, 328)]], top, .045, ['ochre', 'red']),
            ('leaflets', [[(192, 401), (232, 390), (248, 396), (205, 408)],
                          [(226, 394), (268, 388), (279, 393), (240, 402)]], top, .006, ['paper', 'paper'])]:
        g = obj(ctx, key, S.at(*quads[0][0], 2, top))
        for i, q in enumerate(quads):
            extrude(g, 'Counter item', [S.at(u, v, 2, z+h+i*.0015) for u, v in q], (0, 0, -h-i*.0015),
                    m[mats[i]], .003)
        if key == 'leaflets':
            for q in quads:
                a, b, c, d = [S.at(u, v, 2, z+h+.004) for u, v in q]
                for f in (.3, .55, .75):
                    tb(g, 'Printed line', [a+(d-a)*f+(b-a)*.12, a+(d-a)*f+(b-a)*.85], .0025, m['ink'], 6)
        attach(g, ctr)

    g = obj(ctx, 'shaving_dish', (-.85, 4.15, top))
    extrude(g, 'Enamel tray', [S.at(u, v, 2, top+.03) for u, v in
                              [(226, 373), (252, 363), (276, 366), (278, 375), (250, 387), (232, 383)]],
            (0, 0, -.03), m['white'], .01)
    c = S.at(254, 373, 2, top+.03)
    vessel(g, m, 'bowl', c, .06, .045, 'white')
    tb(g, 'Shaving brush', [c+np.array([.02, -.12, .015]), c+np.array([.02, -.02, .03])], .013, m['amber'])
    attach(g, ctr)

    g = obj(ctx, 'tin_green', (-1.05, 3.75, top))
    cy(g, 'Tin body', (-1.05, 3.75, top+.028), .055, .056, m['tin'], b=.003)
    cy(g, 'Green lid', (-1.05, 3.75, top+.066), .058, .022, m['teal'], b=.004)
    attach(g, ctr)

    g = obj(ctx, 'plates_stack', (-.68, 6.42, top))
    stacks(g, m, (-.68, 6.42, top), .10, 4, .028)
    attach(g, ctr)

    g = obj(ctx, 'jar_large', (-.84, 6.5, top))
    la(g, 'Tall jar of tonic', (-.84, 6.5, top), [(0, .06), (.01, .068), (.25, .068), (.28, .05)], m['dkglass'])
    la(g, 'Glass shoulder and lid', (-.84, 6.5, top+.28), [(0, .05), (.015, .055), (.035, .04), (.05, .015)], m['tin'])
    attach(g, ctr)

    row(ctx, m, S, 'bottles_shelf_near', -1.09, ledge, ['bottle', 'jar', 'jar', 'tin'], 9, ctr, 3, .045, .25, mats=LEDGE)
    row(ctx, m, S, 'bottles_shelf_far', -1.06, ledge, ['bottle', 'bottle', 'jar'], 11, ctr, 5, .055, .27, mats=LEDGE)
    crowd = obj(ctx, 'Small flasks and tins on the ledge', inferred=True)
    rnd = random.Random(31)
    y = 2.5
    while y < 6.4:
        kind = rnd.choice(['bottle', 'jar', 'bottle', 'tin'])
        r = rnd.uniform(.017, .028)
        h = rnd.uniform(.09, .15) if kind == 'bottle' else rnd.uniform(.045, .08)
        vessel(crowd, m, kind, (-1.155+rnd.uniform(-.012, .02), y, ledge), r, h,
               MATS[kind][rnd.randrange(4 if kind != 'bottle' else 2)])
        y += rnd.uniform(.055, .12)
    attach(crowd, ctr)

    g = obj(ctx, 'bottle_shelf_mid', (-1.05, 4.2, ledge))
    foot = S.at(219, 366, 2, ledge)
    vessel(g, m, 'bottle', (-1.05, 4.2, ledge), .04, .2, 'amber')
    attach(g, ctr)

    near, c2, c3 = cabs
    g = obj(ctx, 'bottles_cabinet_1', (-1.05, 3.28, 1.606))
    vessel(g, m, 'bottle', (-1.06, 3.3, 1.606), .065, .27, 'dkglass')
    for y, r, h, k in [(3.12, .033, .12, 'amber'), (3.18, .03, .09, 'clear'), (3.37, .033, .13, 'dkglass'),
                       (3.43, .028, .1, 'amber'), (3.25, .03, .08, 'clear')]:
        vessel(g, m, 'bottle', (-1.02, y, 1.606), r, h, k)
    attach(g, near)
    g = obj(ctx, 'bowls_cabinet', (-1.06, 3.28, 1.267))
    stacks(g, m, (-1.06, 3.28, 1.267), .15, 2, .09)
    attach(g, near)
    row(ctx, m, S, 'jars_cabinet', -1.06, None, ['jar'], 6, c3, 9, .045, .12)
    g = obj(ctx, 'boxes_cabinet', (-1.05, 2.66, 1.35))
    for quad, key in [([(76, 236), (97, 237), (104, 243), (120, 248), (120, 251), (76, 251)], 'teal'),
                      ([(85, 315), (96, 315), (97, 320), (120, 320), (120, 330), (85, 330)], 'wood')]:
        extrude(g, 'Folded carton', [S.at(u, v, 0, -.975) for u, v in quad], (-.13, 0, 0), m[key], .003)
    attach(g, near)

    g = obj(ctx, 'globe', (-1.07, 4.23, 1.91))
    cy(g, 'Globe foot', (-1.07, 4.23, 1.92), .05, .02, m['wood'], b=.004)
    cy(g, 'Globe stem', (-1.07, 4.23, 1.945), .009, .04, m['brass'])
    bl(g, 'Globe sphere', (-1.07, 4.23, 2.045), (.14, .14, .14), m['globe'], n=20, rings=14)
    ring(g, 'Meridian', L(g, (-1.07, 4.23, 2.045)), .08, .006, m['brass'], 0)


# ------------------------------------------------------------------ seating and floor furniture
def sofa(ctx, m, S, floor):
    g = obj(ctx, 'sofa', (.62, 9.5, 0))
    f = m['sofa']
    bx(g, 'Sofa base', (-.47, 9.08, .06), (1.68, 9.9, .34), f, .045)
    bx(g, 'Back frame', (-.49, 9.66, .3), (1.69, 9.935, .93), f, .09)
    for i in range(3):
        a = -.45+i*.68
        bx(g, 'Seat cushion', (a, 9.0, .32), (a+.675, 9.68, .50), f, .065)
        bx(g, 'Back cushion', (a+.005, 9.55, .49), (a+.67, 9.72, .94), f, .075)
    for x in (-.51, 1.71):
        tb(g, 'Curved arm', [(x, 9.02, .1), (x, 8.99, .5), (x, 9.08, .65), (x, 9.3, .68), (x, 9.8, .68)],
           .055, f, 12)
    for x in (-.4, 1.6):
        for y in (9.14, 9.82):
            cy(g, 'Foot', (x, y, .035), .035, .07, m['wood'])


def waiting_chair(ctx, m, S):
    g = obj(ctx, 'armchair_waiting', (-.22, 7.75, 0))
    f = m['sofa']
    bx(g, 'Seat base', (-.47, 7.48, .08), (.03, 8.05, .36), f, .05)
    bx(g, 'Cushion', (-.39, 7.54, .34), (.02, 7.99, .46), f, .05)
    bx(g, 'Back', (-.50, 7.48, .34), (-.36, 8.05, .72), f, .065)
    for y in (7.48, 8.05):
        tb(g, 'Bent wooden arm', [(-.46, y, .66), (-.25, y, .69), (-.08, y, .64), (.02, y, .52), (.02, y, .36)],
           .032, m['chest'], 10)
        bx(g, 'Arm panel', (-.45, y-.02, .3), (-.0, y+.02, .5), f, .012)
    for x in (-.43, -.03):
        for y in (7.53, 8.0):
            cy(g, 'Leg', (x, y, .045), .024, .09, m['wood'])


def side_table(ctx, m):
    g = obj(ctx, 'side_table', (.86, 7.9, 0))
    cy(g, 'Round top', (.86, 7.9, .53), .24, .045, m['chest'], b=.01, n=32)
    cy(g, 'Under tier', (.86, 7.9, .2), .17, .025, m['chest'], b=.006)
    for i in range(4):
        a = tau*i/4+.6
        tb(g, 'Turned leg', [(.86+.16*cos(a), 7.9+.16*sin(a), .52), (.86+.13*cos(a), 7.9+.13*sin(a), .25),
                             (.86+.18*cos(a), 7.9+.18*sin(a), 0)], .022, m['chest'])
    bx(g, 'Magazine', (.75, 7.8, .553), (.95, 8.0, .565), m['paper'], .002)


def brown_chair(ctx, m):
    g = obj(ctx, 'chair_brown', (2.42, 3.45, 0))
    f = Vector((-.55, .84, 0)).normalized()
    s = Vector((f.y, -f.x, 0))
    ang = atan2(f.y, f.x)
    O = g.location.copy()
    def P(u, v, z):
        return O + f*u + s*v + Vector((0, 0, z))
    def block(name, u, v, z, dims, mat, bevel, tilt=0):
        return box(g, name, P(u, v, z)-O, dims, mat, bevel, (0, tilt, ang), 3)
    block('Seat cushion', .03, 0, .47, (.54, .56, .13), m['brownfab'], .06)
    block('Seat rail', .02, 0, .38, (.52, .54, .075), m['wood'], .012)
    half = [(.215, .44), (.232, .72), (.228, .93), (.205, 1.03), (.15, 1.085), (.07, 1.108)]
    outline = [(v, z) for v, z in half] + [(0, 1.113)] + [(-v, z) for v, z in half[::-1]]
    lean = lambda z: -.265-(z-.44)*.21
    extrude(g, 'Padded back', [P(lean(z)-.045, v, z) for v, z in outline], f*.095, m['brownfab'], .038, True)
    tb(g, 'Back piping', [P(lean(z)+.035, v*.94, z-.012) for v, z in outline], .006, m['wood'], 6)
    for v in (-.31, .31):
        tb(g, 'Arm rest', [P(-.33, v*.8, .72), P(-.18, v, .70), P(.08, v, .72), P(.22, v, .69), P(.26, v, .6)],
           .03, m['chest'], 10)
        tb(g, 'Arm post', [P(.26, v, .6), P(.22, v*.92, .48), P(.24, v*.9, .38)], .025, m['chest'])
        tb(g, 'Front leg', [P(.24, v*.86, .4), P(.29, v*.9, 0)], .028, m['wood'])
        tb(g, 'Rear leg', [P(-.23, v*.82, .4), P(-.36, v*.86, 0)], .028, m['wood'])


def trolley(ctx, m):
    g = obj(ctx, 'trolley', (1.32, 2.68, 0))
    x0, x1, y0, y1 = 1.08, 1.54, 2.47, 2.91
    for x in (x0, x1):
        for y in (y0, y1):
            cy(g, 'Upright', (x, y, .50), .011, .92, m['nickel'], n=10)
            cy(g, 'Castor', (x, y, .032), .032, .024, m['rubber'], FRONT, .004, 14)
    for z in (.14, .31, .47, .63, .79, .88):
        bx(g, 'Tray floor', (x0, y0, z), (x1, y1, z+.012), m['trolley'], .002)
        for lo, hi in [((x0-.012, y0-.012), (x1+.012, y0+.008)), ((x0-.012, y1-.008), (x1+.012, y1+.012)),
                       ((x0-.012, y0+.008), (x0+.008, y1-.008)), ((x1-.008, y0+.008), (x1+.012, y1-.008))]:
            bx(g, 'Tray lip', (lo[0], lo[1], z), (hi[0], hi[1], z+(.075 if z > .85 else .095 if z > .2 else .06)), m['trolley'], .007)
    for y in (y0, y1):
        tb(g, 'Handle', [(x0, y, .94), (x0, y, 1.0), (x0+.06, y, 1.02), (x0+.1, y, .96)], .008, m['nickel'])

    items = obj(ctx, 'cart_items', (1.3, 2.68, .892))
    cy(items, 'Lying tonic tin', (1.255, 2.63, .945), .052, .19, m['green'], SIDE, .008)
    cy(items, 'Tin label', (1.255, 2.63, .945), .0535, .07, m['paper'], SIDE, .002)
    cy(items, 'Tin cap', (1.357, 2.63, .945), .022, .02, m['nickel'], SIDE, .003)
    cy(items, 'Lying bottle', (1.40, 2.63, .93), .037, .16, m['clear'], SIDE, .01)
    cy(items, 'Bottle neck', (1.50, 2.63, .93), .015, .05, m['nickel'], SIDE, .003)
    bx(items, 'Folded cloth', (1.15, 2.70, .892), (1.5, 2.86, .925), m['towel'], .012)
    attach(items, g)


def chest(ctx, m, S):
    g = obj(ctx, 'chest_drawers', (2.86, 6.62, 0))
    x0, x1, y0, y1 = 2.70, 3.03, 6.13, 7.13
    bx(g, 'Carcase', (x0, y0, .17), (x1, y1, 1.035), m['chest'], .006)
    bx(g, 'Top', (x0-.035, y0-.035, 1.035), (x1+.005, y1+.035, 1.075), m['chest'], .008)
    bx(g, 'Apron', (x0-.008, y0, .17), (x0+.02, y1, .23), m['chest'], .006)
    for y in (y0+.04, y1-.04):
        for x in (x0+.03, x1-.04):
            la(g, 'Turned foot', (x, y, 0), [(0, .02), (.08, .03), (.17, .04)], m['chest'], 12)
    zs = np.linspace(.25, 1.02, 6)
    for i in range(5):
        ys = np.linspace(y0+.02, y1-.02, 5)
        for j in range(4):
            bx(g, 'Drawer gap', (x0-.003, ys[j]+.003, zs[i]+.003), (x0+.001, ys[j+1]-.003, zs[i+1]-.003),
               m['black'])
            bx(g, 'Small drawer', (x0-.016, ys[j]+.008, zs[i]+.008), (x0+.004, ys[j+1]-.008, zs[i+1]-.008),
               m['chest'], .004)
            bl(g, 'Ivory knob', (x0-.028, (ys[j]+ys[j+1])/2, (zs[i]+zs[i+1])/2), (.03, .03, .03),
               m['cream'], n=10, rings=7)

    st = obj(ctx, 'statue', (2.79, 6.38, 1.075))
    y = 6.38
    cy(st, 'Figurine plinth', (2.8, y, 1.095), .07, .04, m['gold'], b=.006)
    la(st, 'Body', (2.8, y, 1.115), [(0, .03), (.04, .065), (.1, .055), (.14, .025)], m['gold'])
    bl(st, 'Big head', (2.8, y, 1.34), (.15, .17, .16), m['gold'])
    bl(st, 'Muzzle', (2.73, y, 1.31), (.07, .09, .06), m['gold'])
    for s in (-1, 1):
        bl(st, 'Round ear', (2.81, y+s*.085, 1.425), (.04, .085, .085), m['gold'])
        tb(st, 'Arm', [(2.8, y+s*.05, 1.23), (2.76, y+s*.1, 1.19), (2.74, y+s*.13, 1.25)], .016, m['gold'])
    attach(st, g)
    cup = obj(ctx, 'cup_chest', (2.87, 6.95, 1.075))
    la(cup, 'White cup', (2.87, 6.95, 1.075), [(0, .03), (.005, .038), (.085, .042), (.088, .036), (.02, .03)],
       m['white'])
    ring(cup, 'Cup handle', L(cup, (2.87, 6.905, 1.12)), .022, .006, m['white'], 0, 20, 6)
    attach(cup, g)
    return g


def small_floor(ctx, m, S, floor, right):
    g = obj(ctx, 'towel_rail', (2.8, 7.62, 0))
    for y in (7.42, 7.92):
        tb(g, 'Stand upright', [(2.79, y, 0.02), (2.79, y, .74)], .016, m['cream'])
        bx(g, 'Stand foot', (2.66, y-.022, 0), (2.93, y+.022, .03), m['cream'], .006)
    for z in (.73, .45):
        tb(g, 'Cross bar', [(2.79, 7.42, z), (2.79, 7.92, z)], .014, m['cream'])
    bx(g, 'Hung towel', (2.76, 7.5, .42), (2.82, 7.72, .75), m['white'], .02)

    g = obj(ctx, 'radiator', (2.9, 8.45, 0))
    y = 7.92
    while y < 9.14:
        bx(g, 'Cast column', (2.85, y, .08), (3.02, y+.085, .90), m['iron'], .035)
        y += .098
    for z in (.18, .78):
        tb(g, 'Header pipe', [(2.9, 7.9, z), (2.9, 9.16, z)], .03, m['iron'], 10)
    for yy in (7.96, 9.05):
        bx(g, 'Foot', (2.84, yy, 0), (2.95, yy+.06, .09), m['iron'], .008)
    tb(g, 'Feed pipe', [(2.9, 9.14, .18), (2.95, 9.25, .12), (2.95, 9.25, 0)], .022, m['iron'])

    g = obj(ctx, 'shelf_books', (RIGHT, 8.0, 1.2))
    bx(g, 'Shelf board', (2.83, 7.55, 1.45), (RIGHT, 8.55, 1.48), m['woodlt'], .004)
    bx(g, 'Rack back', (3.02, 7.65, 1.18), (RIGHT, 8.45, 1.45), m['woodlt'], .004)
    bx(g, 'Rack lip', (2.91, 7.65, 1.18), (2.93, 8.45, 1.33), m['woodlt'], .004)
    bx(g, 'Rack floor', (2.91, 7.65, 1.18), (3.02, 8.45, 1.2), m['woodlt'], .003)
    rnd = random.Random(8)
    y = 7.62
    while y < 8.3:
        w = rnd.uniform(.035, .065)
        bx(g, 'Book', (2.88, y, 1.48), (3.04, y+w-.004, 1.48+rnd.uniform(.19, .29)),
           m[rnd.choice(['red', 'ink', 'ochre', 'teal', 'paper', 'woodlt'])], .004)
        y += w
    bx(g, 'Paper bundle', (2.93, 7.72, 1.2), (3.01, 8.3, 1.4), m['paper'], .02, (0, .1, 0))
    for yy in (7.7, 8.4):
        extrude(g, 'Shelf bracket', [(RIGHT, yy, 1.45), (2.9, yy, 1.45), (RIGHT, yy, 1.34)], (0, .025, 0),
                m['woodlt'], .002)
    attach(g, right)

    g = obj(ctx, 'broom', (2.9, 5.28, 0))
    a, b = S.at(804, 252, 0, 3.02), S.at(771, 388, 0, 2.88)
    d = b-a
    foot = b + d*((.14-b[2])/d[2])
    tb(g, 'Long handle', [a, b, foot], .016, m['woodlt'], 10)
    bx(g, 'Broom head', (foot[0]-.05, foot[1]-.14, .08), (foot[0]+.05, foot[1]+.14, .15), m['woodlt'], .012)
    bx(g, 'Bristles', (foot[0]-.045, foot[1]-.13, 0), (foot[0]+.045, foot[1]+.13, .085), m['straw'], .012)

    for key, y0, y1, z0, z1 in [('towel_right_1', 4.62, 4.83, .40, .95), ('towel_right_2', 4.14, 4.44, .42, .95)]:
        g = obj(ctx, key, (3.0, (y0+y1)/2, z0))
        mid = (y0+y1)/2
        x = RIGHT-.05
        outline = [(x, mid-.025, z1), (x, mid+.025, z1), (x, mid+.07, z1-.12), (x, y1, z1-.3), (x, y1-.015, z0+.02),
                   (x, mid, z0), (x, y0+.01, z0+.04), (x, y0, z1-.28), (x, mid-.07, z1-.1)]
        extrude(g, 'Hanging towel', outline, (-.028, 0, 0), m['towel'], .012)
        for off in (-.04, .035):
            tb(g, 'Fold', [(x-.03, mid+off*.4, z1-.08), (x-.038, mid+off, z1-.3), (x-.035, mid+off*1.3, z0+.05)],
               .014, m['towel'])
        cy(g, 'Towel peg', (RIGHT-.03, mid, z1-.015), .014, .06, m['brass'], SIDE, .002)
        attach(g, right)

    g = obj(ctx, 'towel_left', (-.48, 6.72, .3))
    pts = [S.at(u, v, 1, 6.645) for u, v in [(367, 305), (374, 303), (379, 322), (386, 350), (388, 378),
                                            (380, 380), (372, 362), (367, 340)]]
    extrude(g, 'Hanging towel', pts, (0, .035, 0), m['towel'], .012)
    for u0, u1 in ((372, 377), (376, 384)):
        tb(g, 'Towel fold', [S.at(u0, 307, 1, 6.64), S.at((u0+u1)/2+1, 340, 1, 6.635), S.at(u1, 377, 1, 6.64)],
           .013, m['towel'], 8)
    bx(g, 'Towel ring arm', (-.55, 6.655, .9), (-.43, 6.695, .93), m['brass'], .002)
    attach(g, bpy.data.objects['pillar_left'])

    for key, quad, z in [('floor_inlay_near', [(345, 529), (556, 524), (521, 457), (378, 458)], .006),
                         ('floor_inlay_far', [(352, 463), (528, 461), (503, 410), (384, 411)], .0065)]:
        pts = [S.at(u, v, 2, z) for u, v in quad]
        pts = [np.array([max(p[0], -.52), p[1], z]) for p in pts]
        g = obj(ctx, key, np.mean(pts, axis=0))
        extrude(g, 'Encaustic tile bed', pts, (0, 0, -.006), m['inlay'])
        a, b, c, d = pts
        nu, nv = 10, 10
        for i in range(nu):
            for j in range(nv):
                def at(s, t):
                    return (a*(1-s)+b*s)*(1-t) + (d*(1-s)+c*s)*t
                q = at((i+.5)/nu, (j+.5)/nv)
                w = np.linalg.norm(b-a)/nu*.44
                key2 = 'woodlt' if (i+j) % 2 else 'inlaydark'
                extrude(g, 'Tile motif', [q+(w, 0, .0012), q+(0, w, .0012), q+(-w, 0, .0012), q+(0, -w, .0012)],
                        (0, 0, -.001), m[key2])
                for du, dv in ((-.38, -.38), (.38, .38), (-.38, .38), (.38, -.38)):
                    q2 = at((i+.5+du)/nu, (j+.5+dv)/nv)
                    extrude(g, 'Tile corner', [q2+(w*.3, 0, .0012), q2+(0, w*.3, .0012), q2+(-w*.3, 0, .0012),
                                               q2+(0, -w*.3, .0012)], (0, 0, -.001), m['woodlt'])
        for p, q in ((a, b), (b, c), (c, d), (d, a)):
            tb(g, 'Inlay border', [p, q], .006, m['woodlt'], 6)
        attach(g, floor)

    g = obj(ctx, 'doormat', (-.5, 4.4, 0))
    pts = [S.at(u, v, 2, .02) for u, v in [(320, 537), (372, 537), (374, 492), (345, 492)]]
    extrude(g, 'Rubber mat', pts, (0, 0, -.015), m['rubber'], .004)
    a, b, c, d = pts
    for i in range(1, 9):
        t = i/9
        tb(g, 'Rib', [a+(b-a)*t, d+(c-d)*t], .006, m['rubber'], 6)
    attach(g, floor)


# ------------------------------------------------------------------ right hand furniture
def right_side(ctx, m, S, photo, right):
    g = obj(ctx, 'display_counter', (1.7, 1.56, 0))
    x0, x1, y0, y1 = .83, 2.62, 1.22, 1.88
    for x in (x0+.03, x1-.03):
        for y in (y0+.03, y1-.03):
            bx(g, 'Counter post', (x-.028, y-.028, 0), (x+.028, y+.028, .90), m['wood'], .005)
    bx(g, 'Base cupboard', (x0+.03, y0+.03, .06), (x1-.03, y1-.03, .60), m['wood'], .008)
    bx(g, 'Display floor', (x0+.03, y0+.03, .66), (x1-.03, y1-.03, .69), m['dado'], .002)
    for lo, hi in [((x0, y0), (x1, y0+.05)), ((x0, y1-.05), (x1, y1)), ((x0, y0+.05), (x0+.05, y1-.05)),
                   ((x1-.05, y0+.05), (x1, y1-.05))]:
        bx(g, 'Top frame', (lo[0], lo[1], .88), (hi[0], hi[1], .93), m['wood'], .006)
        bx(g, 'Lower frame', (lo[0], lo[1], .60), (hi[0], hi[1], .66), m['wood'], .005)
    bx(g, 'Solid till shelf', (1.88, y0+.05, .88), (x1-.05, y1-.05, .929), m['wood'], .003)
    bx(g, 'Top pane', (x0+.05, y0+.05, .915), (1.88, y1-.05, .921), m['glass'])
    bx(g, 'Front pane', (x0+.06, y0+.006, .66), (x1-.06, y0+.012, .88), m['glass'])
    bx(g, 'Back pane', (x0+.06, y1-.012, .66), (x1-.06, y1-.006, .88), m['glass'])
    bx(g, 'Mid post', (1.86, y1-.05, .66), (1.91, y1, .88), m['wood'], .004)
    for x, y, key in [(1.12, 1.6, 'green'), (1.38, 1.45, 'ochre'), (1.6, 1.66, 'paper')]:
        bx(g, 'Displayed box', (x-.1, y-.07, .69), (x+.1, y+.07, .73), m[key], .006)
    bl(g, 'Displayed sponge', (1.22, 1.76, .72), (.07, .07, .06), m['straw'])
    newspapers(ctx, m, S, photo, g)

    r = obj(ctx, 'cash_register', (2.1, 1.48, .93))
    x = 1.94
    def on(px, plane=x):
        return S.at(px[0], px[1], 0, plane)
    panel = [(1080, 488), (1081, 312), (1086, 307), (1104, 308), (1109, 335), (1127, 345), (1150, 368),
             (1158, 383), (1169, 396), (1168, 430), (1180, 440), (1209, 449), (1211, 489), (1190, 495), (1120, 493)]
    pts = [on(p) for p in panel]
    pts = [np.array([x, p[1], max(.93, p[2])]) for p in pts]
    extrude(r, 'Engraved side casting', pts, (.035, 0, 0), m['regface'], .005)
    extrude(r, 'Far side casting', [np.array([x+.31, p[1], min(1.19, p[2])]) for p in pts], (.035, 0, 0), m['register'], .005)
    ymax, ymin = max(p[1] for p in pts), min(p[1] for p in pts)
    bx(r, 'Drawer case', (1.975, ymin, .93), (2.28, ymax-.02, 1.075), m['register'], .01)
    bx(r, 'Drawer front', (1.99, ymin-.012, .945), (2.27, ymin, 1.05), m['register'], .005)
    bx(r, 'Drawer panel', (2.02, ymin-.018, .965), (2.24, ymin-.01, 1.03), m['register'], .006)
    tb(r, 'Drawer pull', [(2.07, ymin-.02, 1.0), (2.09, ymin-.042, .995), (2.17, ymin-.042, .995),
                          (2.19, ymin-.02, 1.0)], .007, m['brass'])
    bx(r, 'Works housing', (1.985, yk_ if False else ymin+.19, 1.07), (2.26, ymax-.06, 1.19), m['register'], .012)
    bx(r, 'Black till ledge', (1.975, ymin, 1.075), (2.28, ymin+.14, 1.092), m['regdark'], .003)
    hood = [(1109, 338), (1140, 330), (1175, 332), (1205, 342), (1232, 362), (1248, 386), (1250, 402),
            (1168, 402), (1150, 368), (1127, 346)]
    extrude(r, 'Domed hood', [on(p, 1.975) for p in hood], (.19, 0, 0), m['register'], .022)
    ring(r, 'Hood medallion', L(r, on((1170, 360), 1.962)), .032, .004, m['register'], 0, 28, 6)
    bl(r, 'Hood lock', on((1190, 385), 1.965), (.016, .022, .022), m['regdark'])
    # key bank facing the near end, three stepped rows running into the casting
    yk = on((1180, 420), 1.97)[1]
    bx(r, 'Key bed', (1.975, yk, 1.09), (2.27, yk+.12, 1.14), m['regdark'], .008)
    for j in range(3):
        y, z = yk-.012+j*.034, 1.128+j*.028
        tb(r, 'Key bar', [(1.975, y, z), (2.265, y, z)], .006, m['register'], 8)
        for i in range(8):
            xk = 1.99+i*.037
            cy(r, 'Key stem', (xk, y-.008, z+.006), .0035, .026, m['nickel'], n=6)
            cy(r, 'Ivory key', (xk, y-.01, z+.02), .011, .008, m['cream'], None, .002, 10)
    # indicator window on top
    a, b = on((1104, 306), 1.99), on((1190, 332), 1.99)
    y0, y1, z0, z1 = b[1], a[1], b[2], a[2]+.006
    bx(r, 'Indicator glass', (1.995, y0+.008, z0), (2.005, y1-.008, z1-.01), m['teal'], .002)
    for lo, hi in [((y0, z1-.012), (y1, z1)), ((y0, z0-.012), (y1, z0+.004)), ((y0, z0), (y0+.012, z1)),
                   ((y1-.012, z0), (y1, z1)), ((y0+(y1-y0)*.34, z0), (y0+(y1-y0)*.34+.01, z1))]:
        bx(r, 'Indicator frame', (1.983, lo[0], lo[1]), (2.02, hi[0], hi[1]), m['regface'], .003)
    bx(r, 'Indicator back', (2.006, y0, z0-.02), (2.12, y1, z1), m['register'], .01)
    # relief on the near casting: beaded borders, a medallion and leaf scrolls
    def chain(path, size=.0085, step=.013):
        for p0, p1 in zip(path, path[1:]):
            q0, q1 = on(p0, x-.001), on(p1, x-.001)
            k = max(1, int(np.linalg.norm(q1-q0)/step))
            for i in range(k):
                bl(r, 'Cast bead', q0+(q1-q0)*i/k, (.006, size, size), m['regface'], n=8, rings=5)
    chain([(1085, 482), (1086, 316), (1101, 314), (1104, 340), (1123, 351), (1145, 374), (1161, 398), (1160, 434),
           (1203, 454), (1204, 484), (1190, 488), (1085, 482)])
    for cu, cv, ru, rv, n in [(1124, 405, 30, 36, 34), (1124, 405, 20, 25, 20)]:
        chain([(cu+ru*cos(tau*i/n), cv+rv*sin(tau*i/n)) for i in range(n+1)], .009, .012)
    for cu, cv, r0, turn in [(1124, 405, 14, 1), (1096, 350, 9, -1), (1100, 460, 10, 1), (1145, 462, 11, -1),
                             (1185, 468, 9, 1), (1108, 375, 7, 1), (1165, 448, 7, -1)]:
        tb(r, 'Leaf scroll', [on((cu+r0*(1-i/30)*cos(turn*i*.45), cv+r0*(1-i/30)*sin(turn*i*.45)), x-.002)
                              for i in range(26)], .0032, m['regface'], 6)
    attach(r, g)

    c = obj(ctx, 'cabinet_right', (2.85, 1.55, 0))
    ya, yb, x0 = 1.02, 1.83, 2.645
    bx(c, 'Back', (3.02, ya, 0), (RIGHT, yb, 2.0), m['wood'])
    for y in (ya, yb-.035):
        bx(c, 'Side', (x0, y, 0), (3.02, y+.035, 1.99), m['wood'], .004)
    for z0, z1 in ((.06, .12), (.84, .9), (1.88, 1.94)):
        bx(c, 'End rail', (x0+.03, ya-.012, z0), (3.0, ya+.002, z1), m['woodlt'], .004)
    for xx in (x0+.005, 2.96):
        bx(c, 'End stile', (xx, ya-.012, .06), (xx+.055, ya+.002, 1.94), m['woodlt'], .004)
    bx(c, 'Base doors', (x0+.01, ya+.035, .05), (3.02, yb-.035, .88), m['wood'], .006)
    for z in (.88, 1.12, 1.33, 1.56):
        bx(c, 'Shelf', (x0, ya+.035, z), (3.02, yb-.035, z+.028), m['wood'], .003)
    bx(c, 'Drawer rail', (x0, ya+.035, 1.56), (3.02, yb-.035, 1.68), m['wood'], .003)
    for y in (1.12, 1.46):
        bx(c, 'Little drawer', (x0-.012, y, 1.575), (x0, y+.3, 1.665), m['woodlt'], .004)
        bl(c, 'Knob', (x0-.022, y+.15, 1.62), (.025, .03, .03), m['brass'])
    y = ya+.05
    while y < yb-.07:
        bx(c, 'Fluted panel board', (x0+.03, y, 1.68), (x0+.06, y+.052, 1.95), m['wood'], .012)
        y += .058
    arch = [(x0, ya, 1.93), (x0, yb, 1.93)]
    for i in range(13):
        t = i/12
        arch.append((x0, yb-(yb-ya)*t, 1.99+.17*sin(pi*t)**.7))
    extrude(c, 'Arched crest', arch, (.34, 0, 0), m['wood'], .008)
    bx(c, 'Crest cornice', (x0-.03, ya, 1.93), (3.04, yb+.02, 1.975), m['wood'], .012)

    items = obj(ctx, 'bottles_cabinet_right', (2.76, 1.72, 1.148))
    rnd = random.Random(12)
    for z in (1.148, 1.358):
        y = 1.42
        while y < 1.76:
            h = rnd.uniform(.07, .14)
            kind = rnd.choice(['jar', 'bottle', 'tin'])
            vessel(items, m, kind, (2.73+rnd.random()*.05, y, z), .032, h, MATS[kind][rnd.randrange(3 if kind != 'jar' else 4) % len(MATS[kind])])
            y += .072
    for k in range(5):  # dark tins crowded on the shelf below
        vessel(items, m, 'jar', (2.70, 1.47+k*.07, .908), .033, .17, ['tin', 'teal', 'amber', 'tin', 'clear'][k] if False else 'teal' if k % 2 else 'tin')
    attach(items, c)

    sh = obj(ctx, 'shelf_right', (RIGHT, 2.05, 1.4))
    plane = 2.88
    def on(u, v):
        return S.at(u, v, 0, plane)
    def board(name, quad):
        extrude(sh, name, [on(u, v) for u, v in quad], (RIGHT-plane, 0, 0), m['woodlt'], .003)
    mk = S.mask('shelf_right')
    cols = np.nonzero(mk.any(0))[0]
    u0, u1 = cols.min(), cols.max()+1
    rows_ = np.nonzero(mk[:, int(u1-4)])[0]
    bands = np.split(rows_, np.nonzero(np.diff(rows_) > 2)[0]+1)
    for b in bands:
        board('Little shelf', [(u0, b.min()), (u1, b.min()), (u1, b.max()+1), (u0, b.max()+1)])
    vs = np.nonzero(mk[:, u0+1])[0]
    board('Shelf upright', [(u0, vs.min()), (u0+4, vs.min()), (u0+4, vs.max()), (u0, vs.max())])
    attach(sh, right)
    items = obj(ctx, 'bottles_shelf_right', (2.9, 2.05, 1.45))
    mk = S.mask('bottles_shelf_right')
    rows_ = np.nonzero(mk.any(1))[0]
    for k, b in enumerate(np.split(rows_, np.nonzero(np.diff(rows_) > 2)[0]+1)):
        us = np.nonzero(mk[b].any(0))[0]
        a0, a1 = us.min(), us.max()+1
        foot, top = on((a0+a1)/2, b.max()+1), on((a0+a1)/2, b.min())
        width = np.linalg.norm(on(a1, b.max())-on(a0, b.max()))
        h = float(top[2]-foot[2])
        if k == 0:
            vessel(items, m, 'bottle', tuple(foot), float(width*.48), h, 'clear')
        else:
            for side in (-.25, .25):
                p_ = foot+np.array((0, side*width, 0))
                vessel(items, m, 'jar', tuple(p_), float(width*.26), h, 'tin' if k == 1 else 'white')
    attach(items, sh)


# ------------------------------------------------------------------ lamps and hardware
def lamps(ctx, m, S, ceiling, right):
    shade = material('Amber stained glass', (210, 166, 102), .18, glow=.95)
    shade2 = material('Pale opaline stained glass', (232, 196, 120), .22, glow=1.6)
    cache = []
    for key, pos, scale, watts in [('lamp_hanging_front', (-.43, 2.905, 1.954), 1.035, 9),
                                   ('lamp_hanging_back', (-.37, 5.66, 1.955), .97, 9)]:
        g = obj(ctx, key, pos)
        if not cache:
            prof = [(.0, .155), (.012, .153), (.05, .139), (.098, .122), (.142, .092), (.172, .058), (.188, .034)]
            cache.append(lathe(g, 'Stained glass shade', (0, 0, 0), prof, shade, 12))
            cache.append(lathe(g, 'Lower glass skirt', (0, 0, -.006), [(0, .12), (.02, .148)], shade2, 12))
            for i in range(12):
                a = tau*i/12
                pts = [(r*1.012*cos(a), r*1.012*sin(a), z) for z, r in prof]
                cache.append(tube(g, 'Leaded came', pts, .0045, m['iron'], 6))
                def on_shade(t, z):   # point on the glass at bay angle t (in bays) and height z
                    rr = float(np.interp(z, [p[0] for p in prof], [p[1] for p in prof]))*1.02
                    return (rr*cos(a+t*tau/12), rr*sin(a+t*tau/12), z)
                for side in (1, -1):
                    cache.append(tube(g, 'Leaf came', [on_shade(.5+side*u, z) for u, z in (
                        (.0, .012), (.22, .035), (.34, .065), (.22, .09), (.04, .105), (.13, .128), (.27, .122))],
                        .003, m['iron'], 6))
                cache.append(tube(g, 'Scalloped rim', [on_shade(u, .004+.014*sin(pi*u)) for u in
                                                       (0, .2, .4, .5, .6, .8, 1)], .0055, m['iron'], 6))
            for z, r in (prof[4],):
                cache.append(ring(g, 'Came band', (0, 0, z), r*1.012, .0045, m['iron'], 2, 36, 6))
            cache.append(ring(g, 'Rim came', (0, 0, .002), .157, .006, m['iron'], 2, 36, 6))
            cache.append(lathe(g, 'Brass cap', (0, 0, .18), [(0, .048), (.02, .038), (.035, .014)], m['brass']))
        else:
            for part in cache:
                instance(g, part)
        parts = list(g.children)
        for p in parts:
            p.location = p.location*scale
            p.scale = (scale,)*3
        top = pos[2]+.21*scale
        cy(g, 'Drop rod', (pos[0], pos[1], (top+HEIGHT)/2), .008, HEIGHT-top, m['iron'], n=8)
        cy(g, 'Ceiling rose', (pos[0], pos[1], HEIGHT-.012), .05, .024, m['iron'], b=.004)
        bulb = light(g, 'Warm bulb', (0, 0, -.035), None, watts*.32, .05, (1., .70, .38))

    g = obj(ctx, 'fan_ceiling', (-.15, 5.5, 2.62))
    c = np.array((-.15, 5.48, 2.62))
    for dy in (-.07, .07):
        for r in (.19, .13, .07):
            ring(g, 'Cage wire', L(g, c+(0, dy, 0)), r, .005, m['black'], 1, 36, 6)
    for i in range(16):
        a = tau*i/16
        tb(g, 'Cage spoke', [c+(.19*cos(a), -.07, .19*sin(a)), c+(.03*cos(a), -.085, .03*sin(a))], .0035,
           m['black'], 5)
        tb(g, 'Cage rim bar', [c+(.19*cos(a), -.07, .19*sin(a)), c+(.19*cos(a), .07, .19*sin(a))], .0035,
           m['black'], 5)
        tb(g, 'Rear spoke', [c+(.19*cos(a), .07, .19*sin(a)), c+(.05*cos(a), .08, .05*sin(a))], .0035,
           m['black'], 5)
    for i in range(4):
        a = tau*i/4+.4
        bl(g, 'Fan blade', c+(.085*cos(a), 0, .085*sin(a)), (.12, .018, .08), m['iron'], (0, -a, 0), 14, 8)
    cy(g, 'Motor', c+(0, .1, 0), .065, .12, m['black'], FRONT, .02)
    bpy.context.view_layer.update()
    turn = Matrix.Rotation(radians(48), 4, 'Z') @ Matrix.Rotation(radians(30), 4, 'X')
    pivot = Matrix.Translation(L(g, c))
    for part in list(g.children):
        part.matrix_basis = pivot @ turn @ pivot.inverted() @ part.matrix_basis
    hinge = c+np.array((turn @ Vector((0, .13, .03))).to_tuple())
    tb(g, 'Fan stem', [hinge, (hinge[0], hinge[1], HEIGHT)], .022, m['black'])
    cy(g, 'Fan ceiling foot', (hinge[0], hinge[1], HEIGHT-.01), .055, .02, m['black'], b=.004)

    g = obj(ctx, 'spotlight', (.12, 7.3, 2.47))
    tb(g, 'Arm', [(.12, 7.36, HEIGHT), (.12, 7.36, 2.52), (.12, 7.32, 2.48)], .012, m['black'])
    la(g, 'Lamp can', (.12, 7.27, 2.455), [(-.07, .065), (-.02, .06), (.06, .035), (.07, .02)], m['iron'],
       20, (radians(50), 0, radians(-25)))
    ring(g, 'Can lip', L(g, (.12, 7.23, 2.41)), .06, .008, m['cream'], 1, 24, 6)

    g = obj(ctx, 'tube_lamp', (1.2, 1.22, 2.11))
    a = S.at(745, -8, 1, 1.22)
    b = S.at(1222, 22, 1, 1.22)
    d = (b-a)/np.linalg.norm(b-a)
    rot = Vector(d).to_track_quat('Z', 'Y').to_euler()
    glow = material('Tube lamp diffuser', (228, 200, 130), .4, glow=.3)
    mid = (a+b)/2
    length = float(np.linalg.norm(b-a))
    cy(g, 'Nickel barrel', mid, .056, length-.14, m['chrome'], rot, .006, 24)
    cy(g, 'Glowing tube', mid+(0, -.038, -.026), .02, length-.18, glow, rot, .004, 16)
    bx(g, 'Brass reflector', (mid[0]-length*.47, 1.20, mid[2]+.028), (mid[0]+length*.47, 1.29, mid[2]+.055),
       m['brass'], .012, (0, float(atan2(-d[2], d[0])), 0))
    for off, mat in ((-.052, 'chrome'), (.05, 'brass')):
        tb(g, 'Rail', [a+(0, off, -.03), b+(0, off, -.03)], .009, m[mat], 8)
    for p, s in ((a, 1), (b, -1)):
        cy(g, 'End cup', p+d*s*.04, .072, .08, m['brass'], rot, .012, 28)
        ring(g, 'End ring', L(g, p+d*s*.085), .067, .009, m['chrome'], 0, 36, 8)
        tb(g, 'Hanger', [p+d*s*.05+(0, 0, .05), p+d*s*.05+(0, 0, HEIGHT-p[2])], .011, m['brass'])
    light(g, 'Tube glow', L(g, mid+(0, 0, -.11)), L(g, mid+(0, 0, -1)), 1.5, length*.8, (1., .76, .45), .07)

    opal = material('Frosted opal globe', (176, 168, 156), .22, glow=.0)
    for key, pos, r, watts, wm in [('lamp_wall_right', (2.80, 2.43, 1.89), .098, .25, .02),
                                   ('lamp_wall_mid', (2.91, 6.08, 1.89), .098, 9., .9)]:
        g = obj(ctx, key, pos)
        p = np.array(pos)
        mat = opal if key == 'lamp_wall_right' else material('Lit opal globe', (240, 214, 160), .3, glow=wm*.9)
        bl(g, 'Opal globe', p, (r*2, r*2, r*1.8), mat, n=24, rings=16)
        la(g, 'Globe gallery', p+(0, 0, -r*.98), [(0, .022), (.025, .058), (.04, .066)], m['brass'])
        def skin_(a, z):       # a point on the flattened globe at height z from its centre
            rr = r*1.012*max(0., 1-(z/(r*.9))**2)**.5
            return p+(rr*cos(a), rr*sin(a), z)
        for i in range(8):
            a = tau*i/8
            tb(g, 'Gallery petal', [skin_(a+d, r*z) for d, z in (
                (-.25, -.76), (-.34, -.45), (-.3, -.2), (-.08, -.12), (.08, -.12), (.3, -.2), (.34, -.45),
                (.25, -.76))], .0042, m['iron'], 6)
        dy = -.015 if key == 'lamp_wall_right' else .03
        wx = 3.014 if key == 'lamp_wall_right' else 3.043
        tb(g, 'Swan neck arm', [p+(0, 0, -r), p+(.005, dy*.3, -r-.09), p+(.08, dy*.8, -r-.11), p+(.15, dy, -r-.05),
                                (wx-.018, pos[1]+dy, pos[2]+.12)], .013, m['brass'], 10)
        cy(g, 'Wall boss', (wx-.022, pos[1]+dy, pos[2]+.12), .048, .044, m['brass'], SIDE, .008)
        light(g, 'Wall globe glow', L(g, p+(-r-.03, 0, .02)), None, watts, .05, (1., .72, .42))
        attach(g, right)

    for key, x, y, z0, z1, r, support in [('barber_pole', 2.94, 3.46, 1.37, 2.33, .047, right)]:
        pole(ctx, m, S, key, x, y, z0, z1, r, support, 0)
    pole(ctx, m, S, 'barber_pole_small', -.17, 9.89, 1.45, 2.24, .033, bpy.data.objects['wall_back'], 1)


def pole(ctx, m, S, key, x, y, z0, z1, r, support, axis):
    g = obj(ctx, key, (x, y, z0))
    la(g, 'Pole core', (x, y, z0+.1), [(0, r), (z1-z0-.2, r)], m['enamel'])
    turns = (z1-z0-.2)/.26
    for k, mat in ((0, m['red']), (2.1, m['stripe'])):
        pts = []
        for i in range(int(turns*16)+1):
            a = tau*i/16+k
            pts.append((x+r*cos(a), y+r*sin(a), z0+.1+(z1-z0-.2)*i/(turns*16)))
        tb(g, 'Spiral stripe', pts, r*.24, mat, 8)
    for z in (z0+.08, z1-.08):
        cy(g, 'Pole collar', (x, y, z), r*1.25, .05, m['brass'], b=.008)
    bl(g, 'Top finial', (x, y, z1-.01), (r*2.1, r*2.1, r*2.1), m['woodlt'])
    la(g, 'Bottom finial', (x, y, z0), [(0, r*.3), (.03, r*.9), (.065, r*.5)], m['brass'])
    wall = (RIGHT, y, 0) if axis == 0 else (x, BACK, 0)
    for z in (z0+.1, z1-.1):
        tb(g, 'Wall bracket', [(x, y, z), (wall[0], wall[1], z)], .012, m['iron'])
    attach(g, support)


# ------------------------------------------------------------------ unseen end of the room
def unseen(ctx, m):
    g = obj(ctx, 'Plain entrance end', inferred=True)
    bx(g, 'Near wall', (LEFT-WALL, REAR-WALL, 0), (RIGHT+WALL, REAR, HEIGHT), m['wall'])
    wainscot(g, m, 1, REAR, LEFT, RIGHT, 1)
    d = obj(ctx, 'Plain interior door', inferred=True)
    bx(d, 'Door leaf', (.4, REAR+.02, 0), (1.3, REAR+.05, 2.05), m['door'], .004)
    for lo, hi in [(.33, .4), (1.3, 1.37)]:
        bx(d, 'Jamb', (lo, REAR, 0), (hi, REAR+.07, 2.12), m['trim'], .005)
    bx(d, 'Head', (.33, REAR, 2.05), (1.37, REAR+.07, 2.12), m['trim'], .005)
    bl(d, 'Knob', (1.2, REAR+.085, 1.0), (.07, .07, .07), m['brass'])
    b = obj(ctx, 'Waiting bench by the door', inferred=True)
    bx(b, 'Bench seat', (1.6, REAR+.03, .42), (2.8, REAR+.45, .49), m['woodlt'], .012)
    bx(b, 'Bench back', (1.6, REAR+.03, .6), (2.8, REAR+.08, .95), m['woodlt'], .012)
    for x in (1.66, 2.68):
        for y in (REAR+.08, REAR+.37):
            bx(b, 'Bench leg', (x, y, 0), (x+.055, y+.055, .42), m['wood'], .006)
        bx(b, 'Back post', (x, REAR+.03, .49), (x+.055, REAR+.08, .95), m['wood'], .006)
    h = obj(ctx, 'Coat rail', inferred=True)
    bx(h, 'Hook board', (-1.0, REAR, 1.62), (.0, REAR+.028, 1.72), m['wood'], .006)
    for x in (-.88, -.62, -.36, -.12):
        tb(h, 'Coat hook', [(x, REAR+.03, 1.66), (x, REAR+.1, 1.63), (x, REAR+.11, 1.69)], .011, m['brass'])
    f = obj(ctx, 'Plain frames at the near end', inferred=True)
    for x in (1.75, 2.35):
        bx(f, 'Frame', (x, REAR, 1.4), (x+.4, REAR+.025, 1.92), m['frame'], .006)
        bx(f, 'Print paper', (x+.045, REAR+.02, 1.445), (x+.355, REAR+.029, 1.875), m['paper'])


# ------------------------------------------------------------------ fit
# Small corrections of position and size found against the masks: (dx, dy, dz, scale)
# about the centre of each object's footprint.
SETTLE = {
    'barber_chair_1': (-.03, .015, 0, .985), 'chair_brown': (-.045, .015, 0, 1.0),
    'trolley': (.015, .09, 0, 1.0), 'armchair_waiting': (0, -.04, 0, 1.0),
    'statue': (0, .03, -.015, 1.3), 'towel_rail': (0, .09, 0, .98),
    'lamp_wall_mid': (0, .03, -.045, 1.14), 'lamp_wall_right': (.015, 0, -.055, 1.2), 'spotlight': (-.03, -.06, .015, 1.3),
    'sofa': (-.08, -.04, 0, 1.0), 
    'barber_pole_small': (0, .02, -.06, 1.18), 'fan_ceiling': (-.015, -.04, 0, 1.06),
    'cart_items': (.05, .13, 0, .9),
    'tin_green': (0, 0, 0, 1.18),
}


# second pass, measured on the result of the first
SETTLE_AGAIN = {
    'tins_counter': (-.06, .165, 0, 1.07),
    'soaps_counter': (0, .06, 0, .93), 'bowls': (-.02, .12, 0, .8), 'boxes_cabinet': (0, 0, 0, 1.0),
    'bowls_cabinet': (0, -.22, 0, .93), 'bottles_cabinet_1': (.02, -.15, 0, .93), 'jars_cabinet': (0, 0, 0, 1.28),
    'radiator': (0, -.1, 0, 1.0), 'bottle_shelf_mid': (0, .03, 0, .8), 'shaving_dish': (0, .18, 0, .86),
   
    'plates_stack': (0, .12, 0, 1.0),
    'soaps_far': (-.015, .18, 0, 1.2), 'leaflets': (0, -.015, 0, 1.1), 'doormat': (-.015, -.15, 0, 1.28),
    'lamp_wall_mid': (0, -.06, 0, 1.0), 'side_table': (0, .06, 0, .93), 'shelf_books': (0, -.03, 0, 1.06),
}


def settle(ctx, table):
    bpy.context.view_layer.update()
    objects = bpy.data.objects
    moves = {}
    for key, (dx, dy, dz, s) in table.items():
        g = objects[key]
        parts = [g.matrix_world @ ob.matrix_local @ Vector(v) for ob in g.children
                 if ob.type == 'MESH' for v in ob.bound_box]
        lo = Vector([min(p[i] for p in parts) for i in range(3)])
        hi = Vector([max(p[i] for p in parts) for i in range(3)])
        c = Vector(((lo.x+hi.x)/2, (lo.y+hi.y)/2, lo.z))
        M = (Matrix.Translation(c+Vector((dx, dy, dz))) @ Matrix.Scale(s, 4) @ Matrix.Translation(-c))
        # whatever grew into a wall is pushed back to its face
        over = [max(0, max((M @ p)[i] for p in parts) - wall) for i, wall in ((0, RIGHT), (1, BACK))]
        moves[key] = Matrix.Translation((-over[0], -over[1], 0)) @ M @ g.matrix_world
    for key in sorted(moves, key=lambda k: objects[k].parent is not None and objects[k].parent.name in moves):
        objects[key].matrix_world = moves[key]
        bpy.context.view_layer.update()


# ------------------------------------------------------------------ fitted tone
# Light strengths and material reflectances solved from per-lamp linear renders against the photo.
LIGHT_FIT = {
    'back': (0.823, 0.819, 0.909),
    'behind': (0.0174, 0.0174, 0.0183),
    'blind': (2.88, 3.32, 4.68),
    'bounce': (0.768, 0.781, 0.924),
    'door': (0.0426, 0.0425, 0.0425),
    'globe_mid': (1.05, 1.12, 1.01),
    'globe_right': (0.104, 0.104, 0.101),
    'hang': (1.26, 1.73, 1.98),
    'mid': (0.571, 0.766, 0.783),
    'side': (0.0447, 0.0443, 0.0474),
    'sky': (0.262, 0.26, 0.259),
    'tube': (5.8e-10, 5.87e-10, 7.36e-10),
    'unseen': (1.92, 1.96, 2.04),
}
ALBEDO_FIT = {
    'Aged brass': (0.5, 0.5, 0.5),
    'Aged paper': (1.58, 1.55, 1.6),
    'Amber bottle glass': (1.91, 1.96, 1.96),
    'Antique bronze casting': (0.5, 0.5, 0.5),
    'Black enamel': (2, 2, 2),
    'Black rubber mat': (2, 2, 2),
    'Blue glazed border': (2, 2, 2),
    'Blue rim glaze': (0.968, 0.967, 0.958),
    'Brown cast iron': (0.739, 0.791, 0.759),
    'Brown encaustic figure': (0.969, 0.97, 0.979),
    'Cream paint': (1.16, 1.19, 1.26),
    'Dark green bottle glass': (0.628, 0.627, 0.627),
    'Dark green moulding': (2, 2, 2),
    'Dark walnut joinery': (1.69, 1.54, 1.48),
    'Deep green wainscot': (1.01, 0.887, 0.723),
    'Dull nickel': (1.77, 1.76, 1.79),
    'Frosted opal globe': (1.15, 1.13, 1.15),
    'Gilded figurine': (1.05, 1.05, 1.08),
    'Glazed cream tile': (1.23, 1.18, 1.1),
    'Green card': (1.74, 1.74, 1.74),
    'Grey olive door paint': (1.14, 1.02, 0.99),
    'Ivory blind slat': (1.21, 1.33, 1.4),
    'Mahogany frame moulding': (1.11, 1.29, 1.29),
    'Oat towel cloth': (0.714, 0.69, 0.687),
    'Ochre carton': (0.785, 0.785, 0.8),
    'Old lime plaster': (0.973, 0.988, 0.925),
    'Oxblood red leather': (2, 2, 2),
    'Pale blue grey enamel': (1.94, 1.88, 1.91),
    'Pale bottle glass': (1.51, 1.51, 1.51),
    'Pale sage wall paint': (0.997, 1.02, 1.14),
    'Peach orange leather': (0.683, 0.646, 0.591),
    'Polished chrome': (1.01, 1.05, 1.15),
    'Polished register casting': (2, 2, 2),
    'Printed ink': (2, 2, 2),
    'Red brown drawer fronts': (0.917, 0.922, 0.934),
    'Red carton': (0.586, 0.587, 0.591),
    'Register dark casting': (0.5, 0.5, 0.5),
    'Rosy oak chest': (2, 2, 2),
    'Sage joinery paint': (0.842, 0.899, 1),
    'Sage wall paint': (1.23, 1.13, 1.07),
    'Tan encaustic tile': (1.34, 1.37, 1.44),
    'Tarnished globe': (1.06, 1.05, 1.05),
    'Taupe painted beam': (0.893, 0.918, 1.07),
    'Teal tin': (0.5, 0.5, 0.5),
    'Tile grout': (2, 2, 2),
    'Tinplate': (0.971, 0.961, 0.996),
    'Tobacco brown upholstery': (1.33, 1.35, 1.45),
    'Veined grey marble': (1.92, 1.76, 1.73),
    'Warm grey ceiling': (1.05, 1.1, 1.1),
    'Weathered brown crest': (1.6, 1.62, 1.78),
    'White enamel': (0.677, 0.67, 0.663),
    'White glazed pottery': (0.737, 0.7, 0.683),
    'Worn oak board 0': (0.926, 1.12, 1.21),
    'Worn oak board 1': (0.892, 0.969, 1.04),
    'Worn oak board 2': (0.627, 0.642, 0.66),
    'Worn oak board 3': (1.08, 1.08, 1.08),
    'Worn oak board 4': (1.22, 1.3, 1.39),
    'caricatures Picture print': (1.34, 1.3, 1.25),
    'certificate_left Picture print': (1.17, 1.23, 1.26),
    'frame_article Picture print': (0.856, 0.853, 0.841),
    'frame_blue_1948 Picture print': (1.64, 1.66, 1.66),
    'frame_building Picture print': (0.652, 0.653, 0.645),
    'frame_label_blue Picture print': (1.18, 1.17, 1.16),
    'frame_moonlight_high Picture print': (0.961, 0.948, 0.932),
    'frame_moonlight_left Picture print': (2, 2, 2),
    'frame_moonlight_low Picture print': (0.822, 0.817, 0.805),
    'frame_news_low Picture print': (0.709, 0.706, 0.699),
    'frame_news_top Picture print': (0.5, 0.5, 0.5),
    'frame_newspaper Picture print': (0.935, 0.929, 0.907),
    'frame_note Picture print': (0.688, 0.689, 0.689),
    'frame_small_high Picture print': (1.39, 1.41, 1.37),
    'frame_small_left Picture print': (0.805, 0.817, 0.831),
    'frame_tall_mid Picture print': (0.703, 0.704, 0.705),
    'frames_back_left Frame 0 print': (1.07, 1.07, 1.06),
    'frames_back_left Frame 1 print': (0.794, 0.786, 0.769),
    'frames_back_left Frame 2 print': (0.929, 0.93, 0.928),
    'frames_back_left Frame 3 print': (0.909, 0.91, 0.91),
    'frames_far_cluster Frame 0 print': (0.585, 0.587, 0.588),
    'frames_far_cluster Frame 1 print': (0.5, 0.5, 0.5),
    'frames_far_cluster Frame 2 print': (0.85, 0.851, 0.851),
    'frames_far_cluster Frame 3 print': (0.5, 0.5, 0.5),
    'frames_far_cluster Frame 4 print': (0.5, 0.5, 0.5),
    'frames_over_window Frame 0 print': (1.2, 1.23, 1.21),
    'frames_over_window Frame 1 print': (1.3, 1.32, 1.32),
    'frames_over_window Frame 2 print': (1.55, 1.56, 1.56),
    'frames_over_window Frame 3 print': (1.57, 1.61, 1.6),
    'frames_over_window Frame 4 print': (1.28, 1.29, 1.29),
    'painting_landscape Picture print': (1.77, 1.79, 1.75),
    'photo_bus Picture print': (0.605, 0.589, 0.584),
    'photo_low_1 Picture print': (0.832, 0.828, 0.82),
    'photo_low_2 Picture print': (1.07, 1.07, 1.07),
    'photo_ship Picture print': (1.04, 1.05, 1.03),
    'photo_shop_1 Picture print': (1.18, 1.15, 1.13),
    'photo_shop_2 Picture print': (0.81, 0.809, 0.8),
    'picture_behind_pole Picture print': (0.718, 0.719, 0.714),
    'picture_board Picture print': (0.5, 0.5, 0.5),
    'plaque_brown Picture print': (1.37, 1.37, 1.36),
    'portrait_large Picture print': (0.923, 0.869, 0.844),
    'portrait_mid Picture print': (0.697, 0.692, 0.678),
    'portrait_small Picture print': (1.55, 1.57, 1.56),
    'portrait_writer Picture print': (1.32, 1.44, 1.43),
    'poster_red_tall Picture print': (0.572, 0.577, 0.576),
    'poster_shave Picture print': (0.549, 0.529, 0.525),
    'poster_tan Picture print': (0.907, 0.9, 0.871),
    'poster_teal Picture print': (1.39, 1.41, 1.36),
    'sign_cream Picture print': (0.504, 0.507, 0.507),
    'sign_witloff Picture print': (1.7, 1.75, 1.78),
}
# extra hidden lamps: name, position, aim, width, height, watts, colour
FILL = [
    ('c_floorfar', (0.9, 7, 2.6), (0.9, 7, 0), 1.6, 1.6, 0.00136, (1, 0.934, 0.854)),
    ('c_floornear', (0.9, 2.8, 2.6), (0.9, 2.8, 0), 1.2, 1.6, 0.000452, (1, 0.914, 0.823)),
    ('c_winlow', (0.8, 9.7, 1.6), (0.8, 6.5, 0), 1.6, 1, 0.0016, (1, 0.968, 0.938)),
    ('c_rightwall', (-0.3, 4.5, 2.3), (3, 4.5, 1.6), 0.6, 2, 0.000349, (1, 0.936, 0.822)),
    ('c_leftctr', (1.8, 3.2, 2.5), (-1, 3.8, 1), 0.8, 1.6, 0.000301, (1, 0.932, 0.826)),
    ('c_behind_hi', (0.2, -0.5, 2.6), (0.4, 3, 0.8), 1, 0.6, 0.000265, (1, 0.917, 0.84)),
    ('c_tiles', (-0.5, 3, 2.65), (-1.3, 3.2, 2), 0.4, 2.5, 4.56, (1, 0.869, 0.848)),
    ('c_sofa', (0.6, 8.5, 2.6), (0.6, 9.4, 0.4), 1, 0.5, 0.343, (1, 0.889, 0.685)),
    ('c_hangdown2', (-0.37, 5.66, 1.92), (-0.55, 5.66, 0), 0.2, 0.2, 15.4, (1, 0.875, 0.499)),
    ('c_till', (1.6, 0.7, 2.3), (2, 1.6, 0.9), 0.5, 0.5, 2.99, (1, 0.831, 0.856)),
    ('c_window_right', (0.2, 8.8, 2.2), (3, 5.5, 1.2), 1, 1, 1.96, (0.994, 0.967, 1)),
]


# ------------------------------------------------------------------ light
def lighting(ctx):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.threads_mode, scene.render.threads = 'FIXED', 6
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_indirect = 5.0
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    world = bpy.data.worlds.new('Dim evening sky')
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (.8, .85, 1., 1.)
    bg.inputs['Strength'].default_value = .3
    scene.world = world
    rig = root(ctx, 'Soft daylight and fill', inferred=True)
    def area(name, pos, target, watts, w, h, color):
        o = light(rig, name, pos, target, watts, w, color, h)
        o.visible_glossy = False
        o.visible_camera = False
        if name.startswith('Window side'):
            o.data.spread = radians(100)  # keeps the hemisphere's edge off the ceiling
        return o
    area('Dim lamp at the unseen end', (.9, .3, 2.55), (.9, -.8, .9), 5, .8, .5, (1., .84, .66))
    area('Daylight through the blind', (.78, 9.78, 1.7), (.78, 5.0, .6), 90, 1.6, 1.0, (.95, .97, 1.))
    area('Daylight at the back', (.9, 8.0, 2.62), (.9, 8.0, 0), 90, 2.4, 1.8, (.93, .96, 1.))
    area('Soft ceiling fill middle', (.9, 5.4, 2.62), (.9, 5.4, 0), 55, 2.4, 2.4, (.92, .95, 1.))
    area('Window side fill on the tiles', (1.4, 4.4, 2.3), (-1.3, 4.6, 1.2), 17, 2.0, .9, (.92, .95, 1.))
    area('Weak fill behind camera', (.6, -.4, 2.3), (1.0, 3.5, .8), 7, 1.6, 1.0, (1., .92, .83))
    area('Bounce to ceiling', (.8, 5.0, 1.1), (.8, 5.0, 3), 14, 2.4, 6.0, (.94, .93, .98))
    for name, pos, target, w, h, watts, color in FILL:
        area('cand_' + name, pos, target, watts, w, h, color)


def light_group(o):
    for key, prefix in (('blind', 'Daylight through'), ('back', 'Daylight at the back'), ('mid', 'Soft ceiling'),
                        ('side', 'Window side'), ('behind', 'Weak fill'), ('bounce', 'Bounce to'),
                        ('unseen', 'Dim lamp'), ('hang', 'Warm bulb'), ('tube', 'Tube glow')):
        if o.name.startswith(prefix):
            return key
    if o.name.startswith('Wall globe'):
        return 'globe_mid' if o.parent.name == 'lamp_wall_mid' else 'globe_right'
    return None


def grade():
    for o in bpy.data.objects:
        if o.type == 'LIGHT' and light_group(o) in LIGHT_FIT:
            color = np.array(o.data.color) * LIGHT_FIT[light_group(o)]
            o.data.energy *= float(color.max())
            o.data.color = [float(v) for v in color/color.max()]
    bpy.context.scene.world.node_tree.nodes.get('Background').inputs['Strength'].default_value *= LIGHT_FIT['sky'][0]
    glows = {'Overcast street glow': LIGHT_FIT['sky'][0], 'Frosted door light': LIGHT_FIT['door'][0],
             'Lit opal globe': LIGHT_FIT['globe_mid'][0], 'Amber stained glass': LIGHT_FIT['hang'][0],
             'Pale opaline stained glass': LIGHT_FIT['hang'][0]}
    for mat in bpy.data.materials:
        if mat.name in glows:
            mat.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value *= glows[mat.name]
        k = ALBEDO_FIT.get(mat.name)
        if k is None or mat.get('sr_photo'):
            continue
        base = mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color']
        if base.is_linked:
            tint = base.links[0].from_node.inputs[0]
            tint.default_value = [v*f for v, f in zip(tint.default_value, k)]
        else:
            base.default_value = [min(.85, v*f) for v, f in zip(base.default_value, k)] + [1.]
        mat.diffuse_color = [min(.85, v*f) for v, f in zip(mat.diffuse_color, k)] + [1.]


def build(ctx):
    CACHE.clear()
    S = Survey(ctx)
    m = palette(ctx)
    floor, right, back, left, pillar, ceiling = shell(ctx, m, S)
    window_door(ctx, m, S, back)
    photo = wall_art(ctx, m, S, (right, back, pillar))
    barber_chair(ctx, m, S)
    ctr = counter(ctx, m, S)

    near = cabinet(ctx, m, S, 'cabinet_left_1', 2.31, 3.545, 1.245, 1.9, .2, left, open_to=2.82)
    c2 = cabinet(ctx, m, S, 'cabinet_left_2', 3.60, 4.47, 1.29, 1.88, .3, left)
    c3 = cabinet(ctx, m, S, 'cabinet_left_3', 4.62, 5.74, 1.31, 1.88, 0, left, x=-1.0)
    cabinet(ctx, m, S, 'cabinet_left_4', 5.78, 6.70, 1.26, 1.89, 0, left, x=-.93)
    crown = obj(ctx, 'cabinet_crown', (-1.15, 4.4, 1.9))
    for a, b, rise in [(2.12, 3.45, .09), (3.52, 4.45, .08), (4.80, 5.72, .08), (5.82, 6.65, .06)]:
        pts = [(-1.11, a, 1.90), (-1.11, b, 1.90), (-1.11, b, 1.935)]
        for i in range(9):
            t = i/8
            pts.append((-1.11, b-.06-(b-a-.12)*t, 1.935+rise*.9*min(1, sin(pi*t)*1.7)))
        pts.append((-1.11, a, 1.935))
        extrude(crown, 'Shaped crest board', pts, (.07, 0, 0), m['crest'], .008)
        bx(crown, 'Crest bed', (-1.22, a+.02, 1.87), (-1.04, b-.02, 1.915), m['crest'], .006)
    attach(crown, left)
    for key, y0, y1, z0, z1 in [('mirror_left_near', 2.88, 3.66, 1.07, 1.30),
                                ('mirror_left_far', 4.42, 6.55, .982, 1.25)]:
        g = obj(ctx, key, (LEFT, (y0+y1)/2, z0))
        if key == 'mirror_left_near':   # only an irregular patch of it shows between the bottles
            pts = [S.at(u, v, 0, LEFT+.014) for u, v in [(82, 330), (110, 330), (110, 319), (124, 317), (136, 324),
                                                        (136, 341), (118, 346), (100, 352), (90, 360), (82, 369)]]
            extrude(g, 'Mirror glass', pts, (-.01, 0, 0), m['mirror'])
            tb(g, 'Mirror frame edge', [p+np.array((.008, 0, 0)) for p in pts], .007, m['wood'], 6, True)
            attach(g, left)
            continue
        bx(g, 'Mirror glass', (LEFT+.004, y0, z0), (LEFT+.014, y1, z1), m['mirror'])
        for a, b, c, d in [(y0-.02, z0-.004, y1+.02, z0+.015), (y0-.02, z1-.015, y1+.02, z1+.008),
                           (y0-.02, z0, y0+.008, z1), (y1-.008, z0, y1+.02, z1)]:
            bx(g, 'Mirror frame', (LEFT+.002, a, b), (LEFT+.03, c, d), m['wood'], .003)
        attach(g, left)

    small_things(ctx, m, S, ctr, (near, c2, c3))
    sofa(ctx, m, S, floor)
    waiting_chair(ctx, m, S)
    side_table(ctx, m)
    brown_chair(ctx, m)
    trolley(ctx, m)
    chest(ctx, m, S)
    small_floor(ctx, m, S, floor, right)
    right_side(ctx, m, S, photo, right)
    lamps(ctx, m, S, ceiling, right)
    for key in ('lamp_hanging_front', 'lamp_hanging_back', 'fan_ceiling', 'spotlight', 'tube_lamp'):
        attach(bpy.data.objects[key], ceiling)
    attach(bpy.data.objects['globe'], crown)
    unseen(ctx, m)
    settle(ctx, SETTLE)
    settle(ctx, SETTLE_AGAIN)
    lighting(ctx)
    bpy.context.view_layer.update()
    grade()
    partition_shell(ctx, [ob for ob in ctx.collections['scene'].objects if ob.parent and
                          ob.parent.get('sr_kind') == 'architecture'])

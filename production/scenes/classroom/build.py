"""The classroom in metres, in the supplied camera's world coordinates."""
from math import atan2, cos, pi, radians, sin, tau
import random

import bpy
import numpy as np
from mathutils import Vector
from production.kit import (
    attach, ball, box, cyl, glass, lathe, light, linear, material, mesh,
    partition_shell, pbr, ring, root, skin, tube,
)


LEFT, RIGHT = -5.55, 1.026
REAR, ENTRY = 8.42, -1.10
HEIGHT = 3.22
WALL = .24
WINDOW_WALL = .126
DADO = 1.29
SILL = 1.014
HEAD = 3.095
WINDOW_SKEW = .013
OBSERVED_BAYS = ((6.245, 8.345), (4.185, 6.160), (2.071, 3.991))
UNSEEN_BAY = (-.61, 1.818)
BAYS = tuple(tuple(y*(RIGHT+WINDOW_SKEW*REAR)/(RIGHT+WINDOW_SKEW*y) for y in bay)
             for bay in (*OBSERVED_BAYS, UNSEEN_BAY))
DOOR_LO, DOOR_HI, DOOR_TOP = 6.173, 7.468, 2.851
FRONT = (pi / 2, 0, 0)
SIDE = (0, pi / 2, 0)


class Survey:
    """Unproject landmarks onto a measured support plane or their sampled depth."""

    def __init__(self, ctx):
        pose = np.asarray(ctx.camera['cam_to_world'])
        self.eye = pose[:3, 3]
        self.rotation = pose[:3, :3]
        self.intrinsics = np.asarray(ctx.camera['K'])
        self.rays = np.linalg.inv(self.intrinsics).T @ self.rotation.T
        with np.load(ctx.dir / 'depth.npz') as field:
            self.points = field['points'] @ self.rotation.T + self.eye
            self.valid = field['valid'] & np.isfinite(self.points).all(axis=2)
        self.dir = ctx.dir
        self.masks = {obj['id']: obj['mask'] for obj in ctx.scene['objects']}

    def plane(self, xy, axis, value):
        xy = np.atleast_2d(xy)
        ray = np.c_[xy, np.ones(len(xy))] @ self.rays
        return self.eye + ray * ((value - self.eye[axis]) / ray[:, axis])[:, None]

    def mask_anchor(self, key, pixel):
        """Sample the interior of a labelled visible chair part, in world space."""
        x, y = pixel
        r = 6
        region = np.s_[y-r:y+r+1, x-r:x+r+1]
        mask = bpy.data.images.load(str(self.dir / self.masks[key]), check_existing=False)
        pixels = np.empty(len(mask.pixels), dtype=np.float32)
        mask.pixels.foreach_get(pixels)
        values = pixels.reshape(mask.size[1], mask.size[0], 4)[::-1, :, 0]
        valid = self.valid[region] & (values[region] >= .5)
        position = np.median(self.points[region][valid], axis=0)
        bpy.data.images.remove(mask)
        return position


def scale_uv(mat, factors):
    """Scale the library grain separately across and along the fibres."""
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    coords = next(node for node in nodes if node.type == 'TEX_COORD')
    mapping = next(node for node in nodes if node.type == 'VECT_MATH')
    stretch = nodes.new('ShaderNodeVectorMath')
    stretch.operation = 'MULTIPLY'
    stretch.inputs[1].default_value = factors
    stretch.location = (-1110, 240)
    links.new(coords.outputs['UV'], stretch.inputs[0])
    links.new(stretch.outputs[0], mapping.inputs[0])


def flecks(mat, scale, distance, strength, stretch=(1, 1, 1), tint=None):
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bs = nodes.get('Principled BSDF')
    coord = nodes.new('ShaderNodeTexCoord')
    vec = nodes.new('ShaderNodeVectorMath')
    vec.operation = 'MULTIPLY'
    vec.inputs[1].default_value = stretch
    links.new(coord.outputs['Object'], vec.inputs[0])
    grain = nodes.new('ShaderNodeTexNoise')
    grain.inputs['Scale'].default_value = scale
    grain.inputs['Detail'].default_value = 2.5
    links.new(vec.outputs[0], grain.inputs['Vector'])
    bump = nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = strength
    bump.inputs['Distance'].default_value = distance
    if bs.inputs['Normal'].is_linked:
        links.new(bs.inputs['Normal'].links[0].from_socket, bump.inputs['Normal'])
    links.new(grain.outputs['Fac'], bump.inputs['Height'])
    links.new(bump.outputs[0], bs.inputs['Normal'])
    if tint:
        ramp = nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].position = .21
        ramp.color_ramp.elements[1].position = .79
        ramp.color_ramp.elements[0].color = linear(tint[0])
        ramp.color_ramp.elements[1].color = linear(tint[1])
        links.new(grain.outputs['Fac'], ramp.inputs[0])
        links.new(ramp.outputs[0], bs.inputs['Base Color'])


def woodgrain(mat, across, along, lower, upper):
    """Fine checks and changes in fibre density in the veneer, in metric UVs."""
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    color = bs.inputs['Base Color'].links[0].from_socket
    normal = bs.inputs['Normal'].links[0].from_socket
    coords = next(node for node in nt.nodes if node.type == 'TEX_COORD')
    warp = nt.nodes.new('ShaderNodeTexNoise')
    warp.inputs['Scale'].default_value = 7.5
    warp.inputs['Detail'].default_value = 1.5
    nt.links.new(coords.outputs['UV'], warp.inputs['Vector'])
    drift = nt.nodes.new('ShaderNodeVectorMath')
    drift.operation = 'MULTIPLY_ADD'
    drift.inputs[1].default_value = (.013, .003, 0)
    nt.links.new(warp.outputs['Color'], drift.inputs[0])
    nt.links.new(coords.outputs['UV'], drift.inputs[2])
    stretch = nt.nodes.new('ShaderNodeVectorMath')
    stretch.operation = 'MULTIPLY'
    stretch.inputs[1].default_value = (across, along, 1)
    nt.links.new(drift.outputs[0], stretch.inputs[0])
    grain = nt.nodes.new('ShaderNodeTexNoise')
    grain.inputs['Scale'].default_value = 1
    grain.inputs['Detail'].default_value = 4.0
    grain.inputs['Roughness'].default_value = .53
    grain.inputs['Distortion'].default_value = .25
    nt.links.new(stretch.outputs[0], grain.inputs['Vector'])
    density = nt.nodes.new('ShaderNodeMapRange')
    for key, value in [('From Min', .26), ('From Max', .73), ('To Min', lower), ('To Max', upper)]:
        density.inputs[key].default_value = value
    nt.links.new(grain.outputs['Fac'], density.inputs['Value'])
    tint = nt.nodes.new('ShaderNodeVectorMath')
    tint.operation = 'SCALE'
    nt.links.new(color, tint.inputs[0])
    nt.links.new(density.outputs[0], tint.inputs['Scale'])
    nt.links.new(tint.outputs[0], bs.inputs['Base Color'])
    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = .33
    bump.inputs['Distance'].default_value = .00043
    nt.links.new(normal, bump.inputs['Normal'])
    nt.links.new(grain.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs[0], bs.inputs['Normal'])


def board_reflectance(mat, low, high):
    """Use the natural range of oak colour across individual boards."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    color = nodes.get('Principled BSDF').inputs['Base Color']
    grain = color.links[0].from_socket
    board = nodes.new('ShaderNodeObjectInfo')
    limits = nodes.new('ShaderNodeMapRange')
    limits.inputs['To Min'].default_value = low
    limits.inputs['To Max'].default_value = high
    links.new(board.outputs['Random'], limits.inputs['Value'])
    reflectance = nodes.new('ShaderNodeVectorMath')
    reflectance.operation = 'SCALE'
    links.new(grain, reflectance.inputs[0])
    links.new(limits.outputs[0], reflectance.inputs['Scale'])
    links.new(reflectance.outputs[0], color)


def palette(ctx):
    m = {}
    for key, name, rgb, rough, metal in [
        ('putty', 'Painted putty trim', (179, 171, 153), .61, 0),
        ('frame', 'Aged ivory window enamel', (205, 198, 183), .48, 0),
        ('pilaster', 'Warm ivory paint on window pilasters', (226, 216, 193), .62, 0),
        ('blind', 'Ivory painted slats', (250, 250, 251), .39, 0),
        ('slate_trim', 'Satin ivory slate frame', (212, 209, 204), .59, 0),
        ('screen', 'Off-white painted screen housing', (178, 171, 165), .72, 0),
        ('cord', 'Braided cotton ladder tape', (184, 178, 165), .92, 0),
        ('steel', 'Polished nickel over steel', (221, 216, 207), .121, .96),
        ('screw', 'Brushed nickel fittings', (151, 146, 133), .31, .82),
        ('rubber', 'Hard black rubber', (39, 37, 34), .78, 0),
        ('iron', 'Grey beige radiator enamel', (205, 197, 179), .54, .035),
        ('pipe', 'Painted steel conduit', (154, 145, 126), .59, .08),
        ('vent', 'Dull enamel on ceiling diffusers', (151, 140, 122), .66, .11),
        ('globe', 'Warm opal lamp glass', (250, 246, 235), .30, 0),
        ('chalk', 'Chalk and paper white', (226, 221, 206), .84, 0),
        ('paper', 'Book paper edges', (206, 197, 175), .82, 0),
        ('ink', 'Black enamel clock case', (38, 35, 30), .27, .15),
        ('card', 'Dark lithographed card', (52, 45, 34), .69, 0),
        ('board', 'Chalkboard slate', (59, 61, 57), .76, 0),
        ('hall', 'Pale vestibule limewash', (215, 205, 187), .84, 0),
        ('blue', 'Blue bookcloth', (47, 60, 77), .74, 0),
        ('burgundy', 'Oxblood bookcloth', (92, 57, 45), .69, 0),
        ('brass', 'Dulled brass fasteners', (170, 133, 85), .36, .71),
        ('groove', 'Dark end grain in floor joints', (96, 78, 61), .77, 0),
    ]:
        m[key] = material(name, rgb, rough, metal)
    m['wall'] = pbr(ctx, 'Warm lime plaster', (184, 167, 147), 'plastered_wall_04',
                    1.33, .257, 1.17, .36)
    m['rear_plaster'] = pbr(ctx, 'Rear wall lime plaster', (188, 173, 155), 'plastered_wall_04',
                           1.33, .257, 1.20, .36)
    m['ceiling'] = pbr(ctx, 'Warm ceiling plaster', (189, 164, 138), 'beige_wall_001',
                       1.48, .273, 1.39, .35)
    m['ceiling'].node_tree.nodes.get('Principled BSDF').inputs['Specular IOR Level'].default_value = .27
    for plaster in ('wall', 'rear_plaster', 'ceiling'):
        flecks(m[plaster], 104, .00072, .33, (.9, 1, 1.28))
    m['panel'] = pbr(ctx, 'Olive-grey painted dado', (110, 105, 94), 'oak_veneer_01',
                     .76, .235, 1.22, .17)
    m['floor'] = pbr(ctx, 'Worn honey-brown floorboards', (97, 82, 71), 'oak_veneer_01',
                     1.26, .235, 1.27, .42)
    m['floor'].node_tree.nodes.get('Principled BSDF').inputs['Specular IOR Level'].default_value = .16
    m['veneer'] = pbr(ctx, 'Rotary-cut amber seat veneer', (164, 125, 82), 'oak_veneer_01',
                      .51, .235, .85, .40, .12)
    m['amber_veneer'] = pbr(ctx, 'Light honey birch seat veneer', (183, 144, 98), 'oak_veneer_01',
                            .51, .235, .88, .40, .10)
    m['edge'] = pbr(ctx, 'Exposed birch ply laminations', (164, 123, 76), 'oak_veneer_03',
                    .55, .623, 1.04, .25, .07)
    m['teacher'] = pbr(ctx, 'Quarter-sawn oak cabinet', (150, 104, 62), 'oak_veneer_01',
                       .84, .235, .85, .35, .11)
    m['darkwood'] = pbr(ctx, 'Dark stained oak', (98, 63, 42), 'dark_wood', .71, .043, .79, .23, .12)
    m['ebonized'] = pbr(ctx, 'Dark walnut stain on the teacher chair', (52, 34, 21),
                        'dark_wood', .71, .043, .94, .23, .04)
    scale_uv(m['panel'], (2.2, .63, 1))
    scale_uv(m['floor'], (2.35, .73, 1))
    scale_uv(m['veneer'], (1.7, .75, 1))
    scale_uv(m['amber_veneer'], (1.7, .75, 1))
    scale_uv(m['teacher'], (1.38, .79, 1))
    woodgrain(m['veneer'], 131, 6.2, .38, 1.55)
    woodgrain(m['amber_veneer'], 124, 6.8, .43, 1.49)
    woodgrain(m['teacher'], 64, 3.6, .61, 1.31)
    woodgrain(m['floor'], 95, 3.8, .52, 1.41)
    woodgrain(m['panel'], 145, 3.1, .84, 1.17)
    board_reflectance(m['panel'], .92, 1.09)
    board_reflectance(m['floor'], .41, 1.66)
    m['tablet'] = material('Sand-coloured writing laminate', (187, 165, 139), .57)
    flecks(m['tablet'], 510, .00022, .44, tint=((166, 138, 112), (201, 176, 148)))
    m['old_tablet'] = material('Darker tan writing laminate near the left aisle', (165, 145, 122), .60)
    flecks(m['old_tablet'], 510, .00022, .44, tint=((145, 126, 106), (181, 159, 134)))
    m['buff_tablet'] = material('Pale buff tablet laminate', (207, 181, 153), .59)
    flecks(m['buff_tablet'], 510, .00022, .44, tint=((186, 160, 130), (223, 197, 173)))
    m['cork'] = material('Granulated dark cork', (122, 97, 68), .91)
    flecks(m['cork'], 188, .00083, .63, tint=((76, 56, 36), (176, 146, 107)))
    m['coat'] = pbr(ctx, 'Tobacco twill', (97, 62, 36), 'rough_linen', .29, .4, 1.12, .44)
    m['hide'] = pbr(ctx, 'Brown satchel leather', (131, 84, 46), 'brown_leather',
                    .28, .038, .90, .37, .09)
    m['glass'] = glass('Clear sash glass', (255, 255, 253), .022, .057)
    slat_finish = m['blind'].node_tree.nodes.get('Principled BSDF')
    slat_finish.inputs['Transmission Weight'].default_value = .33
    slat_finish.inputs['Coat Weight'].default_value = .15
    globe = m['globe'].node_tree.nodes.get('Principled BSDF')
    globe.inputs['Emission Color'].default_value = (1, 1, 1, 1)
    globe.inputs['Emission Strength'].default_value = 1.09
    m['corner_globe'] = m['globe'].copy()
    m['corner_globe'].name = 'Opal glass at the brighter left pendant'
    m['corner_globe'].node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value = 1.81
    return m


def bounds_box(g, name, lower, upper, mat, bevel=0):
    lo, hi = np.array(lower), np.array(upper)
    return box(g, name, (lo+hi)/2, hi-lo, mat, bevel)


def rounded(points, radii, steps=6):
    """Fillet polygon corners with quadratic arcs and preserved straight edges."""
    points = np.asarray(points, dtype=float)
    if isinstance(radii, (float, int)):
        radii = [radii] * len(points)
    result = []
    for i, (p, distance) in enumerate(zip(points, radii)):
        a = points[i-1]-p
        b = points[(i+1) % len(points)]-p
        a = p + a * min(.47, distance/np.linalg.norm(a))
        b = p + b * min(.47, distance/np.linalg.norm(b))
        for j in range(steps+1):
            t = j / steps
            result.append(tuple((1-t)**2*a + 2*t*(1-t)*p + t*t*b))
    return result


def bent(points, passes=3):
    """Soften only the corners of a tube's centreline."""
    path = list(np.asarray(points, dtype=float))
    for _ in range(passes):
        path = [path[0], *[a*(1-t)+b*t for a, b in zip(path, path[1:])
                           for t in (.25, .75)], path[-1]]
    return path


def strip(g, name, a, b, rad, mat, sides=12):
    return tube(g, name, [a, b], rad, mat, n=sides)


def wall_box(g, name, u0, u1, z0, z1, face, thickness, mat, bevel=.0015):
    # Local wall coordinates: the inside of the room is negative Y.
    return box(g, name, ((u0+u1)/2, face+thickness/2, (z0+z1)/2),
               (u1-u0, thickness, z1-z0), mat, bevel)


def panel_run(g, m, lo, hi, z, label='Dado'):
    wall_box(g, label+' backing', lo, hi, .015, z-.035, -.016, .017, m['panel'])
    count = max(1, round((hi-lo)/.104))
    step = (hi-lo)/count
    for i in range(count):
        a = lo + i*step
        wall_box(g, 'Tongue-and-groove board', a+.0014, a+step-.0014,
                 .037, z-.041, -.029, .015, m['panel'], .0018)
    wall_box(g, 'Skirting board', lo, hi, .005, .090, -.048, .035, m['panel'], .004)
    wall_box(g, 'Skirting bead', lo, hi, .077, .097, -.052, .033, m['panel'], .003)
    wall_box(g, 'Dado lower bead', lo, hi, z-.056, z-.025, -.044, .031, m['panel'], .003)
    wall_box(g, 'Dado cap', lo, hi, z-.027, z+.007, -.057, .048, m['panel'], .004)


def floorboards(ctx, m):
    g = root(ctx, 'floor')
    bounds_box(g, 'Continuous subfloor and floor slab',
               (LEFT-WALL, ENTRY-WALL, -.23), (RIGHT+WALL, REAR+WALL, -.014), m['groove'])
    rng = random.Random(103)
    count = 48
    width = (RIGHT+WINDOW_SKEW*(REAR-ENTRY)-LEFT)/count
    for col in range(count):
        x = LEFT+col*width
        y = ENTRY
        length = rng.uniform(.32, 1.25)
        while y < REAR-.003:
            hi = min(REAR, y+length)
            edge_x = RIGHT+WINDOW_SKEW*(REAR-y)+.003
            end_x = min(x+width-.00145, edge_x)
            if end_x-x < .003:
                y = hi
                length = rng.uniform(.70, 1.64)
                continue
            ob = bounds_box(g, 'Staggered oak floorboard', (x+.00145, y+.0015, -.017),
                            (end_x, hi-.0015, 0), m['floor'], .0007)
            # Every plank starts on a different part of the same veneer.
            u, v = rng.uniform(0, 6), rng.uniform(0, 6)
            for loop in ob.data.uv_layers[0].data:
                loop.uv.x += u
                loop.uv.y += v
            y = hi
            length = rng.uniform(.70, 1.64)


def shell(ctx, m):
    floorboards(ctx, m)

    ceiling = root(ctx, 'ceiling')
    bounds_box(ceiling, 'Ceiling slab', (LEFT-WALL, ENTRY-WALL, HEIGHT),
               (RIGHT+WALL, REAR+WALL, HEIGHT+.22), m['ceiling'])
    for ya, yb, underside in [(4.56, 4.72, 3.197), (6.68, 6.82, 3.042),
                              (8.20, REAR+.02, 3.062)]:
        bounds_box(ceiling, 'Plastered transverse beam',
                   (LEFT-.005, ya, underside), (RIGHT+WINDOW_SKEW*(REAR-ya)+.006, yb, HEIGHT+.012),
                   m['ceiling'], .009)
    footprint = [(LEFT-.006, 6.145), (RIGHT+.032, 6.453),
                 (RIGHT+.032, 6.731), (LEFT-.006, 6.443)]
    vertices = [(x, y, z) for z in (2.974, HEIGHT+.007) for x, y in footprint]
    mesh(ceiling, 'Main transverse plaster beam', vertices, skin(4, 2),
         m['ceiling'], bevel=.008)
    for a, b in [(LEFT, LEFT+.18)]:
        bounds_box(ceiling, 'Perimeter cornice', (a, ENTRY, 3.069),
                   (b, REAR, HEIGHT+.012), m['ceiling'], .009)

    left = root(ctx, 'wall_left', (LEFT, 0, 0), 90)
    wall_box(left, 'Plaster and masonry', ENTRY, DOOR_LO, 0, HEIGHT, 0, WALL, m['wall'], 0)
    wall_box(left, 'Plaster and masonry', DOOR_HI, REAR+.012, 0, HEIGHT, 0, WALL, m['wall'], 0)
    wall_box(left, 'Door lintel masonry', DOOR_LO, DOOR_HI, DOOR_TOP, HEIGHT, 0, WALL, m['wall'], 0)
    for a, b in [(ENTRY, DOOR_LO), (DOOR_HI, REAR)]:
        panel_run(left, m, a, b, DADO+.018)

    back = root(ctx, 'wall_back', (0, REAR, 0))
    wall_box(back, 'Plaster and masonry', LEFT-WALL, RIGHT+WALL, 0, HEIGHT, 0, WALL, m['rear_plaster'], 0)
    panel_run(back, m, LEFT, RIGHT, DADO)
    wall_box(back, 'Shallow plaster pilaster', -4.385, -3.931, DADO-.01, 3.10,
             -.171, .184, m['rear_plaster'], .007)
    wall_box(back, 'Pilaster dado', -4.385, -3.931, .021, DADO, -.184, .176, m['panel'], .002)
    for i in range(4):
        wall_box(back, 'Pilaster field', -4.369+i*.108, -4.268+i*.108, .071, DADO-.045,
                 -.204, .025, m['panel'], .002)
    wall_box(back, 'Pilaster skirting', -4.387, -3.929, 0, .088, -.225, .06, m['panel'], .004)
    wall_box(back, 'Pilaster cap', -4.387, -3.929, DADO-.032, DADO+.007,
             -.224, .067, m['panel'], .004)

    right = root(ctx, 'wall_right', (RIGHT, 0, 0), -90)
    wall_box(right, 'Window knee wall', -REAR-.012, -ENTRY, 0, SILL, 0, WINDOW_WALL, m['wall'], 0)
    wall_box(right, 'Window lintel masonry', -REAR-.012, -ENTRY, HEAD, HEIGHT, 0, WINDOW_WALL, m['wall'], 0)
    end = ENTRY
    for a, b in sorted(BAYS):
        wall_box(right, 'Window pier', -a, -end, SILL, HEAD, 0, .063, m['wall'], 0)
        end = b
    wall_box(right, 'Corner window pier', -REAR-.012, -end, SILL, HEAD, 0, .070, m['wall'], 0)
    panel_run(right, m, -REAR, -ENTRY, SILL-.017)
    for mid, width in [((BAYS[0][0]+BAYS[1][1])/2, .069),
                       ((BAYS[1][0]+BAYS[2][1])/2, .146),
                       ((BAYS[2][0]+BAYS[3][1])/2, .147)]:
        wall_box(right, 'Window pilaster', -mid-width/2, -mid+width/2, .018, 3.15,
                 -.024, .046, m['pilaster'], .005)
        wall_box(right, 'Pilaster plinth', -mid-width*.57, -mid+width*.57, .016, 1.21,
                 -.054, .063, m['panel'], .004)
        for z, hi in [(1.17, 1.22), (1.25, 1.285)]:
            wall_box(right, 'Pilaster collar', -mid-width*.59, -mid+width*.59, z, hi,
                     -.073, .080, m['panel'], .004)

    wall_box(right, 'Upper window cornice', -REAR, -ENTRY, 3.09, HEIGHT+.010,
             -.139, .147, m['ceiling'], .004)
    extra = root(ctx, 'Entrance wall behind camera', (0, ENTRY, 0), 180, inferred=True)
    wall_box(extra, 'Closed rear masonry', -RIGHT-WALL, -LEFT+WALL, 0, HEIGHT,
             0, WALL, m['wall'], 0)
    panel_run(extra, m, -RIGHT-WINDOW_SKEW*(REAR-ENTRY), -LEFT, DADO)
    return right, left, back, ceiling


def window(ctx, m, i, lo, hi):
    g = root(ctx, f'window_{i}', (RIGHT, (lo+hi)/2, 0), -90, inferred=i > 3)
    w = hi-lo
    a = w/2
    sill = SILL
    head = HEAD
    wall_box(g, 'Bevelled stone sill', -a-.019, a+.019, sill-.003, sill+.024,
             -.036, .171, m['putty'], .004)
    wall_box(g, 'Window head casing', -a-.008, a+.008, head-.052, head+.007,
             -.005, .051, m['frame'], .003)
    for u in (-a+.024, a-.024):
        wall_box(g, 'Deep window casing', u-.027, u+.027, sill+.011, head-.034,
                 -.004, .066, m['frame'], .003)
    # The sash sits behind the inner casing, with a visible plaster reveal.
    wall_box(g, 'Glazing', -a+.043, a-.043, sill+.022, head-.031, .061, .004, m['glass'], .001)
    mullion = .125 if i == 2 else 0
    near_bar = a*(.644 if i == 2 else .51)
    far_bar = -a*((.58, .49, .52, .58)[i-1])
    for u, width in [(-a+.055, .037), (a-.055, .037), (mullion, .055),
                     (far_bar, .022), (near_bar, .020)]:
        wall_box(g, 'Sash stile or glazing bar', u-width/2, u+width/2, sill+.028,
                 head-.04, .042, .039, m['frame'], .003)
    lower = (1.492, 1.477, 1.489, 1.515)[i-1]
    upper = (2.395, 1.940, 2.035, 2.210)[i-1]
    for z, width in [(sill+.047, .052), (lower, .031), (upper, .029), (head-.053, .060)]:
        wall_box(g, 'Horizontal sash rail', -a+.039, a-.039, z-width/2, z+width/2,
                 .039, .041, m['frame'], .003)
    wall_box(g, 'Lip on the overlapping meeting rail', -a+.044, a-.044,
             lower+.011, lower+.019, .031, .013, m['frame'], .0015)
    for u in (-.14, .14):
        wall_box(g, 'Sash lift', u-.027, u+.027, sill+.093, sill+.104, .049, .020, m['screw'], .002)
    if i > 3:
        for ob in g.children:
            ob['sr_kind'] = 'architecture'
    return g


def slat(g, m, x, y0, y1, z0, z1, width, angle):
    # Roll-formed slat with a slight transverse camber and solid edges.
    verts = []
    for y, z in [(y0, z0), (y1, z1)]:
        for t, thickness in [(-.5, -.001), (0, .0018), (.5, -.001),
                             (.5, .001), (0, .0038), (-.5, .001)]:
            verts.append((x+t*width*cos(angle), y, z+t*width*sin(angle)+thickness))
    mesh(g, 'Curved Venetian slat', verts, [face[::-1] for face in skin(6, 2)], m['blind'])


def blinds(ctx, m):
    for i, (lo, hi) in enumerate(BAYS[:3], 1):
        g = root(ctx, f'blind_{i}')
        attach(g, bpy.data.objects[f'window_{i}'])
        x = RIGHT+.026
        sections = [(lo+.028, hi-.035, 1.66, 1.823)]
        if i == 2:
            sections = [(lo+.22, lo+.96, 1.455, 1.47), (lo+.96, hi-.025, 1.606, 1.616)]
        if i == 3:
            sections = [(lo+.067, hi-.025, 1.648, 1.615)]
        for a, b, bottom_a, bottom_b in sections:
            mid = (a+b)/2
            top_a, top_b = (2.861, 2.946) if i == 1 else (HEAD-.077, HEAD-.077)
            head_tilt = atan2(top_b-top_a, b-a)
            box(g, 'Venetian headrail', (x, mid, (top_a+top_b)/2+.017),
                (.053, b-a, .039), m['frame'], .004, (head_tilt, 0, 0))
            for u, z in [(a+.009, top_a), (b-.009, top_b)]:
                box(g, 'Venetian rail sash bracket', (x+.021, u, z+.022),
                    (.079, .024, .035), m['frame'], .003)
            slope = atan2(bottom_b-bottom_a, b-a)
            box(g, 'Weighted lower rail', (x, mid, (bottom_a+bottom_b)/2),
                (.049, b-a, .013), m['blind'], .002, (slope, 0, 0))
            n = round(((top_a+top_b)-(bottom_a+bottom_b))/.067)
            for j in range(n):
                t = (j+.65)/n
                za = bottom_a + t*(top_a-bottom_a)
                zb = bottom_b + t*(top_b-bottom_b)
                if i == 2:
                    angle = radians((8 if a < lo+.50 else -16) + sin(j*.61))
                else:
                    angle = radians(-18 + sin(j*.61))
                slat(g, m, x, a, b, za, zb, .054, angle)
            for t in (.17, .81):
                u = a+(b-a)*t
                low = bottom_a+(bottom_b-bottom_a)*t
                high = top_a+(top_b-top_a)*t
                for dx in (-.023, .023):
                    strip(g, 'Braided ladder tape', (x+dx, u, low), (x+dx, u, high),
                          .0019, m['cord'], 7)
                for j in range(0, n, 2):
                    z = low+(high-low)*(j+.45)/n
                    strip(g, 'Blind ladder rung', (x-.025, u, z), (x+.025, u, z-.003),
                          .0008, m['cord'], 6)
            u = b-.052
            strip(g, 'Blind lift cord', (x-.025, u, bottom_b-.238),
                  (x-.025, u, top_b), .0013, m['cord'], 6)
            lathe(g, 'Cord pull', (x-.025, u, bottom_b-.252),
                  [(-.014, .003), (-.009, .006), (.012, .005), (.015, .003)], m['frame'], 10)


def door(ctx, m):
    g = root(ctx, 'door', (LEFT, (DOOR_LO+DOOR_HI)/2, 0), 90)
    w = DOOR_HI-DOOR_LO
    for j in (-1, 1):
        u = j*(w/2-.027)
        wall_box(g, 'Jamb lining', u-.028, u+.028, 0, DOOR_TOP, -.008, .248, m['putty'], .003)
        wall_box(g, 'Moulded architrave', u-.042, u+.035, .020, DOOR_TOP+.013,
                 -.035, .040, m['putty'], .006)
        wall_box(g, 'Inner stop bead', u-.013, u+.014, .024, DOOR_TOP-.034,
                 -.038, .023, m['frame'], .003)
    for z, th in [(DOOR_TOP-.026, .057), (2.337, .057), (2.407, .017)]:
        wall_box(g, 'Transom rail', -w/2, w/2, z-th/2, z+th/2, -.039, .163, m['putty'], .004)
    ow = w-.099
    box(g, 'Pivoting transom glazing', (0, .045, 2.600), (ow, .014, .395),
                  m['glass'], .001, (radians(-12), 0, 0))
    for u in (-ow/2+.017, -ow/6, ow/6, ow/2-.017):
        box(g, 'Transom glazing bars', (u, .040, 2.602), (.035, .046, .436),
            m['putty'], .003, (radians(-12), 0, 0))
    # The panelled leaf swings into the room from its far jamb.
    leaf = bpy.data.objects.new('Open classroom door leaf', None)
    g.users_collection[0].objects.link(leaf)
    leaf.parent = g
    leaf.location = (w/2-.063, .038, 0)
    leaf.rotation_euler.z = radians(23)
    dw, dh = 1.167, 2.294
    box(leaf, 'Solid panelled door', (-dw/2, 0, dh/2+.0215), (dw, .044, dh), m['putty'], .003)
    for side in (-1, 1):
        for a, b in [(.133, 1.064), (1.187, 2.167)]:
            box(leaf, 'Panel moulding', (-dw/2, side*.023, (a+b)/2),
                (dw-.158, .017, b-a), m['frame'], .009)
            box(leaf, 'Recessed field of door', (-dw/2, side*.028, (a+b)/2),
                (dw-.206, .012, b-a-.046), m['putty'], .008)
        box(leaf, 'Escutcheon', (-dw+.077, side*.032, 1.065),
            (.047, .009, .113), m['screw'], .005)
        cyl(leaf, 'Knob spindle', (-dw+.077, side*.051, 1.092),
            .010, .038, m['screw'], FRONT, .002)
        ball(leaf, 'Porcelain knob', (-dw+.077, side*.071, 1.092),
             (.044, .033, .044), m['frame'])
    for z in (.232, 1.145, 2.108):
        cyl(g, 'Jamb butt hinge', (w/2-.06, .038, z), .009, .064, m['screw'], b=.001)
    # A plain, sealed vestibule visible through the opening and transom.
    alcove = root(ctx, 'Vestibule beyond classroom', inferred=True)
    bounds_box(alcove, 'Vestibule floor', (LEFT-1.16, DOOR_LO-.12, -.13),
               (LEFT-.01, DOOR_HI+.12, 0), m['floor'])
    bounds_box(alcove, 'Vestibule end wall', (LEFT-1.18, DOOR_LO-.12, 0),
               (LEFT-.99, DOOR_HI+.12, 2.98), m['hall'])
    for y in (DOOR_LO-.10, DOOR_HI+.10):
        return_wall = box(alcove, 'Vestibule return wall', (LEFT-.612, y, 1.49),
                          (1.180, .207, 2.98), m['hall'])
        attach(return_wall, g)
    bounds_box(alcove, 'Vestibule ceiling', (LEFT-1.16, DOOR_LO-.12, DOOR_TOP),
               (LEFT-.005, DOOR_HI+.12, DOOR_TOP+.14), m['ceiling'])
    light(alcove, 'Diffuse vestibule ceiling light', (LEFT-.32, 6.91, 2.707),
          (LEFT-1.13, 6.91, 1.16), 5.12, .79, (1., .945, .876), .56)
    light(alcove, 'Vestibule side-wall bounce', (LEFT-.48, 6.22, 1.51),
          (LEFT-1.13, 7.5, 1.15), 2.1, .43, (.968, .961, .927), 1.03)
    return g


def plywood(g, name, outline, surface, face, m, thickness, cross_grain=False):
    """Bent plywood with a radiused perimeter and distinct edge laminations."""
    poly = np.asarray(outline)
    center = poly.mean(0)
    levels = ((-.50, .982), (-.37, 1), (-.19, 1), (.04, 1), (.22, 1), (.40, 1), (.50, .982))
    verts = []
    uvs = []
    for offset, scale in levels:
        for u, v in center+(poly-center)*scale:
            verts.append(surface(u, v, offset*thickness))
            uvs.append((v, u) if cross_grain else (u, v))
    n = len(poly)
    ob = mesh(g, name, verts, skin(n, len(levels)), face, uvs=uvs)
    ob.data.materials.append(m['edge'])
    dark = m.get('glue')
    if dark is None:
        dark = material('Dark birch lamination', (133, 94, 52), .61)
        m['glue'] = dark
    ob.data.materials.append(dark)
    for p in list(ob.data.polygons)[:-2]:
        p.material_index = 1 if p.index//n in (0, 1, 3, 5) else 2
        p.use_smooth = True
    return ob


# Pixel anchor and XY offset back to the centre of the rear face, then
# heading, back width and height, and the dimensions of the tablet. The two
# chairs with the back outside the photograph use a tablet anchor instead.
# The depth and object mask are sampled again when the build is rerun.
CHAIRS = {
    'r1': ((904, 704), 0.006719, -0.000465, 6, 0.454, 0.952, 0.837, 0.27, -0.22, -0.09, 0.795),
    'r2': ((919, 517), 0.024264, -0.007941, 11, 0.452, 0.954, 0.797, 0.377, -0.23, -0.12, 0.69),
    'r3': ((949, 466), -0.007619, -0.005230, 7, 0.448, 0.943, 0.806, 0.325, -0.263, -0.13, 0.67),
    'r4': ((960, 443), -0.010488, -0.004613, 9, 0.432, 0.951, 0.825, 0.343, -0.22, -0.1, 0.68),
    'r5': ((885, 433), 0.064674, 0.010361, 7, 0.424, 0.952, 0.831, 0.375, -0.22, -0.1, 0.68),
    'left_front': ((150, 565), -0.326652, -0.563812, -2, 0.443, 0.944, 0.849, 0.495, -0.168, -0.035, 0.794),
    'm1': ((242, 486), -0.006661, 0.017589, 4, 0.446, 0.957, 0.85, 0.466, -0.193, -0.155, 0.73),
    'm2': ((481, 454), 0.056080, -0.012936, 8, 0.448, 0.957, 0.84, 0.378, -0.225, -0.088, 0.697),
    'm3': ((539, 433), 0.113528, -0.052542, 3, 0.458, 0.948, 0.834, 0.459, -0.208, -0.08, 0.65),
    'm4': ((624, 422), -0.001582, 0.012721, 2, 0.444, 0.944, 0.815, 0.4, -0.22, -0.08, 0.64),
    'l_edge': ((16, 484), -0.325675, -0.492005, -9, 0.447, 0.952, 0.835, 0.46, -0.201, -0.1, 0.65),
    'l1': ((37, 447), -0.056897, -0.005223, -12, 0.45, 0.947, 0.842, 0.568, -0.18, -0.083, 0.59),
    'l2': ((355, 420), 0.007804, -0.011145, -8, 0.447, 0.963, 0.843, 0.432, -0.207, -0.08, 0.67),
    'l3': ((185, 432), -0.010773, -0.013295, -10, 0.401, 0.955, 0.836, 0.523, -0.21, -0.1, 0.65),
    'l5': ((8, 426), -0.109629, -0.029365, -15, 0.425, 0.971, 0.846, 0.452, -0.22, -0.1, 0.65),
    'l4': ((124, 421), 0.013719, -0.010721, -10, 0.44, 0.97, 0.875, 0.482, -0.215, -0.1, 0.646),
}


# Small corrections to placement, frame dimensions, seat and back heights,
# and tablet geometry. Depth and ground contact constrain the fit alongside
# the visible outline, especially where the next chair hides most of the frame.
CHAIR_FITS = {
    'left_front': ((0.018, -0.058, 3.969), (0.108, 0.000, -0.043, -0.033, 0.000), (-0.007, -0.004), (0.000, 0.000, 0.000, 0.105, 0.024, 12.032)),
    'm1': ((-0.013, -0.034, -7.569), (0.020, 0.000, 0.122, 0.028, 0.031), (0.004, -0.018), (0.049, 0.040, 0.000, -0.148, -0.041, 10.932)),
    'm2': ((0.039, 0.000, 0.000), (0.000, 0.046, 0.000, 0.008, 0.000), (0.000, -0.044), (-0.042, -0.063, 0.000, 0.026, 0.088, 2.722)),
    'm3': ((0.0255, -0.0101, 5.7053), (0.0499, 0.1694, 0.1274, 0.0417, -0.0138), (0.0091, -0.0456), (0.0201, -0.0565, -0.0089, -0.1213, 0.3260, -8.1809)),
    'm4': ((0.0650, -0.0270, -0.0650), (-0.0221, -0.0224, 0.0183, -0.0393, -0.0106), (-0.0002, -0.0847), (-0.0719, -0.0627, 0.0054, -0.0722, 0.2056, -5.8063)),
    'l1': ((0.021, -0.034, 2.971), (0.065, 0.000, 0.072, -0.033, 0.009), (-0.007, -0.049), (0.087, 0.066, 0.000, -0.196, 0.025, -2.232)),
    'l2': ((-0.020, -0.034, 5.880), (-0.098, -0.061, 0.056, 0.000, 0.000), (0.012, -0.024), (-0.056, -0.075, -0.025, -0.192, -0.120, 0.027)),
    'l3': ((-0.0629, 0.0505, 3.9688), (-0.1601, -0.1859, -0.0953, -0.0351, -0.0141), (0.0042, -0.0351), (-0.1190, -0.1711, -0.0589, -0.1391, -0.2068, -8.2804)),
    'l4': ((-0.0285, -0.0396, 3.7011), (0.0345, 0.1143, 0.0396, 0.0098, 0.0007), (0.0098, 0.0815), (0.0017, -0.0462, -0.0130, 0.0956, -0.0516, -9.6678)),
    'l5': ((-0.008, 0.000, 0.000), (-0.098, 0.000, -0.063, -0.033, -0.012), (0.000, 0.032), (0.030, 0.095, 0.000, 0.039, 0.076, 10.473)),
    'r1': ((0.000, 0.000, 0.000), (0.060, 0.075, -0.024, 0.003, 0.000), (-0.016, 0.000), (0.030, 0.000, 0.000, -0.079, 0.000, -0.871)),
    'r2': ((0.012, -0.048, -7.579), (0.022, -0.027, -0.050, -0.001, 0.000), (0.000, -0.015), (0.000, 0.142, 0.012, -0.036, -0.029, -7.185)),
    'r3': ((0.005, -0.026, 6.475), (0.015, -0.032, 0.094, -0.028, -0.012), (0.000, 0.006), (0.007, 0.104, 0.000, -0.177, 0.164, -2.562)),
    'r4': ((0.000, -0.013, -8.668), (-0.020, 0.071, 0.014, 0.000, 0.000), (0.000, 0.006), (-0.056, 0.000, 0.000, -0.194, 0.000, 0.000)),
    'r5': ((0.021, 0.000, 2.202), (0.020, 0.010, -0.006, -0.023, -0.014), (0.004, -0.006), (0.046, 0.014, 0.000, -0.043, -0.016, 0.000)),
    'l_edge': ((-0.065, 0.000, -0.664), (-0.151, 0.038, 0.000, 0.000, 0.000), (0.000, 0.000), (-0.049, 0.000, 0.000, -0.043, 0.100, -12.032)),
}


def calibrate_chair(group, fit, tablet, brackets, mounts, shape_center, writing_z):
    placement, frame, elevations, top = fit
    stretch_x, stretch_y, rake_x, rake_y, splay = frame
    back_z, seat_z = elevations
    tx, ty, tz, tw, td, turn = top
    theta = radians(turn)
    turn_table = np.array([[cos(theta), sin(theta)], [-sin(theta), cos(theta)]])
    center = np.asarray(shape_center)
    for ob in group.children:
        me = ob.data
        coords = np.empty((len(me.vertices), 3), dtype=np.float32)
        me.vertices.foreach_get('co', coords.ravel())
        matrix = np.array(ob.matrix_basis, dtype=np.float64)
        basis, origin = matrix[:3, :3], matrix[:3, 3]
        q = coords @ basis.T + origin
        x, y, z = q.T
        if ob == tablet or ob in mounts:
            join = np.ones(len(z))
        elif ob in brackets:
            join = np.clip((z-.55)/(writing_z-.56), 0, 1)**1.4
        else:
            join = np.zeros(len(z))
        frame_weight = 1-join
        ahead = np.clip((y-.04)/.43, 0, 1.2)
        foot = np.clip(1-z/.39, 0, 1)**1.3*np.sign(x)
        back = np.clip((z-.60)/.28, 0, 1)
        seat = np.maximum(0, 1-abs(z-.52)/.19)
        adjusted = np.column_stack((
            x*(1+stretch_x)+frame_weight*(ahead*rake_x+foot*splay),
            y*(1+stretch_y)+frame_weight*ahead*rake_y,
            z+frame_weight*(back*back_z+seat*seat_z)+join*tz,
        ))
        moved = ((q[:, :2]-center)*[1+tw, 1+td]) @ turn_table + center + [tx, ty]
        adjusted[:, :2] += (moved-q[:, :2])*join[:, None]
        coords[:] = (adjusted-origin) @ basis
        me.vertices.foreach_set('co', coords.ravel())
        me.update()
    dx, dy, heading = placement
    group.location.x += dx
    group.location.y += dy
    group.rotation_euler.z += radians(heading)


def desk_chair(ctx, m, survey, label, fit):
    pixel, dx, dy, heading, width, back_top, writing_z, tip_x, far_left, rear, forward = fit
    key = 'desk_chair_'+label
    x, y, _ = survey.mask_anchor(key, pixel)
    g = root(ctx, key, (x+dx, y+dy, 0), heading)
    g['design'] = 'Bent tube tablet-arm chair'
    half = width/2
    back_low = back_top-.286
    seat_z = .517
    tube_r = .0121
    s = half-.018
    birch = m['amber_veneer' if label in ('m2', 'r4') else 'veneer']
    back = rounded([(-half, back_low), (-half, back_top), (half, back_top),
                    (half, back_low)], [.023, .031, .031, .023], 7)
    plywood(g, 'Curved veneer backrest', back,
            lambda u, z, t: (u, .016+.120*(back_top-z)+.037*(u/half)**2+t, z),
            birch, m, .0135)
    seat = rounded([(-half, .029), (half, .029), (half+.007, .439),
                    (-half-.007, .439)], [.049, .049, .053, .053], 7)
    plywood(g, 'Saddle seat veneer', seat,
            lambda u, v, t: (u, v, seat_z+.020*(abs(u)/half)**2
                              +.022*((v-.19)/.25)**2+t), birch, m, .014, cross_grain=True)
    # The forward writing field is broad. A rounded, narrower arm runs back
    # alongside the sitter and leaves clear access from the left.
    inside = tip_x-.177
    tablet = rounded([(far_left, .255), (inside-.020, .255),
                      (inside, rear+.019), (tip_x, rear),
                      (tip_x+.004, forward-.012), (far_left+.009, forward)],
                     [.054, .034, .032, .080, .083, .063], 8)
    tablet_finish = m[{'left_front': 'old_tablet', 'm2': 'buff_tablet', 'r4': 'buff_tablet'}.get(label, 'tablet')]
    tablet_face = plywood(g, 'High-pressure laminate tablet and birch ply edge', tablet,
            lambda u, v, t: (u, v, writing_z-.011+t), tablet_finish, m, .022)

    # A continuous horseshoe wraps around the rear of the backrest and bends
    # under the seat at both ends where it joins the front tube weldments.
    arch = []
    for j in range(27):
        a = j*pi/26
        z = back_top-.165+.104*sin(a)
        u = s*.86*cos(a)
        v = .016+.120*(back_top-z)+.037*(u/half)**2-.019
        arch.append((u, v, z))
    arch_ends = []
    for k in (1, -1):
        first = arch[0 if k == 1 else -1]
        arch_ends.append(bent([first, (k*s, .052, .702), (k*(s+.003), .068, .55),
                               (k*s, .147, .485), (k*s, .272, .495)], 3))
    tube(g, 'Bent backrest and seat cradle',
         list(reversed(arch_ends[0]))+arch[1:-1]+arch_ends[1], tube_r, m['steel'], n=12)
    for k in (-1, 1):
        u = k*s
        frame = [(k*(s+.052), -.045, .016), (u, .055, .420), (u, .104, .474),
                 (u, .337, .492), (u, .414, .498), (k*(s+.053), .496, .016)]
        tube(g, 'Side frame and splayed legs', bent(frame), tube_r, m['steel'], n=12)
        for yy in (-.045, .496):
            box(g, 'Rubber chair glide', (k*(s+.052), yy, .014),
                (.030, .029, .028), m['rubber'], .006)
        for z in (back_top-.119, back_top-.213):
            u = k*(s*.83 if z > back_top-.17 else s*.97)
            yy = .016+.120*(back_top-z)+.037*(u/half)**2
            cyl(g, 'Backrest mounting rivet', (u, yy-.019, z), .0078, .012, m['screw'], FRONT, .001, 12)
            cyl(g, 'Recessed seatback rivet', (u, yy+.008, z), .0063, .004, m['screw'], FRONT, .0008, 12)
    for v in (.097, .395):
        strip(g, 'Welded seat crossmember', (-s, v, .496), (s, v, .496), .0105, m['steel'])
    for v, z in [(.043, .214), (.427, .208)]:
        strip(g, 'Stretcher', (-s-.025, v, z), (s+.025, v, z), .0075, m['steel'])
    # Bent right support follows the rounded nose and turns under the top.
    u = tip_x-.076
    nose_support = tube(g, 'Tablet arm and nose support',
         bent([(s, .048, .675), (s+.065, .036, .676), (u-.017, rear+.078, .743),
               (u, rear+.055, writing_z-.035), (u, rear+.12, writing_z-.027),
               (u, .319, writing_z-.027)]), .0108, m['steel'], n=12)
    forward_support = tube(g, 'Forward rising tablet strut',
         bent([(s, .411, .49), (s+.022, .410, .584), (u+.021, .386, .705),
               (u+.017, .377, writing_z-.033), (u-.018, .377, writing_z-.025)]),
         .0108, m['steel'], n=12)
    mounts = [box(g, 'Tablet mounting lug', (x, y, writing_z-.027), (.035, .043, .010),
                  m['screw'], .003) for x, y in [(u, rear+.080), (u, .393), (far_left+.103, .449)]]
    # A wire book tray, open so it casts the same fine shadows as the frame.
    zz = .227
    tray_w = s+.016
    tube(g, 'Book rack rim',
         rounded([(-tray_w, .08, zz), (tray_w, .08, zz), (tray_w, .406, zz+.016),
                  (-tray_w, .406, zz+.016)], .043, 5), .0042, m['steel'], n=8, closed=True)
    for j in range(5):
        u = (j-2)*tray_w*.39
        strip(g, 'Book rack wire', (u, .083, zz), (u, .402, zz+.016), .0028, m['steel'], 7)
    bpy.context.view_layer.update()
    calibrate_chair(g, CHAIR_FITS[label], tablet_face, (nose_support, forward_support), mounts,
                    ((tip_x+far_left)/2, (forward+rear)/2), writing_z)
    return g


def book(g, m, at, width, depth, height, color, yaw=0):
    x, y, z = at
    box(g, 'Paper block', (x, y, z+height/2),
        (width-.016, depth-.013, height-.005), m['paper'], .0015, (0, 0, yaw))
    for k in (0, 1):
        box(g, 'Clothbound cover', (x, y, z+.0016+k*(height-.0032)),
            (width, depth, .0032), m[color], .001, (0, 0, yaw))
    box(g, 'Cloth spine', (x+sin(yaw)*depth*.485, y-cos(yaw)*depth*.485, z+height/2),
        (width, .008, height), m[color], .002, (0, 0, yaw))


def teacher_furniture(ctx, m):
    d = root(ctx, 'teacher_desk', (-.341, 6.490, 0))
    w, dep, h = 1.447, .766, .858
    box(d, 'Solid oak desktop', (0, 0, h-.021), (w+.049, dep+.053, .042), m['teacher'], .012)
    box(d, 'Desktop rounded edge bead', (0, -.392, h-.041), (w+.025, .021, .018), m['edge'], .004)
    box(d, 'Oak front modesty panel', (0, -dep/2+.017, .453), (w-.026, .034, .674),
        m['teacher'], .004)
    for x in (-w/2+.028, w/2-.028):
        box(d, 'Frame-and-panel end', (x, 0, .451), (.037, dep-.028, .698), m['teacher'], .004)
        for y in (-dep/2+.024, dep/2-.023):
            box(d, 'Desk stile to floor', (x, y, .398), (.052, .051, .796), m['teacher'], .003)
    for x in (-w/2+.043, w/2-.043, .106):
        box(d, 'Front panel stile', (x, -dep/2-.004, .452), (.036, .023, .694), m['teacher'], .004)
    box(d, 'Recessed plinth', (0, -.207, .036), (w-.065, .315, .072), m['darkwood'], .003)
    inside = root(ctx, 'Teacher desk rear fittings', tuple(d.location), inferred=True)
    attach(inside, d)
    box(inside, 'Drawer cabinet frame', (w*.302, .016, .436), (.474, dep-.081, .700), m['teacher'], .004)
    for z in (.247, .433, .619, .756):
        hh = .107 if z > .70 else .167
        box(inside, 'Inset drawer face', (w*.302, dep/2-.014, z),
            (.420, .028, hh), m['teacher'], .003)
        tube(inside, 'Drawer handle',
             bent([(w*.302-.070, dep/2-.001, z), (w*.302-.069, dep/2+.023, z),
                   (w*.302+.068, dep/2+.023, z), (w*.302+.070, dep/2-.001, z)], 2),
             .0048, m['brass'], n=10)
    box(inside, 'Pencil drawer front', (-.250, dep/2-.016, .746),
        (.560, .031, .094), m['teacher'], .004)
    tube(inside, 'Pencil drawer pull', [(-.294, dep/2+.011, .746), (-.206, dep/2+.011, .746)],
         .005, m['brass'], n=10)

    books = root(ctx, 'books_desk', (-.890, 6.53, h))
    book(books, m, (-.009, .010, 0), .369, .212, .023, 'burgundy', -.016)
    book(books, m, (-.035, .066, .023), .272, .184, .043, 'blue', .065)
    book(books, m, (.115, -.003, .023), .146, .117, .012, 'darkwood', -.08)
    attach(books, d)
    boxes = root(ctx, 'boxes_desk', (-.583, 6.64, h))
    box(boxes, 'Chalk carton base', (.021, -.022, .018), (.147, .106, .036), m['chalk'], .003)
    box(boxes, 'Chalk carton lid', (.021, -.022, .038), (.155, .113, .012), m['chalk'], .003)
    box(boxes, 'Upright spare chalk carton', (-.030, .098, .064), (.126, .065, .128), m['chalk'],
        .003, (0, -.052, .030))
    attach(boxes, d)

    for key, pos, yaw, height, width in [
        ('teacher_chair', (.087, 7.740, 0), 184, .955, .505),
        ('chair_back_corner', (-4.558, 7.572, 0), -21.17, 1.011, .485),
    ]:
        g = root(ctx, key, pos, yaw)
        if key == 'chair_back_corner':
            g.scale = (1.1165, 1.1733, 1)
        rail_low = height-(.19 if key == 'teacher_chair' else .246)
        o = rounded([(-width/2, rail_low), (-width/2, height-.023), (-width*.37, height),
                     (width*.37, height), (width/2, height-.023), (width/2, rail_low)], .029)
        timber = m['ebonized' if key == 'teacher_chair' else 'darkwood']
        plywood(g, 'Shaped wooden top rail', o,
                lambda x, z, t: (x, -.022+.082*(height-z)+.052*(x/(width/2))**2+t, z),
                timber, m, .034)
        seat_width = .375 if key == 'teacher_chair' else width+.006
        box(g, 'Broad wooden chair seat', (0, .166, .490), (seat_width, .381, .033),
            m['darkwood'], .021, seg=5)
        for k in (-1, 1):
            u = k*(seat_width/2-.025)
            tube(g, 'Rear chair stile',
                 [(u, -.055, .012), (u, .025, .470), (u, -.020, height-.029)],
                 .020, m['darkwood'], n=12)
            box(g, 'Front chair leg', (u, .333, .240), (.030, .033, .480),
                m['darkwood'], .004, (radians(-3), 0, k*radians(1)))
            box(g, 'Chair apron', (u, .175, .449), (.025, .330, .047), m['darkwood'], .002)
        for y in (.029, .326):
            box(g, 'Chair apron rail', (0, y, .450), (seat_width-.031, .026, .047), m['darkwood'], .002)
            box(g, 'Chair stretcher', (0, y, .235), (seat_width-.031, .021, .022), m['darkwood'], .002)


def radiator(ctx, m, label, lo, hi, cap_u, cap_z):
    g = root(ctx, label)
    xa, xb = .799, 1.004
    za, zb = .081, .783
    count = round((hi-lo)/.037)
    pitch = (hi-lo)/count
    for j in range(count):
        y = lo+pitch*(j+.5)
        box(g, 'Joined cast radiator section', ((xa+xb)/2, y, (za+zb)/2),
            (xb-xa, pitch+.003, zb-za), m['iron'], .014, seg=3)
        # The exposed return and crown turn around each raised water channel.
        tube(g, 'Rounded radiator fluting',
             bent([(xa+.018, y, za+.007), (xa+.003, y, za+.042), (xa+.003, y, zb-.042),
                   (xa+.016, y, zb-.006), (xb-.026, y, zb-.006)], 2),
             .008, m['iron'], n=8)
    for y in (lo+.091, hi-.101):
        box(g, 'Cast radiator foot', (.906, y, .056), (.114, .060, .112), m['iron'], .011)
        box(g, 'Wall anchor', (1.027, y, .592), (.111, .042, .075), m['iron'], .004)
    for z in (.172, .664):
        cyl(g, 'Tapping boss', ((xa+xb)/2, lo-.006, z), .048, .022, m['iron'], FRONT, .006)
    cyl(g, 'Radiator stopcock base', (cap_u, lo-.015, cap_z), .046, .024, m['iron'], FRONT, .005)
    cyl(g, 'Hexagonal plug', (cap_u, lo-.033, cap_z), .034, .027, m['iron'], FRONT, .003, 8)
    cyl(g, 'Valve stem', (cap_u, lo-.052, cap_z), .013, .015, m['iron'], FRONT, .002)
    return g


def heating(ctx, m):
    radiator(ctx, m, 'radiator_far', 5.396, 6.458, .877, .711)
    g = radiator(ctx, m, 'radiator_near', 3.566, 4.565, .938, .700)
    supply = root(ctx, 'radiator_pipe', (.935, 3.534, 0))
    path = bent([(0, -.016, .012), (0, -.016, .162), (0, .002, .186),
                 (0, .027, .179), (0, .043, .174)])
    tube(supply, 'Radiator supply riser', path, .016, m['iron'], n=14)
    cyl(supply, 'Floor collar', (0, -.016, .007), .030, .014, m['iron'], b=.002)
    cyl(supply, 'Compression union', (0, -.016, .108), .022, .038, m['iron'], b=.003, n=8)
    cyl(supply, 'Top cap', (0, -.016, .189), .017, .026, m['iron'], b=.003, n=12)
    attach(supply, g)


def read_reference(ctx):
    source = bpy.data.images.load(ctx.scene['photo'], check_existing=False)
    data = np.empty(len(source.pixels), dtype=np.float32)
    source.pixels.foreach_get(data)
    result = data.reshape(source.size[1], source.size[0], 4)[::-1, :, :3].copy()
    bpy.data.images.remove(source)
    return result


def rectify(image, corners, size):
    """Sample a front-facing rectangular print from its four source corners."""
    design = []
    for (u, v), (x, y) in zip([(0, 0), (1, 0), (1, 1), (0, 1)], corners):
        design.extend([[u, v, 1, 0, 0, 0, -u*x, -v*x],
                       [0, 0, 0, u, v, 1, -u*y, -v*y]])
    homography = np.r_[np.linalg.solve(design, np.ravel(corners)), 1].reshape(3, 3)
    u, v = np.meshgrid((np.arange(size[0])+.5)/size[0], (np.arange(size[1])+.5)/size[1])
    flat = np.stack([u, v, np.ones_like(u)], axis=-1) @ homography.T
    x = np.clip(flat[..., 0]/flat[..., 2], 0, image.shape[1]-1.001)
    y = np.clip(flat[..., 1]/flat[..., 2], 0, image.shape[0]-1.001)
    ix, iy = x.astype(int), y.astype(int)
    a, b = (x-ix)[..., None], (y-iy)[..., None]
    return ((1-b)*((1-a)*image[iy, ix]+a*image[iy, ix+1])
            +b*((1-a)*image[iy+1, ix]+a*image[iy+1, ix+1]))


def box_blur(a, radius):
    for axis in (0, 1):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (radius+1, radius)
        cs = np.cumsum(np.pad(a, pads, mode='edge'), axis=axis, dtype=np.float64)
        if axis == 0:
            a = cs[2*radius+1:] - cs[:-2*radius-1]
        else:
            a = cs[:, 2*radius+1:] - cs[:, :-2*radius-1]
        a /= 2*radius+1
    return a


def even_paper_light(rgb):
    """Remove the broad illumination slope measured on blank paper patches."""
    h, w = rgb.shape[:2]
    grey = rgb @ np.array([.30, .58, .12])
    patches, lightness = [], []
    for v in (.19, .40, .61, .82):
        for u in (.19, .40, .61, .82):
            patch = grey[int((v-.077)*h):int((v+.077)*h), int((u-.077)*w):int((u+.077)*w)]
            patches.append((1, u-.5, v-.5))
            lightness.append(np.percentile(patch, 88))
    patches, lightness = np.asarray(patches), np.asarray(lightness)
    keep = lightness >= np.percentile(lightness, 18)
    center, dx, dy = np.linalg.lstsq(patches[keep], lightness[keep], rcond=None)[0]
    u, v = np.meshgrid(np.linspace(-.5, .5, w), np.linspace(-.5, .5, h))
    gradient = np.clip(1 + (u*dx+v*dy)/max(center, .2), .88, 1.12)
    return rgb/gradient[..., None]


def slate_dust(mat, pigment):
    """Simulate sparse deposits from a worn felt eraser."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    color = nodes.get('Principled BSDF').inputs['Base Color']
    uv = nodes.new('ShaderNodeTexCoord')
    across = nodes.new('ShaderNodeVectorMath')
    across.operation = 'MULTIPLY'
    across.inputs[1].default_value = (4.7, 38, 1)
    links.new(uv.outputs['UV'], across.inputs[0])
    wipe = nodes.new('ShaderNodeTexNoise')
    wipe.inputs['Scale'].default_value = 1
    wipe.inputs['Detail'].default_value = 3.3
    wipe.inputs['Distortion'].default_value = .32
    links.new(across.outputs[0], wipe.inputs['Vector'])
    coverage = nodes.new('ShaderNodeMapRange')
    coverage.inputs['From Min'].default_value = .49
    coverage.inputs['From Max'].default_value = .75
    coverage.inputs['To Max'].default_value = .11
    links.new(wipe.outputs['Fac'], coverage.inputs['Value'])
    blend = nodes.new('ShaderNodeMixRGB')
    blend.inputs[2].default_value = linear((130, 127, 120))
    links.new(coverage.outputs[0], blend.inputs[0])
    links.new(pigment, blend.inputs[1])
    links.new(blend.outputs[0], color)


def artwork(name, photo, uv, size, medium):
    rgb = rectify(photo, uv, size)
    if medium == 'chalk':
        grey = rgb @ np.array([.30, .56, .14])
        high = np.maximum(0, grey-box_blur(grey, 13)-.006)
        ink = np.clip(high*2.63, 0, .74)**.84
        ink[-18:, -size[0]//4:] = 0
        # Chalk pigment over unlit slate; the photographed glare is removed.
        rgb = np.array([.291, .290, .283]) + ink[..., None]*np.array([.63, .63, .64])
    elif medium == 'paper':
        rgb = even_paper_light(rgb)
        white = np.maximum(.56, np.percentile(rgb, 87, axis=(0, 1)))
        rgb = np.clip(rgb*np.array([.985, .985, .998])/white, 0, 1)
    elif medium == 'lettering':
        grey = rgb @ np.array([.41, .36, .23])
        ink = np.clip((grey-box_blur(grey, 11)-.018)*3.64, 0, 1)
        rgb = np.array([.179, .151, .121])+ink[..., None]*np.array([.81, .66, .46])
    else:
        # Compensation is for the print as a whole, with lighting supplied by
        # the room. Local variation here comes from the printed pigments.
        white = np.maximum(.56, np.percentile(rgb, 91, axis=(0, 1)))
        rgb = np.clip(rgb*np.array([1.020, 1.087, 1.122])/white, 0, .98)
    data = bpy.data.images.new(name, size[0], size[1], alpha=False)
    pixels = np.ones((size[1], size[0], 4), dtype=np.float32)
    pixels[..., :3] = rgb[::-1]
    data.pixels.foreach_set(pixels.ravel())
    data.update()
    data.pack()
    mat = material(name, (208, 201, 182), .79)
    mat['sr_photo'] = 1
    nt = mat.node_tree
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image, tex.extension = data, 'EXTEND'
    nt.links.new(tex.outputs[0], nt.nodes.get('Principled BSDF').inputs['Base Color'])
    if medium == 'chalk':
        slate_dust(mat, tex.outputs['Color'])
        flecks(mat, 225, .00019, .29)
    elif medium in ('paper', 'map'):
        flecks(mat, 420 if medium == 'paper' else 225, .00017, .38, (1.0, .83, 1.2))
    return mat


def quad(g, name, corners, thick, face, edges):
    vertices = np.asarray(corners, dtype=float)
    normal = np.cross(vertices[1]-vertices[0], vertices[3]-vertices[0])
    normal /= np.linalg.norm(normal)
    verts = [*vertices, *(vertices+normal*thick)]
    # Match the diagonal on both sides of a flexed sheet so the two skins
    # stay the given thickness apart under triangulation.
    faces = [(3, 2, 0), (2, 1, 0), (4, 5, 6), (4, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
             (2, 3, 7, 6), (3, 0, 4, 7)]
    ob = mesh(g, name, verts, faces, face, uvs=[(0, 1), (1, 1), (1, 0), (0, 0)]*2)
    ob.data.materials.append(edges)
    for p in list(ob.data.polygons)[2:]:
        p.material_index = 1
    return ob


def framed(g, m, c, width, backing, edge):
    c = np.asarray(c)
    quad(g, 'Solid panel backing', c, .021, backing, backing)
    for p, q in zip(c, np.roll(c, -1, axis=0)):
        strip(g, 'Rounded frame bead', p, q, width*.31, edge)
        u = (p+q)/2
        across = Vector(q-p).to_track_quat('X', 'Z').to_euler()
        box(g, 'Mitred perimeter frame', u, (np.linalg.norm(q-p)+width*.82, .025, width),
            edge, .002, across)


def wall_art(ctx, m, survey, left, back):
    photo = read_reference(ctx)
    def panel(key, pix, dim, medium, axis, value, thickness, edge, support, face_pix=None):
        g = root(ctx, key)
        face = artwork(key.replace('_', ' ').title()+' print', photo, face_pix or pix, dim, medium)
        quad(g, 'Printed face', survey.plane(pix, axis, value), thickness, face, edge)
        attach(g, support)
        return g

    panel('alphabet_short', [(432, 221), (480, 219), (480, 243), (433, 244)],
          (116, 53), 'lettering', 1, 8.233, .018, m['card'], back)
    panel('alphabet_long', [(485, 221), (974, 200), (975, 226), (485, 244)],
          (900, 51), 'lettering', 1, 8.396, .022, m['card'], back)

    for i, uv in enumerate([
            [(604, 182), (655, 180), (656, 202), (604, 204)],
            [(727, 177), (789, 174), (789, 196), (728, 197)]], 1):
        face_pix = uv
        if i == 2:
            # The pendant covers the last digits in the reference. The
            # uninterrupted card is drawn as lettering on the wooden board.
            g = root(ctx, 'number_board_2')
            c = survey.plane(uv, 1, 8.391)
            quad(g, 'Painted number plaque', c, .027, m['card'], m['card'])
            printed_numbers(g, c, '678910', m)
            attach(g, back)
        else:
            panel('number_board_1', uv, (139, 58), 'lettering', 1, 8.391, .027, m['card'], back,
                  face_pix=face_pix)

    outer = [(542, 267.5), (830, 261.8), (832, 418.8), (542.5, 418.1)]
    inside = [(549, 273), (820, 266.2), (821, 410), (549, 410)]
    g = root(ctx, 'blackboard')
    c = survey.plane(outer, 1, 8.339)
    framed(g, m, c, .048, m['board'], m['slate_trim'])
    board_face = artwork('Chalk pigment on slate', photo,
                         [(549, 274), (818, 267), (819, 409), (549, 410)], (810, 420), 'chalk')
    quad(g, 'Slate writing surface', survey.plane(inside, 1, 8.333), .014, board_face, m['board'])
    a, b = c[3], c[2]
    box(g, 'Chalk tray', (a+b)/2 + (0, -.044, -.006),
        (np.linalg.norm(b-a), .101, .033), m['frame'], .004)
    box(g, 'Wooden slate eraser', (-2.032, 8.296, .811), (.128, .066, .029),
        m['darkwood'], .005, (0, 0, .05))
    cyl(g, 'Chalk stub', (-2.240, 8.280, .800), .0062, .043, m['chalk'], SIDE, .001, 12)
    attach(g, back)

    g = panel('map', [(327, 234), (432, 232), (432, 353), (327, 353)],
              (320, 347), 'map', 1, 8.414, .006, m['paper'], back)
    p = survey.plane([(327, 234), (432, 232), (432, 353), (327, 353)], 1, 8.411)
    strip(g, 'Upper map batten', p[0], p[1], .010, m['teacher'])
    strip(g, 'Lower map batten', p[3], p[2], .012, m['teacher'])

    boards = [
        ('cork_board_right', [(860, 241.8), (1031, 240.5), (1032, 355), (861, 354.5)],
         1, 8.383, back, [
             [(868, 255), (896, 252), (899, 290), (873, 292)],
             [(894, 246), (925, 246), (925, 286), (895, 286)],
             [(921, 255), (952, 254), (956, 293), (924, 296)],
             [(966, 244), (1021, 242), (1022, 282), (966, 283)],
             [(872, 306), (911, 304), (912, 343), (873, 344)],
             [(926, 306), (956, 309), (951, 347), (922, 344)],
             [(940, 296), (969, 292), (976, 330), (944, 337)],
             [(961, 303), (997, 302), (996, 341), (962, 341)],
             [(1000, 294), (1030, 289), (1036, 328), (1006, 333)],
         ]),
        ('cork_board_left', [(-68, 183.6), (85.5, 211), (85, 350.2), (-68, 353)],
         0, LEFT+.030, left, [
             [(17, 211), (47, 219), (48, 263), (19, 259)],
             [(35, 211), (63, 211), (66, 261), (37, 260)],
             [(54, 225), (83, 231), (82, 274), (52, 269)],
             [(0, 266), (31, 272), (31, 314), (0, 308)],
             [(35, 276), (63, 271), (60, 318), (36, 321)],
             [(60, 301), (82, 303), (82, 349), (55, 348)],
         ]),
    ]
    for key, outline, axis, value, support, sheets in boards:
        g = root(ctx, key)
        corners = survey.plane(outline, axis, value)
        framed(g, m, corners, .042, m['cork'], m['putty'])
        for frac in (.24, .76):
            v = corners[0]*(1-frac)+corners[1]*frac
            v[2] -= .075
            v[axis] += -.024 if axis == 0 else .025
            dims = (.017, .063, .052) if axis == 0 else (.063, .031, .052)
            box(g, 'Cork board hanging cleat', v, dims, m['darkwood'], .001)
        for i, pixels in enumerate(sheets):
            off = .005+.0014*i
            position = value+off if axis == 0 else value-off
            front = survey.plane(pixels, axis, position)
            front[2, axis] += .006 if axis == 0 else -.006
            sheet = artwork('Classwork '+key.split('_')[-1]+' '+str(i+1), photo, pixels, (122, 151), 'paper')
            quad(g, 'Pinned exercise sheet', front, .0014, sheet, m['paper'])
            for j, k in [(0, 1)]:
                at = front[j]*.63+front[k]*.37
                at[2] -= .018
                at[axis] += .0017 if axis == 0 else -.0017
                ball(g, 'Drawing pin', at, (.009, .009, .008),
                     m['burgundy' if i % 3 == 0 else 'brass'], n=9, rings=5)
        attach(g, support)

    location = survey.plane([(123.3, 336.7)], 0, LEFT+.013)[0]
    switch = root(ctx, 'light_switch', location, 90)
    box(switch, 'Bakelite cover plate', (0, -.008, 0), (.220, .015, .122), m['putty'], .007)
    box(switch, 'Recessed switch mounting block', (0, .007, 0),
        (.172, .020, .096), m['putty'], .002)
    box(switch, 'Small toggle', (-.004, -.020, .001), (.018, .021, .037), m['frame'], .002,
        (radians(21), 0, 0))
    for u in (-.083, .083):
        cyl(switch, 'Slotted mounting screw', (u, -.018, 0), .0037, .004, m['screw'], FRONT, .0008, 10)
    attach(switch, left)

    screen = root(ctx, 'screen_roll')
    points = survey.plane([(521, 255.8), (847, 246.2)], 1, 8.306)
    a, b = points
    # The white roller and catch bar are in front of a shallow fixed cassette.
    strip(screen, 'Roller housing', a+(0, .034, .014), b+(0, .034, .014), .036, m['screen'], 18)
    strip(screen, 'Rolled projection screen', a, b, .026, m['screen'], 18)
    strip(screen, 'Pull bar', a+(0, -.018, -.033), b+(0, -.018, -.033), .012, m['putty'])
    for p in (a, b):
        box(screen, 'Projector screen end cap', p+(0, .059, .009),
            (.031, .12, .097), m['frame'], .006)
    attach(screen, back)
    luminaire = light(screen, 'Slate wash from the roller valance', (-1.967, 8.214, 2.171),
                      (-1.967, 8.355, 1.58), 26, 2.73, (1, .960, .901), .032)
    luminaire.visible_glossy = False


DIGITS = [
    [(-.41, -.70), (-.44, .60), (-.23, .96), (.25, .96), (.43, .67), (.43, -.66),
     (.22, -.98), (-.24, -.98), (-.41, -.70)],
    [(-.35, .55), (.12, .92), (.12, -.98)],
    [(-.44, .59), (-.24, .94), (.23, .97), (.44, .66), (.39, .23), (-.42, -.89), (.47, -.94)],
    [(-.38, .91), (.29, .95), (.40, .55), (.20, .12), (-.11, .07), (.30, -.02),
     (.46, -.42), (.34, -.85), (-.09, -.96), (-.45, -.72)],
    [( .24, -.97), (.24, .97), (-.48, -.28), (.48, -.28)],
    [( .38, .94), (-.36, .94), (-.46, .11), (.16, .15), (.45, -.13), (.41, -.72),
     (.19, -.94), (-.19, -.95), (-.43, -.73)],
    [( .34, .83), (-.16, .94), (-.39, .56), (-.45, -.48), (-.27, -.94), (.16, -.96),
     (.44, -.63), (.44, -.28), (.23, -.05), (-.14, -.05), (-.41, -.26)],
    [(-.46, .94), (.45, .94), (-.12, -.95)],
    [( .00, .04), (-.41, .42), (-.36, .80), (.00, .96), (.35, .80), (.40, .43),
     (.00, .04), (-.43, -.31), (-.44, -.65), (-.25, -.92), (.21, -.97),
     (.45, -.71), (.43, -.30), (.00, .04)],
    [( .38, .15), (.21, -.66), (-.11, -.96), (-.40, -.79), (.22, -.72), (.43, .07),
     (.38, .68), (.15, .95), (-.22, .94), (-.44, .63), (-.42, .25), (-.23, .06), (.38, .15)],
]


def lettering(g, chars, center, x_axis, z_axis, width, height, radius, mat):
    for i, numeral in enumerate(chars):
        x = (i-(len(chars)-1)/2)*width*1.16
        drawing = DIGITS[int(numeral)]
        closed = drawing[0] == drawing[-1]
        p = [center+x_axis*(x+u*width)+z_axis*(v*height/2)
             for u, v in drawing[:len(drawing)-int(closed)]]
        tube(g, 'Numeral '+numeral, bent(p, 2) if not closed else p, radius, mat, n=7, closed=closed)


def printed_numbers(g, c, chars, m):
    w = np.linalg.norm(c[1]-c[0])
    h = np.linalg.norm(c[0]-c[3])
    right = (c[1]-c[0])/w
    up = (c[0]-c[3])/h
    lettering(g, chars, c.mean(0)+(0, -.001, 0), right, up, w/6.65, h*.62, .004,
              m['edge'])


def clock(ctx, m, back):
    g = root(ctx, 'clock', (-1.836, 8.422, 2.774))
    lathe(g, 'Moulded clock body', (0, 0, 0),
          [(-.006, .173), (.019, .191), (.065, .194), (.090, .187), (.102, .177)],
          m['ink'], 48, FRONT)
    ring(g, 'Polished clock bezel', (0, -.098, 0), .173, .010, m['ink'], axis=1, n=64)
    cyl(g, 'Ivory dial', (0, -.101, 0), .163, .004, m['paper'], FRONT, .001, 64)
    for i in range(60):
        a = i*tau/60
        box(g, 'Minute dial mark', (.148*sin(a), -.104, .148*cos(a)),
            (.0025, .0015, .014 if i % 5 == 0 else .007), m['ink'], 0, (0, a, 0))
        if i % 5 == 0:
            lettering(g, str(i//5 or 12), np.array([.117*sin(a), -.104, .117*cos(a)]),
                      np.array([1, 0, 0]), np.array([0, 0, 1]), .016, .027, .00155, m['ink'])
    for a, l, w, shift in [(radians(255), .077, .009, .111),
                             (radians(188), .119, .005, .115)]:
        box(g, 'Clock hand', (sin(a)*l*.41, -shift, cos(a)*l*.41),
            (w, .003, l), m['ink'], .001, (0, a, 0))
    cyl(g, 'Hand pin', (0, -.118, 0), .007, .005, m['brass'], FRONT, .001, 14)
    attach(g, back)


def cloth_shape(g, name, profiles, mat):
    verts = []
    steps = 32
    for j, (x, y, z, rx, ry) in enumerate(profiles):
        for i in range(steps):
            a = tau*i/steps
            wobble = 1+.11*sin(5*a+.44*j)+.045*cos(9*a-1.19*j)
            verts.append((x+rx*cos(a)*wobble, y+ry*sin(a)*wobble,
                          z+.011*sin(3*a+.29*j)*min(1, rx/.06)))
    return mesh(g, name, verts, skin(steps, len(profiles)), mat, smooth=True)


def coat_rack(ctx, m):
    rack = root(ctx, 'coat_stand', (-3.628, 8.092, 0))
    lathe(rack, 'Turned oak upright', (0, 0, 0),
          [(.028, .022), (.14, .032), (.26, .031), (.30, .024), (.45, .031),
           (.48, .028), (1.425, .027), (1.45, .030), (1.50, .030),
           (1.53, .025), (1.838, .025), (1.857, .031), (1.892, .031),
           (1.916, .014)], m['darkwood'], 24)
    for a in (.12, .12+tau/3, .12+tau*2/3):
        # Keep the tripod clear of the backing wall.
        yspan = .214 if sin(a) > 0 else .265
        p = [(0, 0, .246), (.073*cos(a), .073*sin(a), .163),
             (.181*cos(a), yspan*.76*sin(a), .066),
             (.244*cos(a), yspan*sin(a), .024)]
        tube(rack, 'Bent oak coat stand foot', bent(p), .022, m['darkwood'], n=12)
    for a in (1.8, 3.75, 5.65):
        p = [(0, 0, 1.823), (.046*cos(a), .046*sin(a), 1.854),
             (.096*cos(a), .096*sin(a), 1.894), (.100*cos(a), .100*sin(a), 1.884)]
        tube(rack, 'Turned coat hook', bent(p, 2), .011, m['darkwood'], n=12)
        ball(rack, 'Hook finial', p[-1], (.031, .031, .032), m['darkwood'], n=10, rings=6)

    coat = root(ctx, 'coat', (-3.694, 7.983, 0), -7)
    cloth_shape(coat, 'Hanging coat body', [
        (-.034, -.011, .946, .066, .053), (-.046, -.010, .981, .111, .075),
        (-.055, .000, 1.120, .118, .075), (-.043, .006, 1.304, .095, .065),
        (-.024, .009, 1.476, .069, .047), (.006, .013, 1.658, .055, .040),
        (.015, .018, 1.797, .038, .036), (.015, .022, 1.852, .019, .019),
    ], m['coat'])
    cloth_shape(coat, 'Empty hanging sleeve', [
        (.053, -.041, 1.040, .035, .037), (.038, -.048, 1.109, .043, .044),
        (.021, -.053, 1.282, .044, .041), (.006, -.051, 1.464, .047, .041),
        (.016, -.036, 1.622, .045, .040), (.026, -.020, 1.726, .036, .035),
    ], m['coat'])
    tube(coat, 'Folded collar seam',
         bent([(.008, -.017, 1.704), (-.014, -.026, 1.798), (.013, .006, 1.868),
               (.044, .024, 1.853), (.046, .007, 1.759)], 2), .014, m['coat'], n=10)
    tube(coat, 'Stitched front seam',
         bent([(-.038, -.047, 1.666), (-.063, -.061, 1.47), (-.077, -.078, 1.235),
               (-.081, -.060, 1.010)]), .0022, m['hide'], n=7)
    attach(coat, rack)

    bag = root(ctx, 'coat_bag', (-3.469, 7.945, 1.398), -11)
    box(bag, 'Structured leather satchel', (0, 0, 0), (.283, .096, .211), m['hide'], .022,
        (0, radians(-11), 0), seg=5)
    v = rounded([(-.160, -.016), (-.158, .109), (.135, .112),
                 (.148, -.017), (.071, -.043), (-.084, -.046)], .035, 6)
    ob = plywood(bag, 'Stitched leather flap', v,
                 lambda x, z, t: (x, -.055+.025*(z/.13)**2+t, z+.010),
                 m['hide'], dict(m, edge=m['hide'], glue=m['hide']), .009)
    ob.rotation_euler.y = radians(-11)
    tube(bag, 'Rounded flap edge', [(x, -.061+.025*(z/.13)**2, z+.010) for x, z in v],
         .0029, m['hide'], n=8, closed=True).rotation_euler.y = radians(-11)
    for u in (-.109, .112):
        box(bag, 'Shoulder strap mounting tab', (u, -.013, .080),
            (.026, .032, .063), m['hide'], .006)
    tube(bag, 'Hanging shoulder strap',
         bent([(-.116, -.011, .096), (-.158, .008, .25), (-.177, .104, .465),
               (-.157, .126, .477), (-.137, .093, .423), (-.092, .038, .261),
               (.104, -.007, .096)], 3), .008, m['hide'], n=10)
    cyl(bag, 'Satchel clasp', (0, -.061, -.002), .015, .008, m['brass'], FRONT, .002, 16)
    cyl(bag, 'Satchel lock button', (0, -.068, -.002), .006, .006, m['screw'], FRONT, .001, 12)
    attach(bag, rack)


def ceiling_hardware(ctx, m, ceiling):
    for key, x, y, z, r in [
        ('vent_front', -2.188, 5.364, 3.222, .253),
        ('vent_right', .022, 7.556, 3.208, .229),
        ('vent_back', -4.389, 7.385, 3.184, .170),
    ]:
        g = root(ctx, key, (x, y, z))
        cyl(g, 'Ceiling diffuser socket', (0, 0, .012), r, .035, m['ceiling'], b=.004, n=52)
        ring(g, 'Vent outer flange', (0, 0, -.006), r-.011, .010, m['vent'], n=55)
        cyl(g, 'Recessed diffuser cup', (0, 0, -.005), r*.944, .009, m['ceiling'], b=.004, n=48)
        for k, drop in [(.89, .023), (.735, .032), (.59, .036)]:
            ring(g, 'Spun concentric vent louvre', (0, 0, -drop),
                 r*k, .0077, m['vent'], n=52)
        lathe(g, 'Hollowed central baffle', (0, 0, 0),
              [(-.044, r*.36), (-.043, r*.46), (-.031, r*.51), (-.017, r*.46)],
              m['vent'], 48, b=.002)
        if z+.029 < HEIGHT:
            cyl(g, 'Recessed duct collar', (0, 0, (HEIGHT-z)/2),
                r*.86, HEIGHT-z, m['ceiling'], b=.001, n=40)
        attach(g, ceiling)

    left = root(ctx, 'pipes_left')
    far = root(ctx, 'pipes_back')
    for i in range(3):
        x = -4.665 + i*.074
        d = i*.028
        connection = (-4.648+i*.066, 7.124, 3.136-i*.0045)
        path = [
            (x, 4.49, 3.176), (x, 5.970+d, 3.160),
            (x, 6.075+d, 3.133), (x, 6.095+d, 2.963),
            (x, 6.170+d, 2.904), (x, 6.346+d, 2.904),
            (x, 6.413+d, 2.935), (x, 6.449+d, 3.115),
            (x, 6.562+d, 3.155), connection,
        ]
        tube(left, 'Bent ceiling conduit', bent(path, 2), .024, m['pipe'], n=14)
        box(left, 'Ceiling conduit clip', (x, 4.70, 3.204), (.043, .042, .052), m['putty'], .003)
        path = [connection, (-4.656+i*.067, 7.33, 3.132-i*.0045),
                (-4.622+i*.062, 8.12, 3.108+i*.0035),
                (-4.585+i*.054, 8.29, 3.091+i*.005),
                (-4.515+i*.042, 8.42, 3.066+i*.007)]
        tube(far, 'Rear ceiling conduit', bent(path, 2), .022, m['pipe'], n=12)
    tube(left, 'Return elbow by near wall',
         bent([(-4.876, 4.162, 3.214), (-4.852, 4.179, 3.072),
               (-4.805, 4.230, 3.024), (-4.751, 4.305, 3.020),
               (-4.704, 4.353, 3.036), (-4.688, 4.378, 3.093),
               (-4.685, 4.38, 3.217)], 2), .024, m['pipe'], n=14)
    attach(left, ceiling)
    attach(far, ceiling)

    right = root(ctx, 'pipes_right')
    for y, z in [(6.11, 3.194), (7.94, 3.131)]:
        box(right, 'Continuous metal saddle rail', (.521, y, z),
            (.414, .033, .023), m['pipe'], .004)
        for x in (.336, .705):
            cyl(right, 'Saddle rail anchor', (x, y, z-.012), .010, .012, m['screw'], b=.002, n=12)
    for i in range(3):
        x = .442+i*.078
        d = i*.014
        path = [(x, 4.35, 3.187), (x, 6.191+d, 3.174),
                (x, 6.273+d, 3.153), (x, 6.301+d, 3.099),
                (x, 6.313+d, 2.973), (x, 6.377+d, 2.925),
                (x, 6.598+d, 2.929), (x, 6.657+d, 2.991),
                (x, 6.731+d, 3.086), (x, 6.848+d, 3.110), (x, 8.105, 3.109),
                (x, 8.202, 3.101), (x, 8.255, 3.075), (x, REAR+.008, 3.070)]
        tube(right, 'Bent overhead heating line', bent(path, 2), .0285, m['pipe'], n=16)
        for y, z in [(6.11, 3.172), (7.94, 3.109)]:
            ring(right, 'Split saddle around conduit', (x, y, z),
                 .029, .004, m['pipe'], axis=1, n=22)
        cyl(right, 'Union sleeve at rear return', (x, 8.15, 3.106),
            .033, .047, m['pipe'], FRONT, .002, 16)
    attach(right, ceiling)


def pendants(ctx, m, survey, ceiling):
    for name, pixel, plane_y, cap, size in [
        ('lamp_front_left', (168, 101), 4.645, HEIGHT, (.259, .238)),
        ('lamp_front_right', (742, 54), 4.607, HEIGHT, (.237, .253)),
        ('lamp_back_left', (395, 184), 6.79, 3.042, (.257, .222)),
        ('lamp_back_right', (796, 164), 6.79, 3.042, (.231, .219)),
    ]:
        x, y, z = survey.plane([pixel], 1, plane_y)[0]
        lamp = root(ctx, name, (x, y, z))
        r, h = size
        r *= 1.026
        profile = [(-h*.47, r*.30), (-h*.435, r*.54), (-h*.33, r*.77),
                   (-h*.10, r*.93), (h*.13, r), (h*.30, r*.956),
                   (h*.39, r*.68), (h*.46, r*.20)]
        finish = m['corner_globe'] if name == 'lamp_front_left' else m['globe']
        lathe(lamp, 'Pressed opal schoolhouse lamp shade', (0, 0, 0),
              profile, finish, 8, (0, 0, radians(11)), b=.004)
        cyl(lamp, 'Shade cap and socket', (0, 0, h*.50), r*.185, .031, m['screw'], b=.003)
        lathe(lamp, 'Tapered pendant socket collar', (0, 0, h*.59),
              [(-.014, .018), (.002, .019), (.017, .012), (.028, .008)],
              m['screw'], 16, b=.001)
        zh = cap-z
        lathe(lamp, 'Ceiling canopy', (0, 0, zh-.010),
              [(-.019, .012), (-.009, .013), (-.003, .034), (.007, .039),
               (.012, .037)], m['frame'], 24)
        strip(lamp, 'Vertical pendant stem', (0, 0, h*.60+.019), (0, 0, zh-.01),
              .0065, m['pipe'], 11)
        # Lamps contribute a soft local pool and a little ceiling bounce from
        # the opal glass above the socket.
        source = light(lamp, 'Downward pendant illumination', (0, 0, -h*.49),
                       (0, 0, -1), 7.9, r*1.09, (1, .890, .751), r*1.09)
        source.visible_glossy = False
        attach(lamp, ceiling)


def courtyard(ctx, m):
    """The two deep vertical openings visible through the middle sash."""
    g = root(ctx, 'Plain courtyard return seen through the glazing', inferred=True)
    stucco = pbr(ctx, 'Courtyard lime render', (225, 216, 198), 'plastered_wall_02',
                 1.65, .29, .95, .21)
    lo, hi, y, height = 2.04, 3.24, 12.5, 5.15
    a, b, c, d = 2.515, 2.671, 2.796, 3.028
    shutter = material('Weathered black paint in courtyard recesses', (8, 11, 10), .91)
    shutter.node_tree.nodes.get('Principled BSDF').inputs['Specular IOR Level'].default_value = .12
    bounds_box(g, 'Courtyard paving', (1.40, 10.2, -.155), (4.35, 13.30, -.007), stucco)
    for u, v in [(lo, a), (b, c), (d, hi)]:
        bounds_box(g, 'Courtyard pier', (u, y, 0), (v, y+.33, height), stucco)
    bounds_box(g, 'Continuous courtyard lintel', (lo, y, 4.46), (hi, y+.33, height), stucco)
    bounds_box(g, 'Lower head of the narrow recess', (a, y, 4.12), (b, y+.33, 4.46), stucco)
    bounds_box(g, 'Courtyard plinth', (lo, y, 0), (hi, y+.33, .71), stucco)
    for u, v, top in [(a, b, 4.12), (c, d, 4.46)]:
        bounds_box(g, 'Recessed painted shutter', (u, y+.29, .71), (v, y+.33, top), shutter)
        for x in (u+.004, v-.004):
            bounds_box(g, 'Timber jamb in the recess', (x-.008, y+.019, .71),
                       (x+.008, y+.31, top), shutter)
    masonry = pbr(ctx, 'Pale mineral render across the near window', (221, 200, 173),
                   'plastered_wall_02', .78, .29, 1.12, .26)
    flecks(masonry, 80, .001, .44)
    bounds_box(g, 'Pale masonry return beyond the near pane', (3.39, 12.58, -.12),
               (3.93, 12.82, 4.87), masonry, .002)


def lighting(ctx):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.threads_mode, scene.render.threads = 'FIXED', 6
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 72
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 9
    scene.cycles.diffuse_bounces = 5
    scene.cycles.glossy_bounces = 4
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_indirect = 6.0
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    sky = bpy.data.worlds.new('Soft blue daylight sky')
    sky.use_nodes = True
    bg = sky.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (.889, .941, 1, 1)
    # A hazy horizon is brighter than the upper sky. The gradient is in
    # world directions, seen equally by the windows, materials and cameras.
    nt = sky.node_tree
    direction = nt.nodes.new('ShaderNodeTexCoord')
    axis = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(direction.outputs['Normal'], axis.inputs[0])
    elevation = nt.nodes.new('ShaderNodeMath')
    elevation.operation = 'ABSOLUTE'
    nt.links.new(axis.outputs['Z'], elevation.inputs[0])
    radiance = nt.nodes.new('ShaderNodeMapRange')
    radiance.interpolation_type = 'SMOOTHERSTEP'
    for key, value in [('From Min', .14), ('From Max', .73), ('To Min', 3.07), ('To Max', 1.68)]:
        radiance.inputs[key].default_value = value
    nt.links.new(elevation.outputs[0], radiance.inputs['Value'])
    nt.links.new(radiance.outputs[0], bg.inputs['Strength'])
    scene.world = sky
    rig = root(ctx, 'Sun and soft daylight at the three windows', inferred=True)
    sun = bpy.data.lights.new('Late morning sun', 'SUN')
    sun.energy, sun.angle, sun.color = 6.10, radians(.53), (1.0, .938, .849)
    source = bpy.data.objects.new(sun.name, sun)
    rig.users_collection[0].objects.link(source)
    source.parent = rig
    source.rotation_euler = Vector((-1, -.20, -.57)).to_track_quat('-Z', 'Y').to_euler()
    for i, (lo, hi) in enumerate(BAYS):
        u = (lo+hi)/2
        power = (21.5, 23.3, 15.3, 9.07)[i]
        x = RIGHT+WINDOW_SKEW*(REAR-u)
        aim = (LEFT, u+(.92 if i != 1 else -.28), 1.69)
        if i == 2:
            aim = (-1.6, u+.54, .77)
        bounced = light(rig, 'Soft sky at the window reveal', (x-.018, u, 1.895),
                        aim, power, (hi-lo)*.84, (.927, .951, 1), 1.69)
        bounced.data.spread = radians((125, 94, 91, 112)[i])
        bounced.visible_transmission = False
        bounced.visible_glossy = False


def build(ctx):
    survey = Survey(ctx)
    m = palette(ctx)
    right, left, back, ceiling = shell(ctx, m)
    for i, (a, b) in enumerate(BAYS, 1):
        window(ctx, m, i, a, b)
    door(ctx, m)
    for label, fit in CHAIRS.items():
        desk_chair(ctx, m, survey, label, fit)
    teacher_furniture(ctx, m)
    heating(ctx, m)
    blinds(ctx, m)
    bay_alignment = root(ctx, 'Measured angle of the window wall', (RIGHT, REAR, 0), inferred=True)
    for member in [right, *(bpy.data.objects[f'window_{i}'] for i in range(1, 5))]:
        attach(member, bay_alignment)
    bay_alignment.rotation_euler.z = radians(.7448)
    wall_art(ctx, m, survey, left, back)
    clock(ctx, m, back)
    coat_rack(ctx, m)
    ceiling_hardware(ctx, m, ceiling)
    pendants(ctx, m, survey, ceiling)
    courtyard(ctx, m)
    lighting(ctx)
    # Keep the provenance of unobserved continuations without opening the
    # room or exposing the inside of the solid wall meshes.
    partition_shell(ctx, list(ctx.collections['scene'].objects))

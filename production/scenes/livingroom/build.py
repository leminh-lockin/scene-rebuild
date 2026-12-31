"""Living room in metres, reconstructed in the fixed OpenCV camera frame.

Positions below are depth-mask medians refined by ray/plane intersections at
feet, shelf tops and wall attachments. All detail is independent of the camera.
"""
import json
from math import sin, cos, sqrt, pi, tau, radians
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from production.kit import (asset, root, child, attach, partition_shell, box, mesh, cyl, ball, tube, ring,
                            skin, lathe, reskin, rest_on, material, pbr, glass, linear, light)

X_END, Y_END = 2.48, -1.55
FRONT = (pi/2, 0, 0)
SIDE = (0, pi/2, 0)


def palette(ctx):
    # Measured sRGB medians include shadows. These are diffuse colours before
    # illumination. Map gains are normalised by the CC0 image's linear mean.
    m = {}
    for key, col, rough, metal in [
        ('brass', (243, 192, 123), .165, .94), ('nickel', (216, 210, 201), .154, .95),
        ('bronze', (89, 55, 34), .32, .73), ('wire', (40, 32, 29), .35, .65),
        ('wine', (68, 4, 9), .139, .49), ('ink', (21, 17, 18), .36, .08),
        ('bakelite', (35, 26, 24), .22, .17), ('screen', (18, 10, 6), .032, .22),
        ('cream', (231, 221, 203), .42, 0), ('paper', (223, 208, 186), .62, 0),
        ('white', (241, 240, 242), .36, .06), ('aluminium', (176, 166, 160), .29, .36),
        ('grille', (139, 120, 110), .65, .17), ('red', (190, 21, 20), .34, .06),
        ('blue', (33, 62, 104), .41, 0), ('olive', (103, 142, 30), .4, 0),
        ('leaf', (59, 99, 31), .48, 0), ('orange', (241, 74, 10), .51, 0),
        ('ochre', (252, 167, 37), .45, 0), ('claret', (120, 32, 23), .5, 0),
        ('sand', (173, 126, 72), .57, 0), ('binding', (43, 24, 20), .71, 0),
        ('cord', (92, 70, 50), .54, 0), ('taupe', (157, 130, 104), .8, 0)]:
        m[key] = material(key, col, rough, metal)
    # Low-reflection, warm-tinted cover glass on the switched-off panel.
    screen = m['screen'].node_tree.nodes.get('Principled BSDF')
    screen.inputs['Specular IOR Level'].default_value = .49
    screen.inputs['Specular Tint'].default_value = linear((255, 219, 183))
    screen.inputs['Coat Weight'].default_value = .23
    screen.inputs['Coat Roughness'].default_value = .025
    m['glass'] = glass('Smoked tea glass', (230, 218, 207), .315, .074)
    m['slat'] = glass('Rolled jalousie glass', (226, 225, 217), .505, .21)
    slat_bs = m['slat'].node_tree.nodes.get('Principled BSDF')
    slat_bs.inputs['Transmission Weight'].default_value = .24
    slat_bs.inputs['Metallic'].default_value = .03
    m['glass_rim'] = material('Tinted glass rim', (172, 144, 83), .19, .46)
    m['storm'] = glass('Clear outer pane', (254, 254, 254), .045, .07)
    m['edge'] = material('Polished float glass edge', (70, 56, 40), .14, .48)
    m['bulb'] = material('Frosted diffuser', (184, 179, 205), .43, glow=.067)
    m['led'] = material('Green LCD', (89, 201, 151), glow=.8)
    m['wall'] = pbr(ctx, 'Warm ivory emulsion', (235, 227, 217), 'beige_wall_001', 2, .28, 1.18, .24)
    m['sidewall'] = pbr(ctx, 'Ivory in the reveal', (243, 233, 218), 'beige_wall_001', 2, .28, 1.18, .24)
    plaster(m['wall'])
    plaster(m['sidewall'])
    m['ceiling'] = pbr(ctx, 'Honey ash', (255, 231, 194), 'oak_veneer_03', 1.2, .589, 1.18)
    m['floor'] = stone()
    m['grout'] = material('Pearl grey grout', (144, 133, 130), .63)
    m['wood'] = pbr(ctx, 'Dark mahogany', (85, 42, 28), 'dark_wood', 1.05, .042, .52, .32, .16)
    m['frame'] = calm_wood('Oxblood enamel', (74, 39, 29), (96, 52, 37))
    m['window_iron'] = material('Painted window iron', (67, 56, 45), .57, .12)
    m['door'] = calm_wood('Door red-brown', (90, 31, 22), (108, 41, 28))
    m['door_moulding'] = calm_wood('Door moulding', (70, 29, 19), (86, 38, 24))
    m['skirt'] = pbr(ctx, 'Travertine skirting', (164, 128, 99), 'large_floor_tiles_02', 1.45, .187, .63)
    m['silk'] = pbr(ctx, 'Old gold damask', (233, 212, 164), 'rough_linen', .47, .403, .53, .77, .22)
    damask(m['silk'])
    fabric = m['silk'].node_tree.nodes.get('Principled BSDF')
    fabric.inputs['Sheen Weight'].default_value = .155
    fabric.inputs['Sheen Tint'].default_value = linear((255, 229, 161))
    for key, col in [('cognac', (108.43, 50.38, 21.79)), ('russet', (116.73, 57.27, 42.18)),
                     ('chocolate', (105, 51, 29)), ('chestnut', (91, 41, 19))]:
        welt = {'cognac': (115, 58, 33), 'russet': (125, 62, 44)}.get(key, col)
        m[key+'_welt'] = material(key+' welt', tuple(round(v*.63) for v in welt), .235, coat=.22)
        # The height map repeats a grain about every 20 of its 2048 texels.
        # At 215 mm per tile a metre contains 4.65 repeats, ~2.1 mm per grain.
        m[key] = pbr(ctx, key.title() + ' hide', col, 'brown_leather', .215, .036, .216, .32, .14)
        # The two sofas are matter than the chairs: at a grazing angle a glossy
        # coat mirrors the bright room and lays a grey veil over their backs.
        hide_finish(m[key], *((0., .02) if key in ('cognac', 'russet') else ()))
        veins = [n for n in m[key].node_tree.nodes if n.type == 'MIX_RGB'][0].inputs[2]
        k = {'cognac': [0.7587, 0.7495, 0.546], 'russet': [0.8632, 0.8571, 0.9264]}.get(key, (1., 1., 1.))
        veins.default_value = [veins.default_value[i]*k[i] for i in range(3)] + [1.]
        if key == 'cognac':
            m[key].node_tree.nodes.get('Principled BSDF').inputs['Coat Tint'].default_value = linear((255, 222, 196))
    m['rosewood'] = pbr(ctx, 'Oiled stool', (65, 19, 10), 'dark_wood', .79, .042, .47, .39, .075)
    m['rosewood'].node_tree.nodes.get('Principled BSDF').inputs['Specular IOR Level'].default_value = .12
    m['wine'].node_tree.nodes.get('Principled BSDF').inputs['Coat Weight'].default_value = .23
    m['runner'] = pbr(ctx, 'Runner weave', (116, 89, 74), 'dirty_carpet', .68, .026, 1.05, .65)
    m['rug'] = pbr(ctx, 'Cut pile wool', (181, 117, 68), 'dirty_carpet', .85, .026, 1.08, .75)
    return m


def shader_node(mat, kind, xy, **values):
    node = mat.node_tree.nodes.new('ShaderNode'+kind)
    node.location = xy
    for key, value in values.items():
        node.inputs[key].default_value = value
    return node


def relief(me, hide):
    """Signed mean curvature from the change of normals along each edge.

    Average over an extra ring to suppress tessellation noise before estimating
    bend in inverse metres. Keep both the grain and wear fixed to the object.
    """
    v = np.empty((len(me.vertices), 3), np.float32)
    me.vertices.foreach_get('co', v.ravel())
    n = np.empty_like(v)
    me.vertices.foreach_get('normal', n.ravel())
    edges = np.empty((len(me.edges), 2), np.int32)
    me.edges.foreach_get('vertices', edges.ravel())
    i, j = np.vstack((edges, edges[:, ::-1])).T
    d = v[i]-v[j]
    lengths = np.maximum(.002, np.linalg.norm(d, axis=1))
    weights = 1/lengths
    totals = np.bincount(i, weights)

    def smooth(field, passes):
        for _ in range(passes):
            avg = np.array([np.bincount(i, weights*a[j])/totals for a in field.T]).T
            field = .5*(field+avg)
        return field

    n = smooth(n, 4)
    n /= np.maximum(1e-6, np.linalg.norm(n, axis=1, keepdims=True))
    bend = np.sum(d*(n[i]-n[j]), axis=1)/lengths**2
    k = smooth((np.bincount(i, weights*bend)/totals)[:, None], 3).ravel()
    wear = .39*np.tanh(np.maximum(0, k-1.8)/7) + .48*np.tanh(np.minimum(0, k)/6)
    # Less handled outside backs. The rolled shoulders and arm caps
    # are burnished, particularly where the rolled seam turns down the side.
    x, y, z = v.T
    back = np.clip((y-.30)/.12, 0., 1.)
    high = np.exp(-((z-.67)/.084)**2)
    shoulder = np.clip((abs(x)/abs(x).max()-.72)/.19, 0., 1.)
    if hide == 'cognac':
        wear += -.10*back + .30*high*shoulder   # no painted shadow: light must do that
    elif hide == 'russet':
        wear += -.12*back + .32*high*shoulder
    else:
        wear += .115*high*shoulder - .06
    attr = me.attributes.new('Edge wear', 'FLOAT', 'POINT')
    attr.data.foreach_set('value', wear.astype(np.float32))


def calm_wood(name, dark, light_):
    """Varnished timber: quiet upright grain, low contrast, no tiled map."""
    mat = material(name, dark, .3, coat=.19)
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    bs.inputs['Specular IOR Level'].default_value = .25
    squash = shader_node(mat, 'VectorMath', (-900, 300))
    squash.operation = 'MULTIPLY'
    squash.inputs[1].default_value = (28., 28., 1.6)
    nt.links.new(shader_node(mat, 'TexCoord', (-1100, 300)).outputs['Object'], squash.inputs[0])
    grain = shader_node(mat, 'TexNoise', (-700, 300), Scale=1., Detail=3., Distortion=.6)
    nt.links.new(squash.outputs[0], grain.inputs[0])
    ramp = shader_node(mat, 'ValToRGB', (-450, 300))
    a, b = ramp.color_ramp.elements
    a.position, a.color = .35, linear(dark)
    b.position, b.color = .68, linear(light_)
    nt.links.new(grain.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bs.inputs['Base Color'])
    return mat


def hide_finish(mat, lacquer=.15, specular=.29):
    """Fine grain over slower variations in dye, polish and compression."""
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    bs.location.x = 750
    nt.nodes.get('Material Output').location.x = 1090
    bs.inputs['Specular IOR Level'].default_value = specular
    bs.inputs['Specular Tint'].default_value = linear((255, 180, 122))
    grain = bs.inputs['Base Color'].links[0].from_socket
    rough = bs.inputs['Roughness'].links[0].from_socket
    normal = bs.inputs['Normal'].links[0].from_socket
    coords = nt.nodes.get('Texture Coordinate').outputs['Object']
    def scalar(operation, a, b, xy):
        node = shader_node(mat, 'Math', xy)
        node.operation = operation
        for index, value in enumerate([a, b]):
            if isinstance(value, (int, float)):
                node.inputs[index].default_value = value
            else:
                nt.links.new(value, node.inputs[index])
        return node.outputs[0]
    field = shader_node(mat, 'TexNoise', (-940, 1020), Scale=2.46, Detail=4.3, Roughness=.61)
    nt.links.new(coords, field.inputs[0])
    dye = scalar('SUBTRACT', field.outputs['Fac'], .5, (-705, 1080))
    dye = scalar('MULTIPLY', dye, 1.2, (-500, 1080))
    wear = shader_node(mat, 'Attribute', (-500, 840))
    wear.attribute_name = 'Edge wear'
    polish = scalar('ADD', dye, wear.outputs['Fac'], (-270, 970))
    # Curvature and location affect roughness only, never albedo.
    gain = scalar('ADD', dye, 1.0, (-55, 970))
    gain = scalar('MAXIMUM', gain, .12, (130, 970))
    tint = shader_node(mat, 'VectorMath', (380, 710))
    tint.operation = 'SCALE'
    nt.links.new(grain, tint.inputs[0])
    nt.links.new(gain, tint.inputs['Scale'])
    softness = scalar('MULTIPLY', polish, -.185, (-35, 340))
    softness = scalar('ADD', softness, .165, (135, 340))
    final = scalar('ADD', softness, rough, (312, 340))
    final = scalar('MAXIMUM', final, .18, (499, 340))
    # Irregular fine stress lines, stretched across the upholstery.
    stretch = shader_node(mat, 'VectorMath', (-925, -790))
    stretch.operation = 'MULTIPLY'
    stretch.inputs[1].default_value = (1.1, 1.4, 5.8)
    nt.links.new(coords, stretch.inputs[0])
    fold = shader_node(mat, 'TexNoise', (-695, -785), Scale=10.7, Detail=3.5, Distortion=1.6)
    nt.links.new(stretch.outputs[0], fold.inputs[0])
    ridge = scalar('SUBTRACT', fold.outputs['Fac'], .51, (-430, -765))
    ridge = scalar('ABSOLUTE', ridge, 0., (-235, -765))
    ridge = scalar('MINIMUM', ridge, .075, (-48, -765))
    bump = shader_node(mat, 'Bump', (332, -388), Strength=.38, Distance=.003)
    nt.links.new(ridge, bump.inputs['Height'])
    nt.links.new(normal, bump.inputs['Normal'])
    # Crackle: centimetre cells with wandering, sunken borders that hold less
    # polish than the crowns. Relief and roughness only.
    warp = shader_node(mat, 'TexNoise', (-930, -1420), Scale=38., Detail=2.)
    nt.links.new(coords, warp.inputs[0])
    bent = shader_node(mat, 'VectorMath', (-700, -1420))
    bent.operation = 'MULTIPLY_ADD'
    bent.inputs[1].default_value = (.016, .016, .016)
    nt.links.new(warp.outputs['Color'], bent.inputs[0])
    nt.links.new(coords, bent.inputs[2])
    cells = shader_node(mat, 'TexVoronoi', (-470, -1420), Scale=92.)
    cells.feature = 'DISTANCE_TO_EDGE'
    nt.links.new(bent.outputs[0], cells.inputs['Vector'])
    crown = scalar('MINIMUM', scalar('DIVIDE', cells.outputs['Distance'], .13, (-240, -1420)),
                   1., (-60, -1420))
    crackle = shader_node(mat, 'Bump', (520, -420), Strength=.51, Distance=.00062)
    nt.links.new(crown, crackle.inputs['Height'])
    nt.links.new(bump.outputs[0], crackle.inputs['Normal'])
    nt.links.new(crackle.outputs[0], bs.inputs['Normal'])
    # Thin, transparent protective lacquer. Rubbing leaves the convex
    # edges smoother than the grain in the broad, unhandled panels.
    coat = scalar('ADD', lacquer, scalar('MULTIPLY', wear.outputs['Fac'], .43, (280, 80)), (464, 80))
    nt.links.new(scalar('MAXIMUM', coat, .04, (620, 80)), bs.inputs['Coat Weight'])
    bs.inputs['Coat IOR'].default_value = 1.39
    bs.inputs['Coat Roughness'].default_value = .19
    nt.links.new(bump.outputs[0], bs.inputs['Coat Normal'])
    dull = scalar('MULTIPLY', scalar('SUBTRACT', 1., crown, (110, -1420)), .10, (290, -1420))
    nt.links.new(scalar('ADD', final, dull, (700, 340)), bs.inputs['Roughness'])
    # Crackle: millimetre-wide paler veins that wander over the whole hide.
    vein = shader_node(mat, 'TexNoise', (-695, -1080), Scale=74., Detail=2.2, Distortion=2.4)
    nt.links.new(coords, vein.inputs[0])
    line = scalar('SUBTRACT', vein.outputs['Fac'], .5, (-430, -1080))
    line = scalar('ABSOLUTE', line, 0., (-235, -1080))
    line = scalar('DIVIDE', line, .045, (-48, -1080))
    line = scalar('SUBTRACT', 1., line, (152, -1080))
    line = scalar('MAXIMUM', line, 0., (331, -1080))
    # A very narrow, slightly paler line on raised stress marks.
    scuff = scalar('LESS_THAN', ridge, .006, (152,-832))
    fade = scalar('MULTIPLY', scuff, .062, (331,-856))
    fade = scalar('ADD', fade, scalar('MULTIPLY', line, .12, (510,-1080)), (510,-856))
    rub = shader_node(mat, 'MixRGB', (570, 735))
    nt.links.new(fade, rub.inputs[0])
    nt.links.new(tint.outputs[0], rub.inputs[1])
    rub.inputs[2].default_value = linear((209, 143, 92))
    nt.links.new(rub.outputs[0], bs.inputs['Base Color'])


def refine(ob, size=.0065):
    """Rebuild the scan with an even, closed mesh. Its long triangles spread
    the normals of a rounded corner half way across the flat panel next to
    it, and were too coarse to hold a fold."""
    mod = ob.modifiers.new('Even leather', 'REMESH')
    mod.mode, mod.voxel_size = 'VOXEL', size
    dense = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    ob.modifiers.remove(mod)
    bm = bmesh.new()
    bm.from_mesh(dense)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(dense)
    bm.free()
    ob.data = dense


def round_ends(me, radius):
    """Fillet the upright corners where the outside back meets the two ends.

    The scan turns them in about 5 cm, which reads as a hard edge of shade;
    the stuffed cover rounds them far more widely.
    """
    co = np.empty((len(me.vertices), 3), np.float32)
    me.vertices.foreach_get('co', co.ravel())
    x, y, z = co.T.copy()
    levels = np.linspace(z.min(), z.max(), 40)
    mid = abs(x) < .35
    end, back = [], []
    for level in levels:
        band = abs(z-level) < .02
        end.append(abs(x[band]).max() if band.any() else 0.)
        back.append(y[band & mid].max() if (band & mid).any() else y[band].max() if band.any() else 0.)
    du = abs(x) - (np.interp(z, levels, end)-radius)
    dv = y - (np.interp(z, levels, back)-radius)
    d = np.hypot(du, dv)
    over = (du > 0) & (dv > 0) & (d > radius)
    k = radius/d[over]
    co[over, 0] = np.sign(x[over])*(abs(x[over]) - du[over]*(1-k))
    co[over, 1] = y[over] - dv[over]*(1-k)
    me.vertices.foreach_set('co', co.ravel())
    me.update()


def creases(me, key):
    """Pull the cover into the seams, then gather the surplus on either side.

    Work in three charts on the closed scan: distance around the outside
    corner, angle around each arm roll, and the face of the back cushion.
    All dimensions (including displacement along the normal) are metres.
    """
    xyz = np.empty((len(me.vertices), 3), np.float32)
    n = np.empty_like(xyz)
    me.vertices.foreach_get('co', xyz.ravel())
    me.vertices.foreach_get('normal', n.ravel())
    half = abs(xyz[:, 0]).max()
    chair = key.startswith('armchair')
    orange = key == 'sofa_orange'
    rng = random.Random(key+' upholstery')
    move = np.zeros(len(xyz))

    def ease(t):
        t = np.clip(t, 0, 1)
        return t*t*(3-2*t)

    def crease(q):
        # Narrow valley and two much broader shoulders.
        return .44*np.exp(-.21*q*q)-1.37*np.exp(-q*q)

    for sign in (-1, 1):
        sel = np.flatnonzero((sign*xyz[:, 0] > half-.53) & (xyz[:, 2] > .07))
        x, y, z = xyz[sel].T
        inset = half-sign*x
        outer = ease((.205-inset)/.09)
        if chair:
            outer = ease((.25-inset)/.08)
        join = panel_join(z, chair)
        # Continue a tuck around the turn without stamping it on the flat back.
        s = y-join + ease((y-.27)/.15)*(.87*inset-.04)
        depth = .007*crease(s/.014)*ease((z-.07)/.13)*ease((.95-z)/.14)
        depth *= outer
        for level, slope, length, w, amount in [
                (.212, -.18, .16, .013, .004), (.298, .14, .21, .016, .007),
                (.378, -.12, .19, .018, .007), (.428, .19, .23, .012, .005),
                (.505, -.08, .28, .022, .010), (.574, .13, .27, .022, .009),
                (.633, .36, .30, .014, .009), (.695, .51, .26, .012, .006)]:
            level += rng.uniform(-.014, .014)
            slope += rng.uniform(-.09, .09)
            t = s/length
            q = (z-level-slope*s-.013*np.sin(4.5*t))/(w*(1+.38*np.clip(t,0,1)))
            depth += (.79 if orange else .42)*amount*crease(q)*ease((s+.023)/.072)*ease((1-t)/.6)*outer
        # Smaller tucks run forwards across the side panel from the same seam.
        for i in range(6):
            z0 = .17+.082*i+rng.uniform(-.025,.025)
            length = rng.uniform(.083,.241)
            q = (z-z0+s*rng.uniform(-.42,.38)+.006*np.sin(28*s))/.009
            depth += .0027*crease(q)*ease(-s/.04)*ease((length+s)/.09)*outer

        # Cylindrical coordinates on the arm. At the front the hide wraps
        # over the cap. At the other end it bunches into the back cushion.
        xc, zc = roll_centre(half, chair, orange)
        phi = np.arctan2(z-zc, sign*x-xc)
        arm = ease((.37-inset)/.07)*ease((z-.46)/.091)*ease((.83-z)/.07)
        for end, direction in ((-.438, 1), (.164, -1)):
            run = (y-end)*direction
            tuck = .0054*crease(run/.012)
            for k in range(13):
                theta = -.58+.303*k+rng.uniform(-.081,.081)
                length = rng.uniform(.074,.192)
                t = run/length
                bend = rng.uniform(-.34,.34)*t+.038*np.sin(5*t+k)
                q = (phi-theta-bend)/rng.uniform(.061,.104)
                tuck += rng.uniform(.003,.0065)*crease(q)*ease((run+.008)/.034)*ease((1-t)/.66)
            depth += tuck*arm
        # Creases spreading into the backrest from the padded insert.
        face = ease((.19-y)/.10)*ease((y+.10)/.09)*ease((z-.47)/.13)
        dist = inset-(.315 if chair else .38)
        for k in range(7):
            dz = z-(.73 if chair else .68)-rng.uniform(-.021,.021)
            q = (dz+dist*(k-3)*.245+.009*np.sin(23*dist+k))/.011
            depth += .004*crease(q)*ease(-dist/.065)*ease((dist+.24)/.11)*face
        # Short diagonal pulls on the shoulders below the crown.
        crown = ease((z-.64)/.15)*ease((y-.09)/.12)*ease((.30-inset)/.18)
        for k in range(6):
            d = y-.235-.034*k
            q = (z-.75-.038*k+.61*d+.68*inset)/.010
            depth += .0024*crease(q)*ease((d+.05)/.065)*ease((.14-d)/.09)*crown
        move[sel] += depth
    # Relax the raised centre joint on the outer back, keeping the
    # padded top edge and the natural rake of the panel.
    if orange:
        x, y, z = xyz.T
        strip = np.flatnonzero((abs(x)<.27) & (y>.36) & (z>.105) & (z<.90))
        fit = np.stack((np.ones(len(strip)), x[strip], z[strip], z[strip]**2), 1)
        surface = fit @ np.linalg.lstsq(fit, y[strip], rcond=None)[0]
        weight = ease((.26-abs(x[strip]))/.17)*ease((z[strip]-.11)/.12)*ease((.89-z[strip])/.12)
        xyz[strip,1] += weight*np.clip(surface-y[strip], -.005, .005)
    # The outside back is stretched almost flat between its fastenings.
    x, y, z = xyz.T
    back = ease((y-.345)/.081)*ease((z-.09)/.08)*ease((.84-z)/.15)
    for k in range(5):
        centre = rng.uniform(-.76,.76)*half
        u = (x-centre)/rng.uniform(.26,.62)
        q = (z-.18-.116*k+.012*np.sin(4*u+k)+.035*u)/.009
        move += .0025*crease(q)*ease(1-abs(u))*back
    xyz += n*(.011*np.tanh(move/.011))[:, None]
    me.vertices.foreach_set('co', xyz.ravel())
    me.update()


def panel_join(z, chair):
    return (.143 if chair else .18) + .022*np.sin(8*z) + .33*np.maximum(z-.65, 0)


def roll_centre(half, chair, orange):
    return half-(.128 if chair else .14), (.646 if chair else .657 if orange else .612)


def smooth_patch(me, side=-1, centre=(.96, .40), reach=.27, rounds=40, level=.42, half=.28):
    """Relax the crumpled rear corner of the scan, feathered to nothing.

    Taubin steps (shrink, then inflate) keep the outline. UV-split vertices are
    welded for the neighbourhoods, so no seam can open.
    """
    co = np.empty((len(me.vertices), 3))
    single = np.empty((len(me.vertices), 3), np.float32)
    me.vertices.foreach_get('co', single.ravel())
    co[:] = single
    _, first, weld = np.unique(np.round(co, 5), axis=0, return_index=True, return_inverse=True)
    weld = weld.ravel()
    v = co[first]
    edges = np.empty((len(me.edges), 2), np.int32)
    me.edges.foreach_get('vertices', edges.ravel())
    e = np.unique(np.sort(weld[edges], axis=1), axis=0)
    i, j = np.vstack((e[e[:, 0] != e[:, 1]], e[e[:, 0] != e[:, 1]][:, ::-1])).T
    count = np.maximum(1, np.bincount(i, minlength=len(v)))[:, None]
    x, y, z = v.T
    d = np.sqrt((x-side*centre[0])**2+(y-centre[1])**2+np.maximum(0, abs(z-level)-half)**2)
    w = np.clip((reach-d)/(.6*reach), 0, 1)
    w = (w*w*(3-2*w)*np.clip((z-.06)/.07, 0, 1))[:, None]
    for _ in range(rounds):
        for step in (.62, -.64):
            avg = np.stack([np.bincount(i, v[j, k], len(v)) for k in range(3)], 1)/count
            v = v+step*w*(avg-v)
    me.vertices.foreach_set('co', v[weld].astype(np.float32).ravel())
    me.update()


def piping(g, me, welt, chair, on_fold=False):
    """Continuous welts fitted to the scan, turning around the rolled arms."""
    tree = BVHTree.FromPolygons([v.co for v in me.vertices], [p.vertices[:] for p in me.polygons])
    half = max(v.co.x for v in me.vertices)

    def trace(points):
        # A ray grazing a corner can hit the far side or a recessed foot.
        # Trace the uninterrupted outside run, discarding those outliers.
        runs = [[]]
        for origin, direction in points:
            p = tree.ray_cast(origin, direction)[0]
            if p is None:
                continue
            if runs[-1] and (p-runs[-1][-1]).length > .043:
                runs.append([])
            runs[-1].append(p)
        return max(runs, key=len)

    def sew(name, radius, *runs):
        # Follow the surface across corners instead of intersecting two
        # independent cords. Tuck each free end back into the hide.
        path = []
        for run in runs:
            if not run:
                continue
            if path:
                start, end = path[-1], run[0]
                steps = max(1, round((end-start).length/.008))
                path.extend(start.lerp(end, i/steps) for i in range(1, steps))
            path.extend(run)
        smooth = [path[0]] + [(a+b*2+c)*.25 for a,b,c in zip(path,path[1:],path[2:])] + [path[-1]]
        cord = []
        for j, v in enumerate(smooth):
            p, normal, _, _ = tree.find_nearest(v)
            tip = max(0, 1-min(j, len(smooth)-1-j)/4)
            p += normal*(.0005-radius*1.6*tip)
            if not cord or (p-cord[-1]).length > .0015:
                cord.append(p)
        tube(g, name, cord, radius, welt, n=10)

    # Follow the transition between the side panel and the flared back,
    # including its curved shoulder, instead of running down the flat rear.
    wings = []
    width = half-(.20 if chair else .152)
    for s in (-1, 1):
        wing = trace([((s*(half+.18), panel_join(z, chair), z), (-s,0,0))
                      for z in np.linspace(.064, .724, 106)])
        # Round the shoulder, approaching the crown from above and behind.
        for t in np.linspace(.01, 1., 48):
            y = panel_join(.724, chair)*(1-t)+.459*t
            origin = (s*(width+.34*cos(t*pi/2)), y+.361*t, .724+.606*sin(t*pi/2))
            target = (s*(width-.085*(1-t)), y-.089*t, .724+.156*t)
            hit = tree.ray_cast(origin, Vector(target)-Vector(origin))[0]
            if hit is not None:
                wing.append(hit)
        wings.append(wing)
        # A turned welt around the front of the scroll, then a vertical
        # seam down the nearest edge of the apron.
        xc, zc = roll_centre(half, chair, on_fold)
        roll = []
        for theta in np.linspace(-.95, 3.31, 76):
            dx, dz = s*cos(theta), sin(theta)
            roll.append(((s*xc+.28*dx, -.438, zc+.28*dz), (-dx,0,-dz)))
        cap = trace(roll)
        front = trace([((s*(half+.19), -.74, z), (-s,1,0))
                       for z in np.linspace(.091, zc-.118, 64)])
        sew('Scroll piping', .0064 if chair else .0053, front, cap)
        arm = trace([((s*(half+.24), y, zc-.062), (-s,0,0))
                     for y in np.linspace(-.437, .159, 83)])
        sew('Arm welt', .0041, arm)
    crown = trace([((u,.82,1.33), (0,-1,-1)) for u in np.linspace(-width,width,181)])
    sew('Back and crown piping', .0057 if chair else .0051, wings[0], crown, list(reversed(wings[1])))


def damask(mat):
    """Pale satin with small, sparse woven sprigs in staggered rows."""
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    tint = bs.inputs['Base Color'].links[0].from_node

    def op(kind, a, b, x, y):
        n = shader_node(mat, 'Math', (x, y))
        n.operation = kind
        for pin, value in zip(n.inputs, (a, b)):
            if isinstance(value, (float, int)):
                pin.default_value = value
            else:
                nt.links.new(value, pin)
        return n.outputs[0]

    uv = shader_node(mat, 'SeparateXYZ', (-3050, 840))
    nt.links.new(nt.nodes.get('Texture Coordinate').outputs['UV'], uv.inputs[0])
    row = op('MULTIPLY', uv.outputs[1], 8.5, -2850, 700)
    col = op('MULTIPLY', uv.outputs[0], 12.5, -2850, 940)
    col = op('ADD', col, op('MULTIPLY', op('FLOOR', row, 0., -2650, 700), .5, -2470, 700), -2290, 940)
    u = op('SUBTRACT', op('FRACT', col, 0., -2100, 940), .5, -1900, 940)
    v = op('SUBTRACT', op('FRACT', row, 0., -2100, 700), .5, -1900, 700)
    u = op('ADD', u, op('MULTIPLY', v, .16, -1900, 500), -1700, 900)
    def oval(du, dv, a, b, x, y):
        """1 inside an ellipse of half-axes 1/a, 1/b of the repeat."""
        p = op('POWER', op('MULTIPLY', du, a, x, y), 2., x+180, y)
        q = op('POWER', op('MULTIPLY', dv, b, x, y-180), 2., x+180, y-180)
        return op('LESS_THAN', op('ADD', p, q, x+360, y), 1., x+540, y)

    motif = oval(u, v, 24., 2.6, -1500, 940)                      # stalk
    for k, (up, out) in enumerate([(.17, .12), (-.07, .15)]):     # two pairs of leaves
        lift = op('SUBTRACT', v, up, -1500, 440-420*k)
        side = op('SUBTRACT', op('ABSOLUTE', u, 0., -1700, 440-420*k), out, -1600, 440-420*k)
        side = op('SUBTRACT', side, op('MULTIPLY', lift, .45, -1400, 300-420*k), -1300, 440-420*k)
        motif = op('MAXIMUM', motif, oval(side, lift, 13., 9., -1140, 440-420*k), -420, 640-200*k)
    silk = shader_node(mat, 'MixRGB', (-480, 950))
    silk.inputs[1].default_value = tuple(x*1.05/.403 for x in linear((240.0, 220.0, 161.43))[:3])+(1.,)
    silk.inputs[2].default_value = tuple(x*1.18/.403 for x in linear((250.0, 238.0, 194.45))[:3])+(1.,)
    nt.links.new(motif, silk.inputs[0])
    nt.links.new(silk.outputs[0], tint.inputs[0])
    nt.links.new(op('MULTIPLY', motif, .05, -390, 700), bs.inputs['Metallic'])
    bs.inputs['Anisotropic'].default_value = .45
    bs.inputs['Coat Roughness'].default_value = .27


def stone():
    """The tile's printed pattern: a warm grey body scraped over with chalky
    streaks that run along one edge of the tile. Glazed, so the worn streaks
    are matt and the rest reflects the windows faintly."""
    mat = material('Glazed limestone', (181, 169, 176), .14, coat=.3)
    mat['repeat_m'] = 1.
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    bs.location = (430, 60)
    nt.nodes.get('Material Output').location = (790, 60)
    bs.inputs['Coat Roughness'].default_value = .055
    uv = shader_node(mat, 'TexCoord', (-1900, 170)).outputs['UV']
    def noise(xy, stretch, **k):
        m = shader_node(mat, 'VectorMath', (xy[0]-230, xy[1]))
        m.operation = 'MULTIPLY'
        m.inputs[1].default_value = (*stretch, 1.)
        nt.links.new(uv, m.inputs[0])
        n = shader_node(mat, 'TexNoise', xy, **k)
        nt.links.new(m.outputs[0], n.inputs[0])
        return n.outputs['Fac']
    def math(op, a, b, xy):
        n = shader_node(mat, 'Math', xy)
        n.operation = op
        for pin, value in zip(n.inputs, (a, b)):
            if isinstance(value, bpy.types.NodeSocket):
                nt.links.new(value, pin)
            else:
                pin.default_value = value
        return n.outputs[0]
    def blend(fac, a, b, xy):
        n = shader_node(mat, 'MixRGB', xy)
        for pin, value in zip(n.inputs, (fac, a, b)):
            if isinstance(value, bpy.types.NodeSocket):
                nt.links.new(value, pin)
            else:
                pin.default_value = value
        return n.outputs[0]
    def step(value, lo, hi, xy):
        n = shader_node(mat, 'MapRange', xy)
        nt.links.new(value, n.inputs['Value'])
        n.inputs['From Min'].default_value = lo
        n.inputs['From Max'].default_value = hi
        return n.outputs[0]
    # Broad worn areas, each made of long thin scrapes with broken edges.
    area = noise((-1200, 560), (1.7, 3.9), Scale=1., Detail=3., Roughness=.6)
    band = noise((-1200, 280), (4.4, 26.), Scale=1., Detail=5., Roughness=.77, Distortion=.46)
    grit = noise((-1200, 0), (113., 176.), Scale=1., Detail=2.6, Roughness=.72)
    wear = math('ADD', math('MULTIPLY', area, .84, (-960, 500)), math('MULTIPLY', band, .87, (-960, 320)),
                (-780, 420))
    wear = math('ADD', wear, math('MULTIPLY', grit, .88, (-780, 200)), (-600, 320))
    chalk = step(wear, 1.266, 1.362, (-420, 320))
    cloud = noise((-1200, -280), (6., 9.), Scale=1., Detail=5., Roughness=.7)
    body = blend(step(cloud, .38, .62, (-640, -120)), linear((151, 141, 143)), linear((175, 163, 164)),
                 (-380, 40))
    pale = blend(step(grit, .4, .66, (-640, -300)), linear((179, 172, 173)), linear((206, 201, 199)),
                 (-380, -200))
    nt.links.new(blend(chalk, body, pale, (-120, 120)), bs.inputs['Base Color'])
    nt.links.new(math('ADD', math('MULTIPLY', chalk, .2, (-120, -120)), .1, (80, -120)),
                 bs.inputs['Roughness'])
    bump = shader_node(mat, 'Bump', (100, -340), Strength=.31, Distance=.0005)
    nt.links.new(math('ADD', chalk, math('MULTIPLY', grit, .4, (-300, -420)), (-120, -340)),
                 bump.inputs['Height'])
    nt.links.new(bump.outputs[0], bs.inputs['Normal'])
    return mat


def tile_floor(floor, m, a, d):
    # Joint endpoints rectified on z=0 at 300 px/m. Five columns and
    # four courses fit an orthogonal grid with 1.03 px RMS residual.
    angle, w, h = radians(43.727), .56885, .57169
    gap = .0032
    u = np.array((cos(angle), sin(angle)))
    v = np.array((-sin(angle), cos(angle)))
    size = np.array((a, d))*.5+.15
    box(floor, 'Grouted bed', (0, 0, -.086), (a+.4, d+.4, .168), m['grout'], b=.0006)
    # Cut each perimeter stone to the walls, with the bed sealing every joint.
    rng = random.Random(142)
    for i in range(-13, 14):
        for j in range(-13, 14):
            mid = (.26144+w*(i+.5))*u + (2.73992+h*(j+.5))*v - np.array(floor.location[:2])
            if (abs(mid) > size+.42).any():
                continue
            outline = [mid + sx*u*(w-gap)/2 + sy*v*(h-gap)/2
                       for sx, sy in ((-1,-1), (1,-1), (1,1), (-1,1))]
            for k in range(2):
                for sign in (-1, 1):
                    clipped = []
                    for start, end in zip(outline, outline[1:]+outline[:1]):
                        da, db = size[k]-sign*start[k], size[k]-sign*end[k]
                        if da >= 0:
                            clipped.append(start)
                        if da*db < 0:
                            clipped.append(start+(end-start)*da/(da-db))
                    outline = clipped
            if len(outline) < 3:
                continue
            verts = [(*p, z) for z in (-.018, 0) for p in outline]
            shift = (rng.uniform(-8,8), rng.uniform(-8,8))
            # Laid by hand: now and then a tile is turned a quarter.
            a0, a1 = (v, u) if rng.random() < .16 else (u, v)
            uv = [(p@a0+shift[0], p@a1+shift[1]) for p in outline]*2
            mesh(floor, 'Honed stone', verts, skin(len(outline), 2), m['floor'],
                 bevel=.0014, seg=2, uvs=uv)


def plaster(mat):
    """Low-amplitude roller stipple and broad changes in emulsion coverage."""
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    coords = nt.nodes.get('Texture Coordinate').outputs['UV']
    noise = shader_node(mat, 'TexNoise', (-1120, -690), Scale=1.75, Detail=5.5, Roughness=.68)
    nt.links.new(coords, noise.inputs[0])
    ramp = shader_node(mat, 'ValToRGB', (-900, -680))
    a, b = ramp.color_ramp.elements
    a.position, a.color = .22, (.937,.941,.942,1.)
    b.position, b.color = .78, (1.055,1.052,1.044,1.)
    nt.links.new(noise.outputs[0], ramp.inputs[0])
    paint = shader_node(mat, 'MixRGB', (-266, 690))
    paint.blend_type = 'MULTIPLY'
    paint.inputs[0].default_value = 1
    nt.links.new(bs.inputs['Base Color'].links[0].from_socket, paint.inputs[1])
    nt.links.new(ramp.outputs[0], paint.inputs[2])
    nt.links.new(paint.outputs[0], bs.inputs['Base Color'])
    stipple = shader_node(mat, 'TexNoise', (-1120, -1110), Scale=190., Detail=2.3)
    nt.links.new(coords, stipple.inputs[0])
    bump = shader_node(mat, 'Bump', (-340,-806), Strength=.23, Distance=.00036)
    nt.links.new(stipple.outputs[0], bump.inputs['Height'])
    nt.links.new(bs.inputs['Normal'].links[0].from_socket, bump.inputs['Normal'])
    nt.links.new(bump.outputs[0], bs.inputs['Normal'])


def door_trim(door, m):
    # Brass lever, sprung rose, cylinder, stops and three visible hinge pins.
    for s in (-1, 1):
        box(door, 'Planted stop', (s*.465, .045, 1.142), (.024,.038,2.284), m['door_moulding'], .002)
        box(door, 'Casing bead', (s*.49,-.08,1.15), (.014,.018,2.30), m['door_moulding'], .003)
    for z in (.228, 1.15, 2.073):
        box(door, 'Hinge plate', (-.457,-.035,z), (.048,.004,.095), m['bronze'], .001)
        for j in range(3):
            cyl(door, 'Hinge knuckle', (-.478,-.043,z+(j-1)*.032),
                .007,.031,m['brass'], b=.001,n=16)
        for v in (-.029,.029):
            cyl(door, 'Countersunk screw', (-.445,-.038,z+v), .003,.002,m['brass'],FRONT,.0005,12)
    for z in (1.04, .938):
        cyl(door, 'Escutcheon', (.362, -.055, z), .038, .018, m['brass'], FRONT, .003)
        ring(door, 'Stepped rose', (.362,-.065,z), .031,.0026, m['bronze'], 1)
    cyl(door, 'Lever spindle', (.362,-.081,1.04), .014,.045,m['brass'],FRONT,.002)
    tube(door, 'Lever', [(.362,-.089,1.04),(.362,-.101,1.04),(.356,-.112,1.04),
         (.339,-.115,1.041),(.288,-.115,1.047),(.247,-.109,1.046),(.242,-.103,1.045)],
         .012, m['brass'], 16)
    cyl(door, 'Barrel', (.362,-.068,.938), .014,.01,m['nickel'],FRONT,.001)
    box(door, 'Keyway', (.362,-.073,.938), (.003,.002,.018),m['ink'],.0006)


def shell(ctx, m, x, y, h):
    # The backing slab seals even the tiny V-grooves between ceiling boards.
    a, d = X_END-x, y-Y_END
    cx, cy = x+a/2, y-d/2
    floor = root(ctx, 'floor', (cx, cy, 0))
    tile_floor(floor, m, a, d)
    ceiling = root(ctx, 'ceiling', (cx, cy, h))
    joint = material('Shadow in board joint', (124, 93, 66), .63)
    box(ceiling, 'Ceiling backing', (0, 0, .075), (a+.4, d+.4, .10), joint, .0008)
    count = round(d/.097)
    for i in range(count):
        box(ceiling, 'Tongue and groove', (0, -d/2+(i+.5)*d/count, .0125),
            (a, d/count-.0014, .025), m['ceiling'], .0023, seg=2)
    left = root(ctx, 'wall_left', (x, 0, 0))
    sill, lintel = 1.075, 2.88
    gaps = [(1.89, 2.873), (3.286, 4.27), (4.684, 5.675)]
    def segment(y0, y1, z0, z1):
        box(left, 'Masonry', (-.09, (y0+y1)/2, (z0+z1)/2),
            (.18, y1-y0, z1-z0), m['sidewall'], b=.0003)
    segment(Y_END, y, 0, sill)
    segment(Y_END, y, lintel, h)
    prev = Y_END
    for (lo, hi), label in zip(gaps, ('left', 'center', 'right')):
        segment(prev, lo, sill, lintel)
        window(ctx, m, label, x, lo, hi, sill, lintel)
        prev = hi
    segment(prev, y, sill, lintel)
    box(left, 'Skirting', (.009, cy, .06), (.018, d, .12), m['skirt'], .002)
    back = root(ctx, 'wall_tv', (0, y, 0))
    door_x, door_w, door_h = -1.16, 1.04, 2.33
    for start, end in [(x-.18, door_x), (door_x+door_w, X_END+.18)]:
        box(back, 'Plaster wall', ((start+end)/2, .09, h/2), (end-start, .18, h), m['wall'], b=.0003)
        box(back, 'Skirting', ((start+end)/2, -.009, .06), (end-start, .018, .12), m['skirt'], .002)
    box(back, 'Header', (door_x+door_w/2, .09, (h+door_h)/2), (door_w, .18, h-door_h), m['wall'], b=.0003)
    door = root(ctx, 'door_frame', (door_x+door_w/2, y, 0))
    for side in (-1, 1):
        box(door, 'Door jamb', (side*(door_w/2-.016), .051, door_h/2),
            (.067, .258, door_h), m['door_moulding'], .004)
        box(door, 'Raised casing', (side*(door_w/2-.01), -.079, door_h/2),
            (.033, .014, door_h), m['door'], .004)
    box(door, 'Head casing', (0, .051, door_h-.021), (door_w, .258, .058), m['door_moulding'], .003)
    box(door, 'Door leaf', (0, -.003, 1.146), (.954, .061, 2.292), m['door'], .003)
    for u in (-.218, .218):
        for z, length in [(.479, .65), (1.55, 1.24)]:
            box(door, 'Fielded panel', (u, -.037, z), (.355, .019, length), m['door_moulding'], .009)
            box(door, 'Panel face', (u, -.049, z), (.322, .013, length-.035), m['door'], .006)
    door_trim(door, m)
    extra = root(ctx, 'Return walls', inferred=True)
    east = [(Y_END, 2.85, 0, h), (3.95, y, 0, h), (2.85, 3.95, 0, 1.075), (2.85, 3.95, 2.88, h)]
    for pos, dims in [((X_END+.09, (y0+y1)/2, (z0+z1)/2), (.18, y1-y0, z1-z0))
                      for y0, y1, z0, z1 in east] + [((cx, Y_END-.09, h/2), (a+.36, .18, h))]:
        box(extra, 'Return wall', pos, dims, m['wall'], b=.0003)
    box(extra, 'Return skirting', (X_END-.009, cy, .06), (.018, d, .12), m['skirt'], .002)
    box(extra, 'Return skirting', (cx, Y_END+.009, .06), (a, .018, .12), m['skirt'], .002)
    tube(left, 'Curtain rail', [(.13, 1.61, 2.981), (.13, 5.89, 2.981)], .011, m['bronze'])
    for v in (1.61, 2.87, 4.41, 5.89):
        cyl(left, 'Bracket rosette', (.006,v,2.981), .031, .012, m['bronze'], SIDE, .002)
        ring(left, 'Rail socket', (.13,v,2.981), .014, .003, m['brass'], 1, 16)
        cyl(left, 'Rail bracket', (.067, v, 2.981), .009, .14, m['bronze'], SIDE, b=.00085)
        if v in (1.61, 5.89):
            ball(left, 'Rail finial', (.13, v, 2.981), (.036, .049, .036), m['brass'])


def window(ctx, m, label, x, lo, hi, sill, lintel, yaw=0, inferred=False):
    w, h = hi-lo, lintel-sill
    reveal = .056 if label == 'left' else .024
    g = root(ctx, 'window_'+label, (x, (lo+hi)/2, sill), yaw, inferred)
    for s in (-1, 1):
        box(g, 'Meranti jamb', (-.072, s*(w/2-.01), h/2), (.155, reveal, h+.022), m['frame'], .003)
        box(g, 'Louvre channel', (-.065, s*(w/2-.032), .67), (.037, .011, 1.27), m['brass'], .002)
    for z, ht in [(0, .039), (1.323, .088), (h, .051)]:
        box(g, 'Transom rail', (-.06, 0, z), (.16, w, ht), m['frame'], .004)
    # A closed outer storm pane behind the adjustable jalousie.
    box(g, 'Clear glazing', (-.132, 0, h/2), (.005, w-.044, h), m['storm'], b=.00085)
    pane = m['slat']
    if label != 'left':
        pane = glass('Diffuse '+label+' jalousie',
                     (231,233,226) if label=='center' else (227,222,201), .51, .235)
        blade = pane.node_tree.nodes.get('Principled BSDF')
        blade.inputs['Transmission Weight'].default_value = .262 if label=='center' else .235
        blade.inputs['Metallic'].default_value = .028
    pane_tree = pane.node_tree
    pane_tree.nodes.get('Mix Shader').inputs[0].default_value -= .055
    blade = pane_tree.nodes.get('Principled BSDF')
    blade.inputs['Coat Weight'].default_value = .08
    blade.inputs['Coat Roughness'].default_value = .28
    blade.inputs['Specular IOR Level'].default_value = .27
    # Adjustable slats overlap in elevation, with slim ground edges and iron fittings.
    rng = random.Random('louvre '+label)
    shadowline = material('Rusted louvre edge '+label, (57, 52, 45), .61, .13)
    for i in range(8):
        z = .104+i*.156
        angle = .535+.022*sin(i*.95+lo)
        box(g, 'Tilted glass blade', (-.063, 0, z), (.006, w-.080, .192),
            pane, .0017, (0, angle, 0))
        # The blade's inner ground edge reads as a thin dark line, never quite level.
        lean = rng.uniform(-.011, .011)
        box(g, 'Dark lower arris', (-.063+.096*sin(angle)+.004, 0, z+.096*cos(angle)+rng.uniform(-.004, .004)),
            (.009, w-.081, rng.uniform(.008, .013)), shadowline, .001, (lean, angle, 0))
        if i % 2:
            box(g, 'Weathered bar', (-.142, rng.uniform(-.05, .05)*w, z+rng.uniform(-.03, .03)),
                (.006, w*rng.uniform(.62, .92), .007), shadowline, .0005, (rng.uniform(-.018, .018), 0, 0))
        for side in (-1, 1):
            box(g, 'Pivot shoe', (-.063, side*(w/2-.046), z), (.01, .014, .187),
                m['bronze'], .002, (0, angle, 0))
            cyl(g, 'Blade pivot', (-.062, side*(w/2-.04), z), .013, .023,
                m['brass'], FRONT, .001, 12)
    for v in (-.29, -.256, .256, .29):
        cyl(g, 'Outer grille', (-.119, v, h/2), .0058, h, m['window_iron'], n=10, b=.00085)
    for z in (.24, .708, 1.176):
        cyl(g, 'Grille stay', (-.119, 0, z), .003, w-.04, m['window_iron'], FRONT, n=10, b=.00045)
    # Courtyard greenery: real leaves outside, lit only by the sky and lamps.
    greens = [material(f'Pale foliage {label} {k}', col, .7) for k, col in
              enumerate([(168, 186, 128), (130, 156, 96), (196, 204, 156)])]
    for i in range(520):
        cluster = rng.randrange(7)
        cy = (cluster % 3 - 1)*w*.33 + rng.gauss(0, w*.13)
        cz = (.25, .55, .9, .35, 1.05, .7, .15)[cluster] + rng.gauss(0, .13)
        if abs(cy) > w*.62 or not 0 < cz < h:
            continue
        leaf = ball(g, 'Courtyard leaf', (-.27-rng.uniform(0, .07), cy, cz),
                    (.006, rng.uniform(.06, .11), rng.uniform(.028, .05)), greens[i % 3],
                    (rng.uniform(-1.2, 1.2), rng.uniform(-.3, .3), 0), n=6, rings=4)
        leaf.visible_shadow = leaf.visible_diffuse = leaf.visible_glossy = False
    box(g, 'Fanlight', (-.055, 0, (h+1.37)/2), (.006, w-.05, h-1.37), pane, .001)


def drapes(ctx, m, x, specs=None, yaw=0, inferred=False):
    # Measurements at the heading, tie and hem, in metres along the reveal.
    for key, left, right, center, tie, hem, width, folds in specs or [
            ('left', 1.853, 2.82, 2.346, 2.098, 2.387, .40, 12),
            ('center', 2.84, 4.408, 3.648, 1.972, 3.66, .425, 15),
            ('right', 4.464, 5.732, 4.954, 2.073, 4.978, .462, 12)]:
        g = root(ctx, 'curtain_'+key, (x-.125 if yaw else x+.125, 0, 0), yaw, inferred)
        nu, nv = folds*24, 54
        verts, uv, faces = [], [], []
        seed = 20+len(key)
        ribbon = material('Yellow green tie '+key, (176, 178, 66), .42)
        for j in range(nv+1):
            t = (j-32)/32 if j <= 32 else (j-32)/22
            q = abs(t)
            center_y = center + ((hem if t<0 else (left+right)/2)-center)*q
            span = .080 + ((width if t<0 else right-left)-.080)*q**(.86 if t<0 else (.887 if key=='center' else .928))
            if t < 0:
                span += .028*max(0., (q-.55)/.45) - .022*sin(pi*min(1., q/.7))
            if key=='right' and t>0:
                span += .109*sin(pi*t)
                center_y += .053*sin(pi*t)
            elif key=='center' and t>0:
                center_y -= .015*sin(pi*t)
            for i in range(nu+1):
                u = i/nu
                # Uneven gathering: fold spacing and depth wander across and down.
                w = float(value_noise(np.array(u*5.3), np.array(t*1.1), seed))
                w2 = float(value_noise(np.array(u*11.), np.array(t*2.3), seed+1))
                amp = float(value_noise(np.array(u*7.1), np.array(t*1.7+3), seed+2))
                phase = tau*(folds*1.15*u + .85*w + .3*w2)
                dx = (.008+.047*q**.77)*(sin(phase)+.22*sin(2.3*phase+2*w))
                dx *= max(.2, .9+.8*amp)
                dx *= .92
                crease = sin(tau*(folds*1.9*u + 1.6*w2 + .5*amp))
                dx += (.004+.007*q)*max(0., amp+.45)*crease*abs(crease)
                dx += .012*sin(19*u+3*t)*q + .017*sin(q*pi) + .010*w2*min(1., 3*q)
                # The lower drape slips down the gap behind the seating.
                if t < -.35:
                    blend = min(1., (-t-.35)*6)
                    dx = dx*(1-.63*blend) - .070*blend
                y = center_y+(u-.5)*span + .005*sin(phase+.4)*q+.012*q*sin(15*u+3*t)*sin(pi*u)
                # Narrow creases pressed into the satin between the deeper folds.
                dx += .0055*min(1., .25+q)*sin(tau*folds*2.9*u + 5.*w - 2.*w2 + 1.3*t)*max(.15, .6+amp)
                z = tie + t*(2.959-tie if t>=0 else tie-.041)
                z += (.008 if t>0 else .018)*sin(phase+.35)*q
                verts.append((dx, y, z))
                uv.append((u*(right-left), z))
                if i and j:
                    k = j*(nu+1)+i
                    faces.append((k-nu-2, k-nu-1, k, k-1))
        cloth = mesh(g, 'Gathered damask', verts, faces, m['silk'], smooth=True, uvs=uv)
        thick = cloth.modifiers.new('Lined hem', 'SOLIDIFY')
        thick.thickness, thick.offset = .0028, 0.
        for i in [0, nu]:
            tube(g, 'Selvedge', [verts[j*(nu+1)+i] for j in range(nv+1)], .0032, m['sand'])
        for j in [0, nv]:
            tube(g, 'Hem', verts[j*(nu+1):(j+1)*(nu+1)], .0038, m['silk'])
        for j in range(5):
            tube(g, 'Tie band', [(.027*cos(i*tau/32), center+.052*sin(i*tau/32),
                 tie+.0075*(j-2)+.004*sin(i*tau/32)) for i in range(32)], .0048,
                 ribbon, closed=True)
        for i in range(folds):
            v = left+(right-left)*(i+.5)/folds
            tube(g, 'Heading loop', [(.005, v, 2.966), verts[nv*(nu+1)+i*24+12]], .002, m['silk'])
            ring(g, 'Heading ring', (.005, v, 2.981),
                 .016, .002, m['brass'], 1, 12, 5)


def lighting(ctx, m, x, h):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.max_bounces = 9
    scene.cycles.diffuse_bounces = 5
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.sample_clamp_indirect = 4
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.exposure = 0
    world = bpy.data.worlds.new('Bright overcast sky')
    world.use_nodes = True
    sky = world.node_tree.nodes.get('Background')
    sky.inputs['Color'].default_value = (.96, .98, 1., 1.)
    sky.inputs['Strength'].default_value = 1.12
    scene.world = world
    light_rig = root(ctx, 'Indirect lighting', inferred=True)
    for v in (2.38, 3.78, 5.18):
        window_light = light(light_rig, 'Courtyard daylight', (x-.46, v, 2.18), (-2, v, .94), 146, 1.13,
                             (.89, .936, 1.), 1.77)
        # Avoid a second white rectangle in reflections and refractions.
        # The visible exterior and its reflections are provided by the sky.
        window_light.visible_transmission = False
        window_light.visible_glossy = False
    light(light_rig, 'Ceiling bounce', (-2.9, 3.45, h-.07), (-2.9, 3.45, 0),
          69, 3.9, (.81, .9, 1.), 3.5)
    near = light(light_rig, 'Near wall bounce', (.46, .1, 1.62), (-3.2, 4.8, -.3),
                 138, 3.2, (.74, .86, 1.), 1.0)
    # Held clear of the ceiling and narrowed a little, so it cannot scorch it.
    near.data.spread = radians(135)
    light(light_rig, 'Front fill', (-.10, .04, 1.87), (-3.4, 4.1, 1.12),
          29, .94, (.84, .91, 1.), .58)
    bulb = root(ctx, 'bulb', (-4.321, 4.972, h))
    bulb.scale = (1.08, 1., 1.021)
    cyl(bulb, 'Ceiling rose', (0, 0, -.015), .065, .03, m['cream'], b=.004)
    cyl(bulb, 'Flex', (0, 0, -.184), .008, .32, m['cream'], n=10, b=.0006)
    lathe(bulb, 'Lampholder', (0, 0, -.40), [(-.02, .028), (.018, .028),
          (.043, .019), (.059, .019), (.07, .01)], m['white'])
    for i in range(3):
        cyl(bulb, 'Thread', (0, 0, -.408+i*.008), .0285, .004, m['nickel'], b=.00065)
    lathe(bulb, 'Pendant lamp', (0, 0, -.49), [(-.07, .047), (-.066, .057),
          (.046, .057), (.056, .048), (.073, .027)], m['bulb'], 36)
    lathe(bulb, 'White shoulder', (0, 0, -.49), [(.006, .0578), (.046, .0578), (.057, .0486), (.074, .0276)],
          m['white'], 36)
    for side in (-1, 1):
        ball(bulb, 'Contact slot', (side*.017, -.024, -.398), (.013, .012, .016), m['ink'], n=8, rings=6)
    ring(bulb, 'Diffuser seam', (0,0,-.484), .0578, .0018, m['aluminium'], n=36)
    ring(bulb, 'Base seam', (0,0,-.546), .0564, .0017, m['white'], n=36)
    cyl(bulb, 'End cap', (0,0,-.561), .047, .005, m['cream'], b=.0015)


def cushion(g, name, at, dims, mat, power=.36, shape=None, pipe=False):
    """Stuffed superellipsoid with a tailored profile and optional welt."""
    def sp(v):
        return (-1 if v < 0 else 1)*abs(v)**power
    def surface(a, t):
        u, v, z = sp(cos(a))*sp(cos(t)), sp(sin(a))*sp(cos(t)), sp(sin(t))
        p = [u*dims[0]*.5, v*dims[1]*.5, z*dims[2]*.5]
        return shape(*p, u, v, z) if shape else p
    n, count = 48, 25
    verts = [surface(tau*i/n, pi*(j/(count-1)-.5)*.99999)
             for j in range(count) for i in range(n)]
    obj = mesh(g, name, verts, skin(n, count), mat, at, smooth=True)
    if pipe:
        tube(obj, 'Leather piping', [surface(tau*i/72, .28) for i in range(72)],
             .0045, mat, closed=True)
    def seam(u, v, t, side=1):
        # Solve for the third coordinate on the stuffed surface. This keeps
        # piping attached when a cushion's scale, rake or profile changes.
        xyz = [u, v, t]
        power_sum = sum(abs(c)**(2/power) for c in xyz if c is not None)
        xyz[xyz.index(None)] = side*max(0, 1-power_sum)**(power/2)
        local = [d*c/2 for d, c in zip(dims, xyz)]
        if shape:
            local = shape(*local, *xyz)
        return tuple(a+b for a,b in zip(at, local))
    return seam


def couch(ctx, m, key, pos, angle, w, d, h, hide, seats):
    made = asset(ctx, key)
    if made is not None:
        made['sr_note'] = 'back and front invented'
        # Refit depth and rake to the measured reveal. Leave room behind
        # the wings for the lining as well as the skirting board.
        if seats == 1:
            if key == 'armchair_left':
                made.location.xy = (-5.616, 2.967)
                made.rotation_euler.z = radians(89.25)
                fit = (1.009, .916, .995)
            else:
                made.location.xy = (-5.600, 4.425)
                made.rotation_euler.z = radians(87.47)
                fit = (1.020, .912, 1.006)
            made.scale = Vector(np.array(made.scale)*fit)
        # Bake nonuniform GLB scales once. Both the grain and new hardware
        # are then specified in actual metres in the assembly coordinate frame.
        for ob in made.children:
            me = ob.data
            me.transform(Matrix.Diagonal((*made.scale, 1.)))
            if seats == 1:
                # Soft seat foam compressed under the cover, feathered into
                # the two arms and the back. Keep the frame and feet rigid.
                coords = np.empty((len(me.vertices), 3), np.float32)
                me.vertices.foreach_get('co', coords.ravel())
                across, depth, z = coords.T
                pad = np.clip((.354-abs(across))/.095, 0, 1)
                pad *= np.clip((.16-depth)/.13, 0, 1)
                z -= .019*pad*np.exp(-((z-.53)/.159)**2)
                me.vertices.foreach_set('co', coords.ravel())
                me.update()
            else:
                xyz = np.empty((len(me.vertices), 3), np.float32)
                me.vertices.foreach_get('co', xyz.ravel())
                # Compress the vestigial foot stubs into the underside.
                xyz[:, 2] = np.interp(xyz[:, 2], [0, .055, .17, 2], [.042, .064, .17, 2])
                me.vertices.foreach_set('co', xyz.ravel())
                me.update()
            if key == 'sofa_orange':
                smooth_patch(me)
                # The top of both rear corners is pitted too.
                for side in (-1, 1):
                    smooth_patch(me, side, (.90, .36), .36, 60, .80, .12)
            refine(ob)
            if key == 'sofa_red':
                round_ends(ob.data, .15)
        made.scale = (1, 1, 1)
        reskin(made, m[hide], m['nickel'] if seats == 1 else None, .061)
        for ob in list(made.children):
            creases(ob.data, key)
            relief(ob.data, hide)
            piping(made, ob.data, m[hide+'_welt'], seats == 1, key == 'sofa_orange')
        if seats > 1:
            for u in (-1, 1):
                for v in (-.421, .335):
                    pos = (u*(.946 if seats == 3 else .709), v, 0)
                    lathe(made, 'Turned nickel glide', pos,
                          [(0,.029), (.003,.034), (.009,.037), (.015,.036),
                           (.021,.029), (.028,.025), (.034,.026), (.038,.034),
                           (.044,.035), (.047,.028), (.081,.025)], m['nickel'], 32)
                    ring(made, 'Glide recess', (*pos[:2], .025), .026, .002, m['bronze'], n=24)
        return
    g = root(ctx, key, pos, angle)
    mat = m[hide]
    for u in (-1, 1):
        for v in (-1, 1):
            lathe(g, 'Chrome button glide', (u*(w/2-.088), v*(d/2-.086), 0),
                  [(0, .029), (.006, .035), (.016, .036), (.026, .028),
                   (.038, .026), (.044, .034), (.056, .034), (.057,.02), (.096,.02)], m['nickel'])
    cushion(g, 'Apron', (0, -.052, .17), (w-.056, d-.122, .25), mat, .21)
    aw = .218 if seats == 1 else .236
    # Broad bowed crown, swept shoulders and a slight rake towards the rear.
    def back(x, y, z, u, v, t):
        y += .050*t-.024*u**4
        if seats>1:
            y += .071*max(0, -t)**1.65
            # Slight compression folds where the side panels meet the back.
            y += .0045*sin(24*t+3*u)*abs(u)**6
        z -= max(t, 0)*(.072*u**6+.016*u*u)
        return x, y, z
    shell_seam = cushion(g, 'Upholstered shell', (0, d/2-.14, (h+.05)/2),
            (w-.041, .247, h-.05), mat, .205 if seats>1 else .235, back)
    # Back seam follows the rounded crown, then turns down the wings.
    seam_color = m[hide+'_welt']
    path = [shell_seam(u, .79, None) for u in np.linspace(-.954, .954, 80)]
    tube(g, 'Crown welt', path, .0057, seam_color)
    for side in (-1, 1):
        tube(g, 'Wing welt', [shell_seam(None, .79, z, side)
             for z in np.linspace(-.92, .92, 42)], .004, seam_color)
    clear = w-2*aw+.022
    for i in range(seats):
        x = (i-(seats-1)/2)*clear/seats
        cushion(g, 'Box seat cushion', (x, -.114, .371), (clear/seats-.004, d-.211, .182),
                mat, .34, pipe=True)
        def back_pad(x, y, z, u, v, t):
            y += .067*t+.012*cos(6*t)*(1-u*u)
            z -= max(t, 0)*.041*u**4
            return x, y, z
        front = cushion(g, 'Lumbar cushion', (x, d/2-.221, (h+.402)/2),
                (clear/seats+.055, .178, h-.505), mat, .465, back_pad)
        tube(g, 'French seam', [front(u, None, .02-.055*cos(u*pi), -1)
             for u in np.linspace(-.77, .77, 38)], .0036, seam_color)
        for sign in (-1, 1):
            tube(g, 'Topstitch', [front(sign*(.51+.082*t), None, t, -1)
                 for t in np.linspace(.12, .96, 24)], .0023, seam_color)
    for sign in (-1, 1):
        x = sign*(w/2-aw*.5)
        def cheek(xx, y, z, u, v, t):
            return xx+sign*(.014*t+.011*cos(4*t)), y, z+.036*v*max(t, 0)
        side_seam = cushion(g, 'Arm panel', (x, -.028, .311), (aw-.013, d-.045, .53), mat, .265, cheek)
        def rolled(xx, y, z, u, v, t):
            return xx+.009*sign*t, y, z+.038*v+.02*v*v
        scroll = cushion(g, 'Rolled arm', (x, -.063, .573), (aw+.042, d-.065, .19),
                mat, .56, rolled)
        for rr in (.88, .71):
            path = [scroll(rr*cos(t), None, rr*sin(t), -1)
                    for t in np.linspace(-.29*pi, 1.30*pi, 44)]
            tube(g, 'Arm scroll piping', path, .0046, seam_color)
        tube(g, 'Side seam', [side_seam(sign*.84, None, t, -1)
             for t in np.linspace(-.9, .78, 36)], .0048, seam_color)
        tube(g, 'Arm welt', [scroll(None, v, .57, sign)
             for v in np.linspace(-.91, .89, 43)], .0047, seam_color)


def seating(ctx, m):
    couch(ctx, m, 'sofa_orange', (-3.314, 1.69, 0), 182.86, 2.235, .959, .951, 'cognac', 3)
    couch(ctx, m, 'sofa_red', (-1.413, 4.212, 0), -87.55, 1.744, .922, .988, 'russet', 2)
    couch(ctx, m, 'armchair_left', (-5.615, 3.006, 0), 91.53, 1.021, .827, 1.026, 'chocolate', 1)
    couch(ctx, m, 'armchair_right', (-5.624, 4.487, 0), 92.25, 1.016, .824, 1.022, 'chestnut', 1)
    tissue = root(ctx, 'box_green', (-5.245, 2.811, .462), 11)
    if 'sr_note' not in bpy.data.objects['armchair_left']:
        tissue.location.xy = (-5.425, 2.914)
    rest_on(ctx, tissue, bpy.data.objects['armchair_left'], .055, slide=False)
    if 'sr_note' in bpy.data.objects['armchair_left']:
        tissue.rotation_euler.x, tissue.rotation_euler.y = .053, -.055
        tissue.location.z -= .006
    tissue.scale = (.914, .932, .894)
    lime = material('Printed lime carton', (141,183,74), .37)
    box(tissue, 'Tissue carton', (0, 0, .0515), (.171, .105, .103), lime, .004)
    for j in range(3):
        for k in range(5):
            a = tau*k/5
            ball(tissue, 'Blossom', (.086, .032*(j-1)+.009*cos(a), .043+.009*sin(a)),
                 (.0016,.012,.012), m['paper'], n=8,rings=5)
    box(tissue, 'Cream border', (0, 0, .078), (.178, .108, .008), m['cream'], .001)
    ball(tissue, 'Dispensing slot', (0, 0, .103), (.094, .023, .002), m['ink'])
    for i in range(4):
        ball(tissue, 'Leaf print', (i*.042-.063, -.0527, .034), (.035, .002, .019),
             m['cream'], (0, .46, 0), n=10, rings=6)
    remote = root(ctx, 'remote', (-1.711, 4.456, .462), 12)
    rest_on(ctx, remote, bpy.data.objects['sofa_red'])
    box(remote, 'Handset', (0, 0, .017), (.215, .065, .034), m['ink'], .009)
    for j in range(9):
        for i in range(3):
            cyl(remote, 'Key', (.019*(j-4), .014*(i-1), .033), .0046, .004,
                m['red'] if j == i == 0 else m['grille'], n=8, b=.00074)


def small_seats(ctx, m):
    for key, at, w, d, h in [('stool', (-3.407, 3.458, 0), .541, .435, .302),
                               ('side_table', (-5.597, 3.732, 0), .482, .381, .308)]:
        g = root(ctx, key, at, -2.6 if key == 'stool' else -3.6)
        if key=='side_table':
            box(g, 'Lower shelf', (0, 0, .142), (w-.032, d-.032, .026), m['rosewood'], .004)
        box(g, 'Polished top', (0, 0, h-.022), (w, d, .044), m['rosewood'], .009)
        for s in (-1, 1):
            x, y = s*(w/2-.029), s*(d/2-.029)
            for v in (-1, 1):
                base = .008 if key=='stool' and v*y>0 else 0
                box(g, 'Square leg', (x, v*y, (h-.035+base)/2),
                    (.052, .052, h-.035-base), m['rosewood'], .006)
                cyl(g, 'Peg', (x, v*y, h+.0006), .008, .002, m['bronze'], n=12, b=.00085)
            box(g, 'Lower rail', (x, 0, .093 if key=='stool' else .141), (.032, d-.067, .049), m['rosewood'], .004)
            if key=='side_table':
                box(g, 'Stretchers', (0, y, .137), (w-.06, .027, .041), m['rosewood'], .004)
            if key == 'stool':
                box(g, 'End apron', (x, 0, h-.079), (.044, d-.051, .086), m['rosewood'], .004)
                for v in (-1, 1):
                    box(g, 'Leg shoulder', (x, v*y, h-.092),
                        (.071, .07, .106), m['rosewood'], .006)
            box(g, 'Apron', (0, y, h-.06), (w-.067, .035, .068), m['rosewood'], .005)
    made = asset(ctx, 'chair_white')
    if made is not None:
        # The slats sit inside the bowed tube. Fit their width and
        # rake separately from the hoop and the splay of the legs.
        for ob in made.children:
            xyz = np.empty((len(ob.data.vertices), 3), np.float32)
            ob.data.vertices.foreach_get('co', xyz.ravel())
            x, y, z = xyz.T
            slat = np.clip((.242-abs(x))/.046, 0, 1)*np.clip((.982-z)/.053, 0, 1)
            slat *= np.clip((z-.56)/.083, 0, 1)
            leg = np.clip((.64-z)/.31, 0, 1)
            rail = (1-slat)*np.clip((z-.50)/.15, 0, 1)
            dx = .01301+.00463*x*rail-(.03348+.0885*x)*slat+leg*(-.0161+.00836*(.45-z))
            z += (.00656+.02378*x)*slat-.00622*z
            x += dx
            ob.data.vertices.foreach_set('co', xyz.ravel())
            ob.data.update()
        reskin(made, material('Satin aluminium', (222, 222, 226), .225, .92))
        return
    g = root(ctx, 'chair_white', (-5.393, 1.621, 0), 57.35)
    g.scale = (.976, .991, 1.008)
    box(g, 'White enamel seat', (.04, -.02, .435), (.421, .464, .038), m['cream'], .02)
    for s in (-1, 1):
        for v in (-1, 1):
            # A splayed rear pair supports the wraparound back. Front legs
            # fold inboard below the overhang of the slatted seat.
            x = (.215 if s>0 else -.117) if v<0 else (.244 if s>0 else -.15)
            cyl(g, 'Rubber foot', (x, v*.257, .007), .014, .014, m['grille'], n=12, b=.00085)
            tube(g, 'Chromed leg', [(x, v*.257, .008), (x+.012*s, v*.226, .446)],
                 .012, m['nickel'], 12)
        tube(g, 'Tubular arm', [(s*.196+.04, -.21, .44), (s*.264+.041, -.203, .565),
             (s*.29+.023, -.14, .614), (s*.303, .22, .637)], .012, m['nickel'])
    path = [(-.20, .20, .432), (-.286, .22, .606), (-.309, .22, .635)]
    path.extend((-.311*cos(a), .22+.058*sin(a), .635+.166*sin(a)**.89) for a in np.linspace(.08, pi-.08, 26))
    path += [(.316, .22, .635), (.249, .22, .43)]
    tube(g, 'Arched back', path, .0125, m['nickel'], 12)
    for i in range(4):
        box(g, 'Back slat', (-.038, .234+i*.009, .49+i*.076), (.306, .023, .065), m['white'], .007)
    for s in (-1, 1):
        tube(g, 'Back upright', [(s*.152-.038, .21, .45), (s*.152-.038, .27, .787)], .011, m['nickel'])


def value_noise(x, y, seed):
    """Smooth lattice noise in [-1, 1], generated from a seed."""
    grid = np.random.default_rng(seed).uniform(-1, 1, (64, 64))
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x-i, y-j
    u, v = u*u*(3-2*u), v*v*(3-2*v)
    g = lambda a, b: grid[a % 64, b % 64]
    return ((g(i, j)*(1-u)+g(i+1, j)*u)*(1-v) + (g(i, j+1)*(1-u)+g(i+1, j+1)*u)*v)


def rug_colors(x, y):
    """Broad flowing zebra bands in black, chestnut and sand, with a woven border.
    x, y are metres in the rug's own frame."""
    wx = x + .085*value_noise(x*3.1, y*3.1, 1) + .022*value_noise(x*9, y*9, 2)
    wy = y + .080*value_noise(x*2.7, y*2.7, 3) + .022*value_noise(x*10, y*10, 4)
    # Bands lie diagonally through the middle and turn upright towards the ends.
    turn = np.clip((np.abs(x)-.62)/.3, 0, 1)
    flow = (wy - .34*wx + .055*np.sin(5.2*wx))*(1-turn) + (.93*wx + .28*wy*np.sign(x) + .05*np.sin(9*wy))*turn
    phase = (flow/.14 + (.34+.3*turn)*value_noise(x*4.3, y*6.1, 5)) % 1.
    swell = .09*value_noise(x*5.5, y*5.5, 6)
    black, chestnut, sand = (21, 13, 11), (104, 48, 28), (184, 138, 96)
    col = np.empty(x.shape+(3,))
    col[...] = black
    col[phase < .31+swell] = sand
    col[(phase > .52) & (phase < .80-swell)] = chestnut
    # Fine dark hairlines split the broader bands here and there.
    hair = (np.abs(phase-.67) < .035) & (value_noise(x*7, y*7, 7) > .1)
    col[hair] = black
    col[(value_noise(x*2.3, y*3.4, 8) > .42) & (phase < .34+swell) & (x > .1)] = chestnut
    # Woven border: a dark selvedge either side of a broken sand thread.
    edge = np.minimum(1.0385-np.abs(x), .6775-np.abs(y))
    col[edge < .034] = black
    thread = (edge > .010) & (edge < .022)
    col[thread & (((x+y)*55) % 1. < .62)] = (122, 92, 68)
    return col


def dyed_slab(parent, name, nx, ny, hx, hy, z0, z1, paint, mat, at=(0, 0, 0), rot=None):
    """A closed slab whose top is a fine grid; paint(x, y) gives sRGB per point."""
    xs, ys = np.linspace(-hx, hx, nx), np.linspace(-hy, hy, ny)
    verts = [(float(x), float(y), z1) for y in ys for x in xs]
    faces = [(j*nx+i, j*nx+i+1, (j+1)*nx+i+1, (j+1)*nx+i)
             for j in range(ny-1) for i in range(nx-1)]
    rim = ([i for i in range(nx)] + [j*nx+nx-1 for j in range(1, ny)]
           + [(ny-1)*nx+i for i in range(nx-2, -1, -1)] + [j*nx for j in range(ny-2, 0, -1)])
    low = len(verts)
    verts += [(verts[k][0], verts[k][1], z0) for k in rim]
    n = len(rim)
    faces += [(rim[(i+1) % n], rim[i], low+i, low+(i+1) % n) for i in range(n)]
    faces.append(tuple(low+i for i in range(n))[::-1])
    ob = mesh(parent, name, verts, faces, mat, at, rot)
    co = np.array(verts)
    col = np.clip(paint(co[:, 0], co[:, 1])/255, 0, 1)
    col = np.where(col < .04045, col/12.92, ((col+.055)/1.055)**2.4)
    attr = ob.data.attributes.new('Dye', 'FLOAT_COLOR', 'POINT')
    attr.data.foreach_set('color', np.c_[col, np.ones(len(col))].astype(np.float32).ravel())
    return ob


def rug_pile(rug, mat):
    rng = np.random.default_rng(9)
    dyed_slab(rug, 'Wool pile', 416, 272, 1.0385, .6775, .0036, .011,
              lambda x, y: rug_colors(x, y)*(1 + rng.uniform(-.16, .16, (len(x), 1))), mat)


def picture(parent, name, w, h, at, paint):
    """A print facing -Y, painted by code."""
    mat = bpy.data.materials.get('Painted print')
    if mat is None:
        mat = material('Painted print', (128, 128, 128), .34)
        nt = mat.node_tree
        dye = nt.nodes.new('ShaderNodeAttribute')
        dye.attribute_name = 'Dye'
        nt.links.new(dye.outputs['Color'], nt.nodes.get('Principled BSDF').inputs['Base Color'])
    return dyed_slab(parent, name, 72, 96, w/2, h/2, -.0005, .0005, paint, mat, at, (pi/2, 0, 0))


def soft_blob(col, x, y, cx, cy, rx, ry, rgb, edge=.35):
    d = np.sqrt(((x-cx)/rx)**2 + ((y-cy)/ry)**2)
    f = np.clip((1+edge-d)/(2*edge), 0, 1)[:, None]
    return col*(1-f) + np.array(rgb, float)*f


def zebra(mat):
    """Take the wool colour from the dyed knots, keeping the weave's grain."""
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    bs.inputs['Specular IOR Level'].default_value = .019
    tint = bs.inputs['Base Color'].links[0].from_node
    dye = nt.nodes.new('ShaderNodeAttribute')
    dye.attribute_name = 'Dye'
    gain = shader_node(mat, 'VectorMath', (-394, 954))
    gain.operation = 'SCALE'
    gain.inputs['Scale'].default_value = 1/.026
    nt.links.new(dye.outputs['Color'], gain.inputs[0])
    nt.links.new(gain.outputs[0], tint.inputs[0])


def fringe(g, m):
    rng = random.Random(51)
    for side in (-1, 1):
        verts, faces = [], []
        for i in range(245):
            y = -.669+1.338*i/244
            length = rng.uniform(.009, .021)
            curl = rng.uniform(-.003, .003)
            start = len(verts)
            for t, z, r in [(0, .006, .0024), (.44, .0031, .0019), (1, .0016, .00125)]:
                for j in range(5):
                    a = tau*j/5
                    verts.append((side*(1.036+t*length), y+t*curl+r*cos(a), z+side*r*sin(a)))
            faces.extend(tuple(start+k for k in f) for f in skin(5,3))
        mesh(g, 'Twisted wool tassels', verts, faces, m['cord'], smooth=True)


def carpets(ctx, m):
    mat = m['rug']
    zebra(mat)
    rug = root(ctx, 'rug', (-3.551, 4.253, 0), .96)
    rug.scale = (1.006, 1.042, 1.)
    box(rug, 'Jute backing', (0, 0, .0018), (2.071, 1.348, .0036), m['binding'], .001)
    rug_pile(rug, mat)
    fringe(rug, m)
    tube(rug, 'Overlocked edge', [(x, y, .005) for x, y in [
        (-1.038, -.677), (1.038, -.677), (1.038, .677), (-1.038, .677)]], .004, m['binding'], closed=True)
    g = root(ctx, 'mat', (-2.238, 4.152, 0), .96)
    box(g, 'Striped mat', (0, 0, .0035), (.489, 1.27, .007), m['runner'], .003)
    for i in range(7):
        x = (i-3)*.074
        box(g, 'Woven stripe', (x, 0, .0072), (.011, 1.264, .0008), m['claret'], .0003)
        box(g, 'Gold stripe', (x+.009, 0, .0072), (.004, 1.264, .0008), m['taupe'], b=.00017)
    for s in (-1, 1):
        box(g, 'Binding', (0, s*.622, .0071), (.49, .014, .001), m['binding'], b=.00022)


def shelf(g, m, z, w, d, thick=.012, center=(0, 0)):
    """One closed shelf with a polished edge band between two glass bevels."""
    x, y = center
    corner, bevel = .003, .0015
    verts = []
    for height, inset in ((-thick, bevel), (-thick+bevel, 0), (-bevel, 0), (0, bevel)):
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for j in range(4):
                angle = (i+j/3)*pi/2
                verts.append((sx*(w/2-corner)+(corner-inset)*cos(angle),
                              sy*(d/2-corner)+(corner-inset)*sin(angle), height))
    ring_size = 16
    ob = mesh(g, 'Glass shelf', verts, skin(ring_size, 4), m['glass'], (x, y, z))
    ob.data.materials.append(m['edge'])
    for face in ob.data.polygons[ring_size:2*ring_size]:
        face.material_index = 1


def books(ctx, m, key, pos, w, d, heights, colors, yaw):
    """Stack sewn signatures between thin boards with a rounded cloth spine."""
    g = root(ctx, key, pos, yaw)
    rng = random.Random(key)
    z = 0.
    for i, (h, color) in enumerate(zip(heights, colors)):
        u = w*(rng.uniform(.84, 1.0) if i else 1.)
        v = d*(rng.uniform(.86, 1.0) if i else 1.)
        angle = rng.uniform(-.087, .087) if i else 0.
        book = child(g, 'Volume', None, (rng.uniform(-.007, .007), rng.uniform(-.008, .008), z),
                     (0, 0, angle))
        book.empty_display_size = .012
        count = max(3, int(h/.004))
        section = (h-.004)/count
        side = -1 if (i+len(key))%3 else 1
        for j in range(count):
            offset = rng.uniform(-.0005,.0005)
            box(book, 'Sewn signature', (side*.001, offset, .002+section*(j+.5)),
                (u-.007+offset, v-.007+offset, section),
                m['paper' if (i+j)%4 else 'cream'], .00042, seg=2)
        for a in (.001, h-.001):
            box(book, 'Board', (0,0,a), (u, v, .002), m[color], .0008)
        spine = side*(u/2-.002)
        box(book, 'Cloth spine', (spine,0,h/2), (.006, v, h), m[color], .0029)
        for a in (-.395, -.361, .361, .395):
            box(book, 'Gilt rule', (spine+side*.003, v*a, h/2),
                (.00065, .002, h*.92), m['brass'], .0002, seg=2)
        box(book, 'Title label', (spine+side*.003, 0, h/2), (.0006, v*.48, h*.62),
            m['ink' if color in ('cream','white','red') else 'claret'], .00024)
        for j in range(7):
            size = rng.uniform(.004, .013)
            box(book, 'Foil lettering', (spine+side*.0034, v*(j-3)*.053, h/2),
                (.0004, size, h*.25), m['cream'], .00016, seg=2)
        if i == len(heights)-1:
            cover = m['blue' if color == 'red' else 'claret']
            box(book, 'Printed border', (0,v*.073,h+.00025), (u*.76,v*.58,.0005), m['brass'], .00018)
            box(book, 'Frontispiece', (0,v*.073,h+.00055), (u*.72,v*.56,.0004), cover, .00015)
            for j in range(2):
                ring(book, 'Foil cartouche', (0,v*.09,h+.001), u*(.204+j*.02),
                     .0008, m['sand' if j else 'brass'], n=32, sides=5)
            for j in range(8):
                t = j*tau/8
                ball(book, 'Embossed leaf', (.097*u*cos(t),v*.09+.097*u*sin(t),h+.001),
                     (.163*u, .057*u, .0008), m['sand'], (0,0,t+.37), n=8, rings=4)
            for j in range(3):
                box(book, 'Stamped title', (0,-v*(.269+j*.046),h+.0003),
                    (u*(.67 if j==0 else .43), .0036,.0006), m['cream'], .00022)
        z += h


def gilt_inlay():
    """Pale gold marbled panel: cloudy cream-gold ground with thin brown veins."""
    mat = material('Pale gold marble', (184,156,106), .24, .08, .25)
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    coords = shader_node(mat, 'TexCoord', (-1100, 120))
    wave = shader_node(mat, 'TexNoise', (-860, 100), Scale=13., Detail=6., Roughness=.72, Distortion=1.6)
    nt.links.new(coords.outputs['Object'], wave.inputs[0])
    ramp = shader_node(mat, 'ValToRGB', (-575, 130))
    stops = ramp.color_ramp.elements
    stops[0].position, stops[0].color = .33, linear((150, 112, 66))
    stops[1].position, stops[1].color = .70, linear((212, 192, 148))
    for pos, rgb in [(.45, (190, 162, 108)), (.497, (128, 92, 52)), (.52, (200, 174, 122))]:
        stops.new(pos).color = linear(rgb)
    nt.links.new(wave.outputs['Fac'], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bs.inputs['Base Color'])
    return mat


def coffee(ctx, m):
    g = root(ctx, 'coffee_table', (-3.426, 4.285, .008), 1.56)
    shelf(g, m, .466, 1.006, .517, .018)
    shelf(g, m, .132, .933, .408, .018)
    inlay = gilt_inlay()
    lacquer = material('Black table border', (30, 20, 16), .16, .1, .4)
    box(g, 'Dark border', (0,0,.4678), (.965,.478,.0036), lacquer, .001)
    box(g, 'Marbled panel', (0,0,.4706), (.875,.392,.0028), inlay, .0006)
    silver = material('Cut crystal silver', (226, 222, 212), .11, .88, .3)
    for side in (-1, 1):
        box(g, 'Gold fillet', (0,side*.197,.4716), (.878,.004,.0012), m['brass'], .0004)
        box(g, 'Gold fillet', (side*.439,0,.4716), (.004,.392,.0012), m['brass'], .0004)
    for s in (-1, 1):
        for v in (-1, 1):
            x, y = s*.429, v*.178
            cyl(g, 'Lacquered foot', (x, y, .0295), .053, .053, m['wine'], b=.004)
            cyl(g, 'Fluted oxblood post', (x, y, .287), .054, .236, m['wine'], b=.002)
            for j in range(12):
                a = tau*j/12
                cyl(g, 'Flute', (x+.054*cos(a), y+.054*sin(a), .287),
                    .005, .231, m['wine'], n=7, b=.0005)
            for z, end in [(.055, .132), (.392, .448)]:
                h = end-z
                part = lathe(g, 'Crystal capital', (x, y, z),
                      [(0, .050), (.006, .058), (.014, .045), (h*.5, .060),
                       (h-.014, .045), (h-.006, .058), (h, .056)], silver, 12)
                for face in part.data.polygons:
                    face.use_smooth = False
                for k in (.006, h-.006):
                    ring(g, 'Silver bead', (x, y, z+k), .057, .0028, m['nickel'], n=20)
            ring(g, 'Shelf collar', (x, y, .17), .055, .004, m['nickel'], n=20)
    books(ctx, m, 'books_left', (-3.809, 4.253, .48), .191, .28, [.022, .040, .024, .040, .026],
          ['red', 'white', 'binding', 'white', 'cream'], .4)
    books(ctx, m, 'books_right', (-3.061, 4.259, .48), .191, .264, [.024, .017, .029, .013, .024, .015],
          ['white', 'ink', 'cream', 'blue', 'white', 'ink'], 4.08)
    books(ctx, m, 'books_low_left', (-3.57, 4.196, .14), .293, .321, [.037, .02, .018],
          ['ink', 'cream', 'red'], -.55)
    top = bpy.data.objects['books_low_left'].children[-1]
    for k, col in enumerate(('red', 'ochre', 'olive', 'white')):
        box(top, 'Cover band', (0, -.07+.032*k, .0196), (.24, .026 if k == 0 else .016, .0008), m[col], .0002)
    books(ctx, m, 'books_low_right', (-3.165, 4.262, .14), .245, .317, [.022, .048],
          ['claret', 'olive'], -3.43)
    tube_g = root(ctx, 'tube', (-3.67, 4.26, .5033), -5.68)
    cyl(tube_g, 'White tube', (0, 0, 0), .023, .196, m['white'], FRONT, .003)
    cyl(tube_g, 'Label', (0, .011, 0), .0233, .124, m['orange'], FRONT, b=.00085)
    cyl(tube_g, 'Cap', (0, .093, 0), .023, .03, m['olive'], FRONT, .002)
    pen = root(ctx, 'pen', (-3.194, 4.162, .494), 1.34)
    cyl(pen, 'Pen barrel', (0, 0, 0), .014, .115, m['red'], FRONT, .002)
    lathe(pen, 'Nib', (0, -.0575, 0), [(0,.013), (.01,.006), (.014,.002)], m['nickel'], 14, FRONT)
    cyl(pen, 'Pen clip', (.008, 0, .011), .002, .057, m['nickel'], FRONT, n=8, b=.00085)


def clock(ctx, m, y):
    g = root(ctx, 'wall_clock', (-3.855, y, 2.745))
    g.scale = (.921, 1., .922)
    box(g, 'Mahogany case', (0, -.04, 0), (.338, .08, .355), m['wood'], .034, seg=6)
    box(g, 'Brass bezel', (0, -.081, 0), (.317, .013, .333), m['brass'], .006)
    box(g, 'Black dial', (0, -.089, 0), (.307, .008, .322), m['ink'], .003)
    # Monoline Arabic numerals drawn as closed, round strokes in the dial.
    digits = [
        [(0,1),(.4,.8),(.5,0),(.4,-.8),(0,-1),(-.4,-.8),(-.5,0),(-.4,.8)],
        [(-.43,.6),(0,1),(0,-1)], [(-.5,.63),(-.27,1),(.31,1),(.5,.6),(.38,.2),(-.5,-1),(.54,-1)],
        [(-.5,.94),(.27,1),(.5,.6),(.2,.05),(-.07,.05),(.3,0),(.52,-.51),(.3,-.97),(-.42,-.97)],
        [(.32,-1),(.32,1),(-.55,-.42),(.58,-.42)], [(.5,1),(-.4,1),(-.5,.05),(.23,.08),(.5,-.24),(.45,-.76),(.05,-1),(-.52,-.87)],
        [(.4,.95),(-.19,.96),(-.5,.44),(-.5,-.64),(-.17,-1),(.23,-.96),(.5,-.51),(.32,-.08),(-.1,.06),(-.47,-.12)],
        [(-.55,1),(.53,1),(-.31,-1)], [(0,0),(-.47,.38),(-.4,.85),(0,1),(.44,.84),(.45,.38),(0,0),(-.47,-.33),(-.42,-.8),(0,-1),(.45,-.84),(.5,-.36)],
        [(-.37,-.97),(.19,-.94),(.48,-.35),(.48,.6),(.2,1),(-.27,.96),(-.5,.6),(-.34,.16),(.03,.05),(.47,.21)]]
    for i in range(60):
        a = i*tau/60
        box(g, 'Minute mark', (.136*sin(a), -.094, .143*cos(a)),
            (.0018, .002, .008 if i%5 else .012), m['brass'], 0, (0, a, 0))
        if i % 5:
            continue
        number = str(i//5 or 12)
        for j, digit in enumerate(number):
            k = int(digit)
            tube(g, 'Numeral '+number, [(.111*sin(a)+.019*(j-(len(number)-1)/2)+.014*u,
                 -.095, .118*cos(a)+.014*v) for u, v in digits[k]], .0021, m['white'], 7, k in (0, 8))
    for i, (a, length, width) in enumerate([(1.04, .075, .009), (5.92, .109, .005), (3.54, .119, .002)]):
        box(g, 'Hand', (sin(a)*length*.41, -.098-i*.003, cos(a)*length*.41),
            (width, .002, length), m['red' if i==2 else 'cream'], .0008, (0, a, 0))
    cyl(g, 'Pin', (0, -.104, 0), .008, .01, m['brass'], FRONT, b=.00085)


def wall_fittings(ctx, m, x, y):
    clock(ctx, m, y)
    tv = root(ctx, 'tv', (-3.916, y, 1.447))
    box(tv, 'VESA plate', (0, -.056, 0), (.47, .112, .31), m['ink'], .006)
    box(tv, 'TV body', (0, -.14, 0), (1.09, .064, .655), m['bakelite'], .011)
    box(tv, 'LCD', (0, -.174, .005), (1.061, .006, .616), m['screen'], .002)
    box(tv, 'Badge', (0, -.173, -.311), (.05, .002, .007), m['aluminium'], .0008)
    ball(tv, 'Standby LED', (.51, -.173, -.311), (.006, .004, .006), m['red'])
    for key, pos, yaw in [('outlet_right', (-2.958, y, .556), 0),
                           ('outlet_left', (x, 6.192, .574), 90)]:
        outlet = root(ctx, key, pos, yaw)
        box(outlet, 'Porcelain faceplate', (0, -.009, 0), (.186, .018, .108), m['white'], .006)
        for sign in (-1, 1):
            cyl(outlet, 'Plate screw', (sign*.079,-.019,0), .0045,.002, m['nickel'], FRONT, .0006,12)
            box(outlet, 'Screw slot', (sign*.079,-.0202,0), (.006,.0005,.0012), m['wire'], .0002)
        for u in [-.042, .042]:
            box(outlet, 'Switch recess', (u+.022,-.0185,.031), (.017,.003,.025), m['grille'], .001)
            box(outlet, 'Rocker', (u+.022,-.021,.031), (.014,.008,.022), m['white'], .002, (.12,0,0))
            for dx, z in [(0, .019), (-.017, -.012), (.017, -.012)]:
                box(outlet, 'Receptacle', (u+dx, -.019, z), (.007, .003, .014), m['ink'], .0015)
        cyl(outlet, 'Plug', (-.042, -.038, 0), .026, .04, m['ink'], FRONT, .004)
    wires(ctx, m, y)


def trace(ctx, pixels, axis, value):
    """Photo pixels to the points where their view rays meet a plane (axis = value)."""
    pose = np.array(ctx.camera['cam_to_world'])
    eye = pose[:3, 3]
    rays = np.c_[np.array(pixels, float), np.ones(len(pixels))] @ np.linalg.inv(ctx.camera['K']).T @ pose[:3, :3].T
    return [tuple(float(v) for v in eye+r*(value-eye[axis])/r[axis]) for r in rays]


def wires(ctx, m, y):
    """Thin grey signal leads and a slack power flex, traced along the plaster."""
    grey = material('Grey PVC flex', (112, 104, 94), .38)
    pale = material('Ivory PVC flex', (206, 197, 178), .36)

    def lay(group, path, radius, finish):
        for _ in range(2):
            path = [path[0]] + [tuple(a*(1-t)+b*t for a, b in zip(p, q))
                   for p, q in zip(path, path[1:]) for t in (.25, .75)] + [path[-1]]
        tube(group, 'Flex', path, radius, finish, 6)

    def on_wall(group, pixels, radius, finish, gap=.006):
        lay(group, trace(ctx, pixels, 1, y-gap-radius), radius, finish)
    video = root(ctx, 'cord_tv', (0, 0, 0))
    k = 2.1
    on_wall(video, [(818.9, 288.9), (820.0, 291.9), (823.28, 299.9), (828.55, 307.9),
                    (831.72, 312.9), (835.03, 321.9), (838.26, 328.9), (842.5, 335.9)], 0.005, grey)
    on_wall(video, [(876.14, 289.44), (876.09, 295.44), (878.02, 302.44), (882.99, 305.44),
                    (890.01, 303.44), (894.05, 299.44), (896.11, 293.44), (896.15, 288.44)], 0.0048, pale)
    on_wall(video, [(896.89, 290.68), (896.73, 300.68), (895.58, 309.68),
                    (891.45, 317.68), (887.35, 323.68), (882.2, 332.68), (880.13, 336.68)], 0.0052, grey, .014)
    on_wall(video, [(877.99, 290.41), (878.57, 300.41),
                    (879.02, 313.41), (878.47, 326.41), (879.05, 336.41)], 0.0048, grey)
    power = root(ctx, 'cord_power', (0, 0, 0))
    on_wall(power, [(948.5,378.8), (952,381.3), (948.7,388.5), (945.5,389.4), (939.2,391), (932,391.5), (923.5,388.5),
                    (910,391), (903.8,387.6), (898.5,386.6), (889.2,383.9), (886.1,380.5), (881.5,378.1)], .0051*k, grey, .03)
    on_wall(power, [(881.3,376.6), (885.6,385.2), (883,390.9), (879.7,399.8)], .0035*2, grey)
    # Leads outside the listed outlines: still in the photograph, but not part of either id.
    loose = bpy.data.objects.new('Loose leads', None)
    ctx.collections['scene'].objects.link(loose)
    on_wall(loose, [(842,336), (843,338), (847,345)], .0048, grey)
    # Tagged with the lead they continue, where that leaves its outline within tolerance.
    for pixels in ([(881,336), (880,340), (878,345)], [(880,336), (880,345)]):
        on_wall(video, pixels, .0048, grey)
    on_wall(power, [(879,343), (880,350), (884,359), (887,370), (888,378), (884,384)], .0055, grey)
    # The slack lead that drops from the plug to the red carton, and its coil on the floor.
    on_wall(loose, [(951,382), (947,388), (944,394), (946,399), (948,405), (948,412), (947,419),
                    (944,425), (940,430), (937,436)], .0038, pale, .02)
    for pixels, z in [([(952,452), (962,455), (968,461), (978,464), (984,460), (980,456), (970,455),
                        (963,459), (967,466), (977,468), (986,465)], .006),
                      ([(950,458), (958,459), (969,459), (976,452), (970,449), (961,452), (964,458),
                        (975,462), (983,457), (975,453)], .012),
                      ([(948,448), (957,449), (964,453), (974,458), (981,466), (972,470), (962,466)], .005)]:
        radius = .0045
        path = trace(ctx, pixels, 2, z)
        # Keep the loops on the floor and clear of the skirting. Slide
        # along the horizontal viewing direction to keep their bearing.
        shift_y = min(0., y-.018-radius-.004-max(p[1] for p in path))
        cx, cy, _ = path[len(path)//2]
        eye = ctx.input_camera.matrix_world.translation
        shift_x = shift_y*(cx-eye.x)/(cy-eye.y)
        lay(loose, [(px+shift_x, py+shift_y, pz) for px, py, pz in path],
            radius, pale if z != .005 else grey)


def veined(name, scale, stops, rough, metal):
    mat = material(name, stops[1][1], rough, metal, .4)
    nt = mat.node_tree
    coords = shader_node(mat, 'TexCoord', (-1100, 120))
    noise = shader_node(mat, 'TexNoise', (-860, 100), Scale=scale, Detail=5., Roughness=.66, Distortion=2.2)
    nt.links.new(coords.outputs['Object'], noise.inputs[0])
    ramp = shader_node(mat, 'ValToRGB', (-575, 130))
    keys = ramp.color_ramp.elements
    (keys[0].position, first), (keys[1].position, last) = stops[0], stops[-1]
    keys[0].color, keys[1].color = linear(first), linear(last)
    for pos, rgb in stops[1:-1]:
        keys.new(pos).color = linear(rgb)
    nt.links.new(noise.outputs['Fac'], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], nt.nodes.get('Principled BSDF').inputs['Base Color'])
    return mat


def equipment(ctx, m):
    g = root(ctx, 'stand_tv', (-3.882, 6.304, 0), 2.6)
    shelf(g, m, .765, .948, .531, .023, (-.018, -.01))
    box(g, 'Cable tray', (0, .249, .74), (.77, .052, .037), m['wire'], .005)
    box(g, 'Cable trunk', (.335, .211, .412), (.067, .064, .646), m['ink'], .005)
    shelf(g, m, .092, .925, .468, .02)
    shelf(g, m, .239, .59, .397, .014, (0, -.025))
    burl = veined('Red gold burl', 24., [(.34, (52, 8, 5)), (.47, (112, 24, 8)), (.54, (190, 112, 34)),
                                         (.60, (96, 16, 7)), (.72, (138, 46, 12))], .12, .35)
    onyx = veined('Honey onyx', 15., [(.36, (108, 74, 36)), (.49, (196, 166, 112)), (.55, (132, 96, 50)),
                                      (.68, (214, 194, 150))], .05, .25)
    for s in (-1, 1):
        x = s*.374+.003
        for v in (-1, 1):
            y = v*.219-.009
            cyl(g, 'Foot', (x, y, .039), .039, .078, m['wire'], b=.004)
            if v>0:
                cyl(g, 'Rear post', (x-.035 if s>0 else x-.037, y, .42),
                    .039 if s>0 else .034, .657, m['wire'], b=.002)
                continue
            cyl(g, 'Marbled column', (x, y, .42), .054, .66, burl, b=.002)
            for z, ht in [(.105, .05), (.262, .045), (.480, .045), (.718, .062)]:
                lathe(g, 'Gilt collar', (x, y, z), [(-ht/2, .056), (-ht*.3, .066), (-ht*.1, .057),
                    (ht*.2, .060), (ht*.36, .068), (ht/2, .062)], m['brass'], 28)
                for j in range(14):
                    a = tau*j/14
                    ball(g, 'Chased leaf', (x+.060*cos(a), y+.060*sin(a), z),
                         (.015, .015, ht*.62), m['brass'], (0, 0, a), n=8, rings=5)
            ball(g, 'Onyx ball', (x, y, .372), (.150, .150, .145), onyx)
            for z in (.300, .445):
                ring(g, 'Ball seat', (x, y, z), .058, .007, m['brass'], n=24)
        for v in (-1, 1):
            cyl(g, 'Bridge foot', (s*.281, v*.14-.025, .158), .015, .134, m['nickel'], b=.0015)
    for key, pos, dims, color in [
        ('receiver', (-3.795, 6.151, .092), (.297, .228, .081), 'ink'),
        ('player', (-3.884, 6.233, .239), (.478, .298, .084), 'aluminium')]:
        a = root(ctx, key, pos, 6.22 if key=='receiver' else 0)
        w, d, h = dims
        box(a, 'Chassis', (0, 0, h/2), dims, m[color], .006)
        box(a, 'Display', (.018, -d/2-.002, h*.46), (.37*w, .005, h*.42), m['screen'], .002)
        box(a, 'Display light', (.015, -d/2-.005, h*.48), (.032, .002, .004), m['led'], b=.0005)
        cyl(a, 'Jog dial', (w*.39, -d/2-.005, h*.5), h*.266, .013, m['nickel'], FRONT, .003)
        for j in range(4):
            cyl(a, 'Button', (-w*.403+j*.013, -d/2-.003, h*.4), .004, .008, m['wire'], FRONT, n=8, b=.0006)
    for k, x, y, w, h, yaw in [('l', -4.059, 6.179, .119, .197, 0),
                                ('c', -3.89, 6.198, .192, .109, 0),
                                ('r', -3.733, 6.221, .103, .187, 1.5)]:
        a = root(ctx, 'speaker_'+k, (x, y, .323), yaw)
        box(a, 'Satellite speaker', (0, 0, h/2), (w, .124, h), m['aluminium'], .008)
        box(a, 'Fabric mesh', (0, -.062, h*.523), (w-.016, .009, h-.029), m['grille'], .004)
        cyl(a, 'Cone', (0, -.067, h*.483), .035, .002, m['grille'], FRONT, b=.0005)
        ring(a, 'Surround', (0, -.069, h*.483), .034, .0017, m['aluminium'], 1, 24, 6)
        box(a, 'Badge', (0, -.063, .011), (.025, .005, .005), m['nickel'], .001)
    m['champagne'] = material('Satin champagne', (201, 184, 165), .32, .3)
    sub = root(ctx, 'subwoofer', (-3.084, 6.18, 0), 1.24)
    sub.scale = (.962, .989, 1.046)
    for s in (-1, 1):
        for v in (-1, 1):
            cyl(sub, 'Isolation foot', (s*.096, v*.158, .013), .015, .026, m['nickel'], b=.00085)
    box(sub, 'Bass enclosure', (0, 0, .208), (.253, .403, .365), m['champagne'], .006)
    box(sub, 'Baffle', (0, -.204, .21), (.235, .009, .34), m['aluminium'], .004)
    cyl(sub, 'Port', (0, -.21, .266), .071, .006, m['ink'], FRONT, n=48, b=.0018)
    ring(sub, 'Port flange', (0, -.214, .266), .07, .009, m['nickel'], 1)
    ring(sub, 'Flared lip', (0, -.217, .266), .058, .005, m['aluminium'], 1)
    lathe(sub, 'Flared bass cone', (0,-.213,.266),
          [(0,.059), (.002,.054), (.004,.049), (.001,.032), (.002,.012)], m['grille'], 48, FRONT)
    ball(sub, 'Dust cap', (0,-.216,.266), (.042,.012,.042), m['wire'])
    for s in (-1,1):
        for z in (.064,.356):
            cyl(sub, 'Panel screw', (.098*s,-.21,z), .0034,.003, m['wire'], FRONT,.0005,10)
    box(sub, 'Label', (0, -.21, .109), (.063, .003, .009), m['wire'], .001)
    for j in range(5):
        box(sub, 'Brand mark', ((j-2)*.009,-.2116,.109), (.006,.0005,.0045),m['nickel'],.0002)
    for j in range(7):
        box(sub, 'Vent', (.127,.124,.132+j*.011), (.001,.094,.004),m['grille'],.0004)
    g = root(ctx, 'box_red', (-2.864, 6.157, 0))
    box(g, 'Red carton', (0, 0, .095), (.161, .222, .19), m['red'], .002)
    box(g, 'Printed front', (0, -.112, .091), (.157, .003, .179), m['cream'], b=.00065)
    ball(g, 'Logo', (0, -.114, .119), (.115, .004, .079), m['leaf'])
    for j in range(3):
        box(g, 'Logo type', (.032*(j-1), -.116, .126), (.021, .002, .024), m['white'], b=.0005)
    box(g, 'Barcode', (.054, -.114, .036), (.019, .002, .036), m['ink'], b=.00085)
    box(g, 'Tape', (0, 0, .191), (.034, .223, .002), m['sand'], b=.00055)


def portrait(ctx, m, key, pos, w, h, yaw, tilt, frame, garment):
    # Front edge of the bottom rail contacts the support. Upper edge leans back.
    g = root(ctx, key, pos, yaw)
    art = child(g, 'Leaning frame', None, (0, 0, .0178*sin(tilt)), (-tilt, 0, 0))
    art.empty_display_size = .01
    for side in (-1, 1):
        box(art, 'Reeded stile', (side*(w-.011)/2, -.012, h/2), (.011,.011,h), m[frame], .003)
        box(art, 'Frame rail', (0, -.012, h/2+side*(h-.011)/2), (w-.022,.011,.011), m[frame], .003)
        box(art, 'Gilt sight edge', (side*(w-.027)/2,-.018,h/2), (.002,.004,h-.024), m['brass'], .0008)
        box(art, 'Gilt sight edge', (0,-.018,h/2+side*(h-.027)/2), (w-.025,.004,.002), m['brass'], .0008)
    box(art, 'Frame', (0, 0, h/2), (w, .018, h), m[frame], .003)
    box(art, 'Inner bevel', (0, -.0095, h/2), (w-.019, .003, h-.019), m['sand'], .001)
    box(art, 'Mount', (0, -.0115, h/2), (w-.026, .002, h-.026), m['white'], b=.0006)
    rng = random.Random(key)
    iw, ih = .66*w, .73*h
    coat = {'wood': (214, 208, 194), 'bronze': (70, 66, 82), 'cream': (52, 72, 122),
            'aluminium': (120, 62, 60)}.get(frame, (40, 40, 44))
    back = (rng.randint(150, 178), rng.randint(162, 184), rng.randint(172, 196))

    def face(x, y):
        u, v = x/iw, y/ih
        col = np.empty((len(x), 3))
        col[:] = back
        col = col*(1 + .14*value_noise(u*3, v*3, 11)[:, None])
        col = soft_blob(col, u, v, 0., -.42, .38, .40, coat, .2)
        col = soft_blob(col, u, v, 0., -.10, .08, .12, (150, 106, 82))
        col = soft_blob(col, u, v, .01, .13, .19, .20, (44, 30, 26), .25)
        col = soft_blob(col, u, v, .02, .07, .13, .15, (158, 112, 86), .3)
        col = soft_blob(col, u, v, 0., -.21, .07, .10, (222, 218, 210), .4)
        return col
    if key != 'print':
        picture(art, 'Painted sitter', iw, ih, (0, -.0136, h/2), face)
    else:
        def cover(x, y):
            u, v = x/iw, y/ih
            col = np.empty((len(x), 3))
            col[:] = (206, 203, 198)
            inside = (np.abs(u) < .46) & (v < .42) & (v > -.46)
            photo = np.empty_like(col)
            photo[:] = (89, 80, 78)
            photo = photo + 70*value_noise(u*9, v*11, 21)[:, None] + 45*value_noise(u*21, v*25, 22)[:, None]
            photo = soft_blob(photo, u, v, -.06, -.08, .24, .25, (214, 206, 198), .45)
            photo = soft_blob(photo, u, v, -.02, .05, .11, .11, (52, 38, 32), .3)
            photo = soft_blob(photo, u, v, .24, -.18, .13, .24, (30, 28, 30), .3)
            col[inside] = photo[inside]
            col[(np.abs(u) < .46) & (v < -.21) & (v > -.40)] = (30, 28, 30)
            return col
        iw, ih = .92*w, .95*h
        picture(art, 'Magazine cover', iw, ih, (0, -.0136, h/2), cover)
        # Large pale lettering across the foot of the cover.
        strokes = {'B': [[(0,0),(0,1),(.7,1),(.85,.75),(.7,.52),(0,.52)], [(.7,.52),(.9,.27),(.7,0),(0,0)]],
                   'L': [[(0,1),(0,0),(.8,0)]], 'A': [[(0,0),(.45,1),(.9,0)], [(.2,.38),(.7,.38)]],
                   'C': [[(.85,.85),(.55,1),(.15,.85),(0,.5),(.15,.15),(.55,0),(.85,.15)]],
                   'K': [[(0,0),(0,1)], [(.85,1),(0,.42)], [(.28,.6),(.9,0)]]}
        for i, ch in enumerate('BLACK'):
            for run in strokes[ch]:
                tube(art, 'Masthead', [((i-2.5)*w*.178+w*.02+a*w*.13, -.0148, h*.135+b*h*.125)
                     for a, b in run], .0062, m['white'], 6)
    box(art, 'Glazing', (0, -.0197, h/2), (w-.024, .002, h-.024), m['storm'], .0008)


def decorations(ctx, m):
    for key, x, w, h, tilt, border, color in [
        ('photo_1', -5.106, .305, .376, .29, 'wood', 'cream'),
        ('photo_2', -4.669, .246, .327, .36, 'bronze', 'claret'),
        ('photo_3', -2.654, .155, .292, .278, 'cream', 'blue'),
        ('photo_4', -1.314, .172, .28, .475, 'aluminium', 'claret')]:
        portrait(ctx, m, key, (x, 6.622-h*sin(tilt), 0), w, h, 0, tilt, border, color)
    bottle = root(ctx, 'bottle', (-4.054, 6.154, .765))
    lathe(bottle, 'Bottle', (0, 0, 0), [(0,.042), (.009,.047), (.105,.046),
          (.12,.042), (.146,.023), (.179,.02)], m['red'])
    cyl(bottle, 'Sleeve', (0, 0, .082), .0472, .074, m['white'], b=.00085)
    cyl(bottle, 'Blue band', (0, 0, .092), .0476, .018, m['blue'], b=.00085)
    cyl(bottle, 'Stopper', (0, 0, .176), .024, .021, m['cream'], b=.002)
    ball(bottle, 'Spherical cap', (0, 0, .197), (.053, .053, .05), m['red'])
    g = root(ctx, 'flowers', (-4.246, 6.357, .765))
    g.scale = (1.02, .986, 1.)
    lathe(g, 'Ceramic vase', (0, 0, 0), [(0,.039), (.012,.048), (.108,.054),
          (.135,.063), (.158,.045), (.18,.045), (.187,.052)], m['cream'], 32)
    for z in (.013, .131, .183):
        ring(g, 'Vase gilding', (0,0,z), .061 if z==.131 else .048, .0035, m['brass'], n=24)
    rng = random.Random(18)
    for i in range(25):
        t = i*2.4
        r = .117*sqrt((i+.1)/25)
        x, y, z = r*cos(t), r*sin(t), .360-r*.58+rng.uniform(-.021, .017)
        tube(g, 'Stem', [(0, 0, .17), (x*.48, y*.48, .235), (x, y, z)], .0033, m['leaf'], 6)
        ball(g, 'Leaf', (x*.66, y*.66, z*.65+.235*.35), (.074, .024, .008), m['leaf'], (0, -.55, t), n=10, rings=6)
        bloom = child(g, 'Marigold', None, (x,y,z), (rng.uniform(.23, 1.22), 0, t+pi/2))
        bloom.empty_display_size = .008
        for j in range(7):
            a = tau*j/7
            ball(bloom, 'Petal', (.021*cos(a), .021*sin(a), .004), (.044, .029, .016),
                 m['orange' if (j+2*i)%4 else 'ochre'], (0, -.32, a), n=10, rings=6)
        ball(bloom, 'Pollen', (0,0,.006), (.027, .027, .022), m['ochre'], n=12, rings=6)


def stereo(ctx, m):
    g = root(ctx, 'stand_left', (-5.73455, 6.16914, 0), .6105)
    g.scale = (1.0834, 1.1098, 1.)
    for z in (.499, .759):
        shelf(g, m, z, .456, .663, .022)
    for s in (-1, 1):
        for v in (-1, 1):
            x, y = s*.2, v*.309
            if s < 0 and v < 0:
                tube(g, 'Front upright', [(x,y,.002), (x,y,.36), (x,y+.012,.424),
                     (x,y+.053,.47), (x,y+.105,.48)], .012, m['wire'])
                tube(g, 'Upper shelf bracket', [(x,-.064,.476), (x,-.064,.685),
                     (x,-.053,.73), (x,-.02,.745)], .009, m['wire'])
            else:
                tube(g, 'Tubular upright', [(x,y,.002), (x,y,.679),
                     (x-.008*s,y,.712), (x-.025*s,y,.738), (x-.068*s,y,.745)], .012, m['wire'])
            cyl(g, 'End cap', (x,y,.012), .013, .024, m['ink'], b=.00085)
            for z in (() if s<0 and v<0 else (.478, .74)):
                cyl(g, 'Shelf boss', (x,y,z), .017, .014, m['bronze'], b=.00085)
        tube(g, 'Bent cross rail', [(s*.207,-.308,.245), (s*.207,-.308,.38),
             (s*.207,-.291,.432), (s*.207,-.25,.461), (s*.207,-.20,.468),
             (s*.207,.219,.468), (s*.207,.28,.453), (s*.207,.31,.38)], .009, m['wire'])
    tube(g, 'Right shelf stay', [(.197,-.306,.267), (.197,-.28,.233),
         (.197,-.203,.222), (.197,.198,.222), (.197,.267,.236), (.197,.309,.294)], .011, m['wire'])
    for side in (-1, 1):
        tube(g, 'Front scroll', [(side*u, -.318, z) for u, z in [
             (.045, .232), (.13, .228), (.185, .238), (.222, .272), (.238, .33),
             (.236, .39), (.222, .435), (.196, .466)]], .009, m['wire'])
    tube(g, 'Scroll tie', [(-.05, -.318, .232), (.05, -.318, .232)], .009, m['wire'])
    # Print propped between the rear of the rack and the plaster.
    portrait(ctx, m, 'print', (-5.93462, 6.4911, 0), .3473, .6061, 11.181, .151, 'ink', 'binding')
    a = root(ctx, 'stereo', (-5.727, 6.208, .759), 34.9)
    a.scale.z = 1.015
    cushion(a, 'Radio housing', (0, 0, .09), (.387, .227, .18), m['bakelite'], .49)
    for s in (-1, 1):
        cyl(a, 'Radio speaker', (s*.119, -.097, .087), .065, .026, m['ink'], FRONT, .005)
        ring(a, 'Speaker rim', (s*.119, -.111, .087), .057, .003, m['bronze'], 1, 28)
    box(a, 'Tuner', (0, -.114, .108), (.096, .008, .041), m['grille'], .004)
    box(a, 'Frequency scale', (0, -.119, .106), (.076, .002, .005), m['led'], b=.00085)
    tube(a, 'Handle', [(-.113,0,.139), (-.113,0,.182), (-.085,0,.19),
         (.086,0,.19), (.113,0,.184), (.113,0,.139)], .009, m['wire'])
    tube(g, 'Stereo flex', [(.049, .065,.778), (.184, .25,.773), (.253, .27,.73),
         (.251,.262,.54), (.265,.245,.426), (.247,.116,.401), (.074,.06,.392),
         (-.038,.063,.386), (-.163,-.025,.395), (-.258,-.082,.491), (-.307,-.059,.562), (-.366,-.036,.574)], .005, m['ink'])


def fan(ctx, m):
    guard = material('Fan guard', (100, 92, 90), .34, .55)
    plastic = material('Fan plastic', (58, 47, 42), .24, .1)
    g = root(ctx, 'fan', (-5.324, 5.561, 0), 43.6)
    lathe(g, 'Pedestal base', (0,0,0), [(0,.16), (.006,.187), (.014,.196), (.032,.196),
          (.043,.176), (.055,.117), (.067,.055)], m['ink'], 48)
    ring(g, 'Base rim', (0,0,.028), .195, .005, m['bronze'])
    cyl(g, 'Column', (0, 0, .427), .034, .74, m['wire'], b=.002)
    cyl(g, 'Height clamp', (0, 0, .764), .034, .079, m['bakelite'], b=.006)
    cyl(g, 'Telescopic pole', (0, 0, .967), .019, .34, m['nickel'], b=.00085)
    tube(g, 'Oscillator lead', [(-.035,.02,1.25), (-.047,.01,1.11), (-.042,.016,.99),
         (-.026,.019,.83), (-.021,.017,.68)], .006, m['ink'])
    tube(g, 'Tilting neck', [(0,0,1.09), (-.014,.016,1.21), (-.049,.032,1.334)], .021, m['ink'], 14)
    head = child(g, 'Oscillating head', None, (-.085, -.051, 1.353), (.08,0,-.08))
    head.empty_display_size = .03
    cyl(head, 'Motor housing', (0, .117, 0), .082, .185, m['ink'], FRONT, .014)
    cyl(head, 'Spindle', (0, 0, 0), .021, .143, m['wire'], FRONT, b=.00085)
    for k in range(5):
        # Swept, pitched blade with a rounded tip and a narrow root.
        coords = []
        for j in range(18):
            t = tau*j/18
            r = .139+.112*cos(t)
            angle = k*tau/5+.47*(r/.25)**1.7+.449*sin(t)
            coords.append((r*cos(angle), .017*sin(t), r*sin(angle)))
        n = len(coords)
        verts = [(x,y+v,z) for v in (.0025,-.0025) for x,y,z in coords]
        mesh(head, 'Pitched blade', verts, skin(n,2), plastic, bevel=.0015)
    for r, y, wire in [(.287, 0, .007), (.266, -.04, .004), (.225, -.062, .002),
                       (.183, -.075, .002), (.118, -.086, .002), (.27, .046, .003),
                       (.212, .067, .002), (.137, .083, .002)]:
        ring(head, 'Cage hoop', (0,y,0), r, wire, guard, 1, 64, 6)
    for i in range(72):
        t = tau*i/72
        points = [(r*cos(t), y, r*sin(t)) for r,y in [
            (.054,-.093), (.13,-.085), (.219,-.065), (.263,-.039),
            (.281,0), (.266,.046), (.206,.071), (.074,.088)]]
        tube(head, 'Guard spoke', points, .0024, guard, 5)
    cyl(head, 'Hub', (0, -.04, 0), .068, .117, m['ink'], FRONT, .012, 36)
    cyl(head, 'Centre badge', (0, -.102, 0), .059, .011, m['bakelite'], FRONT, .004)
    ring(head, 'Badge rim', (0,-.11,0), .056,.0024,m['nickel'],1,32)
    for j in range(3):
        cyl(g, 'Speed selector', (0,-.038,.735+j*.022), .008,.009,
            m['red' if j==0 else 'cream'],FRONT,.001,10)
    box(head, 'Badge lettering', (0, -.109, 0), (.071, .004, .01), m['aluminium'], .001)


def far_end(ctx, m, h):
    """Plain furnishings behind the input camera. Invented, so `inferred`."""
    # A third window in the X_END wall, drawn closed, with a gathered curtain.
    yc, half = 3.4, .55
    window(ctx, m, 'back', X_END, yc-half, yc+half, 1.075, 2.88, 180, True)
    drapes(ctx, m, X_END, [('back', -yc-.66, -yc+.66, -yc, 1.98, -yc, .42, 11)], 180, True)
    rail = root(ctx, 'back_rail', (X_END-.125, yc, 2.981), 0, True)
    cyl(rail, 'Rail', (0, 0, 0), .011, 1.56, m['bronze'], FRONT, .002)
    for v in (-.78, .78):
        ball(rail, 'Finial', (0, v, 0), (.036, .049, .036), m['brass'])
    for v in (-.71, .71):
        cyl(rail, 'Bracket', (.062, v, 0), .009, .125, m['bronze'], SIDE, .001)

    board = root(ctx, 'back_sideboard', (-1.9, Y_END+.245, 0), 0, True)
    for u in (-.68, .68):
        for v in (-.17, .17):
            box(board, 'Leg', (u, v, .08), (.055, .055, .16), m['rosewood'], .006)
    box(board, 'Carcass', (0, 0, .465), (1.5, .44, .62), m['wood'], .006)
    box(board, 'Top', (0, 0, .797), (1.56, .47, .044), m['rosewood'], .008)
    for u in (-.5, 0, .5):
        box(board, 'Door', (u, .226, .465), (.47, .016, .55), m['rosewood'], .006)
        ball(board, 'Knob', (u+.16, .245, .50), (.026, .022, .026), m['brass'])
    glaze = material('Blue stoneware', (52, 82, 108), .22)
    lathe(board, 'Vase', (-.45, 0, .819), [(0, .055), (.05, .095), (.14, .105),
          (.22, .06), (.27, .038), (.30, .052)], glaze, 32)
    lathe(board, 'Bowl', (.38, .02, .819), [(0, .06), (.02, .10), (.075, .155),
          (.085, .15)], m['cream'], 32)

    art = root(ctx, 'back_picture', (-1.9, Y_END+.02, 1.62), 180, True)
    box(art, 'Frame', (0, 0, 0), (.92, .036, .66), m['wood'], .006)

    def abstract(u, v):
        col = np.tile(np.array((214., 198., 168.)), (len(u), 1))
        for blob in [(-.20, .06, .17, .20, (168, 84, 44)), (.10, -.07, .24, .11, (48, 74, 96)),
                     (.22, .13, .09, .09, (214, 156, 60)), (-.05, -.16, .30, .035, (58, 40, 34))]:
            col = soft_blob(col, u, v, *blob, .08)
        return col
    picture(art, 'Abstract', .80, .54, (0, -.022, 0), abstract)

    plant = root(ctx, 'back_plant', (1.98, -1.05, 0), 0, True)
    lathe(plant, 'Terracotta pot', (0, 0, 0), [(0, .14), (.04, .155), (.36, .20),
          (.37, .215), (.41, .215)], material('Terracotta', (168, 92, 58), .7), 32)
    cyl(plant, 'Soil', (0, 0, .413), .19, .012, m['binding'], b=.002)
    rng = random.Random('house plant')
    green = [material(f'House leaf {k}', col, .42) for k, col in
             enumerate([(58, 98, 40), (82, 122, 48)])]
    for i in range(26):
        t, reach, top = i*2.4, rng.uniform(.08, .30), rng.uniform(.68, 1.38)
        tip = (reach*cos(t), reach*sin(t), top)
        tube(plant, 'Stem', [(.03*cos(t), .03*sin(t), .41),
             (.4*tip[0], .4*tip[1], .7*top+.1), tip], .006, green[0], 6)
        ball(plant, 'Leaf', tip, (.19, .085, .012), green[i % 2],
             (rng.uniform(-.5, .5), rng.uniform(-.2, .6), t), n=12, rings=6)


# Fitted by one linear render per lamp group: non-negative strengths, one white for all daylight
# lamps, and one uniform reflectance factor per material (gain 0.6..1.6, hue within 10 percent).
FIT_WHITE = [1.0, 0.996, 1.0]
FIT_SKY = 2.9613
FIT_LAMPS = {"Ceiling bounce": [2.3878], "Courtyard daylight": [193.2568, 242.9855, 240.572], "Front fill": [21.0], "Near wall bounce": [245.0]}
FIT_FILLS = []   # three fills under 1 W each were removed: they added nothing
FIT_ALBEDO = {"Black table border": [0.7224, 0.6755, 0.6536], "Chestnut hide": [0.8659, 0.8269, 0.9339], "Chocolate hide": [0.8743, 0.9122, 0.9862], "Clear outer pane": [1.0281, 1.0745, 1.0002], "Cognac hide": [0.6515, 0.6405, 0.62], "Cut crystal silver": [0.6622, 0.5549, 0.6123], "Cut pile wool": [1.3312, 1.4681, 1.6105], "Dark mahogany": [1.4663, 1.5771, 1.7537], "Diffuse center jalousie": [0.705, 0.6769, 0.7675], "Diffuse right jalousie": [0.7078, 0.6708, 0.7694], "Grey PVC flex": [1.6441, 1.6336, 1.4387], "Honey ash": [0.8767, 0.8817, 0.8746], "Honey onyx": [0.6514, 0.5773, 0.684], "Ivory PVC flex": [0.6967, 0.6805, 0.6543], "Ivory in the reveal": [0.8272, 0.8223, 0.8081], "Glazed limestone": [0.6892, 0.6688, 0.7028], "Oiled stool": [0.9502, 1.0536, 0.8859], "Old gold damask": [0.8135, 0.8226, 0.9], "Oxblood enamel": [1.0528, 1.2432, 1.2114], "Painted print": [1.3455, 1.2056, 1.1306], "Pale gold marble": [0.8189, 0.7723, 0.6925], "Pearl grey grout": [0.7346, 0.6142, 0.6645], "Polished float glass edge": [1.3581, 1.1869, 1.1714], "Printed lime carton": [1.3511, 1.2483, 1.49], "Red gold burl": [1.4855, 1.266, 1.4455], "Rolled jalousie glass": [0.751, 0.7061, 0.6936], "Runner weave": [1.2569, 1.414, 1.5164], "Russet hide": [0.6136, 0.648, 0.6931], "Rusted louvre edge center": [1.6109, 1.615, 1.5732], "Rusted louvre edge left": [1.7541, 1.452, 1.5816], "Rusted louvre edge right": [1.071, 1.1822, 1.177], "Satin aluminium": [1.4659, 1.5271, 1.7315], "Satin champagne": [0.9961, 0.9861, 1.0007], "Shadow in board joint": [0.997, 0.9975, 0.9906], "Smoked tea glass": [1.7514, 1.5814, 1.4486], "Travertine skirting": [1.7275, 1.5388, 1.5334], "Warm ivory emulsion": [0.8255, 0.8086, 0.8207], "Yellow green tie center": [0.8357, 0.8103, 0.8204], "Yellow green tie left": [0.7918, 0.7925, 0.7981], "Yellow green tie right": [0.805, 0.8087, 0.805], "aluminium": [1.2298, 1.1462, 1.271], "bakelite": [1.7243, 1.6347, 1.4407], "binding": [0.6335, 0.6656, 0.6622], "blue": [0.6333, 0.6435, 0.6618], "brass": [1.6501, 1.6344, 1.5152], "bronze": [1.4955, 1.7516, 1.5525], "chestnut welt": [0.959, 0.9449, 0.9426], "chocolate welt": [1.1011, 1.1425, 1.1413], "claret": [0.9157, 1.0175, 1.1085], "cognac welt": [1.5865, 1.6242, 1.5295], "cord": [1.1281, 1.1498, 1.1505], "cream": [0.8772, 0.7965, 0.9636], "grille": [1.0024, 0.9387, 0.9107], "ink": [1.7518, 1.5711, 1.4659], "leaf": [1.261, 1.2166, 1.2835], "nickel": [1.0694, 1.0505, 1.1757], "ochre": [1.0351, 1.075, 1.0735], "olive": [1.6162, 1.5609, 1.6226], "orange": [0.9326, 1.0192, 1.0215], "paper": [0.5953, 0.5647, 0.6711], "red": [0.8631, 0.7292, 0.7628], "russet welt": [0.5971, 0.6125, 0.5907], "sand": [0.6478, 0.5594, 0.6471], "screen": [1.4429, 1.217, 1.2772], "taupe": [1.0609, 1.1678, 1.1921], "white": [1.1068, 1.055, 1.037], "wine": [1.2387, 1.1308, 1.1306], "wire": [1.7067, 1.6523, 1.4407]}


# Colour of each lamp group, fitted by one linear render per group against the photo:
# the courtyard and sky light arrive warm, the returned light slightly cool.
FIT_TINT = {"Ceiling bounce": [1.908, 1.937, 1.966], "Courtyard daylight": [1.079, 1.015, 0.955], "Front fill": [0.689, 0.713, 0.737], "Near wall bounce": [0.786, 0.863, 0.947], "Return daylight": [0.874, 0.935, 1.0], "Side softbox": [1.343, 1.307, 1.272], "sky": [0.661, 0.692, 0.724]}


def fitted_light(ctx):
    scene = bpy.context.scene
    rig = bpy.data.objects['Indirect lighting']
    for name, at, to, wide, high, watts in FIT_FILLS:
        light(rig, name, tuple(at), tuple(to), watts, wide, (1., 1., 1.), high)
    used = {}
    fills = {f[0] for f in FIT_FILLS}
    for ob in sorted((o for o in scene.objects if o.type == 'LIGHT'), key=lambda o: o.name):
        base = ob.name.split('.')[0]
        if base in FIT_LAMPS:
            k = used.get(base, 0)
            ob.data.energy, used[base] = FIT_LAMPS[base][k], k+1
        elif ob.name.split('.')[0] not in fills:
            continue
        ob.data.color = FIT_WHITE
        # The frontal softbox lights the entire room, including specular
        # reflections. The broad bounce cards represent diffuse indirect light.
        ob.visible_camera = ob.visible_transmission = False
        ob.visible_glossy = base == 'Front fill'
    # Real area sources for the returned window and the left reflector.
    light(rig, 'Return daylight', (2.25,3.4,2.03), (-3.2,2.4,.83), 20., 1.02, FIT_WHITE, 1.48)
    # Behind the far end of the orange sofa's back, which the near lamp only grazes.
    light(rig, 'Side softbox', (-3.7,-.15,1.5), (-3.4,1.6,.45), 20., 2.4, FIT_WHITE, 1.2)
    sky = scene.world.node_tree.nodes.get('Background')
    sky.inputs['Color'].default_value = (*[a*b for a, b in zip(FIT_WHITE, FIT_TINT['sky'])], 1.)
    sky.inputs['Strength'].default_value = FIT_SKY
    for ob in scene.objects:
        if ob.type == 'LIGHT':
            tint = [a*b for a, b in zip(FIT_WHITE, FIT_TINT[ob.name.split('.')[0]])]
            ob.data.color = [v/max(tint) for v in tint]
            ob.data.energy *= max(tint)
    for name, gain in FIT_ALBEDO.items():
        tree = bpy.data.materials[name].node_tree
        for bsdf in [n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED']:
            pin = bsdf.inputs['Base Color']
            if pin.is_linked:
                scale = tree.nodes.new('ShaderNodeVectorMath')
                scale.operation = 'MULTIPLY'
                scale.inputs[1].default_value = gain
                tree.links.new(pin.links[0].from_socket, scale.inputs[0])
                tree.links.new(scale.outputs[0], pin)
            else:
                col = [pin.default_value[i]*gain[i] for i in range(3)]
                top = max(1., *col)   # no surface may reflect more than it receives
                pin.default_value = (col[0]/top, col[1]/top, col[2]/top, 1.)


def build(ctx):
    planes = json.loads((ctx.dir / 'planes.json').read_text())
    walls = [p for p in planes if p['kind'] == 'wall']
    x = min(p['centre'][0] for p in walls)
    y = max(p['centre'][1] for p in walls)
    h = 3.17
    m = palette(ctx)
    shell(ctx, m, x, y, h)
    drapes(ctx, m, x)
    lighting(ctx, m, x, h)
    far_end(ctx, m, h)
    seating(ctx, m)
    small_seats(ctx, m)
    carpets(ctx, m)
    coffee(ctx, m)
    wall_fittings(ctx, m, x, y)
    equipment(ctx, m)
    decorations(ctx, m)
    stereo(ctx, m)
    fan(ctx, m)
    for support, items in {
            'armchair_left': ('box_green',),
            'sofa_red': ('remote',),
            'coffee_table': ('books_left', 'books_right', 'books_low_left',
                             'books_low_right', 'pen', 'tube'),
            'stand_left': ('stereo',),
            'stand_tv': ('flowers', 'bottle', 'player', 'receiver'),
            'player': ('speaker_l', 'speaker_c', 'speaker_r')}.items():
        for item in items:
            attach(bpy.data.objects[item], bpy.data.objects[support])
    # Leave the two curtains that cross the input frustum as continuous cloth and hems.
    partition_shell(ctx, [ob for ob in ctx.collections['scene'].objects if ob.parent and
                          (ob.parent.get('sr_kind') == 'architecture' or
                           ob.parent.get('sr_id') == 'curtain_right')])
    fitted_light(ctx)

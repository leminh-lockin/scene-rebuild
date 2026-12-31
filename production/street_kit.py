"""Street joinery, masonry and fittings in metres, Z up.

Pass a parent and a shared palette(ctx). Each builder returns a local assembly.
The street is on the -Y side. Opening sizes are the *masonry* apertures, with
the origin on the outer wall at the bottom centre. Fittings use their wall
fixing, free-standing objects the centre of the footprint. Angles in radians.
"""
from math import sin, cos, pi, tau, atan2, hypot, sqrt
import random

import bmesh
import bpy
from mathutils import Vector
from production.kit import (box, mesh, skin, child, cyl, ball, ring, tube, lathe,
                            pbr, material, glass, light, linear)

FRONT = (pi/2, 0, 0)
ACROSS = (0, pi/2, 0)


def palette(ctx):
    """Metric UV repeats and measured linear luminances for the library maps."""
    m = {}
    for key, rgb, source, repeat, mean, rough, relief in [
        ('plaster', (235, 211, 165), 'painted_plaster_wall', 2.7, .373, 1.1, .42),
        ('stone', (213, 196, 164), 'plaster_grey_04', 1.4, .277, 1, .54),
        ('threshold', (166, 147, 123), 'brushed_concrete', 1.2, .128, .91, .51),
        ('olive', (95, 76, 34), 'oak_veneer_03', .65, .589, .97, .7),
        ('oak', (99, 79, 32), 'oak_veneer_03', 1.25, .589, .86, .46),
        ('wood', (75, 44, 33), 'dark_wood', 1.15, .042, .79, .48),
        ('sash', (247, 240, 222), 'oak_veneer_03', 1.6, .589, .65, .14),
        ('shutter', (49, 99, 105), 'dark_wood', 1.6, .042, .87, .32),
        ('iron', (39, 39, 41), 'green_metal_rust', .64, .066, .65, .29),
        ('japanned', (34, 33, 32), 'green_metal_rust', .64, .066, .57, .22),
        ('canvas', (240, 241, 238), 'rough_linen', .62, .403, .93, .51),
        ('stripe', (143, 12, 15), 'rough_linen', .62, .403, .93, .51),
        ('awning_rail', (193, 188, 175), 'green_metal_rust', .52, .066, .79, .17),
        ('clay', (178, 83, 48), 'brushed_concrete', .72, .128, .98, .48),
        ('slate', (107, 110, 111), 'brushed_concrete', .82, .128, .91, .48),
        ('paver', (176, 172, 167), 'granite_tile_03', .96, .109, .96, .53),
        ('sett', (172, 175, 177), 'granite_tile', .57, .077, 1.1, .64),
        ('sand', (45, 41, 35), 'brushed_concrete', 1, .128, 1.1, .6),
    ]:
        m[key] = pbr(ctx, key.title(), rgb, source, repeat, mean, rough, relief)
    m['iron'].node_tree.nodes.get('Principled BSDF').inputs['Metallic'].default_value = .65
    m['japanned'].node_tree.nodes.get('Principled BSDF').inputs['Metallic'].default_value = .61
    for name, color, rough, metal in [
        ('brass', (213, 152, 64), .31, .69), ('zinc', (107, 101, 92), .41, .75),
        ('gilt', (255, 206, 109), .37, .31), ('ink', (26, 22, 23), .56, .05),
        ('wine', (110, 36, 28), .44, .18), ('blue', (35, 60, 88), .42, .27),
        ('sun', (255, 185, 15), .52, 0), ('red', (215, 31, 35), .49, 0),
        ('box', (41, 89, 34), .61, 0), ('petal', (242, 240, 205), .76, 0),
        ('soil', (56, 41, 29), .94, 0), ('leaf', (30, 72, 22), .57, 0),
        ('shoot', (89, 137, 43), .53, 0), ('deep', (16, 37, 15), .62, 0),
        ('shade', (39, 38, 36), .75, 0), ('linen', (175, 146, 119), .8, 0),
        ('joinery', (89, 65, 49), .53, 0), ('interior', (113, 100, 81), .86, 0),
        ('damask', (139, 62, 45), .83, 0), ('curtain', (128, 116, 96), .86, 0),
        ('voile', (177, 175, 163), .91, 0),
    ]:
        m[name] = material(name, color, rough, metal)
    m['glazing'] = glass('Hand blown window glass', (238, 244, 248), .059, .117)
    m['clear_glazing'] = sheet_glass('Clear shop and casement glass',(251,249,247))
    m['opal'] = material('Opaline lantern', (226, 224, 202), .29, glow=.16)
    m['lit'] = material('Lamplight', (250, 157, 51), .26, glow=.84)
    m['pewter'] = material('Polished pewter',(197,190,167),.23,.75)
    return m


def sheet_glass(name, tint, *, reflection=.64, roughness=.095):
    """Thin panes with angle-dependent reflection and a clear view into the room."""
    mat = material(name,(249,249,249),roughness,metal=1.)
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    output = nt.nodes.get('Material Output')
    pane = nt.nodes.new('ShaderNodeBsdfTransparent')
    pane.inputs[0].default_value = linear(tint)
    fresnel = nt.nodes.new('ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value = 1.48
    limit = nt.nodes.new('ShaderNodeMath')
    limit.operation = 'MULTIPLY'
    limit.inputs[1].default_value = reflection
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(fresnel.outputs[0],limit.inputs[0])
    nt.links.new(limit.outputs[0],mix.inputs[0])
    nt.links.new(pane.outputs[0],mix.inputs[1])
    nt.links.new(bs.outputs[0],mix.inputs[2])
    nt.links.new(mix.outputs[0],output.inputs[0])
    return mat


def _weather(ob, values, variants=()):
    # In a linked course the individual stones need independent colour.
    # Zero attribute on other geometry sharing the material is neutral.
    me = ob.data
    attr = me.attributes.new('Kiln variation', 'FLOAT', 'POINT')
    attr.data.foreach_set('value',values)
    for mat in (me.materials[0],*variants):
        _variation_node(mat)


def _variation_node(mat):
    nt = mat.node_tree
    if nt.nodes.get('Kiln variation'):
        return
    bs = nt.nodes.get('Principled BSDF')
    a = nt.nodes.new('ShaderNodeAttribute')
    a.name = a.attribute_name = 'Kiln variation'
    a.location = (-490,810)
    add = nt.nodes.new('ShaderNodeMath')
    add.operation = 'ADD'
    add.inputs[1].default_value = 1
    add.location = (-251,800)
    nt.links.new(a.outputs['Fac'],add.inputs[0])
    tint = nt.nodes.new('ShaderNodeVectorMath')
    tint.operation = 'SCALE'
    tint.location = (-144,541)
    base = bs.inputs['Base Color']
    if base.is_linked:
        nt.links.new(base.links[0].from_socket,tint.inputs[0])
    else:
        tint.inputs[0].default_value = base.default_value[:3]
    nt.links.new(add.outputs[0],tint.inputs['Scale'])
    nt.links.new(tint.outputs[0],bs.inputs['Base Color'])


def dressed_granite(name, color, *, grain=.0017, roughness=.8):
    """Unpolished granite. Stone tint is independent of the small-scale relief."""
    mat = material(name,color,roughness)
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    tint = nt.nodes.new('ShaderNodeRGB')
    tint.outputs[0].default_value = bs.inputs['Base Color'].default_value
    nt.links.new(tint.outputs[0],bs.inputs['Base Color'])
    space = nt.nodes.new('ShaderNodeNewGeometry')
    flecks = nt.nodes.new('ShaderNodeTexNoise')
    flecks.inputs['Scale'].default_value = 118
    flecks.inputs['Detail'].default_value = 3.0
    nt.links.new(space.outputs['Position'],flecks.inputs['Vector'])
    relief = nt.nodes.new('ShaderNodeBump')
    relief.inputs['Strength'].default_value = .61
    relief.inputs['Distance'].default_value = grain
    nt.links.new(flecks.outputs['Fac'],relief.inputs['Height'])
    nt.links.new(relief.outputs['Normal'],bs.inputs['Normal'])
    return mat


def limewash(ctx, name, color, *, repeat=3.1, wear=.78):
    """Matte limewash with restrained colour variation from the plaster itself."""
    mat = pbr(ctx,name,color,'painted_plaster_wall',repeat,.373,1.04,.53)
    nt = mat.node_tree
    base = nt.nodes.get('Principled BSDF').inputs['Base Color']
    tint = nt.nodes.new('ShaderNodeMixRGB')
    tint.name = 'Limewash and worn plaster'
    tint.inputs[0].default_value = wear
    tint.inputs[1].default_value = linear(color)
    nt.links.new(base.links[0].from_socket,tint.inputs[2])
    nt.links.new(tint.outputs[0],base)
    return mat


def reflectance_gain(mat, rgb):
    """Apply a constant linear reflectance gain to a measured material."""
    nt = mat.node_tree
    base = nt.nodes.get('Principled BSDF').inputs['Base Color']
    if not base.is_linked:
        base.default_value = (*(v*k for v,k in zip(base.default_value[:3],rgb)),1)
        return
    gain = nt.nodes.new('ShaderNodeVectorMath')
    gain.name = 'Uniform reflectance adjustment'
    gain.operation = 'MULTIPLY'
    gain.inputs[1].default_value = rgb
    nt.links.new(base.links[0].from_socket,gain.inputs[0])
    nt.links.new(gain.outputs[0],base)


def overcast_daylight(rig, sky, *, sky_strength, sun_energy, sun_angle, direction,
                      sky_color=(.895,.944,1), sun_color=(1,.91,.815),
                      cloud_low=(197,210,224), cloud_high=(255,255,255),
                      cloud_range=(.23,.806)):
    """Diffuse sky and broad sun under a finite cloud deck."""
    sc = bpy.context.scene
    sc.world = bpy.data.worlds.new('High overcast')
    sc.world.use_nodes = True
    background = sc.world.node_tree.nodes.get('Background')
    background.inputs['Color'].default_value = (*sky_color,1)
    background.inputs['Strength'].default_value = sky_strength
    sun = bpy.data.lights.new('Sun through stratus','SUN')
    sun.energy,sun.angle,sun.color = sun_energy,sun_angle,sun_color
    lamp = child(rig,'South-west sun',sun,(0,0,20))
    lamp.rotation_euler = Vector(direction).to_track_quat('-Z','Y').to_euler()
    mat = material('Stratus',(0,0,0),1,glow=1)
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = .009
    noise.inputs['Detail'].default_value = 5
    coord = nt.nodes.new('ShaderNodeTexCoord')
    nt.links.new(coord.outputs['Object'],noise.inputs['Vector'])
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    a,b = ramp.color_ramp.elements
    a.position,a.color = cloud_range[0],linear(cloud_low)
    b.position,b.color = cloud_range[1],linear(cloud_high)
    nt.links.new(noise.outputs[0],ramp.inputs[0])
    nt.links.new(ramp.outputs[0],bs.inputs['Emission Color'])
    # The world supplies diffuse skylight. The finite deck gives the sky its
    # visible cloud structure and leaves the physical world light path clear.
    deck = box(sky,'Cloud bank',(0,250,60.8),(1250,1300,6),mat,2)
    deck.visible_diffuse = deck.visible_shadow = False
    mat.cycles.emission_sampling = 'NONE'


def group(parent, name, at, rot=None):
    g = child(parent, name, None, at, rot)
    g.empty_display_size = .045
    return g


def panel(parent, name, outline, y, thickness, mat, bevel=.004):
    """Closed extrusion of an X,Z polygon about y, in either winding."""
    if sum(a*d-b*c for (a,b),(c,d) in zip(outline, outline[1:]+outline[:1])) < 0:
        outline = outline[::-1]
    v = [(x, y+dy, z) for dy in (thickness/2, -thickness/2) for x,z in outline]
    return mesh(parent, name, v, skin(len(outline), 2), mat, bevel=bevel, seg=2)


def _frame(g, name, m, w, h, y, depth, rail, z=0, x=0):
    for s in (-1, 1):
        box(g, name+' stile', (x+s*(w-rail)/2, y, z+h/2), (rail, depth, h), m, .004, seg=2)
        box(g, name+' rail', (x, y, z+h/2+s*(h-rail)/2), (w-2*rail, depth, rail), m, .004, seg=2)


def _ashlar_surround(g, mat, w, h, ledge):
    rail = ledge+.012
    for side in (-1,1):
        x = side*(w+2*ledge-rail)/2
        for j in range(3):
            segment = h/3
            box(g,'Dressed jamb block',(x,-.014,(j+.5)*segment),
                (rail,.046,segment-.004),mat,.004,seg=2)
        box(g,'Lintel' if side>0 else 'Sill course',(0,-.014,h/2+side*(h+ledge)/2),
            (w+2*ledge,.046,ledge-.003),mat,.004,seg=2)


def _curtains(g, mat, w, h, y, coverage):
    for side in (-1,1):
        outline = [(0,0), (1,0), (1,.18), (.68,.34), (.64,.52), (.81,.77), (1,1), (0,1)]
        for j in range(8):
            a,b = j/8,(j+1)/8
            # Splayed, alternating folds recede toward the tieback.
            fold = [(side*(w/2-.015-w*coverage*(a+x*(b-a))*edge),.035+(h-.071)*z)
                    for (x,z),edge in zip(outline,(1,1,1,.79,.73,.84,1,1))]
            if side < 0:
                fold.reverse()
            panel(g,'Curtain pleat',fold,y+.019*(j%2),.021,mat,.002)


def _interior_lining(g, m, w, h, start, end, *, back='interior'):
    deep = end-start
    box(g,'Rear wall',(0,end,h/2),(w+.025,.035,h+.025),m[back],.003)
    for side in (-1,1):
        box(g,'Interior return',(side*(w/2-.022),(start+end)/2,h/2),
            (.044,deep,h),m['interior'],.004)
    for z in (.013,h-.013):
        box(g,'Interior floor and ceiling',(0,(start+end)/2,z),
            (w,deep,.032),m['joinery'],.004)


def _interior_light(g, w, h, depth, watts):
    if watts:
        light(g,'Warm room light',(0,depth*.69,h-.066),(0,depth*.88,h*.46),
              watts,min(.42,w*.39),(1,.78,.57),.091)


def window(parent, m, at, w=1.18, h=1.65, *, panes=2, rows=2, shutters=False,
           flower_box=False, trim='stone', backing='shade', reveal=.105, simple=False,
           room_depth=0., curtain_coverage=.28, jointed=False, room_watts=0.):
    """Rebated casements, optional open louvred shutters and a geranium trough."""
    g = group(parent, 'Casement', at)
    ledge = min(.14, w*.135) if trim=='limestone' else min(.105,w*.094)
    if jointed:
        _ashlar_surround(g,m[trim],w,h,ledge)
    else:
        _frame(g, 'Dressed surround', m[trim], w+2*ledge, h+2*ledge,
               -.014, .046, ledge+.012, -ledge)
    _frame(g, 'Lining', m[trim], w, h, reveal/2, reveal+.01, .061 if room_depth else .04)
    box(g, 'Weathered sill', (0,-.056,-.029), (w+.15,.245,.058), m['threshold'], .009)
    box(g, 'Drip edge', (0,-.173,-.011), (w+.16,.026,.023), m['zinc'], .004)
    if room_depth:
        _interior_lining(g,m,w,h,reveal,room_depth,back='shade')
        _interior_light(g,w,h,room_depth,room_watts)
        if backing:
            cloth = m[{'linen':'linen','cherry':'damask','voile':'voile'}.get(backing,'curtain')]
            _curtains(g,cloth,w,h,reveal+.078,curtain_coverage)
            cyl(g,'Curtain rod',(0,reveal+.11,h-.041),.012,w-.085,m['brass'],ACROSS,n=10)
        box(g,'Inner window board',(0,(reveal+room_depth*.65)/2,.052),
            (w-.084,room_depth*.65-reveal,.048),m['joinery'],.005)
    elif backing:
        box(g, 'Curtain', (0,reveal+.092,h/2), (w,.022,h), m[backing], .003)
        if not simple:
            for s in (-1,1):
                for j in range(4):
                    box(g,'Curtain fold',(s*(w*.465-j*.029),reveal+.071,h/2),
                        (.039,.037,h-.027),m['linen' if backing!='cherry' else 'cherry'],.012,seg=2)
    if not simple:
        pane = m['clear_glazing' if room_depth else 'glazing']
        box(g, 'Window glass', (0,reveal+.016,h/2), (w-.046,.008,h-.05), pane, .002)
    per = (w-.052)/panes
    for j in range(panes):
        x = per*(j-(panes-1)/2)
        _frame(g, 'Casement', m['sash'], per-.004, h-.05, reveal-.014, .056,
               min(.047,.13*per), .025, x)
        for i in range(1,rows):
            box(g, 'Muntin', (x,reveal-.013,h*i/rows), (per-.06,.035,.027), m['sash'], .003)
        if not simple:
            box(g, 'Lower glazing bead', (x,reveal-.047,.082), (per-.056,.028,.019), m['sash'], .003)
            cyl(g, 'Latch', (x+per/2-.042,reveal-.052,h*.48), .009,.079,m['brass'], n=8)
    if shutters:
        for s in (-1,1):
            leaf = group(g, 'Shutter', (s*(w/2+.05),-.085,0), (0,0,-s*.13))
            _frame(leaf, 'Shutter', m['shutter'], w*.48,h,0,.05,.067,x=s*w*.24)
            for j in range(16):
                box(leaf, 'Louvre', (s*w*.24,0,.067+(h-.134)*(j+.5)/16),
                    (w*.48-.126,.024,(h-.134)/15), m['shutter'], .003, (.39,0,0), 2)
            for z in (.17,h-.17):
                box(leaf, 'Strap hinge', (s*w*.105,-.031,z), (w*.25,.018,.035),m['iron'],.003)
                cyl(leaf, 'Knuckle', (0,-.037,z), .016,.107,m['iron'],b=.002,n=10)
    if flower_box:
        flowerbox(g, m, (0,-.17,-.013), w)
    return g


def arched_door(parent, m, at, w=1.55, h=2.9, *, rise=None, trim=.15,
                pointed=.22, door=True, surround='stone', wall=None, depth=.32,
                room_depth=0., room_watts=0., door_frame='wood', voussoirs=0):
    """Shop arch with a glazed fanlight. Supply wall for the two spandrels."""
    g = group(parent, 'Arched entrance' if door else 'Arched display', at)
    r = w/2
    rise = rise or min(.64*w, .44*h)
    spring = h-rise
    def arc(extra, start=-pi/2, end=pi/2, count=32):
        # Interpolate from an ellipse to two meeting arcs at the apex.
        return [((r+extra)*sin(t), spring+(rise+extra)*cos(t)*(1-pointed*abs(sin(t))))
                for t in [start+i*(end-start)/count for i in range(count+1)]]
    inner = arc(0)
    if wall:
        for half in (inner[:17],inner[16:]):
            end = half[0] if half[0][0]<0 else half[-1]
            panel(g,'Spandrel',half+[(end[0],h)],depth/2,depth,m[wall],.001)
    if voussoirs:
        panel(g,'Arch bedding',arc(trim)+inner[::-1],.006,.046,m['threshold'],.002)
        for i in range(voussoirs):
            a = -pi/2+i*pi/voussoirs
            b = a+pi/voussoirs
            a += .0021 if i else 0
            b -= .0021 if i+1<voussoirs else 0
            stone = panel(g,'Dressed arch stone',
                          arc(trim,a,b,5)+arc(0,a,b,5)[::-1],-.021,.089,m[surround],.005)
            tint = .052*sin(7.63*i+2.31)
            _weather(stone,[tint]*len(stone.data.vertices))
    else:
        panel(g,'Carved arch',arc(trim)+inner[::-1],-.018,.092,m[surround],.007)
    panel(g,'Fanlight rebate',inner+arc(-.075)[::-1],.088,.184,m['wood'],.006)
    for s in (-1,1):
        box(g,'Dress stone',(s*(r+trim/2),-.018,spring/2),(trim,.092,spring),m[surround],.008)
        box(g,'Jamb',(s*(r-.038),.088,spring/2),(.076,.184,spring),m['wood'],.004)
        box(g,'Plinth',(s*(r+trim/2),-.034,.13),(trim+.035,.127,.26),m['threshold'],.008)
    outline = [(-r,0),(r,0)] + inner[::-1]
    if room_depth:
        _interior_lining(g,m,w,h,.151,room_depth,back='interior')
        _interior_light(g,w,h,room_depth,room_watts)
    else:
        panel(g,'Shop interior',outline,.31,.032,m['ink'],.002)
    panel(g,'Arch glazing',outline,.154,.008,m['clear_glazing' if room_depth else 'glazing'],.001)
    if not door:
        for j in range(3):
            box(g,'Transom glazing bar',(0,.115,spring+rise*(j+1)/4),
                (w*(.845-.108*j),.027,.026),m['wood'],.003)
    box(g,'Transom',(0,.098,spring),(w,.109,.087),m['wood'],.006)
    for i in (4,9,16,23,28):
        x,z = inner[i]
        tube(g,'Sunburst bar',[(0,.103,spring),(x,.103,z)],.015,m['wood'])
    sill = .075 if door else min(.48,h*.19)
    box(g,'Threshold',(0,.046,sill/2),(w,.265,sill),m['threshold'],.008)
    for s in (-1,1):
        x = s*w*.245
        _frame(g,'Oak leaf',m[door_frame],w*.49,spring-sill,.111,.061,.049,sill,x)
        if door:
            box(g,'Kick plate',(x,.067,sill+.24),(w*.49-.105,.065,.43),m[door_frame],.014)
            box(g,'Raised field',(x,.026,sill+.24),(w*.49-.17,.019,.35),m['oak'],.009)
            tube(g,'Pull',[(s*.102,.073,.89),
                 (s*.102,.014,.91),(s*.102,.014,1.17),(s*.102,.073,1.19)],.014,m['brass'])
            if room_depth:
                box(g,'Mid rail',(x,.086,sill+.56),(w*.49-.081,.072,.083),m[door_frame],.009)
                box(g,'Divider',(x,.116,(spring+sill+.59)/2),
                    (.031,.047,spring-sill-.59),m[door_frame],.005)
                for z in (.296,spring-.214):
                    cyl(g,'Knuckle hinge',(x+s*w*.222,.069,z),.018,.109,m['iron'],n=12)
                box(g,'Pull plate',(s*.102,.073,1.04),(.069,.023,.305),m['brass'],.008)
        else:
            box(g,'Display rail',(x,.097,(spring+sill)/2),(w*.45,.049,.034),m['wood'],.003)
    return g


def shop_front(parent, m, at, w=4.2, h=2.85, *, door=.72, door_width=1.04,
               fascia=.27, trim='stone', bays=2, frame='wood', room_depth=0., room_watts=0.):
    """Door centre is a fraction across the opening. Set door=None for glazing only."""
    g = group(parent,'Shop front',at)
    top = h-fascia
    box(g,'Fascia',(0,-.014,h-fascia/2),(w+.14,.17,fascia),m[trim],.009)
    box(g,'Cornice',(0,-.071,h+.009),(w+.21,.17,.046),m[frame],.007)
    if room_depth:
        _interior_lining(g,m,w,top,.142,room_depth,back='shade')
        _interior_light(g,w,top,room_depth,room_watts)
    else:
        box(g,'Interior lining',(0,.33,top/2),(w,.026,top),m['ink'],.002)
    if door is None:
        spans = [(-w/2,w/2,False)]
    else:
        dw = min(w,door_width)
        a = max(-w/2,min(w/2-dw,w*(door-.5)-dw/2))
        spans = [(-w/2,a,False),(a,a+dw,True),(a+dw,w/2,False)]
    for left,right,entry in spans:
        width = right-left
        if width < .003:
            continue
        n = 1 if entry else max(1,round(width*bays/w))
        d = width/n
        for i in range(n):
            x = left+(i+.5)*d
            if d < .28:
                box(g,'Pier',(x,.055,top/2),(d,.16,top),m[trim],.005)
                continue
            base = .062 if entry else .375
            box(g,'Stall riser',(x,.042,base/2),(d,.245,base),m['threshold'],.009)
            _frame(g,'Reveal',m[trim],d,top-base,.046,.179,.083,base,x)
            _frame(g,'Shop joinery',m[frame],d-.139,top-base-.119,.139,.074,.045,base+.058,x)
            pane = m['clear_glazing' if room_depth else 'glazing']
            box(g,'Plate glass',(x,.162,(top+base)/2),(d-.166,.008,top-base-.16),pane,.001)
            box(g,'Transom',(x,.126,top-.34),(d-.13,.061,.046),m[frame],.004)
            if entry:
                box(g,'Door foot',(x,.108,.27),(d-.181,.065,.35),m[frame],.01)
                u = x+d*.29
                tube(g,'Shop pull',[(u,.11,.88),(u,.046,.89),(u,.046,1.17),(u,.11,1.18)],.014,m['brass'])
                if room_depth:
                    box(g,'Meeting rail',(x,.096,.805),(d-.17,.078,.073),m['joinery'],.006)
                    box(g,'Door lower panel',(x,.134,.606),(d-.221,.069,.339),m[frame],.01)
                    _frame(g,'Raised panel moulding',m['joinery'],max(.044,d-.303),.275,
                           .079,.026,.461,x)
                    box(g,'Lock escutcheon',(u,.081,.934),(.068,.026,.216),m['brass'],.009)
                    for z in (.441,top-.461):
                        cyl(g,'Door hinge',(x-d*.394,.091,z),.014,.089,m['iron'],b=.002,n=10)
            else:
                for z in (.62,1.23):
                    box(g,'Display shelf',(x,.242,z),(d-.169,.138,.022),m['wood'],.003)
    return g


def shop_display(parent, m, at, width, *, depth=.46, levels=3, seed=32):
    """Stepped shop shelves with mixed bindings, jars and finished shelf fronts."""
    g = group(parent,'Shop display case',at)
    rng = random.Random(seed)
    for j in range(levels):
        y,z = depth*(.55+.117*j),j*.389
        box(g,'Oak shelf',(0,y,z),(width,depth*.74,.026),m['joinery'],.004)
        n = max(3,round(width/.119))
        advance = width/n
        for i in range(n):
            x = (i-(n-1)/2)*advance
            h = rng.uniform(.096,.287)
            key = rng.choice(('wine','brass','blue','linen','olive','sash','shutter'))
            if i%3 == j%3:
                r = advance*.35
                lathe(g,'Glazed jar',(x,y,z+.015),
                      [(0,.8*r),(.02,r),(.64*h,r),(.82*h,.51*r),(h,.58*r)],m[key],10)
                band = m['linen' if key!='linen' else 'wine']
                box(g,'Jar label',(x,y-r*.88,z+h*.41),(.91*r,.011,h*.29),band,.002)
            else:
                box(g,'Cloth binding',(x,y,z+h/2+.015),(advance*.78,.078,h),
                    m[key],.004,seg=2)
                box(g,'Gilt spine rule',(x,y-.04,z+h*.74),(advance*.63,.006,.009),m['gilt'],.001)
    return g


def awning(parent, m, at, w=3.2, reach=1.3, drop=.48, *, valance=.185,
           stripes=24, cloth='canvas', accent='stripe', scallop=.018,
           red_share=.34, taper=0., arms=2, pinstripe=False, articulated=False,
           cover=0.):
    """Wall roller, articulated folding arms and a stitched two-tone valance.

    stripes gives the number of broad bands, including the canvas. Set it
    to zero for a plain canopy. Taper shortens the hem at the right end.
    """
    g = group(parent,'Folding canopy',at)
    roller = m['awning_rail' if articulated else 'zinc']
    cyl(g,'Winding tube',(0,0,0),.046 if articulated else .066,w+.15,roller,ACROSS,.005)
    if cover:
        cassette = group(g,'Roller hood',(0,0,0),(0,0,pi/2))
        section = [(0,.059),(-cover*.81,.055),(-cover,.033),(-cover,.016),
                   (-cover+.011,.019),(-cover+.011,.030),(-cover*.8,.044),(0,.048),
                   (.014,.035),(.014,.013),(.024,.013),(.024,.040)]
        panel(cassette,'Folded roller hood',section,0,w+.088,m['japanned'],.002)
    if articulated:
        box(g,'Roller mounting rail',(0,.022,-.033),(w+.042,.074,.045),roller,.008)
        nose = group(g,'Front rail',(0,-reach-.037,-drop+.017),(0,0,pi/2))
        section = [(-.022,-.009),(-.026,.007),(-.023,.018),(-.016,.023),(.019,.023),
                   (.026,.016),(.026,.005),(.017,.005),(.017,-.005),(.026,-.005),
                   (.026,-.014),(.018,-.021),(-.013,-.021)]
        panel(nose,'Extruded aluminium section',section,0,w+.078,m['awning_rail'],.002)
        cyl(g,'Canvas spline',(0,-reach-.061,-drop+.036),.007,w+.072,m[cloth],ACROSS,n=10)
        cyl(g,'Valance retaining bead',(0,-reach-.015,-drop+.017),.004,w+.075,m['awning_rail'],
            ACROSS,n=8)
    else:
        cyl(g,'Nose bar',(0,-reach-.042,-drop+.024),.033,w+.107,m[cloth],ACROSS,.003)
    slope = atan2(drop,reach)
    run = hypot(drop,reach)
    for s in (-1,1):
        cyl(g,'Roller cap',(s*(w/2+.025),0,0),.087,.073,m[cloth],ACROSS,.006)
        ball(g,'Nose plug',(s*(w/2+.056),-reach-.042,-drop+.024),(.064,.077,.077),
             m[cloth],n=12,rings=6)
    for j in range(arms):
        x = (w-.22)*(j/(arms-1)-.5) if arms>1 else 0
        elbow = x+(-1 if x>=0 else 1)*min(w*.115,.39)
        box(g,'Cast wall shoe',(x,-.014,-.091),(.093,.132,.277),
            roller if articulated else m['iron'],.01)
        a = (x,-.055,-.12)
        b = (elbow,-reach*.49,-drop*.49-.098)
        c = (x,-reach-.019,-drop+.004)
        for p,q in ((a,b),(b,c)):
            tube(g,'Enamel folding arm',[p,q],.019 if articulated else .025,roller,8)
            tube(g,'Return spring',[(p[0],p[1],p[2]+.029),(q[0],q[1],q[2]+.029)],
                 .009,m[cloth],6)
        for pt in (a,b,c):
            cyl(g,'Hinge',pt,.036,.071,m[cloth],b=.004,n=12)
            cyl(g,'Hinge pin',pt,.013,.082,m['iron'],n=8)
        if articulated:
            for z in (-.191,-.046):
                cyl(g,'Wall shoe bolt',(x,-.078,z),.012,.019,m['iron'],FRONT,n=8)
            box(g,'Arm to rail bracket',(x,-reach-.022,-drop+.006),(.087,.062,.043),roller,.006)
            for side in (-1,1):
                cyl(g,'Arm bracket screw',(x+side*.029,-reach-.029,-drop-.018),
                    .007,.013,m['iron'],b=.001,n=8)
    repeats = max(1,round(stripes/2)) if stripes else max(1,round(w/.34))
    d = w/repeats
    # Each repeat is cut from the same pattern all the way round the front bar.
    bands = [(1,cloth)]
    if stripes:
        bands = [(red_share,accent),(1-red_share,cloth)]
        if pinstripe:
            bands = [(red_share*.78,accent),(.107,cloth),(red_share*.22,accent),(.893-red_share,cloth)]
    for i in range(repeats):
        x0 = -w/2+i*d
        for fraction,key in bands:
            x1 = x0+fraction*d
            box(g,'Stitched canvas',((x0+x1)/2,-reach/2-.013,-drop/2+.045),
                (x1-x0,run+.07,.014),m[key],.0015,(slope,0,0),2)
            points = [(x0,-drop+.036),(x1,-drop+.036)]
            for j in range(5):
                x = x1-(x1-x0)*j/4
                hem = valance*(1-taper*(x/w+.5))
                points.append((x,-drop-hem+scallop*(.5+.5*cos(tau*(x+w/2)/d))))
            panel(g,'Bound valance',points,-reach-.011,.012,m[key],.001)
            x0 = x1
    return g


def _course(g, m, length, n, pitch, stagger, finish, seed, mix, lap, nose, firing):
    """A reusable row of beaver-tail tiles with cut verge pieces.

    Three rings put a chamfer on the exposed edge. The foot stands proud of
    the head so that the next row rests on, and covers, its neighbour.
    """
    rng = random.Random(seed)
    verts, faces = [], []
    values = []
    step = length/n
    slots = []
    joints = [0] + [(j+.5)*step for j in range(n)] + [length] if stagger else [j*step for j in range(n+1)]
    for a,b in zip(joints,joints[1:]):
        r = (b-a-.004)/2
        lip = min(.93*r,rng.uniform(.057,.076))
        crown = [(r*cos(t),lip*(1+sin(t))) for t in [pi+j*pi/8 for j in range(9)]]
        shape = crown+[(r,pitch*lap),(-r,pitch*lap)]
        start = len(verts)
        jitter = rng.uniform(-.002,.002)
        pigment = rng.uniform(-firing,firing)
        # A tile keeps its fired colour all the way around the bullnose.
        slots.extend([rng.randrange(1+len(mix))]*(len(shape)*2+2))
        for level,inset in [(0,0),(nose-.005,0),(nose,.004)]:
            for u,v in shape:
                values.append(pigment)
                z = level+.033-.023*v/pitch+jitter
                verts.append(((a+b)/2+u*(1-inset/r),v+inset*(1-v/pitch),z))
        faces.extend(tuple(start+k for k in f) for f in skin(len(shape),3))
    ob = mesh(g,'Bullnose clay course',verts,faces,m[finish])
    for key in mix:
        ob.data.materials.append(m[key])
    ob.data.polygons.foreach_set('material_index',slots)
    _weather(ob,values,[m[key] for key in mix])
    return ob


def tiled_roof(parent, m, at, w=6.2, depth=7., rise=3.8, *, over=.22, verge=.23,
               tile=.205, gauge=.192, finish='clay', simple=False, reverse_parent=None,
               mix=(), variants=10, lap=1.39, nose=.023, firing=.265):
    """Both slopes, centred on the front gable at eaves height, ridge along +Y.

    The optional reverse_parent has the same frame as parent and lets the
    unseen (-X) slope live in a separate provenance collection.
    """
    g = group(parent,'Pitched roof',at)
    angle = atan2(rise,w/2)
    length = depth+2*verge
    run = (w/2+over)/cos(angle)
    tip = -over*rise*2/w
    count = max(2,round(run/gauge))
    pitch = run/count
    n = max(2,round(length/tile))
    courses = {}
    for s in (1,-1):
        support = group(reverse_parent,'Reverse pitch',at) if s<0 and reverse_parent else g
        slope = group(support,'Roof slope',(s*(w/2+over), -verge if s>0 else depth+verge,tip),
                      (angle,0,s*pi/2))
        box(slope,'Roof deck',(length/2,run/2,-.057),(length,run,.118),
            m[finish if simple else 'wood'],.008)
        if not simple:
            # The verge conceals the ends of the counter-battens. Tile noses
            # project over the lower course, with battens behind their heads.
            for j in range(count):
                box(slope,'Tile batten',(length/2,(j+.88)*pitch,.009),
                    (length-.071,.041,.017),m['wood'])
            for j in range(count):
                variant = j%max(2,2*(variants//2))
                if variant in courses:
                    ob = child(slope,'Linked clay course',courses[variant])
                else:
                    ob = _course(slope,m,length,n,pitch,j%2,finish,variant+172,mix,lap,nose,firing)
                    courses[variant] = ob.data
                ob.location.y = j*pitch
        for x in (0,length):
            box(slope,'Bargeboard',(x,run/2,-.05),(.079,run+.045,.171),m['wood'],.009)
            box(slope,'Verge flashing',(x,run/2,.04),(.093,run+.044,.022),m['zinc'],.004)
        box(slope,'Eaves board',(length/2,.008,-.079),(length,.082,.177),m['wood'],.006)
        # A rolled, open gutter made from a closed U-shaped metal section.
        path = []
        for r,indices in ((.086,range(13)),(.077,range(12,-1,-1))):
            path.extend((r*cos(pi+j*pi/12),r*sin(pi+j*pi/12)) for j in indices)
        gutter = group(support,'Rainwater gutter',(s*(w/2+over+.065),depth/2,tip-.074))
        panel(gutter,'Zinc trough',path,0,length,m['zinc'],.001)
        for dx in (-.086,.086):
            cyl(gutter,'Rolled edge',(dx,0,0),.008,length,m['zinc'],FRONT,n=8)
        if not simple:
            for i in range(max(1,round(length/.85))):
                y = -length/2+(i+.5)*length/max(1,round(length/.85))
                tube(gutter,'Gutter strap',[(.091*cos(t),y,.091*sin(t))
                      for t in [pi+pi*j/10 for j in range(11)]],.008,m['iron'],6)
    cyl(g,'Ridge',(0,depth/2,rise+.025),.104,length+.09,m[finish],FRONT,.008,16)
    if not simple:
        for j in range(1,round(length/.38)):
            cyl(g,'Ridge lap',(0,-verge+j*.38,rise+.025),.114,.044,m[finish],FRONT,.005,16)
    return g


def dormer(parent, m, at, w=1.6, h=1.55, depth=1.65, rise=.83, *, finish='clay', wall='plaster'):
    """Front sill line at the roof intersection, with raking cheek walls."""
    g = group(parent,'Gable dormer',at)
    for s in (-1,1):
        cheek = group(g,'Dormer cheek',(s*(w/2-.063),0,0),(0,0,pi/2))
        panel(cheek,'Cheek boarding',[(0,0),(depth,h),(0,h)],0,.126,m[wall])
        box(g,'Corner board',(s*(w/2-.09),.058,h/2),(.18,.15,h),m[wall],.006)
    panel(g,'Pediment',[(-w/2,h-.12),(w/2,h-.12),(w/2,h),(0,h+rise),(-w/2,h)],
          .068,.136,m[wall])
    box(g,'Apron',(0,.06,.08),(w,.12,.16),m[wall],.007)
    window(g,m,(0,0,.16),w-.36,h-.28)
    tiled_roof(g,m,(0,0,h),w,depth,rise,over=.11,verge=.115,finish=finish)
    return g


def chimney(parent, m, at, w=.76, d=.64, h=1.7, *, pots=2, finish='plaster'):
    """Mount at the roof penetration, including the flashing apron."""
    g = group(parent,'Chimney',at)
    box(g,'Stack',(0,0,h/2),(w,d,h),m[finish],.018)
    for z,extra,thick,key in [(.075,.082,.17,'zinc'),(h-.16,.065,.08,'stone'),
                              (h-.039,.134,.109,'threshold'),(h+.037,.095,.044,'stone')]:
        box(g,'Corbel',(0,0,z),(w+extra,d+extra,thick),m[key],.01)
    r = min(w/pots,d)*.33
    for i in range(pots):
        x = (i-(pots-1)/2)*w/pots
        lathe(g,'Chimney pot',(x,0,h),[(.056,1.1*r),(.1,1.1*r),(.134,r),(.34,.87*r),
              (.356,r),(.401,r),(.403,.72*r),(.315,.72*r)],m['clay'],16,b=.004)
        cyl(g,'Flue',(x,0,h+.32),.715*r,.016,m['ink'],n=16)
    return g


def cobblestone(parent, m, at, w=6, depth=9, *, stone=(.215,.14), gap=.009,
                bevel=.008, finish='sett', seed=41, bond=True, skew=0., wander=0.,
                variation=.31, joint_depth=.007, camber=0., irregularity=.126):
    """Paving centred at finished level. Linked panels of staggered, eased stones.

    Individual blocks have irregular clipped corners, a rolled shoulder and
    a slightly tilted crown. A continuous recessed mortar bed seals the joints.
    """
    g = group(parent,'Paving',at)
    nx,ny = max(1,round(w/stone[0])),max(1,round(depth/stone[1]))
    dx,dy = w/nx,depth/ny
    box(g,'Bedding mortar',(0,0,-.07-joint_depth),(w,depth,.14),m['sand'],.003)
    rng = random.Random(seed)
    batch = 14
    library = {}
    for j in range(0,ny,batch):
        rows = min(batch,ny-j)
        key = (j//batch%4,rows)
        loc = (-w/2,-depth/2+j*dy,0)
        if key in library:
            child(g,'Linked setts',library[key],loc)
            continue
        verts,faces = [],[]
        values = []
        for row in range(rows):
            offset = rng.uniform(.34,.66) if bond and row%2 else 0
            ends = [0]+[(i+offset+rng.uniform(-irregularity,irregularity))*dx
                      for i in range(0 if offset else 1,nx)]+[w]
            for a,b in zip(ends,ends[1:]):
                x,y = (a+b)/2, (row+.5)*dy
                u,v = (b-a-gap)/2,(dy-gap)/2
                c = [min(u,v)*rng.uniform(.13,.35) for _ in range(4)]
                path = [(-u+c[0],-v),(u-c[1],-v),(u,-v+c[1]),(u,v-c[2]),
                        (u-c[2],v),(-u+c[3],v),(-u,v-c[3]),(-u,-v+c[0])]
                start = len(verts)
                high = rng.uniform(-.003,.002)
                lean = rng.uniform(-.003,.003)
                tone = rng.uniform(-variation,variation)
                # One colour per sett. The cut shoulder and recessed joints
                # catch and occlude the sky independently of the stone tint.
                radius = min(bevel,.42*u,.42*v)
                edges = [(-.067,0),(-radius,0),(-.29*radius,.29*radius),(0,radius)]
                if camber:
                    edges.append((camber,radius+.28*min(u,v)))
                for level,shrink in edges:
                    for px,py in path:
                        values.append(tone)
                        z = level+high+lean*px/u
                        xx = x+px*(1-shrink/u)
                        yy = y+py*(1-shrink/v)
                        # Shared continuous displacement across stone boundaries.
                        bow = wander*sin(2.7*xx+1.1*sin(yy*tau/(batch*dy)))
                        verts.append((xx,yy+skew*(xx-w/2)+bow,z))
                faces.extend(tuple(start+k for k in f) for f in skin(8,len(edges)))
        ob = mesh(g,'Hand dressed setts',verts,faces,m[finish],loc)
        _weather(ob,values)
        library[key] = ob.data
    return g


def street_lamp(parent, m, at, reach=.82, size=.72, *, lit=False, scroll=True, sides=4,
                plate_depth=.035):
    """Wrought bracket, tapered opal lantern and folded sheet metal cap."""
    g = group(parent,'Wall lantern',at)
    metal = m['iron']
    box(g,'Wall plate',(0,plate_depth/2-.0325,-.042),(.082,plate_depth,.205),metal,.012)
    tube(g,'Arm',[(0,0,0),(0,-reach,0),(0,-reach,.09*size)],.018,metal)
    if scroll:
        tube(g,'Scroll stay',[(0,-.02,-.077),(0,-.021,-.594*size),
             (0,-.065,-.743*size),(0,-reach*.21,-.743*size),(0,-reach*.30,-.622*size),
             (0,-reach*.32,-.32*size),(0,-reach*.45,-.32*size),(0,-reach*.47,-.12*size),
             (0,-reach*.57,-.047*size),(0,-reach*.74,0)],.012,metal)
    lamp = group(g,'Lantern',(0,-reach,0),(0,0,pi/sides))
    lamp.scale = (size,)*3
    for name, profile, mat in [
        ('Base', [(-.092,.021),(-.044,.053),(.041,.061),(.124,.21),(.153,.212)],metal),
        ('Opal panes',[(.14,.18),(.607,.328)],m['lit' if lit else 'opal']),
        ('Canopy',[(.592,.368),(.622,.394),(.662,.315),(.762,.093),(.784,.082)],metal),
    ]:
        ob = lathe(lamp,name,(0,0,0),profile,mat,sides,b=.005)
        for f in ob.data.polygons:
            f.use_smooth = False
    for j in range(sides):
        a = j*tau/sides
        tube(lamp,'Corner iron',[(r*cos(a),r*sin(a),z) for z,r in [
             (.029,.079),(.12,.19),(.612,.343)]],.018,metal)
    lathe(lamp,'Finial',(0,0,0),[(.76,.061),(.802,.034),(.83,.061),(.867,.049),(.921,.009)],metal,12)
    return g


def _spray(g, m, at, radii, count, rng, *, roughness=.105, lobes=0., leaf_size=1.):
    """Clipped branch clusters with shorter inner leaves and stray new growth."""
    rx,ry,rz = radii
    centre = Vector(at)
    ball(g,'Inner branches',at,(1.51*rx,1.51*ry,1.51*rz),m['deep'],n=12,rings=8)
    # Each twig carries a fan of folded, individually closed leaves. Batch
    # them by pigment so the number of scene objects stays small.
    clusters = max(1,count//26)
    batches = {key:([],[]) for key in ('deep','leaf','shoot','box')}
    for k in range(clusters):
        a = k*2.399963+rng.uniform(-.08,.08)
        v = (2*k+1)/clusters-1
        u = sqrt(1-v*v)
        axis = Vector((u*cos(a),u*sin(a),v))
        radial = Vector((rx*axis.x,ry*axis.y,rz*axis.z))
        bulge = .53*sin(5*a+2*v)+.29*cos(8*v-3*a)+.18*sin(8*a+4*v)
        radial *= 1+lobes*bulge
        tip = centre+radial*(.975+rng.uniform(-roughness,roughness))
        across = Vector((-sin(a),cos(a),0))
        up = axis.cross(across)
        for j in range(26):
            t = j*2.4+rng.uniform(-.37,.37)
            fan = across*cos(t)+up*sin(t)
            length = leaf_size*min(rx,rz)*rng.uniform(.076,.155)
            p = tip-radial*rng.uniform(.012,.162)+fan*rng.uniform(.004,.047)
            e = (axis*.53+fan*rng.uniform(.3,1)+Vector((0,0,rng.uniform(-.24,.91)))).normalized()
            side = e.cross(axis+up*.18).normalized()*(length*.34)
            normal = e.cross(side).normalized()*length*.11
            e *= length
            key = rng.choices(('deep','leaf','shoot','box'),(.27,.41,.075,.245))[0]
            verts,faces = batches[key]
            start = len(verts)
            verts.extend(tuple(q) for q in (p-e*.49,p-side,p+e*.51,p+side,p+normal,p-normal*.39))
            for i in range(4):
                a1,b1 = start+i,start+(i+1)%4
                faces.extend([(a1,b1,start+4),(b1,a1,start+5)])
    for key,(verts,faces) in batches.items():
        if verts:
            mesh(g,'Boxwood • '+key,verts,faces,m[key])


def underplanting(parent, m, at, width, depth, *, seed=31, sprays=11):
    """Pale flowers and variegated leaves trailing over the tub lip."""
    g = group(parent,'Alyssum and ivy',at)
    rng = random.Random(seed)
    for i in range(sprays):
        a = i*tau/sprays+.21
        x,y = cos(a)*width*.397,sin(a)*depth*.397
        # Follow the square lip.
        x,y = x/max(abs(cos(a)),abs(sin(a))),y/max(abs(cos(a)),abs(sin(a)))
        end = Vector((x+.055*cos(a),y+.055*sin(a),rng.uniform(.023,.083)))
        tube(g,'Trailing stem',[(x,y,-.049),(x,y,.017),end],.003,m['leaf'],5)
        for j in range(5):
            t = tau*j/5
            pt = end+Vector((.031*cos(t),.031*sin(t),.009*cos(2*t)))
            ball(g,'Ivy leaf',pt,(.066,.028,.009),m['shoot' if j%3 else 'box'],
                 (.25,rng.uniform(-.84,.45),t),n=6,rings=4)
            if (i%3!=0 or y<0) and j%2:
                for k in range(4):
                    b = tau*k/4+t
                    ball(g,'Cream floret',pt+Vector((.013*cos(b),.013*sin(b),.022)),
                         (.031,.022,.015),m['petal'],(.23,.45,b),n=5,rings=3)
    return g


def flowerbox(parent, m, at, w=1.05, *, blooms=16, seed=73, reach=.17):
    """Trough centre at the sill. Use separately for independently tagged flowers."""
    g = group(parent,'Geranium box',at)
    box(g,'Trough',(0,0,.073),(w,.223,.146),m['wood'],.012)
    box(g,'Lip',(0,0,.146),(w+.024,.246,.037),m['iron'],.006)
    for s in (-1,1):
        x = w*.346*s
        tube(g,'Trough bracket',[(x,reach,-.109),(x,reach,-.012),(x,-.119,-.012),
             (x,-.119,.139)],.013,m['iron'],6)
    rng = random.Random(seed)
    for i in range(blooms):
        x = w*((i+.5)/blooms-.5)
        y,z = rng.uniform(-.107,.09),rng.uniform(.21,.345)
        ball(g,'Geranium leaves',(x,y,.174),(.166,.169,.149),m['leaf'],n=7,rings=4)
        tube(g,'Stem',[(x,0,.145),(x,y,z)],.005,m['deep'],5)
        for j in range(3):
            a = j*tau/3
            ball(g,'Geranium floret',(x+.032*cos(a),y+.032*sin(a),z+.02*cos(a)),
                 (.079,.082,.073),m['red' if i%4 else 'wine'],n=6,rings=4)
    return g


def planter(parent, m, at, w=.63, d=.63, h=.44, *, crown=.67, growth=.57,
            boards=3, seed=18, finish='olive', leaves=9200, flowers=False,
            offset=(0,0), blossom=True, roughness=.105, lobes=0., leaf_size=1.,
            board_variation=0.):
    """Slatted timber tub. Crown is the diameter, growth above the rim."""
    g = group(parent,'Boxwood tub',at)
    timber = m[finish]
    saw = random.Random(seed+101)
    for s in (-1,1):
        for t in (-1,1):
            x,y = s*(w/2-.035),t*(d/2-.035)
            box(g,'Corner post',(x,y,h/2),(.081,.081,h),timber,.006)
            box(g,'Post cap',(x,y,h-.004),(.082,.082,.023),timber,.006)
            for z in (.069,h-.052):
                cyl(g,'Peg',(x+s*.041,y,z),.006,.006,m['iron'],ACROSS,n=8)
                cyl(g,'Carriage bolt',(x,y+t*.039,z),.006,.006,m['brass'],FRONT,n=8)
        step = (h-.051)/boards
        for j in range(boards):
            z = .039+(j+.5)*step
            side = box(g,'Tongue and groove',(0,s*(d/2-.026),z),
                       (w-.12,.032,step-.005),timber,.005)
            end = box(g,'End board',(s*(w/2-.026),0,z),(.032,d-.12,step-.005),timber,.005)
            if board_variation:
                for plank in (side,end):
                    tint = saw.uniform(-board_variation,board_variation)
                    _weather(plank,[tint]*len(plank.data.vertices))
    box(g,'Liner',(0,0,h/2),(w-.079,d-.079,h-.083),m['soil'],.004)
    cyl(g,'Trunk',(0,0,h+.037),.035,.232,m['wood'],n=10)
    rng = random.Random(seed)
    _spray(g,m,(*offset,h+growth*.45),(crown/2,crown/2,growth*.49),leaves,rng,
           roughness=roughness,lobes=lobes,leaf_size=leaf_size)
    if blossom:
        underplanting(g,m,(0,0,h),w,d,seed=seed+7)
    for j in range(28):
        x,y = rng.uniform(-.43,.43)*w, rng.choice((-1,1))*d*.41
        a = rng.uniform(-.6,.6)
        ball(g,'Trailing ivy',(x,y,h+rng.uniform(-.012,.049)),(.067,.106,.018),
             m['shoot' if j%3 else 'leaf'],(a,.32,a),n=6,rings=4)
        if flowers and j%2:
            ball(g,'Begonia',(x,y,h+.092),(.093,.087,.078),m['red'],n=7,rings=4)
    return g


# The engraver's alphabet uses a 3 by 5 point grid. Separate pen strokes
# keep the inside of the letters open without a raster decal or a font file.
_TYPE = {
    'A':'0D2 68','B':'0CDEB876 89A4210','C':'EDC963012',
    'D':'0CDB9410','E':'EC02 68','F':'EC0 68','G':'EDC96301258 87',
    'H':'0C 2E 68','I':'CE D1 02','J':'CE E52103','K':'C0 6E 62',
    'L':'C02','M':'0C7E2','N':'0C2E','O':'0125BEDC930','P':'0CDEB876',
    'Q':'0125BEDC930 42','R':'0CDEB876 72','S':'EDC96785210',
    'T':'CE D1','U':'C30125E','V':'C1E','W':'C042E','X':'C2 E0',
    'Y':'C7E 71','Z':'CE02','1':'9D1 02','2':'CDEB602','3':'CE7820',
    '4':'C68 E2','5':'EC68520','6':'EC60286','7':'CE0','8':'012EDC0 68',
    '9':'2EC68','0':'0125BEDC930',
}


# Signwriter's lower case. Coordinates are fractions of the cap height
# and advance, including the descender of the single-storey g.
_SCRIPT = {
    'a': [[(.2,.57),(.35,.69),(.68,.69),(.81,.55),(.81,0)],
          [(.8,.46),(.34,.44),(.17,.31),(.17,.14),(.32,0),(.63,0),(.8,.12)]],
    'e': [[(.19,.34),(.82,.34),(.82,.51),(.67,.69),(.34,.69),(.18,.51),
           (.18,.18),(.34,0),(.66,0),(.81,.11)]],
    'g': [[(.82,.68),(.82,-.12),(.67,-.26),(.3,-.26),(.19,-.16)],
          [(.82,.54),(.66,.69),(.34,.69),(.18,.53),(.18,.17),(.34,.02),(.65,.02),(.82,.16)]],
    'i': [[(.5,0),(.5,.69)]],
    'l': [[(.4,1),(.4,.07),(.53,0),(.68,0)]],
    'm': [[(.1,0),(.1,.69)],[(.1,.56),(.23,.69),(.39,.69),(.5,.56),(.5,0)],
          [(.5,.56),(.63,.69),(.79,.69),(.9,.56),(.9,0)]],
    'n': [[(.18,0),(.18,.69)],[(.18,.53),(.39,.69),(.65,.69),(.81,.55),(.81,0)]],
    'o': [[(.18,.51),(.35,.69),(.66,.69),(.82,.51),(.82,.18),(.66,0),(.35,0),(.18,.18),(.18,.51)]],
    'r': [[(.22,0),(.22,.69)],[(.22,.45),(.48,.69),(.78,.69)]],
    's': [[(.81,.59),(.67,.69),(.33,.69),(.19,.59),(.19,.44),(.78,.25),
           (.8,.1),(.67,0),(.33,0),(.18,.1)]],
    'u': [[(.18,.69),(.18,.14),(.34,0),(.61,0),(.82,.16)],[(.82,.69),(.82,0)]],
}


def lettering(parent, m, label, w, h, *, color='gilt', y=-.045):
    """Raised enamel lettering centred on the board."""
    width = w/max(1,len(label))
    height = min(h,width*1.93)
    for i,c in enumerate(label):
        if c=='i':
            ball(parent,'Dot',((i-(len(label)-1)/2)*width,y,height*.47),
                 (height*.115,)*3,m[color],n=8,rings=5)
        strokes = _SCRIPT.get(c)
        if strokes is None:
            strokes = []
            for run in _TYPE.get(c.upper(),'').split():
                grid = (int(code,16) for code in run)
                strokes.append([(.5+(j%3-1)*.347,j//3/4) for j in grid])
        for stroke in strokes:
            path = [((i-len(label)/2+x)*width,y,(z-.5)*height) for x,z in stroke]
            loop = path[0]==path[-1]
            tube(parent,'Enamel • '+c,path[:-1] if loop else path,min(width*.096,height*.052),m[color],6,loop)


def cast_lettering(parent, m, label, w, h, *, color='gilt', y=-.061, z=0., italic=0.):
    """Convert the built-in typeface to centred, solid lettering for a plaque."""
    font = bpy.data.curves.new('Sign lettering layout','FONT')
    font.body = label
    font.shear = italic
    font.resolution_u = 7
    font.extrude = .008
    layout = child(parent,'Sign lettering layout',font)
    deps = bpy.context.evaluated_depsgraph_get()
    letters = bpy.data.meshes.new_from_object(layout.evaluated_get(deps))
    bpy.data.objects.remove(layout,do_unlink=True)
    bpy.data.curves.remove(font)
    weld = bmesh.new()
    weld.from_mesh(letters)
    bmesh.ops.remove_doubles(weld,verts=list(weld.verts),dist=.00001)
    bmesh.ops.recalc_face_normals(weld,faces=list(weld.faces))
    weld.to_mesh(letters)
    weld.free()
    coords = [v.co.copy() for v in letters.vertices]
    xmin,xmax = min(v.x for v in coords),max(v.x for v in coords)
    ymin,ymax = min(v.y for v in coords),max(v.y for v in coords)
    sx = min(w/(xmax-xmin),1.38*h/(ymax-ymin))
    sy = min(h/(ymax-ymin),1.57*sx)
    for vertex in letters.vertices:
        x0,y0,z0 = vertex.co
        vertex.co = ((x0-(xmin+xmax)/2)*sx,(y0-(ymin+ymax)/2)*sy,z0*.32)
    letters.materials.append(m[color])
    return child(parent,'Cast enamel lettering',letters,(0,y,z),FRONT)


def sign(parent, m, at, w=1.2, h=.5, *, label='MARKT', face='wine', trim='iron',
         letters='gilt', hanging=False, ornate=False, reach=1.05, lamp=False,
         cast=False, caption='', standoff=0.):
    """Centre fixing for a wall board, wall end of the top arm for a blade sign."""
    g = group(parent,'Trade sign',at)
    board = g
    if hanging:
        box(g,'Back strap',(0,0,-.18),(.047,.057,.58),m[trim],.007)
        tube(g,'Outrigger',[(0,0,0),(0,-reach-.095,0)],.017,m[trim])
        tube(g,'Brace',[(0,-.018,-.416),(0,-reach*.66,0)],.012,m[trim])
        for j in range(3):
            ring(g,'Scroll',(0,-reach*(.137+j*.142),-.116+.025*j),.084-.014*j,.009,m[trim],0,18,6)
        ball(g,'Spear finial',(0,-reach-.11,0),(.08,.14,.08),m[trim])
        for s in (-1,1):
            cyl(g,'Suspender',(0,-reach+w*(.5+s*.32),-.082),.012,.164,m[trim],n=8)
        if lamp:
            cyl(g,'Lamp stem',(0,-reach*.82,.057),.019,.12,m[trim],n=8)
            cyl(g,'Sign light',(0,-reach*.82,.103),.047,.144,m[trim],ACROSS,.008,12)
            for j in range(2):
                ring(g,'Wrought curl',(0,-reach*.141,-.217-j*.156),.085,.012,m[trim],0,20,6)
        board = group(g,'Suspended panel',(0,-reach+w/2,-.15-h/2),(0,0,pi/2))
    elif standoff:
        for s in (-1,1):
            box(board,'Wall spacer',(s*w*.37,standoff/2,.0),(.07,standoff+.023,h*.38),
                m[trim],.004)
    box(board,'Signboard',(0,-.02,0),(w,.064,h),m[face],.018)
    for s in (-1,1):
        box(board,'Frame',(s*(w/2-.017),-.045,0),(.037,.039,h),m[trim],.007)
        box(board,'Frame',(0,-.045,s*(h/2-.017)),(w,.039,.037),m[trim],.007)
        if ornate:
            path = [(w*(j/24-.5),-.069,s*(h/2+.026+.024*sin(j*tau/6)**2))
                    for j in range(25)]
            tube(board,'Scalloped cast bead',path,.016,m[trim],8)
            for j in range(9):
                x = w*(j-4)/8
                ring(board,'Cast volute',(x,-.064,s*h/2),min(.044,w/20),.011,m[trim],1,14,6)
            for t in (-1,1):
                ball(board,'Rosette',(t*w/2,-.055,s*h/2),(.094,.065,.095),m[trim],n=8,rings=5)
        if ornate:
            for j in range(4):
                z = h*(j-1.5)/4
                ring(board,'Cast return',(s*w/2,-.064,z),min(.045,h/10),.012,m[trim],1,14,6)
            for t in (-1,1):
                for j in range(6):
                    a = tau*j/6
                    ball(board,'Cast petal',(t*w/2+.043*cos(a),-.074,s*h/2+.04*sin(a)),
                         (.064,.036,.031),m[trim],(0,-a,0),n=7,rings=4)
                ball(board,'Brass boss',(t*w/2,-.088,s*h/2),(.034,.016,.034),m['brass'])
    if label:
        if cast:
            cast_lettering(board,m,label,w*.871,h*(.46 if caption else .59),
                           color=letters,z=-.078*h if caption else 0.,italic=.245 if ornate else 0.)
        else:
            lettering(board,m,label,w*.84,h*.56,color=letters,y=-.054)
    if caption:
        cast_lettering(board,m,caption,w*.733,h*.162,color=letters,z=.292*h,italic=.12)
    if hanging:
        reverse = group(board,'Reverse face',(0,-.04,0),(0,0,pi))
        if cast and label:
            cast_lettering(reverse,m,label,w*.871,h*.59,color=letters)
        elif label:
            lettering(reverse,m,label,w*.84,h*.56,color=letters,y=-.054)
    return g


def kerb(parent, m, at, length, *, width=.234, height=.069, block=.741,
         finish='paver', joint=.005):
    """Run along +Y, starting at the centreline of the first end face."""
    g = group(parent,'Kerb',at)
    n = max(1,round(length/block))
    for i in range(n):
        box(g,'Dressed kerb',(0,(i+.5)*length/n,0),(width,length/n-joint,height),
            m[finish],.008,seg=2)
    return g


def wall_with_openings(parent, finish, profile, openings, depth=.32):
    """Build piers and lintels up to an ordered eaves profile."""
    left,right = profile[0][0],profile[-1][0]
    edges = sorted({x for x,z in profile} | {x+s*b/2 for x,z,b,h in openings for s in (-1,1)
                                           if left < x+s*b/2 < right})
    slopes = list(zip(profile,profile[1:]))

    def height(x):
        (a,za),(b,zb) = next((start,end) for start,end in slopes if x<=end[0])
        return za+(zb-za)*(x-a)/(b-a)

    for a,b in zip(edges,edges[1:]):
        if b-a<.0001:
            continue
        middle = (a+b)/2
        gaps = sorted((z,z+h) for x,z,v,h in openings if abs(x-middle)<v/2)
        last = -.04
        for bottom,top in gaps:
            if bottom-last > .0001:
                box(parent,'Plaster pier',(middle,depth/2,(last+bottom)/2),
                    (b-a,depth,bottom-last),finish)
            last = top
        panel(parent,'Wall above lintel',[(a,last),(b,last),(b,height(b)),(a,height(a))],
              depth/2,depth,finish,0)


def gable_wall(parent, finish, w, eave, rise, openings, depth=.32):
    """Pier and lintel construction around the openings of a gable."""
    wall_with_openings(parent,finish,[(-w/2,eave),(0,eave+rise),(w/2,eave)],openings,depth)


def terrace_house(parent, m, at, width, depth, eave, rise, *, wall='plaster',
                  roof='clay', bays=3, storeys=2, shops=True, yaw=0, roof_detail=False,
                  roof_mix=()):
    """Gable-fronted infill house with a full return and recessed joinery."""
    g = group(parent,'Town house',at,(0,0,yaw))
    apertures = []
    for i in range(bays):
        x = width*((i+.5)/bays-.5)
        for j in range(storeys):
            z = .91+j*3.08
            if j==0 and shops:
                w,h = width/bays*.74,2.77
                apertures.append((x,.05,w,h))
                arched_door(g,m,(x,0,.05),w,h,door=i==0,wall=wall,pointed=0,rise=.85)
            else:
                apertures.append((x,z,1.15,1.58))
                window(g,m,(x,0,z),1.15,1.58,simple=True)
    gable_wall(g,m[wall],width,eave,rise,apertures)
    # Solid core behind window linings, extending to the rear gable.
    panel(g,'House core',[(-width/2,-.04),(width/2,-.04),(width/2,eave),
          (0,eave+rise),(-width/2,eave)],(depth+.32)/2,depth-.32,m[wall],0)
    for z in (3.18,eave-.19):
        box(g,'Belt course',(0,0,z),(width,.171,.103),m['stone'],.009)
    tiled_roof(g,m,(0,0,eave),width,depth,rise,simple=not roof_detail,finish=roof,over=.12,
               mix=roof_mix)
    return g


def side_return(parent, m, at, length, height, *, wall='plaster', bays=3,
                yaw=0, depth=.29, fitted=False, room_watts=12.):
    """Street-facing end wall with a vaulted entry and recessed upper lights."""
    g = group(parent,'Corner return',at,(0,0,yaw))
    holes = []
    for j in range(bays):
        u = length*((j+.5)/bays-.5)
        window(g,m,(u,0,4.02),1.17,1.56,room_depth=.62 if fitted else 0.,
               backing='cherry' if fitted and j==0 else 'shade',
               jointed=fitted,curtain_coverage=.32)
        holes.append((u,4.02,1.17,1.56))
        holes.append((u,.05,1.85,2.92))
        arch = arched_door(g,m,(u,0,.05),1.85,2.92,door=j==0,wall=wall,depth=depth,
                           room_depth=1.04 if fitted else 0.,room_watts=room_watts if fitted else 0.,
                           door_frame='joinery' if fitted else 'wood',voussoirs=9 if fitted else 0)
        if fitted:
            shop_display(arch,m,(-.49 if j==0 else 0,.267,.613),
                         .69 if j==0 else 1.61,depth=.56,seed=80+j)
    gable_wall(g,m[wall],length,height,0,holes,depth)
    return g


def coronet(parent, m, at, width=.56, *, height=.35, metal='brass', stones='blue'):
    """Five points and inset enamel jewels above a gilded trade emblem."""
    g = group(parent,'Coronet',at,(0,0,pi/2))
    rim = [(-.41*width,0),(.41*width,0)]
    for i in range(9):
        rim.append((width*(.5-i/8),height*(.88+.12*cos((i-4)*pi/4) if i%2==0 else .34)))
    panel(g,'Pierced crown',rim,0,.072,m[metal],.006)
    box(g,'Enamel fillet',(0,0,.021),(width*.89,.092,.056),m[stones],.009)
    for x,z in rim[2::2]:
        ball(g,'Gilded pearl',(x,0,z),(.076,)*3,m['gilt'],n=8,rings=5)
    return g


def sunflower_row(parent, m, at, *, count=7, spacing=.159, angle=.74):
    """Small standing pots of cut flowers for a shop sill."""
    g = group(parent,'Sunflowers',at)
    for j in range(count):
        x = spacing*(j-(count-1)/2)
        z = .181+.063*(.5+.5*cos(2.54*j))
        lathe(g,'Stoneware pot',(x,0,0),[(0,.044),(.016,.06),(.094,.064),(.11,.07)],
              m['wood' if j%2 else 'blue'],10)
        tube(g,'Sunflower stalk',[(x,0,.092),(x,-.034,z)],.008,m['leaf'],6)
        head = group(g,'Sunflower',(x,-.034,z),(.06,0,angle+.32*sin(3*j)))
        for i in range(11):
            a = tau*i/11
            ball(head,'Ray floret',(.038*cos(a),0,.038*sin(a)),(.051,.021,.022),
                 m['sun' if j%3 else 'clay'],(0,-a,0),n=6,rings=4)
        ball(head,'Seed head',(0,-.012,0),(.062,.029,.062),m['soil'],n=8,rings=5)
    return g


def souvenir_rack(parent, m, at, *, width=.46, height=1.64, tier_base=.66,
                  tripod=False, marker=False, rng=None):
    """Turntable display with wire tiers, rolled hooks and small shop stock."""
    g = group(parent,'Souvenir stand',at)
    if rng is None:
        rng = random.Random(178)
    if tripod:
        for k in range(3):
            a = tau*k/3
            tube(g,'Rack foot',[(0,0,.287),(.241*cos(a),.241*sin(a),.017)],.017,m['iron'])
    else:
        cyl(g,'Display base',(0,0,.034),width*.467,.058,m['iron'],n=16,b=.005)
    cyl(g,'Spindle',(0,0,height/2),.021,height,m['iron'],b=.002,n=10)
    hooks = 9 if tripod else 6
    for j in range(5):
        z = tier_base+j*(height-tier_base+.014)/4
        radius = width*(.48-j*.043)
        ring(g,'Turning rack',(0,0,z),radius,.009,m['pewter'],n=16,sides=5)
        for k in range(hooks):
            a = tau*k/hooks+j*.52
            u,v = radius*cos(a),radius*sin(a)
            tube(g,'Hook',[(0,0,z),(u,v,z),(u,v,z-.08)],.007,m['iron'],5)
            color = rng.choice(['wine','pewter','iron','ink','wood','brass','blue'])
            if (j+k)%3:
                box(g,'Postcard',(u,v,z-.113),(.147,.034,.182),m[color],.008,(.032,.106,a+pi/2),2)
                box(g,'Card mount',(u*1.11,v*1.11,z-.116),(.088,.012,.11),m['linen'],
                    .003,(0,0,a+pi/2),2)
            else:
                lathe(g,'Souvenir bell',(u,v,z-.182),
                      [(0,.079),(.017,.078),(.028,.061),(.107,.045),(.126,.017)],m[color],9)
    if marker:
        plate = group(g,'Enamel stock marker',(.034,-width*.294,tier_base-.096))
        box(plate,'Blue enamel plate',(0,0,0),(.143,.026,.179),m['blue'],.009)
        ring(plate,'Ivory border',(0,-.016,0),.050,.006,m['sash'],1,18,6)
    return g


def parked_hatchback(parent, m, at, *, yaw=0., finish='sash'):
    """Compact parked car with separate glass, glazing seals and wheel hubs."""
    g = group(parent,'Hatchback',at,(0,0,yaw))
    box(g,'Painted body',(0,0,.591),(1.619,3.698,.753),m[finish],.213)
    box(g,'Glazed cabin',(0,.22,1.018),(1.478,2.107,.774),m['shade'],.184)
    box(g,'Painted roof',(0,.22,1.393),(1.382,1.946,.067),m[finish],.025)
    for s in (-1,1):
        box(g,'Bumper insert',(0,s*1.811,.481),(1.37,.087,.111),m['iron'],.023)
        box(g,'Number plate',(0,s*1.859,.534),(.446,.032,.092),m['sash'],.007)
        box(g,'Cabin pillar',(s*.713,.25,1.092),(.052,.083,.444),m['iron'],.014)
        ball(g,'Door mirror',(s*.852,-.574,1.005),(.167,.166,.107),m[finish],n=10,rings=5)
        for j in (-1,1):
            box(g,'Front lamp' if j<0 else 'Rear lamp',(s*.549,j*1.815,.65),
                (.386,.093,.202),m['opal' if j<0 else 'wine'],.031)
            cyl(g,'Tyre',(s*.727,j*1.167,.297),.294,.186,m['ink'],ACROSS,.02,12)
            cyl(g,'Wheel hub',(s*.822,j*1.167,.297),.179,.034,m['zinc'],ACROSS,.005,12)
    return g


def courtyard_tree(parent, m, at, *, height=5.6, spread=2.6, seed=41):
    """Small deciduous street tree with separate branches and asymmetric foliage."""
    g = group(parent,'Courtyard tree',at)
    rng = random.Random(seed)
    trunk = [(.01,spread*.047),(height*.41,spread*.037),(height*.77,spread*.012)]
    lathe(g,'Tree trunk',(0,0,0),trunk,m['wood'],12)
    for j in range(6):
        a = tau*j/6+.21
        z = height*rng.uniform(.66,.83)
        rad = spread*rng.uniform(.24,.32)
        u,v = rad*cos(a),rad*sin(a)
        tube(g,'Lateral branch',[(0,0,z*.73),(u*.51,v*.51,z*.91),(u,v,z)],
             spread*.011,m['wood'],7)
        _spray(g,m,(u,v,z),(spread*.27,spread*.26,height*.148),750,rng,roughness=.18,lobes=.16)
    _spray(g,m,(.032,-.069,height*.868),(spread*.28,spread*.27,height*.135),1400,rng,
           roughness=.16,lobes=.19)
    return g


def _pressed_seat(parent, mat, radius, thickness=.014, cells=9):
    """A round seat pressed from a single perforated sheet, including the hole walls."""
    extent = 2*cells
    border = ((0,0),(1,0),(2,0),(2,1),(2,2),(1,2),(0,2),(0,1))
    xy, lattice, patches, rim = [], {}, [], []

    def point(u,v):
        a,b = 2*u/extent-1,2*v/extent-1
        return radius*a*sqrt(1-b*b/2),radius*b*sqrt(1-a*a/2)

    def vertex(u,v):
        key = u,v
        if key not in lattice:
            lattice[key] = len(xy)
            xy.append(point(u,v))
        return lattice[key]

    for j in range(cells):
        for i in range(cells):
            corners = [(2*i+u,2*j+v) for u,v in border]
            outer = [vertex(u,v) for u,v in corners]
            x,y = point(2*i+1,2*j+1)
            inner = []
            if hypot(x,y) < radius*.795:
                for u,v in border:
                    angle = atan2(v-1,u-1)
                    inner.append(len(xy))
                    xy.append((x+radius*.037*cos(angle),y+radius*.037*sin(angle)))
            for k,(u,v) in enumerate(corners):
                u1,v1 = corners[(k+1)%8]
                if (u==u1 and u in (0,extent)) or (v==v1 and v in (0,extent)):
                    rim.append((outer[k],outer[(k+1)%8]))
            patches.append((outer,inner))

    n = len(xy)
    verts = [(x,y,z) for z in (thickness/2,-thickness/2) for x,y in xy]
    faces = []
    for outer,inner in patches:
        if inner:
            for i in range(8):
                j = (i+1)%8
                face = (outer[i],outer[j],inner[j],inner[i])
                faces.extend((face,tuple(n+k for k in face[::-1]),
                              (inner[i],inner[j],n+inner[j],n+inner[i])))
        else:
            faces.extend((tuple(outer),tuple(n+k for k in outer[::-1])))
    faces.extend((b,a,a+n,b+n) for a,b in rim)
    return mesh(parent,'Punched steel seat',verts,faces,mat)


def bistro_chair(parent, m, at, *, yaw=0., tilt=.12, height=.96,
                 radius=.207, finish='iron', perforated=False, straps=1.):
    """Cross-legged folding chair with a rolled seat and forged back scrolls."""
    g = group(parent,'Folding chair',at,(0,0,yaw))
    g.scale.z = height/.904
    iron = m[finish]
    seat = group(g,'Tip-up seat',(0,.034,.425),(tilt,0,0))
    if perforated:
        _pressed_seat(seat,iron,radius)
    else:
        cyl(seat,'Seat pan',(0,0,0),radius,.014,iron,b=.003,n=32)
    ring(seat,'Rolled edge',(0,0,0),radius,.009,iron,n=32,sides=6)
    ring(seat,'Pressed bead',(0,0,.007),radius-.021,.0035,iron,n=32,sides=5)
    for s in (-1,1):
        x = s*.192
        for j in (-1,1):
            tube(g,'Crossed leg',[(x,-j*.25,.012),(x,-j*.208,.084),
                 (x,0,.261),(x,j*.169,.438)],.009*straps,iron,7)
            ball(g,'Shoe',(x,-j*.25,.012),(.036,.044,.024),iron,n=6,rings=4)
        cyl(g,'Pivot pin',(x,0,.261),.016,.036,m['zinc'],ACROSS,.002,10)
        tube(g,'Back standard',[(x,-.153,.417),(x,.035,.426),(x,.16,.577),
             (x,.203,.694),(x,.215,.79)],.011*straps,iron,7)
        tube(g,'Pivot strap',[(x,0,.239),(x,.034,.425)],.009,iron,6)
        # An inward spiral in each half of the back, welded to the arch.
        points = [(0,.215,.633)]
        for i in range(28):
            t = i/27
            a = -pi*.77+1.96*pi*t
            r = .116-.088*t
            points.append((s*(.082+r*cos(a)),.215,.764+r*sin(a)))
        tube(g,'Forged curl',points,.0075*straps,iron,6)
        ball(g,'Scroll bud',points[-1],(.025,)*3,iron,n=6,rings=4)
        tube(g,'Leaf return',[(x,.215,.687),(s*.154,.215,.671),
             (s*.112,.215,.704),(s*.096,.215,.76)],.006,iron,6)
    tube(g,'Crest',[(.192*cos(a),.215,.785+.119*sin(a))
         for a in [k*pi/22 for k in range(23)]],.011,iron,8)
    tube(g,'Double bow',[(.192*cos(a),.212,.754+.108*sin(a))
         for a in [k*pi/18 for k in range(19)]],.007,iron,6)
    tube(g,'Lower rail',[(-.192,.205,.644),(0,.215,.632),(.192,.205,.644)],.009,iron)
    for j in (-1,1):
        tube(g,'Stretcher',[(-.192,j*.184,.105),(.192,j*.184,.105)],.007,iron,6)
    return g


def bistro_table(parent, m, at, *, radius=.345, height=.747, finish='iron', menu=False):
    """Small round pedestal table with forged braces and curled feet."""
    g = group(parent,'Café table',at)
    iron = m[finish]
    cyl(g,'Enamel top',(0,0,height-.013),radius,.026,iron,b=.005,n=36)
    ring(g,'Rolled rim',(0,0,height-.009),radius,.008,iron,n=36,sides=6)
    lathe(g,'Pedestal',(0,0,0),[(.068,.041),(.1,.05),(.137,.043),
          (.202,.024),(height-.123,.022),(height-.055,.047),(height-.022,.052)],iron,12)
    for j in range(3):
        foot = group(g,'Bracket',(0,0,0),(0,0,tau*j/3))
        tube(foot,'Splayed foot',[(0,0,.245),(.085,0,.121),(.21,0,.041),
             (.275,0,.014),(.298,0,.024),(.302,0,.045),(.286,0,.052)],.013,iron,7)
        tube(foot,'Table brace',[(0,0,height-.237),(.07,0,height-.126),
             (radius*.77,0,height-.023)],.009,iron,7)
        ring(foot,'Scroll',(.079,0,height-.091),.061,.007,iron,1,18,6)
    if menu:
        box(g,'Menu stand',(-.105,.02,height+.08),(.124,.052,.164),iron,.011)
    return g

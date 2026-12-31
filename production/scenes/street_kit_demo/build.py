"""Contact sheet. Run via production.run build production/scenes/street_kit_demo."""
from math import radians
import bpy
from production.kit import root, box, light, material
import production.street_kit as street


def build(ctx):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.denoising_use_gpu = False
    scene.cycles.max_bounces = 4
    scene.view_settings.view_transform = 'Standard'
    scene.world = bpy.data.worlds.new('Daylight')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get('Background').inputs['Color'].default_value = (.63,.68,.74,1)
    ctx.input_camera.data.type = 'ORTHO'
    ctx.input_camera.data.ortho_scale = 19.9
    m = street.palette(ctx)
    sheet = root(ctx,'Street • material samples',inferred=True)
    light(sheet,'Softbox',(-7,-9,13),(0,0,0),2450,9,(1,.92,.82))
    paper = material('Porcelain',(238,235,224),.84)
    field = material('Warm grey',(166,169,164),.92)
    box(sheet,'Studio wall',(0,3,0),(40,.2,32),field,.04)
    # The first two entries in each pair are presented at the same scale.
    parts = [
        ('WINDOW', street.window, .97, 0, [
            dict(w=1.24,h=1.96,panes=2,rows=3),
            dict(w=1.23,h=1.81,rows=2,shutters=True,flower_box=True)]),
        ('ARCH', street.arched_door, .77, 0, [
            dict(w=1.65,h=2.85,pointed=0),dict(w=2.24,h=2.7,pointed=.45,door=False)]),
        ('SHOP', street.shop_front, .68, 0, [
            dict(w=3.94,h=3.1,door=.23),dict(w=3.6,h=2.87,door=.5,frame='shutter',trim='oak')]),
        ('AWNING', street.awning, .85, 1.78, [
            dict(w=2.88,reach=1.52,drop=.66,stripes=16),
            dict(w=2.62,reach=1.2,drop=.43,stripes=9,accent='shutter',valance=.32)]),
        ('DORMER', street.dormer, .79, 0, [
            dict(w=1.75,h=1.56,rise=.98),dict(w=2.13,h=1.37,rise=.61,finish='slate')]),
        ('ROOF', street.tiled_roof, .63, .43, [
            dict(w=2.7,depth=3.02,rise=2.21),dict(w=3.2,depth=2.6,rise=1.35,finish='slate',tile=.29)]),
        ('CHIMNEY', street.chimney, 1, 0, [
            dict(w=1,h=1.83,pots=2),dict(w=.84,h=1.45,finish='clay',pots=1)]),
        ('LANTERN', street.street_lamp, 1.5, 1.05, [
            dict(reach=.94,size=.88),dict(reach=.63,size=.68,lit=True,sides=6,scroll=False)]),
        ('PLANTER', street.planter, 1.63, 0, [
            dict(w=.77,h=.52,crown=.86,growth=.77),dict(w=1.08,h=.4,crown=.71,growth=.61,boards=3,flowers=True)]),
        ('PAVING', street.cobblestone, .87, .86, [
            dict(w=2.52,depth=2.36),dict(w=2.5,depth=2.42,stone=(.52,.41),bond=False,finish='paver')]),
        ('SIGN', street.sign, 1.29, 1.07, [
            dict(label='MARKT',w=1.62,h=.7,ornate=True,trim='blue'),
            dict(label='CAFE',w=.9,h=.57,hanging=True,face='sun',letters='ink',reach=1.2)]),
    ]
    for i,(label,fn,scale,z,args) in enumerate(parts):
        x = (i%3-(1 if i<9 else .5))*6.46
        h = 5.42-(i//3)*3.55
        card = street.group(sheet,label,(x,0,h))
        box(card,'Card',(0,1.68,-.60),(6.28,.11,3.50),paper,.055)
        title = street.group(card,'Legend',(0,-.16,-1.407),(-radians(20),0,0))
        street.lettering(title,m,label,len(label)*.219,.243,color='blue')
        for j,kwargs in enumerate(args):
            yaw = .32
            y = 0
            if fn in (street.dormer,street.tiled_roof):
                yaw = .54 if fn == street.tiled_roof else .4
                y = -1.06
            if fn == street.street_lamp or (fn == street.sign and j):
                yaw = -1.04 if fn == street.sign else .87
            part = street.group(card,label+' '+str(j+1),((j-.5)*3.02+(.45 if y else 0),y,-.97+z),(0,0,yaw))
            part.scale = (scale,)*3
            fn(part,m,(0,0,0),**kwargs)

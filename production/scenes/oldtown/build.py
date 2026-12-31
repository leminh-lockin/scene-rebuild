"""Old town. Survey coordinates are metres along the street (+Y).

The shop line is the fitted X=8 plane. Window reveals, feet and wall fixtures
were located by intersecting input rays with that plane or the road. The
building shells, roof courses, fittings and props are camera independent.
"""
from math import sin, cos, pi, tau, radians
import random

import bpy
from mathutils import Matrix, Vector
from production.kit import (root, box, cyl, lathe, tube, ring, ball, mesh,
                            skin, material, pbr)
import production.street_kit as street

FRONT = (pi/2,0,0)
WALK = .055
ROOM_LIGHT = .32


def finishes(ctx):
    m = street.palette(ctx)
    for key, rgb in [
        ('peach',(214,157,120)),('yellow',(255,234,153)),('gray',(190,197,201)),
        ('ochre',(255,224,157)),('ivory',(250,236,197)),('lemon',(243,215,146)),
        ('rose',(202,129,91)),('cream',(229,218,198)),('butter',(246,231,170)),
    ]:
        m[key] = street.limewash(ctx,key.title()+' limewash',rgb,wear=.76 if key=='peach' else .89)
    for key,rgb in [('umber',(101,60,46)),('russet',(145,85,68)),('pantile',(216,114,54)),
                    ('sienna',(177,91,57)),('smoke',(112,83,77)),
                    ('clay_brown',(127,103,93)),('clay_rust',(149,106,94)),
                    ('clay_warm',(161,121,106)),('clay_soft',(155,130,117))]:
        m[key] = pbr(ctx,key.title()+' clay',rgb,'brushed_concrete',1.1,.128,1,.51)
    m['limestone'] = pbr(ctx,'Old grey window reveals',(169,163,149),
                             'plaster_grey_04',1.25,.277,1.03,.47)
    m['copper'] = material('Patinated copper',(78,66,53),.55,.43)
    m['car'] = material('Silver metallic paint',(197,204,212),.26,.4,.32)
    m['cherry'] = material('Damask drapery',(128,66,54),.81)
    m['road_sett'] = street.dressed_granite('Split gray granite',(168,171,173))
    m['walk_sett'] = street.dressed_granite('Bush-hammered footway',(168,164,153),grain=.00115)
    for key,gain in [
        ('peach',(1.055,1.079,1.072)),('yellow',(1.08,1.035,1.035)),
        ('gray',(1.167,)*3),('ochre',(.979,.938,1.022)),
        ('lemon',(.948,1.033,1.126)),('ivory',(.955,.997,1.134)),
        ('stone',(.977,.936,.896)),('road_sett',(.979,)*3),('walk_sett',(.84,)*3),
        ('canvas',(.776,)*3),('stripe',(.96,)*3),('olive',(.848,.812,.745)),
        ('leaf',(.79,)*3),('russet',(.785,.932,.893)),
    ]:
        street.reflectance_gain(m[key],gain)
    return m


def daylight(ctx):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.render.threads_mode = 'FIXED'
    sc.render.threads = 6
    sc.cycles.device = 'CPU'
    sc.cycles.denoising_use_gpu = False
    sc.render.filter_size = 1.07
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.cycles.transparent_max_bounces = 8
    sc.cycles.sample_clamp_indirect = 3
    sc.view_settings.view_transform = 'Standard'
    street.overcast_daylight(root(ctx,'Daylight',inferred=True),root(ctx,'sky'),
                             sky_strength=1.441,sun_energy=1.195,sun_angle=radians(42),
                             direction=(.49,.67,-1),cloud_low=(190,203,218),
                             cloud_range=(.292,.739))


def town_house(ctx,m,key,start,end,depth,eave,rise,windows,shops,arches,roof):
    """The measured front and its inferred returns share one local frame."""
    mid,w = (start+end)/2,end-start
    g = root(ctx,'house_'+key,(8,mid,0),-90)
    other = root(ctx,key+' • courtyard and party walls',(8,mid,0),-90,inferred=True)
    holes = []
    for y,z,width,height,panes,backing in windows:
        x = mid-y
        holes.append((x,z,width,height))
        street.window(g,m,(x,0,z),width,height,panes=panes,backing=backing,
                      reveal=.122 if key=='peach' else .138,
                      trim='stone' if key=='peach' else 'limestone',
                      room_depth=.71 if key=='peach' else .57, jointed=True,
                      curtain_coverage={'cherry':.57,'voile':.38}.get(backing,.254),
                      room_watts=2.6*ROOM_LIGHT if key=='peach' else 0.)
    for a,b,top,door,bays in shops:
        x = mid-(a+b)/2
        holes.append((x,WALK,b-a,top-WALK))
        front = street.shop_front(g,m,(x,0,WALK),b-a,top-WALK,door=door,bays=bays,
                                  door_width=1.49 if a==12.97 else 1.15,fascia=.18,
                                  trim='stone' if key=='peach' else 'threshold',
                                  frame='joinery' if key=='peach' else 'wood',
                                  room_depth=.99 if key=='peach' else 0.,
                                  room_watts=12*ROOM_LIGHT if key=='peach' else 0.)
        if a==12.97:
            box(front,'Dado',(.75,.044,.536),(1.71,.165,.367),m['stone'],.009)
            street.shop_display(front,m,(.75,.189,.796),1.38,depth=.48,seed=32)
        elif key!='peach':
            display(front,m,-1.18 if door>.4 else 1.1,1.49,.652,int(b*10))
    for y,width,top,door in arches:
        x = mid-y
        holes.append((x,WALK,width,top-WALK))
        arch = street.arched_door(g,m,(x,0,WALK),width,top-WALK,door=door,wall=key,
                                  trim=.175,rise=1.11,pointed=.32,
                                  room_depth=.98 if key=='peach' else 0.,
                                  room_watts=11*ROOM_LIGHT if key=='peach' else 0.,voussoirs=9)
        if not door:
            box(arch,'Stone dado',(0,.041,.592),(width,.269,.284),m['threshold'],.013)
            box(arch,'Glazing sill',(0,-.035,.741),(width+.08,.225,.064),m['stone'],.007)
            street.shop_display(arch,m,(0,.192,.789),width-.184,depth=.576,seed=int(y*71))
    street.gable_wall(g,m[key],w,eave,rise,holes)
    for s in (-1,1):
        if s==1 and key=='peach':
            street.side_return(other,m,(w/2,depth/2,0),depth-.64,eave,wall=key,yaw=pi/2,
                               fitted=True,room_watts=12*ROOM_LIGHT)
            continue
        box(other,'Party wall',(s*(w/2-.145),depth/2,eave/2),(.29,depth-.64,eave),m[key],.008)
    back = street.group(other,'Courtyard elevation',(0,depth,0),(0,0,pi))
    rear = [(0,0,1.65,2.62)]
    street.arched_door(back,m,(0,0,0),1.65,2.62,wall=key)
    for i in range(4):
        x = (i-1.5)*w/4.8
        rear.append((x,3.48,1.12,1.62))
        street.window(back,m,(x,0,3.48),1.12,1.62,simple=True)
    street.gable_wall(back,m[key],w,eave,rise,rear)
    for z in (0,3.34,eave-.3):
        box(other,'Floor structure',(0,depth/2,z-.08),(w-.46,depth-.53,.16),m['wood'],.005)
    close_tiles = key in ('peach','yellow')
    street.tiled_roof(g,m,(0,0,eave),w,depth,rise,
                      finish='clay_brown' if close_tiles else roof,over=.145,verge=.186,
                      reverse_parent=other,tile=.166 if close_tiles else .194,
                      gauge=.113 if close_tiles else .158,
                      mix=('clay_rust','clay_warm','clay_soft') if close_tiles else ('clay','sienna'),
                      lap=1.52 if close_tiles else 1.39,nose=.026 if close_tiles else .023,
                      firing=.192 if close_tiles else .265)
    street.chimney(other,m,(-.98,depth*.78,eave+rise-1.63),h=2.01,finish=key)
    # Shoe, socket bends and wall straps on the rain leader.
    u = -w/2+.094
    tube(g,'Downpipe',[(u,-.062,.083),(u,-.085,.22),(u,-.085,eave-.46),
         (u-.035,-.108,eave-.36),(u-.285,-.134,eave-.323),(u-.3,-.134,eave-.212)],
         .051,m['zinc'],12)
    for i in range(4):
        z = .39+i*(eave-.99)/3
        ring(g,'Pipe clamp',(u,-.085,z),.052,.009,m['iron'],n=16)
        box(g,'Saddle',(u,-.035,z),(.052,.07,.026),m['iron'],.004)
    return g


def display(g,m,x,width,z,seed):
    # The backs of the cases are only 14 cm behind the glazing.
    rng = random.Random(seed)
    for k in range(2):
        level = z+k*.425
        box(g,'Oak shelf',(x,.234,level),(width,.114,.023),m['wood'],.003)
        for i in range(10):
            u = x+width*((i+.5)/10-.5)
            h = rng.uniform(.118,.266)
            color = rng.choice(['wine','pewter','iron','wood','linen','oak','blue','shutter'])
            if i%3 or k:
                box(g,'Cloth binding',(u,.234,level+h/2+.013),(width*.083,.094,h),m[color],.004,seg=2)
                box(g,'Spine band',(u,.186,level+h*.73),(width*.074,.004,.014),m['gilt'],.001,seg=1)
            else:
                lathe(g,'Pottery',(u,.234,level+.013),[(0,.033),(.038,.052),
                      (h*.621,.056),(h*.817,.021),(h,.023)],m[color],10)
    for i in range(4):
        cyl(g,'Pendant cord',(x+width*(i-1.5)*.175,.227,1.859),.004,.56,m['iron'],n=6)
        ball(g,'Glass ornament',(x+width*(i-1.5)*.175,.227,1.576),(.096,.092,.123),
             m['brass' if i%2 else 'pewter'],n=8,rings=5)


def shops(ctx,m):
    town_house(ctx,m,'peach',7.56,23.24,9.45,7.14,8.28,[
        (21.16,4.42,2.1,1.406,3,'shade'), (18.015,4.33,2.13,1.47,2,'shade'),
        (15.17,4.064,1.12,1.47,2,'voile'),(13.62,4.025,1.08,1.495,2,'voile'),
        (11.36,3.99,1.12,1.5,2,'cherry'),(18.02,7.9,2.02,1.61,3,'shade')],
        [(12.97,16.19,2.49,.22,2),(16.83,18.07,2.68,.5,1)],
        [(21.67,1.816,2.93,False),(19.32,1.79,2.86,False),(11.196,2.26,2.84,False)],'umber')
    town_house(ctx,m,'yellow',23.24,35.53,9.78,7.59,6.92,[
        (25.56,4.403,1.016,1.79,1,'shade'),(27.89,4.412,1.044,1.78,1,'shade'),
        (29.80,4.409,1.01,1.8,1,'shade'),(31.64,4.43,.984,1.78,1,'linen'),
        (33.86,4.44,.974,1.79,1,'shade'),(28.02,8.28,.913,1.493,1,'shade'),
        (29.88,8.25,.92,1.49,1,'shade'),(31.67,8.25,.91,1.51,1,'shade'),
        (29.88,11.04,.78,1.02,1,'shade')],
        [(24.47,29.13,2.96,.32,2),(29.43,34.93,2.98,.52,3)],[],'russet')
    town_house(ctx,m,'gray',35.53,46.42,9.59,6.128,4.54,[
        (38.7,4.065,1.72,1.295,2,'shade'),(41.48,4.059,1.76,1.334,2,'shade'),
        (44.017,4.072,1.752,1.303,2,'shade'),(40.96,7.07,1.41,1.536,2,'oak')],
        [(36.08,40.7,2.82,.2,2),(41.25,45.19,2.83,.85,2)],[],'pantile')


def road(ctx,m):
    g = root(ctx,'ground')
    # Deep mortar bed continues beneath the far houses and through the gate.
    box(g,'Road foundation',(1,90,-.176),(48,222,.31),m['paver'],.004)
    street.cobblestone(g,m,(2.965,20,0),6.39,44,stone=(.229,.155),gap=.027,
                       bevel=.005,skew=.056,wander=.012,variation=.49,finish='road_sett',
                       joint_depth=.018,camber=.004,irregularity=.185)
    street.cobblestone(g,m,(2.965,56,0),6.39,28,stone=(.26,.172),gap=.019,seed=92,
                       skew=.056,wander=.014,variation=.34,finish='road_sett',joint_depth=.015)
    for x,w in [(-1.53,2.60),(7.085,1.85)]:
        street.cobblestone(g,m,(x,28,WALK),w,60,stone=(.456,.326),gap=.008,
                           finish='walk_sett',bevel=.007,variation=.214)
    for x in (-.347,6.28):
        street.kerb(g,m,(x,-1,.026),78*.741)
    return g


def continuation(ctx,m):
    west = root(ctx,'West pavement and merchant row',inferred=True)
    box(west,'Subgrade',(0,80,-.43),(92,230,.46),m['sand'])
    street.cobblestone(west,m,(-3.965,23.90,WALK),2.27,51.8,stone=(.54,.39),
                       gap=.018,finish='walk_sett',bevel=.009,skew=.032,wander=.008,variation=.31)
    for x in (-.347,6.28):
        street.kerb(west,m,(x,56.798,.026),53.202)
    for x,w in [(-.457,.746),(7.085,1.85)]:
        street.cobblestone(west,m,(x,84,WALK),w,52,stone=(.52,.36),finish='paver')
    for start,end,h,r,wall,roof in [
            (16.5,24.8,6.49,3.6,'ivory','umber'),
            (24.8,33.2,7.15,3.75,'rose','slate'),
            (33.2,40.7,6.63,2.86,'lemon','russet'),
            (40.7,49.8,6.66,3.02,'cream','umber')]:
        street.terrace_house(west,m,(-7.45 if start>40 else -5.1,(start+end)/2,0),end-start,9.4,h,r,
                             wall=wall,roof=roof,yaw=pi/2,storeys=3 if h>9 else 2,
                             roof_detail=True,roof_mix=('smoke',) if roof=='slate' else ('russet','smoke'))
    street.cobblestone(west,m,(-6.275,45.25,WALK),2.35,9.1,stone=(.54,.39),
                       gap=.008,finish='paver',bevel=.005)
    for i in range(5):
        street.terrace_house(west,m,(-.71,61.8+i*11.6,0),11.6,9.4,8.91,3.58,
                             wall=('rose','cream','yellow')[i%3],roof='umber',
                             yaw=pi/2,shops=False,bays=4)
    # Return across the upper end of the street, seen through the gate.
    street.terrace_house(west,m,(22.4,7.56,0),9.9,10.4,7.9,3.6,wall='lemon')
    for x,wall in [(-10,'butter'),(0,'ivory'),(10,'rose')]:
        street.terrace_house(west,m,(x,146,0),10,8.2,7.4,3.3,wall=wall,shops=False)
    # The reverse wide camera looks along the south approach.
    for x,wall,eave in [(-6,'cream',6.4),(4,'ochre',7.2),(14,'rose',6.8),(24,'ivory',7.1)]:
        street.terrace_house(west,m,(x,-18.7,0),10,8.1,eave,2.98,
                             wall=wall,roof='umber',yaw=pi,shops=False)


def backdrop(ctx,m):
    left = root(ctx,'house_left',(-5.339,49.795,.022),6.55)
    left.scale = (1.052,.953,.992)
    # Stepped eaves over a masonry front with true shop and window openings.
    profile = [(-4.7,12.18),(3.72,12.18),(4.7,9.43)]
    street.panel(left,'Ochre core',[(-4.7,0),(4.7,0),*profile[::-1]],3.345,5.71,m['ochre'],.015)
    apertures = [(2.19,.05,2.59,3.32)]
    cap = street.group(left,'Hipped end',(-.48,0,12.20))
    street.gable_wall(cap,m['ochre'],8.41,0,2.68,[],depth=6.2)
    street.tiled_roof(cap,m,(0,0,0),8.41,6.3,2.68,simple=True,finish='umber')
    for x,z in [(3.18,4.95),(3.18,8.14),(2.12,11.31),(-.16,4.95),(-.16,8.14)]:
        apertures.append((x,z-.735,1.02,1.27))
        street.window(left,m,(x,-.029,z-.735),1.02,1.27,trim='sash',jointed=True,
                      backing='voile' if x<0 else 'shade',room_depth=.43)
    street.wall_with_openings(left,m['ochre'],profile,apertures,depth=.49)
    display_arch = street.arched_door(left,m,(2.19,-.055,.05),2.59,3.32,door=False,pointed=0,
                                      rise=.86,wall='ochre',depth=.49,room_depth=.51,
                                      room_watts=4.6,voussoirs=9)
    street.shop_display(display_arch,m,(0,.187,.65),2.21,depth=.298,seed=83)
    for z in (9.46,12.16):
        box(left,'Drip course',(0,-.048,z),(8.18 if z>10 else 9.51,.19,.118),m['wood'],.012)

    g = root(ctx,'houses_far')
    for start,end,eave,rise,key,finish in [
        (46.42,55.34,9.84,2.65,'lemon','umber'),
        (55.34,65.87,11.83,2.57,'butter','russet'),
        (65.87,75.83,8.19,2.55,'rose','umber'),
        (75.83,86.10,7.99,1.92,'cream','slate'),
        (86.10,97.81,8.04,3.19,'ivory','russet'),
        (97.81,109,7.46,2.46,'ochre','umber')]:
        length = end-start
        house = street.group(g,'Merchant house',(8,(start+end)/2,0),(0,0,-pi/2))
        street.panel(house,'Plain gable',[(-length/2,0),(length/2,0),(length/2,eave),
                     (0,eave+rise),(-length/2,eave)],4.51,9.02,m[key],.011)
        street.tiled_roof(house,m,(0,0,eave),length,9.02,rise,simple=True,finish=finish)
        for i in range(4):
            x = (i-1.5)*length/4
            for z in [4.7,7.63,10.17]:
                if z+.92 > eave:
                    continue
                street.window(house,m,(x,-.226,z),1.23,1.63,simple=True,panes=2,
                              backing='shade' if i%2 else 'wood')
            if start<66:
                street.arched_door(house,m,(x,-.349,WALK),1.61,3.403,
                                   rise=1.212,door=i==1,pointed=0)
            else:
                box(house,'Shop opening',(x,-.086,1.48),(1.96,.179,2.96),m['wood'],.034)
        for z in (.38,3.82,eave-.06):
            box(house,'String course',(0,-.11,z),(length,.32,.167),m['threshold'],.017)
    timber = street.group(g,'Half timbered guildhall',(6.47,114,.07))
    street.panel(timber,'Lime infill',[(-2.07,0),(2.07,0),(2.07,3.56),(0,7.39),(-2.07,3.56)],
                 2.7,5.4,m['ochre'])
    street.tiled_roof(timber,m,(0,0,3.56),4.14,5.4,3.83,finish='umber',simple=True)
    for z,w in [(.31,4.14),(1.47,4.14),(2.59,4.14),(3.52,4.14),(4.64,3),(5.63,1.88)]:
        box(timber,'Oak bressummer',(0,-.086,z),(w,.18,.113),m['wood'],.012)
    for i in range(-2,3):
        h = 7.18-abs(i)*1.69
        box(timber,'Stud',(i*.99,-.084,h/2),(.11,.171,h),m['wood'],.009)
    for j in (-2,-1,0,1):
        for z in (.34,2.61,3.56):
            if z>3 and j in (-2,1):
                continue
            s = 1 if j%2 else -1
            box(timber,'Diagonal brace',(j+.5,-.086,z+.46),(.098,.137,1.29),m['wood'],.006,(0,s*.779,0))
        street.window(timber,m,(j+.5,-.268,1.58),.72,.762,simple=True,trim='sash')
    for y in (0,4.5):
        box(g,'Roof behind gate',(6.1,148+y,4.22),(8.1,4.56,8.44),m['rose'],.03)
    gate(ctx,m)


def gate(ctx,m):
    g = root(ctx,'gate_tower',(2.129,114.015,.047),.38)
    g.scale = (.924,1.054,1.027)
    # The passage stays open all the way through the tower.
    arc = [(1.546*cos(t),2.56+1.58*sin(t)) for t in [pi-j*pi/24 for j in range(25)]]
    foot = -.048
    outline = [(-2.61,foot),(-1.546,foot)]+arc+[(1.546,foot),(2.61,foot),(2.61,4.96),(-2.61,4.96)]
    street.panel(g,'Stone gate',outline,2.37,4.74,m['threshold'],.025)
    box(g,'Upper tower',(0,2.37,9.37),(5.22,4.74,8.82),m['ivory'],.026)
    for s in (-1,1):
        for i in range(16):
            width = .75+.105*(i%2)
            box(g,'Corner quoin',(s*(2.61-width/2),-.052,5.223+i*.545),
                (width,.167,.536),m['threshold'],.017)
    for z in (5.6,12.3):
        street.window(g,m,(0,-.234,z),.704,.925,panes=1,rows=1,simple=True)
    for z,w in [(13.682,5.42),(13.91,5.69),(14.12,5.91)]:
        box(g,'Cornice',(0,2.37,z),(w,w-.31,.214),m['threshold'],.025)
    verts = [(s*r,2.37+t*r,h) for h,r in [(14.16,3.02),(14.41,2.66),(15.21,1.538),(16.65,.522)]
             for s,t in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    mesh(g,'Gate roof',verts,skin(4,4),m['pantile'],bevel=.019)
    for i in range(6):
        a = i*tau/6
        cyl(g,'Belfry post',(.39*cos(a),2.37+.39*sin(a),17.29),.061,1.34,m['iron'],n=8)
    lathe(g,'Bell turret',(0,2.37,17.85),[(0,.54),(.11,.645),(.24,.438),(.44,.497),
          (.67,.31),(.81,.116),(1.51,.051)],m['zinc'],16)
    ball(g,'Vane',(0,2.37,19.38),(.198,.198,.28),m['brass'])
    clock = root(ctx,'tower_clock',(2.085,113.78,10.09))
    box(clock,'Clock mounting block',(0,.139,0),(1.62,.19,1.30),m['threshold'],.011)
    box(clock,'Clock tablet',(0,0,0),(1.94,.192,1.609),m['sash'],.018)
    cyl(clock,'Dial',(0,-.106,0),.719,.059,m['cream'],FRONT,n=36)
    ring(clock,'Bezel',(0,-.158,0),.694,.064,m['iron'],1)
    for i in range(12):
        a = tau*i/12
        box(clock,'Hour index',(.554*sin(a),-.176,.554*cos(a)),(.051,.035,.145),
            m['iron'],.006,(0,a,0))
    for x,z in [(-.395,.201),(.389,.348)]:
        tube(clock,'Hand',[(0,-.209,0),(x,-.209,z)],.03,m['wine'])
    cars = root(ctx,'cars',(2.497,127.991,1.098),4.51)
    cars.scale = (.963,1.03,.944)
    ramp = root(ctx,'Rise behind gate',inferred=True)
    box(ramp,'Ramp',(2.5,119,.28),(5.5,11,.34),m['paver'],.009,(.118,0,0))
    box(ramp,'Upper road',(2.5,136,.972),(7,23,.24),m['paver'],.009)
    street.courtyard_tree(ramp,m,(.35,139.7,1.09),height=4.93,spread=2.83,seed=46)
    for j in (-1,1):
        street.parked_hatchback(cars,m,(j*.913,1.97*j,0),yaw=-.097,finish='car')


def wall_fittings(ctx,m):
    def mount(key,y,z,x=8):
        return root(ctx,key,(x,y,z),-90)
    for key,y,z,w,reach,drop,hem,n in [
        ('awning_near',11.572,3.400,3.24,.856,.61,.187,25),
        ('awning_mid',30.179,3.163,11.874,1.343,.816,.188,75),
        ('awning_far',72.629,2.362,10.115,1.597,.98,.224,0)]:
        x,turn,scale = {
            'awning_near':(7.997,.018,(.949,1.068,1.032)),
            'awning_mid':(7.971,.030,(.877,1.040,.995)),
            'awning_far':(7.972,0,(1,1,1)),
        }[key]
        g = mount(key,y,z,x)
        g.rotation_euler.z += turn
        g.scale = scale
        street.awning(g,m,(0,0,0),w,reach,drop,valance=hem,stripes=n,
                      arms=2 if w<5 else 4,pinstripe=key=='awning_near',
                      red_share=.49 if key=='awning_near' else .32,articulated=key!='awning_far',
                      taper=.59 if key=='awning_near' else 0,
                      cover=.156 if key=='awning_near' else .091 if key=='awning_mid' else 0.)
    for key,y,z,w,h,label,face,trim,letters in [
        ('sign_near',14.483,3.173,1.354,.505,'Mars','wine','blue','gilt'),
        ('sign_red',17.49,3.139,1.581,.265,'Sammelsurium','wine','iron','gilt'),
        ('plaque',25.499,3.572,.593,.816,'','stone','oak','wood'),
        ('sign_gray',40.075,3.141,3.102,.349,'KAFFEE','russet','stone','sash')]:
        x,turn,scale,spacer = {
            'sign_near': (7.933,-.0514,(1.063,1,1.050),.091),
            'plaque': (7.949,-.118,(1.001,1.013,.998),.087),
            'sign_gray': (7.926,-.0505,(.947,1.028,1.115),.117),
        }.get(key,(8,0,(1,1,1),0))
        g = mount(key,y,z,x)
        g.rotation_euler.z += turn
        g.scale = scale
        board = street.sign(g,m,(0,0,0),w,h,label=label,face=face,trim=trim,
                            letters=letters,ornate=key=='sign_near',cast=key!='plaque',
                            caption='Schmuck & Kunst' if key=='sign_near' else '',
                            standoff=spacer)
        if key=='plaque':
            for j in range(9):
                box(board,'Name plate',(0,-.056,.286-.071*j),(.389-.027*(j%4),.012,.019),m['wood'],.002)
    for key,y,z,w,h,reach,label,face,letters in [
        ('sign_yellow',26.749,4.031,.496,.649,1.119,'Leguano','sun','ink'),
        ('sign_black',70.87,3.102,.875,.784,1.51,'GAST','ink','gilt')]:
        g = mount(key,y,z,7.972 if key=='sign_yellow' else 8)
        if key=='sign_yellow':
            g.rotation_euler.z += .0325
            g.scale = (1.043,.976,1.008)
        street.sign(g,m,(0,0,0),w,h,hanging=True,reach=reach,
                    label=label,face=face,letters=letters,lamp=key=='sign_yellow',cast=True)
    for key,y,z,reach,size,lit in [
        ('lamp_main',16.532,4.387,.956,.862,False),
        ('lamp_near',9.971,2.674,.318,.418,True)]:
        g = mount(key,y,z,8.058 if key=='lamp_main' else 8.029)
        if key=='lamp_main':
            g.rotation_euler.z -= .0355
            g.scale = (.893,.965,.953)
        else:
            g.rotation_euler.z += .0436
            g.scale = (.996,.982,1.090)
        street.street_lamp(g,m,(0,0,0),reach,size,lit=lit,scroll=not lit)
    far = mount('lamps_far',48.994,3.009,8.082)
    far.scale = (1.057,1.135,1.010)
    for x,z,reach,size in [(0,0,.642,.909),(3.492,.061,.633,.818)]:
        street.street_lamp(far,m,(x,0,z),reach,size,lit=True,scroll=False)
    left = root(ctx,'lamp_left',(-.720,49.844,4.378),78)
    left.scale = (1.081,1.145,.986)
    street.street_lamp(left,m,(0,0,0),.538,.743,scroll=False)
    gate_lamp = root(ctx,'lamp_gate',(7.93,98.881,1.755),-90)
    gate_lamp.scale = (1.01,1.079,1.065)
    street.street_lamp(gate_lamp,m,(0,0,0),.382,.767,lit=True,scroll=False,plate_depth=.105)
    for key,y,z,reach,scale in [('sign_gilt',55.243,3.892,1.957,1.046),
                               ('sign_crown',79.4,5.920,1.36,.922)]:
        g = mount(key,y,z,8.034 if key=='sign_crown' else 8)
        if key=='sign_gilt':
            g.rotation_euler.z += .233
            g.scale = (1.072,1.005,.946)
        else:
            g.rotation_euler.z += .004
            g.scale = (1.023,1.016,.957)
        if key=='sign_crown':
            street.coronet(g,m,(0,-reach*.78,.239),.515,height=.392)
        tube(g,'Trade bracket',[(0,0,-.414),(0,-reach*.67,.018),(0,-reach,.005)],.033,m['iron'])
        tube(g,'Gilt rail',[(0,0,0),(0,-reach-.132,0)],.026,m['brass'])
        for j in range(7):
            r = (.16+.043*sin(j*1.95))*scale
            ring(g,'Gilded tendril',(0,-reach*(.11+j*.134),r),r,.021,m['brass'],0,20,6)
            ball(g,'Gold leaf',(0,-reach*(.11+j*.134),2*r),(.089,.152,.169),m['gilt'],n=7,rings=4)
        for i in range(4):
            ring(g,'Pendant scroll',(0,-reach*(.22+i*.177),-.29),.164,.022,m['brass'],0,16,6)
        sigil = street.group(g,'Guild emblem',(0,-reach*(.521 if key=='sign_gilt' else .767),-.569),(0,0,pi/2))
        sigil.scale = (scale,)*3
        ring(sigil,'Gilt hoop',(0,0,0),.506,.045,m['brass'],1)
        for j in (-1,1):
            box(sigil,'Pendant',(j*.389,0,0),(.046,.086,.842),m['iron'],.009)
        street.panel(sigil,'Shield',[(-.328,.262),(-.276,-.153),(0,-.348),(.276,-.153),(.328,.262)],
                     0,.091,m['blue'])
        for j in range(5):
            ball(sigil,'Coronet',((j-2)*.142,-.07,.187+.1*(j%2)),(.102,.091,.217),m['gilt'],n=8,rings=5)
        if key=='sign_gilt':
            # The wide, gilt canopy above the smaller enamel shield.
            box(g,'Gilt cornice',(0,-reach*.52,.073),(.109,reach,.127),m['brass'],.023)
            for i in range(11):
                t = (i+.5)/11
                ball(g,'Acanthus',(0,-reach*t,.144),(.128,.166,.184),m['gilt'],
                     (.43*cos(t*tau),0,0),n=8,rings=4)
            for side in (-1,1):
                tube(sigil,'Filigree',[(side*.327,0,.351),(side*.619,0,.202),
                     (side*.654,0,-.407),(side*.561,0,-.589)],.028,m['gilt'])
                ring(sigil,'Ornament',(side*.538,0,-.212),.124,.025,m['brass'],1,14,6)
            box(sigil,'Crossbar',(0,0,-.411),(1.442,.071,.05),m['brass'],.009)
        box(sigil,'Legend',(0,0,-.535),(1.161,.161,.264),m['iron'],.027)
    road_sign = root(ctx,'road_sign',(-1.270,49.54,2.516),-28.4)
    road_sign.scale = (1.042,1.014,1.123)
    cyl(road_sign,'Red rim',(0,0,0),.226,.065,m['red'],FRONT,.009,24)
    cyl(road_sign,'Blue enamel',(0,-.038,0),.178,.016,m['blue'],FRONT,n=24)
    box(road_sign,'Stripe',(0,-.051,0),(.043,.015,.367),m['red'],.003,(0,-.738,0))
    box(road_sign,'Tab',(.143,0,.27),(.339,.043,.108),m['sash'],.005)
    oval = root(ctx,'sign_gate',(-.130,51.983,3.233),.22)
    oval.scale = (1.012,.993,1.079)
    tube(oval,'Hanger',[(-.52,0,.208),(0,0,.208),(0,0,0)],.033,m['iron'])
    ball(oval,'Enamel oval',(0,0,0),(.428,.095,.361),m['wine'])
    ring(oval,'Gilt edge',(0,-.048,0),.161,.021,m['brass'],1)
    lion = mount('sculpture',20.557,2.732,8.071)
    lion.scale = (.875,.900,1.116)
    box(lion,'Corbel',(0,-.115,.064),(.442,.234,.126),m['threshold'],.022)
    for x,y,z,dims in [(0,-.146,.32,(.441,.253,.514)),(0,-.153,.582,(.421,.274,.359)),
                        (0,-.316,.546,(.237,.209,.162)),(0,-.391,.574,(.122,.107,.092))]:
        ball(lion,'Lion',(x,y,z),dims,m['copper'])
    for s in (-1,1):
        ball(lion,'Ear',(s*.139,-.17,.703),(.116,.088,.111),m['copper'])
        ball(lion,'Eye',(s*.091,-.273,.617),(.04,.04,.041),m['brass'])
        tube(lion,'Paw',[(s*.161,-.19,.384),(s*.204,-.297,.26),(s*.176,-.345,.214)],
             .057,m['copper'])
    ring(lion,'Ring',(0,-.402,.378),.131,.024,m['brass'],1)
    # (street station, sill height, projection, length/depth/height scales)
    for key,specs in [
        ('flowers_high',[(58.605,9.535,.330,1.450,1.298,1.367),
                         (53.659,8.329,.370,1.109,1.125,1.054),
                         (44.570,7.440,.354,1.209,1.282,1.331)]),
        ('flowers_row',[(62.118,6.705,.402,1.223,1.127,.889),
                        (60.771,6.893,.236,1.157,.720,.913),
                        (59.152,6.712,.467,1.164,.928,.989),
                        (55.645,6.789,.351,1.208,1.306,.854)]),
        ('flowers_mid',[(53.37,4.721,.392,1.03,1,.95),(51.83,4.72,.387,1.03,1,.95),
                        (46.01,4.51,.381,.88,1,.88)]),
        ('flowers_low',[(54.324,.760,.454,1.116,1.040,1.038),
                        (52.481,.649,.389,1.050,.997,1.037),
                        (47.148,1.001,.312,.948,.968,1.132),
                        (45.042,.978,.309,.887,.944,.998)])]:
        g = mount(key,specs[0][0],0)
        for i,(y,z,reach,w,d,h) in enumerate(specs):
            trough = street.flowerbox(g,m,(specs[0][0]-y,-reach,z),1.485,blooms=11,
                                      seed=i+135,reach=(reach+.009)/d)
            trough.scale = (w,d,h)
            if key=='flowers_high':
                trough.rotation_euler.z = (.086,.036,-.065)[i]


def souvenirs(ctx,m):
    rng = random.Random(178)
    for key,x,y,yaw,h,width,low,scale in [
        ('rack_right',7.678,18.174,-5.8,1.683,.469,.661,(.962,.915,.933)),
        ('rack_center',7.728,20.164,-32.2,1.503,.298,.679,(1.123,1.095,1)),
        ('rack_left',7.588,22.802,-31.0,1.645,.621,.762,(.958,.916,1)),
    ]:
        g = root(ctx,key,(x,y,WALK),yaw)
        g.scale = scale
        street.souvenir_rack(g,m,(0,0,0),width=width,height=h,tier_base=low,
                             tripod=key=='rack_left',marker=key=='rack_right',rng=rng)


def bicycle(ctx,m):
    g = root(ctx,'bicycle',(5.649,27.954,0),91)
    g.scale = (.969,1.155,.984)
    for s in (-1,1):
        x = .544*s
        ring(g,'Tyre',(x,0,.343),.319,.026,m['ink'],1,44)
        ring(g,'Rim',(x,0,.343),.292,.012,m['pewter'],1,36,6)
        cyl(g,'Hub',(x,0,.343),.036,.146,m['iron'],FRONT,n=12)
        for j in range(18):
            a = tau*j/18
            tube(g,'Spoke',[(x,.041*(-1)**j,.343),(x+.291*cos(a),0,.343+.291*sin(a))],.002,m['zinc'],5)
        for j in (-1,1):
            tube(g,'Stay',[(x,j*.061,.343),(x*.737,j*.027,.809)],.015,m['iron'])
    for path in [[(-.544,.343),(-.124,.319),(.374,.729),(-.237,.77),(-.544,.343)],
                 [(-.124,.319),(-.259,.917)],[(.544,.343),(.342,.861),(.322,1.079)]]:
        tube(g,'Brazed tube',[(x,0,z) for x,z in path],.022,m['iron'])
    ring(g,'Chain wheel',(-.124,-.036,.319),.089,.013,m['zinc'],1,18)
    ball(g,'Leather saddle',(-.269,0,.93),(.283,.165,.074),m['ink'])
    tube(g,'Handlebar',[(.241,-.25,1.024),(.328,-.204,1.08),(.322,0,1.079),
          (.328,.204,1.08),(.241,.25,1.024)],.016,m['pewter'])
    for s in (-1,1):
        cyl(g,'Grip',(.241,s*.23,1.024),.023,.132,m['ink'],FRONT,n=10)
    box(g,'Rear carrier',(-.521,0,.723),(.442,.219,.045),m['iron'],.009)
    for s in (-1,1):
        box(g,'Pannier',(-.491,.139*s,.569),(.339,.132,.288),m['ink'],.044)
        box(g,'Pannier flap',(-.491,.14*s,.702),(.35,.146,.061),m['wood'],.019)
        tube(g,'Brake cable',[(.33,.25*s,1.08),(.415,.147*s,.966),(.31,0,.804)],.006,m['ink'],5)
    tube(g,'Stand',[(-.09,.013,.352),(-.16,.201,.014)],.011,m['zinc'])
    plate = street.group(g,'Wheel advertisement',(-.524,-.064,.341),(0,.22,-1.074))
    box(plate,'Yellow panel',(0,0,0),(.369,.036,.376),m['sun'],.014)
    street.lettering(plate,m,'7',.209,.206,color='ink',y=-.022)


def furniture_placement(parent, at, adjustment):
    """Place each assembly in surveyed metres, keeping its fitted dimensions."""
    dx,dy,dz,turn,sx,sy,sz = adjustment
    placement = street.group(parent,'Furniture placement',at)
    frame = Matrix.LocRotScale(parent.location,parent.rotation_euler.to_quaternion(),parent.scale)
    origin = frame @ Vector(at)
    translation = Matrix.Translation(origin+Vector((dx,dy,min(0,dz))))
    stretch = Matrix.Diagonal((sx,sy,sz,1))
    local = frame.inverted() @ translation @ Matrix.Rotation(turn,4,'Z') @ stretch
    placement.matrix_parent_inverse = local @ Matrix.Translation(-origin) @ frame
    return placement


def bistro(ctx,m):
    # Individual chair offsets from each group origin. Heights include the
    # arched back. The folded seats leave the passage between tubs clear.
    layouts = [
        ('chairs_near',5.265,10.29,(.099,.195,.873,.341,.207),[
            (.428,.35,-2.054,1.16,.878,.948,1.),
            (.034,.258,.57,.11,.924,.984,.987),
            (-.219,-.359,2.758,1.17,1.018,1.104,1.001)],[
            (-.0749,-.0819,.0090,.1805,.9919,1.0331,1.0423),
            (-.0819,-.1334,-.0073,.0080,.9705,1.0577,.9460),
            (.0267,.0522,-.0087,-.0883,.9658,1.0015,1.0266),
            (-.0064,-.0083,.0026,-.0689,1.0728,.9558,1.0004)]),
        ('chairs_mid',5.228,12.742,(.019,-.057,.850,.357,.055),[
            (.304,.12,-.787,1.16,.905,1.036,1.036),
            (.026,.428,-.479,.14,.996,1.028,1.007),
            (-.452,.088,-.71,1.064,.926,1.043,1.009),
            (-.355,-.317,.06,.16,1.002,1.093,1.078)],[
            (-.0112,-.0006,-.0022,.1901,1.1276,1.1282,1.0294),
            (.0388,.0154,-.0021,-.0088,1.0649,.9987,1.0035),
            (.0266,.0764,.0026,.0270,.9936,.9536,.9968),
            (.0195,-.0175,.0025,-.0476,1.0862,.9967,.9832),
            (-.0092,-.0243,.0013,-.0219,.9872,1.0578,.9991)]),
        ('chairs_far',5.409,15.867,(.023,.083,.827,.31,-.14),[
            (.031,-.394,-.458,1.23,.970,.901,.908),
            (-.337,.095,-.095,.15,.954,1.082,.992),
            (.001,.434,-.049,.17,.964,1.109,1.044)],[
            (.0169,-.0289,-.0036,.0194,1.1105,1.0362,.9935),
            (.0486,.0074,-.0017,.0340,1.0282,1.0061,.9982),
            (-.0095,.0071,-.0030,.0114,.9779,.9634,.9976),
            (-.0541,-.0163,-.0014,.0867,1.1325,1.0935,.9617)]),
        ('cafe_far',4.739,53.31,(-.017,.133,.773,.336,.007),[
            (.369,.014,-.697,1.16,.848,1.004,1.015),
            (-.086,.38,1.006,1.16,.952,.994,.996),
            (-.023,-.381,2.952,1.16,.901,1.,1.)],[
            (-.0111,-.0006,-.0083,.0218,.9980,.9850,1.0045),
            (-.0115,-.0513,-.0071,-.1117,1.0425,.9896,1.0036),
            (-.0895,.0404,.0079,.1497,1.0724,.9766,1.0681),
            (.0067,.0011,-.0024,.0205,1.0046,.9980,.9796)])]
    for key,x,y,(tx,ty,h,radius,turn),seats,adjustments in layouts:
        g = root(ctx,key,(x,y,0))
        if key=='cafe_far':
            g.scale = (.674,.681,.841)
        placement = furniture_placement(g,(tx,ty,0),adjustments[0])
        table = street.bistro_table(placement,m,(0,0,0),radius=radius,height=h,
                                   finish='japanned',menu=key in ('chairs_far','chairs_mid'))
        table.rotation_euler.z = turn
        for (u,v,a,tilt,back,sx,sy),adjustment in zip(seats,adjustments[1:]):
            placement = furniture_placement(g,(u,v,0),adjustment)
            chair = street.bistro_chair(placement,m,(0,0,0),yaw=a,tilt=tilt,height=back,
                                        finish='japanned',perforated=key!='cafe_far',straps=.91)
            chair.scale.x,chair.scale.y = sx,sy


def tubs(ctx,m):
    for j,(x,y,angle,w,h,crown,growth) in enumerate([
            (4.109,16.36,-6,.594,.431,.652,.511),
            (4.152,13.203,-5,.619,.438,.67,.542),
            (4.194,9.568,-4,.659,.449,.742,.568),
            (5.684,9.478,1,.681,.446,.748,.646)]):
        g = root(ctx,'planter_'+str(j+1),(x,y,0),angle)
        street.planter(g,m,(0,0,0),w,w,h,crown=crown,growth=growth,seed=31+j,
                       offset=((.006,-.019,.026,.042)[j],0),roughness=.116,
                       lobes=.153,leaf_size=.84,leaves=11100,board_variation=.086)
    g = root(ctx,'planter_left',(-1.952,28.388,.031),6.72)
    g.scale = (.992,.954,1.05)
    street.planter(g,m,(0,0,0),1.1,1.019,.687,crown=.975,growth=.553,
                   flowers=True,finish='threshold',leaves=1400)


def build(ctx):
    m = finishes(ctx)
    daylight(ctx)
    road(ctx,m)
    continuation(ctx,m)
    shops(ctx,m)
    backdrop(ctx,m)
    wall_fittings(ctx,m)
    pots = root(ctx,'sunflowers',(7.928,13.618,.779),-93)
    pots.scale = (1.018,.914,1.026)
    street.sunflower_row(pots,m,(0,0,0))
    souvenirs(ctx,m)
    bicycle(ctx,m)
    bistro(ctx,m)
    tubs(ctx,m)

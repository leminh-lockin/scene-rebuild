"""Original procedural benchmark. Run: blender -b -P blender/make_benchmark.py -- SCENE OUT_RGB OUT_TRUTH

Only OUT_RGB/<scene>.png may be shown to the reconstructor. Everything in OUT_TRUTH is for scoring.
Ground truth comes from ray casts against the evaluated scene, not from render passes, so its
meaning is exact: depth is camera-space z through the pixel centre.
"""
import json
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

W, H = 960, 720


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.world = bpy.data.worlds.new("World")
    return s


def material(name, color, rough=0.7, metal=0.0, kind=None, color2=None, scale=6.0, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    if kind:
        co = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        nt.links.new(co.outputs["Object"], mp.inputs[0])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*color, 1)
        ramp.color_ramp.elements[1].color = (*(color2 or [c * 0.6 for c in color]), 1)
        if kind == "wood":
            t = nt.nodes.new("ShaderNodeTexWave")
            t.inputs["Distortion"].default_value = 5
            t.inputs["Scale"].default_value = scale
        elif kind == "checker":
            t = nt.nodes.new("ShaderNodeTexChecker")
            t.inputs["Scale"].default_value = scale
        elif kind == "brick":
            t = nt.nodes.new("ShaderNodeTexBrick")
            t.inputs["Scale"].default_value = scale
        else:
            t = nt.nodes.new("ShaderNodeTexNoise")
            t.inputs["Scale"].default_value = scale
        nt.links.new(mp.outputs[0], t.inputs["Vector"])
        nt.links.new(t.outputs["Fac"], ramp.inputs[0])
        nt.links.new(ramp.outputs[0], b.inputs["Base Color"])
    return m


def box(name, size, loc, mat, rot=0.0, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=(0, 0, rot))
    o = bpy.context.object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        mod = o.modifiers.new("Bevel", "BEVEL")
        mod.width, mod.segments = bevel, 3
        bpy.ops.object.modifier_apply(modifier=mod.name)
    o.data.materials.append(mat)
    return o


def cyl(name, r, h, loc, mat, r2=None, verts=40):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=r if r2 is None else r2,
                                    depth=h, location=loc)
    o = bpy.context.object
    o.name = name
    o.data.materials.append(mat)
    return o


def ball(name, r, loc, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=48, ring_count=24, location=loc)
    o = bpy.context.object
    o.name = name
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    return o


def join(name, objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    objs[0].name = name
    return objs[0]


def area(loc, target, size, power, color=(1, 1, 1)):
    d = bpy.data.lights.new("Area", "AREA")
    d.size, d.energy, d.color = size, power, color
    o = bpy.data.objects.new("Area", d)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def camera(loc, target, fov_deg):
    d = bpy.data.cameras.new("SourceCamera")
    d.sensor_fit, d.angle = "HORIZONTAL", math.radians(fov_deg)
    d.clip_start = 0.02
    o = bpy.data.objects.new("SourceCamera", d)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = o
    return o


def scene_shapes():
    box("ground", (8, 8, .1), (0, 0, -.05), material("g", (.55, .5, .42), kind="checker", color2=(.4, .37, .33), scale=1.5))
    box("wall_back", (8, .1, 4), (0, 3, 2), material("w", (.35, .5, .6), kind="noise", color2=(.3, .42, .52)))
    box("cube", (.9, .9, .9), (-1.0, .9, .45), material("c", (.75, .2, .12), kind="wood", scale=2), rot=.5, bevel=.03)
    ball("sphere", .5, (.35, .2, .5), material("s", (.12, .45, .25), .35, kind="noise", color2=(.25, .65, .3)))
    cyl("cylinder", .35, 1.3, (1.35, 1.2, .65), material("cy", (.85, .65, .15), .5))
    cyl("cone", .4, .8, (-.35, -.5, .4), material("co", (.35, .25, .65), .6), r2=.02)
    area((-3, -3, 4), (0, 0, 0), 1.5, 350, (1, .92, .8))
    area((3, -2, 3), (0, 1, 0), 2, 90, (.7, .8, 1))
    camera((.3, -4.4, 2.0), (.1, .6, .55), 50)
    return ["cube", "sphere"]


def scene_room():
    wood = material("wood", (.42, .24, .12), .45, kind="wood", color2=(.25, .13, .06), scale=1.2)
    dark = material("dark", (.12, .08, .06), .5)
    fabric = material("fabric", (.10, .28, .32), .95, kind="noise", color2=(.07, .2, .24), scale=30)
    box("ground", (6, 6, .1), (0, 0, -.05), material("floor", (.62, .45, .3), .5, kind="wood", color2=(.5, .34, .21), scale=.9))
    box("wall_back", (6, .1, 3), (0, 3, 1.5), material("wb", (.78, .7, .6), .9))
    box("wall_left", (.1, 6, 3), (-2.6, 0, 1.5), material("wl", (.62, .42, .34), .9))
    box("rug", (2.6, 1.7, .02), (.15, .6, .01), material("rug", (.6, .15, .13), 1, kind="checker", color2=(.75, .6, .45), scale=5))
    s = [box("s", (1.9, .85, .42), (.35, 2.25, .26), fabric, bevel=.06), box("s", (1.9, .25, .55), (.35, 2.6, .66), fabric, bevel=.07),
         box("s", (.24, .85, .3), (-.52, 2.25, .6), fabric, bevel=.06), box("s", (.24, .85, .3), (1.22, 2.25, .6), fabric, bevel=.06)]
    join("sofa", s)
    t = [box("t", (1.1, .6, .06), (.2, .75, .45), wood, bevel=.01)]
    t += [box("t", (.06, .06, .42), (.2 + x * .48, .75 + y * .23, .21), wood) for x in (-1, 1) for y in (-1, 1)]
    join("table", t)
    cyl("vase", .09, .28, (.42, .72, .62), material("vase", (.1, .25, .6), .2), r2=.05)
    c = [box("c", (.5, .5, .06), (0, 0, .45), wood), box("c", (.5, .05, .55), (0, .23, .75), wood)]
    c += [box("c", (.05, .05, .44), (x * .21, y * .21, .22), dark) for x in (-1, 1) for y in (-1, 1)]
    ch = join("chair", c)
    ch.rotation_euler[2], ch.location = 2.4 - math.pi, Vector((-1.25, .35, .45))
    cab = [box("k", (.45, 1.0, 1.5), (-2.3, 1.9, .75), dark, bevel=.01)]
    cab += [box("k", (.02, .9, .4), (-2.07, 1.9, .3 + i * .47), wood) for i in range(3)]
    join("cabinet", cab)
    metal = material("metal", (.7, .6, .35), .3, .9)
    join("lamp", [cyl("l", .16, .03, (1.75, 2.3, .015), metal), cyl("l", .018, 1.5, (1.75, 2.3, .76), metal),
                  cyl("l", .22, .3, (1.75, 2.3, 1.6), material("shade", (1, .82, .55), .9, emit=1.6), r2=.13)])
    join("picture", [box("p", (.95, .04, .65), (.3, 2.94, 1.75), dark), box("p", (.85, .02, .55), (.3, 2.915, 1.75),
                     material("art", (.9, .5, .2), kind="noise", color2=(.1, .3, .5), scale=3))])
    ball("ball", .17, (1.25, .2, .17), material("ball", (.9, .55, .1), .4))
    area((2.6, -2.2, 2.7), (-.3, 1.5, .4), 1.4, 170, (1, .93, .82))
    area((-1, -2.5, 2.8), (0, 2, 1), 2, 60, (.75, .85, 1))
    camera((.75, -2.9, 1.75), (-.15, 1.4, .7), 58)
    return ["chair", "ball", "table"]


def building(name, x, y, w, d, floors, wall, rng, side):
    h = floors * 1.0
    parts = [box("b", (w, d, h), (x, y, h / 2), wall)]
    glass = material("glass", (.08, .12, .18), .15)
    lit = material("lit", (1, .72, .35), .5, emit=1.4)
    trim = material("trim", (.3, .29, .28), .7)
    n = max(2, int(d / .8))
    fx = x + side * w / 2
    for f in range(floors):
        for i in range(n):
            yy = y - d / 2 + (i + .5) * d / n
            m = lit if rng.random() < .25 else glass
            parts.append(box("b", (.05, .42, .55), (fx, yy, f + .55), m))
            parts.append(box("b", (.12, .5, .05), (fx, yy, f + .25), trim))
        for i in range(max(1, int(w / .8))):
            k = max(1, int(w / .8))
            parts.append(box("b", (.42, .05, .55), (x - w / 2 + (i + .5) * w / k, y - d / 2, f + .55), glass))
    parts.append(box("b", (w + .15, d + .15, .15), (x, y, h), trim))
    join(name, parts)


def scene_street():
    rng = random.Random(7)
    box("ground", (40, 60, .1), (0, 20, -.05), material("road", (.16, .16, .18), .8, kind="noise", color2=(.12, .12, .13), scale=4))
    pave = material("pave", (.42, .4, .38), .9, kind="checker", color2=(.36, .35, .33), scale=2)
    for s in (-1, 1):
        box(f"sidewalk_{'l' if s < 0 else 'r'}", (1.4, 50, .12), (s * 2.7, 18, .06), pave)
    cols = [(.5, .28, .2), (.55, .5, .4), (.3, .35, .4), (.6, .42, .3)]
    for s in (-1, 1):
        y = -1.0
        for i in range(5):
            d, fl = rng.uniform(3, 4.6), rng.randint(3, 7)
            wall = material(f"bw{s}{i}", rng.choice(cols), .9, kind="noise", scale=5)
            building(f"building_{'l' if s < 0 else 'r'}{i}", s * 5.0, y + d / 2 + 2, 3.2, d, fl, wall, rng, -s)
            y += d + .3
    box("building_end", (9, 3, 8), (0, 27, 4), material("end", (.35, .33, .4), .9, kind="brick", scale=1))
    paint = material("paint", (.55, .1, .08), .3, .2)
    tyre = material("tyre", (.03, .03, .03), .9)
    car = [box("v", (1.0, 2.2, .45), (1.2, 6.0, .45), paint, bevel=.08), box("v", (.85, 1.2, .38), (1.2, 6.1, .82), material("cab", (.08, .1, .13), .15), bevel=.1)]
    for x in (-1, 1):
        for y in (-1, 1):
            w = cyl("v", .22, .16, (1.2 + x * .46, 6 + y * .7, .22), tyre)
            w.rotation_euler[1] = math.pi / 2
            bpy.ops.object.transform_apply(rotation=True, location=False, scale=False)
            car.append(w)
    join("car", car)
    crate = material("crate", (.5, .33, .16), .8, kind="wood", scale=2)
    box("crate", (.7, .7, .7), (-2.45, 3.4, .47), crate, rot=.3)
    cyl("barrel", .28, .8, (-1.5, 4.9, .4), material("barrel", (.1, .3, .4), .4, .4))
    metal = material("pole", (.1, .1, .11), .4, .8)
    join("streetlamp", [cyl("p", .05, 3.2, (2.2, 4.2, 1.7), metal), box("p", (.7, .08, .06), (1.9, 4.2, 3.3), metal),
                        ball("p", .13, (1.6, 4.2, 3.2), material("bulb", (1, .8, .5), emit=4))])
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy, sun.color, sun.angle = 2.2, (1, .78, .55), .03
    o = bpy.data.objects.new("Sun", sun)
    bpy.context.collection.objects.link(o)
    o.rotation_euler = (math.radians(52), 0, math.radians(28))
    bg = bpy.context.scene.world
    bg.use_nodes = True
    bg.node_tree.nodes["Background"].inputs[0].default_value = (.42, .5, .68, 1)
    bg.node_tree.nodes["Background"].inputs[1].default_value = .75
    camera((-.3, -2.2, 1.9), (.15, 8, 1.75), 62)
    return ["car", "crate"]


def cycles(scene, samples):
    scene.render.engine = "CYCLES"
    scene.cycles.samples, scene.cycles.seed = samples, 0
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"
    if os.environ.get("SR_GPU") == "1":
        p = bpy.context.preferences.addons["cycles"].preferences
        for t in ("OPTIX", "CUDA"):
            try:
                p.compute_device_type = t
                p.get_devices()
                for d in p.devices:
                    d.use = d.type == t
                if any(d.use for d in p.devices):
                    scene.cycles.device = "GPU"
                    print("RENDER_DEVICE", t)
                    return
            except TypeError:
                pass
    print("RENDER_DEVICE CPU")


def render(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def cam_to_world_cv(cam):
    bpy.context.view_layer.update()
    return np.array(cam.matrix_world) @ np.diag([1., -1., -1., 1.])


def truth(cam, names):
    s = bpy.context.scene
    T = cam_to_world_cv(cam)
    f = W / 2 / math.tan(cam.data.angle / 2)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    depth = np.full((H, W), np.inf, np.float32)
    ids = np.full((H, W), -1, np.int16)
    nrm = np.zeros((H, W, 3), np.float32)
    o = Vector(T[:3, 3])
    R = Matrix(T[:3, :3].tolist())
    for v in range(H):
        for u in range(W):
            c = Vector(((u + .5 - W / 2) / f, (v + .5 - H / 2) / f, 1.0))
            d = R @ c
            hit, loc, n, _, ob, _ = s.ray_cast(dg, o, d.normalized())
            if hit:
                depth[v, u] = (loc - o).dot(d) / d.length_squared
                ids[v, u] = names.index(ob.name)
                nrm[v, u] = n
    return dict(depth=depth, ids=ids, normals=nrm, cam_to_world=T,
                K=np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]))


def main():
    name, out_rgb, out_truth = sys.argv[sys.argv.index("--") + 1:][:3]
    scene = reset()
    fn = globals().get(f"scene_{name}")
    if fn is None:                       # scenes written by the independent evaluator
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import importlib
        held = importlib.import_module(name.split("_")[0] + "_scenes")
        fn = lambda: held.SCENES[name](sys.modules[__name__])
    removable = fn()
    os.makedirs(out_rgb, exist_ok=True)
    out_truth = os.path.join(out_truth, name)
    os.makedirs(out_truth, exist_ok=True)
    cycles(scene, 128)
    cam = scene.camera
    names = [o.name for o in scene.objects if o.type == "MESH"]
    render(os.path.join(os.path.abspath(out_rgb), f"{name}.png"))
    np.savez_compressed(f"{out_truth}/source.npz", **truth(cam, names))
    base = cam.matrix_world.copy()
    dist = 0.1 * float(np.median(np.load(f"{out_truth}/source.npz")["depth"][H // 3:, :]))
    views = {"left": (-dist, 0, 0), "right": (dist, 0, 0), "up": (0, dist, 0), "far_right": (2.5 * dist, .5 * dist, 0)}
    for v, t in views.items():
        cam.matrix_world = base @ Matrix.Translation(t)
        bpy.context.view_layer.update()
        render(os.path.abspath(f"{out_truth}/view_{v}.png"))
        np.savez_compressed(f"{out_truth}/view_{v}.npz", **truth(cam, names))
    cam.matrix_world = base
    for r in removable:
        o = bpy.data.objects[r]
        o.hide_render = o.hide_viewport = True
        bpy.context.view_layer.update()
        render(os.path.abspath(f"{out_truth}/remove_{r}.png"))
        np.savez_compressed(f"{out_truth}/remove_{r}.npz", **truth(cam, names))
        o.hide_render = o.hide_viewport = False
    json.dump({"scene": name, "objects": names, "removable": removable, "views": views,
               "blender": bpy.app.version_string, "resolution": [W, H], "view_transform": "Standard",
               "transforms": {n: np.array(bpy.data.objects[n].matrix_world).tolist() for n in names}},
              open(f"{out_truth}/meta.json", "w"), indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f"{out_truth}/truth.blend"))
    print("BENCHMARK_OK", name, len(names))


main()

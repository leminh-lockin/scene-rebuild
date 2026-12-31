"""Contact sheet of GLB assets from 4 sides: blender -b -P production/turntable.py -- out.png a.glb [b.glb ...] (Eevee-free, CPU or GPU Cycles)"""
import math
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
out, glbs = args[0], args[1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
row = 0
for g in glbs:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=g)
    new = [o for o in set(bpy.data.objects) - before]
    mesh = [o for o in new if o.type == "MESH"]
    pts = [o.matrix_world @ Vector(c) for o in mesh for c in o.bound_box]
    lo, hi = Vector(map(min, zip(*pts))), Vector(map(max, zip(*pts)))
    k = 1 / max(hi - lo)
    root = bpy.data.objects.new("root", None)
    s.collection.objects.link(root)
    for o in new:
        if o.parent is None:
            o.parent = root
    root.scale = (k,) * 3
    root.location = -(lo + hi) / 2 * k
    for i in range(4):
        e = bpy.data.objects.new("spot", None)
        s.collection.objects.link(e)
        c = bpy.data.collections.new(f"{row}")
        for o in [root, *new]:
            if o.name not in c.objects:
                c.objects.link(o)
        e.instance_type, e.instance_collection = "COLLECTION", c
        e.rotation_euler = (0, 0, math.radians(35 + 90 * i))
        e.location = (i * 1.35, 0, -row * 1.25)
        e.rotation_euler.rotate_axis("X", 0)
    for o in [root, *new]:
        for c in list(o.users_collection):
            if c == s.collection:
                c.objects.unlink(o)
    row += 1
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
s.collection.objects.link(cam)
s.camera = cam
cam.data.type = "ORTHO"
cam.data.ortho_scale = 5.5 if 5.5 / 4 > 1 else row * 1.25
cam.location = (2.025, -20, 7.3 - (row - 1) * 0.625)
cam.rotation_euler = (math.radians(70), 0, 0)
w = bpy.data.worlds.new("w")
s.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.85, 0.9, 1)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy, sun.data.angle = 2.5, 0.3
sun.rotation_euler = (0.7, 0.3, 0.5)
s.collection.objects.link(sun)
s.render.engine = "CYCLES"
s.cycles.samples, s.cycles.use_denoising = 24, True
s.render.threads_mode, s.render.threads = "FIXED", 8
s.view_settings.view_transform = "Standard"
s.render.resolution_x, s.render.resolution_y = 1280, int(1280 / 5.5 * 1.25 * row * 1.02)
s.render.filepath = out
bpy.ops.render.render(write_still=True)

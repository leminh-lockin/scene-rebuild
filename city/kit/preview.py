"""Night preview of any part of the kit.

    blender -b --factory-startup -P city/kit/preview.py -- MODULE FUNCTION out.png [key=value ...]
    blender -b --factory-startup -P city/kit/preview.py -- tower sheet out.png      all families
    blender -b --factory-startup -P city/kit/preview.py -- tower group out.png      30 towers

Keys for the picture: size=1600x900 samples=48 gpu=1 yaw=28 (degrees); others go to the function.
"""
from __future__ import annotations

import ast
import importlib
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from city.kit import mats  # noqa: E402

GROUPS = ("windows", "signs", "street", "accent", "key", "sky")


def scene_setup(size, samples, gpu):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.view_settings.view_transform = "Standard"
    if gpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        for dev in prefs.devices:
            dev.use = dev.type != "CPU"
        scene.cycles.device = "GPU"
    for name in GROUPS:
        bpy.context.view_layer.lightgroups.add(name=name)
    world = scene.world = bpy.data.worlds.new("night")
    world.use_nodes = True
    world.lightgroup = "sky"
    nodes, links = world.node_tree.nodes, world.node_tree.links
    coords = nodes.new("ShaderNodeTexCoord")
    split = nodes.new("ShaderNodeSeparateXYZ")
    links.new(coords.outputs["Generated"], split.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    links.new(split.outputs["Z"], ramp.inputs[0])
    stops = ramp.color_ramp.elements
    stops[0].position, stops[0].color = 0.0, (0.070, 0.105, 0.19, 1)
    stops[1].position, stops[1].color = 0.6, (0.006, 0.010, 0.028, 1)
    stops.new(0.12).color = (0.030, 0.052, 0.115, 1)
    links.new(ramp.outputs[0], nodes["Background"].inputs[0])
    key = bpy.data.objects.new("key", bpy.data.lights.new("key", "SUN"))
    key.data.energy, key.data.color, key.data.angle = 0.45, (0.62, 0.74, 1.0), 0.02
    key.rotation_euler = (math.radians(58), 0, math.radians(-40))
    key.lightgroup = "key"
    scene.collection.objects.link(key)
    return scene


def add_ground(scene, half=6000.0):
    me = bpy.data.meshes.new("ground")
    me.from_pydata([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)], [],
                   [[0, 1, 2, 3]])
    me.materials.append(mats.ground("street"))
    ob = bpy.data.objects.new("ground", me)
    ob.lightgroup = "street"
    scene.collection.objects.link(ob)


def camera(scene, eye, target, fov):
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.angle = math.radians(fov)
    cam.data.clip_end = 20000
    cam.location = eye
    cam.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam


def place(scene, ob, xy=(0.0, 0.0), yaw=0.0):
    ob.location = (*xy, 0.0)
    ob.rotation_euler.z = yaw
    scene.collection.objects.link(ob)
    return ob


def sheet(scene, tower, lod):
    spec = {"slab": (38, 34, 18, "dark", "warm"), "glass": (46, 30, 28, "glass", "cool"),
            "deco": (44, 32, 28, "concrete", "warm"), "stepped": (32, 34, 26, "white", "warm"),
            "twist": (50, 30, 30, "dark", "white"), "spire": (52, 30, 30, "glass", "teal"),
            "block": (20, 34, 20, "concrete", "mixed"), "podium": (16, 48, 30, "dark", "mixed"),
            "old_roof": (3, 26, 18, "wood", "warm")}
    x = 0.0
    for i, (family, (floors, w, d, body, window)) in enumerate(spec.items()):
        x += w / 2
        place(scene, tower.tower(family, floors, w, d, body, window, 0.5, seed=i, lod=lod), (x, 0))
        x += w / 2 + 13
    total = x - 13
    camera(scene, (total / 2 - 90, -470, 150), (total / 2, 0, 78), 53)


def group(scene, tower, lod):
    """Two rows of towers on each side of a street, and a skyline behind."""
    rng = random.Random(5)
    kinds = ["slab", "glass", "deco", "stepped", "twist", "spire", "block"]
    spots = [(side * 34, y, 0) for y in (-10, 45, 100, 160, 225) for side in (-1, 1)]
    spots += [(side * rng.uniform(80, 105), y, 1) for y in (15, 90, 170, 260) for side in (-1, 1)]
    spots += [(x + rng.uniform(-14, 14), rng.uniform(320, 520), 2) for x in range(-270, 280, 45)]
    spots = spots[:30]
    for i, (x, y, row) in enumerate(spots):
        family = ("podium", "old_roof")[i // 2 % 2] if i in (0, 3, 4, 7) else kinds[(i * 3 + row) % 7]
        floors = {0: rng.randint(14, 30), 1: rng.randint(26, 46), 2: rng.randint(32, 70)}[row]
        if family in ("twist", "spire") and row < 2:
            floors += 14
        if family == "podium":
            floors = 9
        if family == "old_roof":
            floors = 3
        body = rng.choice(("dark", "dark", "glass", "glass", "concrete", "white", "green"))
        if family == "old_roof":
            body = "wood"
        window = rng.choice(("warm", "warm", "warm", "white", "cool", "mixed", "mixed", "teal"))
        w, d = rng.uniform(24, 34), rng.uniform(22, 32)
        ob = tower.tower(family, floors, w, d, body, window, rng.uniform(0.3, 0.7), seed=i, lod=lod)
        yaw = math.copysign(math.pi / 2, -x) if row == 0 else rng.uniform(-0.25, 0.25)
        place(scene, ob, (x, y), yaw)
    camera(scene, (6, -175, 105), (0, 130, 52), 62)


def frame_one(scene, obs, yaw):
    pts = [ob.matrix_world @ Vector(c) for ob in obs for c in ob.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    mid, size = (lo + hi) / 2, max((hi - lo).length, 2.0)
    a = math.radians(yaw)
    eye = mid + Vector((-math.sin(a) * size * 1.5, -math.cos(a) * size * 1.5, size * 0.45))
    camera(scene, eye, mid, 42)


def main(argv):
    module_name, function, out = argv[:3]
    kw = {}
    for item in argv[3:]:
        k, v = item.split("=", 1)
        try:
            kw[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            kw[k] = v
    size = tuple(map(int, str(kw.pop("size", "1600x900")).split("x")))
    samples, gpu, yaw = kw.pop("samples", 32), kw.pop("gpu", 0), kw.pop("yaw", 28)
    scene = scene_setup(size, samples, gpu)
    module = importlib.import_module(f"city.kit.{module_name}")
    add_ground(scene)
    if function in ("sheet", "group"):
        {"sheet": sheet, "group": group}[function](scene, module, kw.get("lod", 1))
    else:
        ob = place(scene, getattr(module, function)(**kw))
        bpy.context.view_layer.update()
        frame_one(scene, [ob], yaw)
    scene.render.filepath = str(Path(out).resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:])

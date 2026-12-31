"""Inside Blender: camera pose, intrinsics, median depth and free orbit radius of a finished scene -> JSON.

blender -b scene.blend -P production/camera_of.py -- out.json [yaw ...]"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

out, yaws = sys.argv[sys.argv.index("--") + 1], [float(y) for y in sys.argv[sys.argv.index("--") + 2:]]
s = bpy.context.scene
cam = s.objects.get("InputCamera") or s.camera
s.camera = cam
W, H = s.render.resolution_x, s.render.resolution_y
fr = np.array(cam.data.view_frame(scene=s))
x, y = fr[:, 0] / -fr[:, 2], fr[:, 1] / fr[:, 2]
l, r, t, b = x.min(), x.max(), y.min(), y.max()
K = [[W / (r - l), 0, -l * W / (r - l)], [0, H / (b - t), -t * H / (b - t)], [0, 0, 1]]
T = np.array(cam.matrix_world.normalized()) @ np.diag([1, -1, -1, 1])
dg = bpy.context.evaluated_depsgraph_get()
o, z, clip, cut = Vector(T[:3, 3]), [], cam.data.clip_start, set()
for v in np.linspace(.01, .99, 60):
    for u in np.linspace(.01, .99, 90):
        d = np.array([l + u * (r - l), t + v * (b - t), 1.0])
        w = Vector(T[:3, :3] @ d)
        w, near = w.normalized(), clip * float(np.linalg.norm(d))
        hit, p, _, _, ob, _ = s.ray_cast(dg, o, w)
        if hit and (p - o).length < near:   # a camera outside the room looks through this wall by its near clip
            cut.add(ob.name)
            hit, p, *_ = s.ray_cast(dg, o + w * near, w)
        if hit:
            z.append((p - o).length / np.linalg.norm(d))
med = float(np.median(z))
pivot = o + Vector(T[:3, 2]) * med
free = {}
for yaw in yaws:
    a = math.radians(yaw)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    line = Vector(R @ np.array(o - pivot))
    n, f = line.normalized(), 1.0
    for lift in (-.15, -.08, 0, .08, .15):   # several heights: a window must not count as a way out
        begin = pivot + Vector((0, 0, lift * med))
        start, gone = begin.copy(), 0.0
        while gone < line.length:
            hit, p, _, _, ob, _ = s.ray_cast(dg, start, n, distance=line.length - gone)
            if not hit:
                break
            gone = (p - begin).length + 1e-3
            if ob.name in cut or sorted(ob.dimensions)[1] > 0.8 * med or ob.get("sr_kind") == "architecture":   # room-sized: a wall
                f = min(f, .9 * gone / line.length)
                break
            start = begin + n * gone
    while cut and f > .4:   # such a camera orbits through furniture: come closer until the view is clear
        eye, block, rays = pivot + line * f, 0, 0
        for v in np.linspace(.03, .97, 14):
            for u in np.linspace(.03, .97, 24):
                w = Vector(R @ T[:3, :3] @ np.array([l + u * (r - l), t + v * (b - t), 1.0])).normalized()
                hit, p, *_ = s.ray_cast(dg, eye, w)
                rays, block = rays + 1, block + (hit and (p - eye).length < .2 * med)
        if block < .05 * rays:
            break
        f -= .04
    free[str(int(yaw))] = f
json.dump({**({"clip_start": clip} if cut else {}), "width": W, "height": H, "K": K, "cam_to_world": T.tolist(), "median_depth": med, "free": free}, open(out, "w"), default=float)
print("CAMERA_OK")

"""Reopen a .blend in a fresh process, report its contents, render and ray-cast views.

blender -b FILE.blend -P blender/render_views.py -- JOB.json
JOB: {"out": dir, "views": [{"name", "translate": [x,y,z] in Blender camera axes, "hide": [ids],
      "move": {id: [dx,dy,dz]}}], "geometry": bool, "samples": int}
"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector


def gpu(sc):
    p = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA"):
        try:
            p.compute_device_type = t
            p.get_devices()
        except TypeError:
            continue
        for d in p.devices:
            d.use = d.type == t
        if any(d.use for d in p.devices):
            sc.cycles.device = "GPU"
            return t
    return "CPU"


def geometry(sc, W, H, f, step=4):
    for ob in sc.objects:
        if ob.get("role") == "shadow":
            ob.hide_viewport = True
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    M = np.array(sc.camera.matrix_world) @ np.diag([1., -1., -1., 1.])
    o, R = Vector(M[:3, 3]), Matrix(M[:3, :3].tolist())
    h, w = H // step, W // step
    z, ids = np.full((h, w), np.inf, np.float32), np.full((h, w), -1, np.int16)
    inferred = np.zeros((h, w), bool)
    names = sorted({ob.get("node_id", ob.name) for ob in sc.objects if ob.type == "MESH"})
    ix = {n: i for i, n in enumerate(names)}
    r = sc.render
    fy = f * r.pixel_aspect_x / r.pixel_aspect_y
    sx, sy = sc.camera.data.shift_x * W, sc.camera.data.shift_y * W * r.pixel_aspect_x / r.pixel_aspect_y
    for v in range(h):
        for u in range(w):
            d = R @ Vector(((u * step + step // 2 + .5 - W / 2 + sx) / f, (v * step + step // 2 + .5 - H / 2 - sy) / fy, 1.0))
            hit, loc, _, _, ob, _ = sc.ray_cast(dg, o, d.normalized())
            if hit:
                z[v, u] = (loc - o).dot(d) / d.length_squared
                ids[v, u] = ix[ob.get("node_id", ob.name)]
                inferred[v, u] = ob.get("provenance") != "observed"
    return dict(depth=z, ids=ids, inferred=inferred, names=names, cam_to_world=M)


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    sc = bpy.context.scene
    out = os.path.abspath(job["out"])
    os.makedirs(out, exist_ok=True)
    dev = gpu(sc) if job.get("gpu", True) else "CPU"
    sc.cycles.samples = job.get("samples", 16)
    sc.cycles.use_denoising = False
    sc.render.image_settings.file_format = "PNG"
    W, H = sc.render.resolution_x, sc.render.resolution_y
    f = sc.camera.data.lens / 36 * W
    ms = [o for o in sc.objects if o.type == "MESH"]
    rep = {"blender": bpy.app.version_string, "device": dev, "resolution": [W, H],
           "mesh_objects": len(ms), "triangles": sum(len(o.data.polygons) for o in ms),
           "vertices": sum(len(o.data.vertices) for o in ms), "lights": sum(o.type == "LIGHT" for o in sc.objects),
           "packed_images": sum(i.packed_file is not None for i in bpy.data.images),
           "images": len([i for i in bpy.data.images if i.type == "IMAGE"]), "views": []}
    base = sc.camera.matrix_world.copy()
    for v in job["views"]:
        sc.camera.matrix_world = base @ Matrix.Translation(v.get("translate", (0, 0, 0)))
        undo = []
        for o in ms:
            if o.get("node_id") in v.get("hide", []):
                o.hide_render = o.hide_viewport = True
                undo.append(o)
        moved = []
        for k, d in v.get("move", {}).items():
            o = bpy.data.objects[k]
            moved.append((o, o.location.copy()))
            o.location += Vector(d)
        bpy.context.view_layer.update()
        sc.render.filepath = os.path.join(out, v["name"] + ".png")
        if job.get("render", True):
            bpy.ops.render.render(write_still=True)
        if job.get("geometry"):
            np.savez(os.path.join(out, v["name"] + ".npz"), **geometry(sc, W, H, f, job.get('step', 4)))
        for o in undo:
            o.hide_render = o.hide_viewport = False
        for o, l in moved:
            o.location = l
        rep["views"].append(v["name"])
    if job.get("render", True):
        json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    print("VIEWS_OK", json.dumps(rep))


main()

"""Visible mesh IoU at the calibrated camera, including mutual occlusion.

Run inside Blender after a build:
  blender -b runs/livingroom.blend -t 6 -P scripts/livingroom_outline.py \
      -- production/scenes/livingroom runs/outline

Writes a label array plus JSON scores. Every evaluated mesh is triangulated
and first-hit tested, including glass. Thin details are sampled at native
photo resolution. Also check closed edges and the budget after modifiers.
"""
from pathlib import Path
import json
import sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def inspect(objects, ids):
    graph = bpy.context.evaluated_depsgraph_get()
    vertices, triangles, labels = [], [], []
    open_meshes = []
    offset = 0
    for obj in objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        top = obj
        while top.parent and 'sr_id' not in top:
            top = top.parent
        label = ids.get(top.get('sr_id'), 0)
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh()
        v = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", v.ravel())
        tf = np.array(ev.matrix_world)
        vertices.append(v @ tf[:3, :3].T + tf[:3, 3])
        mesh.calc_loop_triangles()
        f = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get("vertices", f.ravel())
        triangles.append(f + offset)
        labels.append(np.full(len(f), label, np.int32))
        offset += len(v)
        edges = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get('edge_index', edges)
        if np.any(np.bincount(edges, minlength=len(mesh.edges)) != 2):
            open_meshes.append(obj.name)
        ev.to_mesh_clear()
    v, f, labels = map(np.concatenate, (vertices, triangles, labels))
    print('TRIANGLES', len(f), 'OPEN OR NONMANIFOLD', open_meshes)
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    return tree, labels, len(f), open_meshes


def project(tree, labels, camera):
    w, h = camera['width'], camera['height']
    pose = np.array(camera['cam_to_world'])
    origin = pose[:3, 3].tolist()
    rays = pose[:3, :3] @ np.linalg.inv(camera['K'])
    y, x = np.mgrid[:h, :w]
    dirs = np.stack((x+.5, y+.5, np.ones_like(x)), -1) @ rays.T
    def hit(v):
        idx = tree.ray_cast(origin, v)[2]
        return -1 if idx is None else labels[idx]
    return np.fromiter((hit(v) for v in dirs.reshape(-1, 3).tolist()), np.int32, w*h).reshape(h, w)


def main(folder, output):
    specs = json.loads((folder / 'scene.json').read_text())['objects']
    ids = {item['id']: i+1 for i, item in enumerate(specs)}
    objects = bpy.context.scene.objects
    roots = [obj['sr_id'] for obj in objects if 'sr_id' in obj]
    print('MISSING OR DUPLICATE', [key for key in ids if roots.count(key) != 1])
    tree, labels, count, defects = inspect(objects, ids)
    image = project(tree, labels, json.loads((folder / 'camera.json').read_text()))
    print('MISS', (image < 0).sum())
    np.save(output.with_suffix('.npy'), image)
    buf = np.empty(image.shape+(4,), np.float32)
    scores, major = {}, []
    for spec in specs:
        key = spec['id']
        img = bpy.data.images.load(str(folder / spec['mask']))
        img.pixels.foreach_get(buf.ravel())
        mask = buf[::-1, :, 0] > .5
        bpy.data.images.remove(img)
        visible = image == ids[key]
        iou = float((mask & visible).sum() / max(1, (mask | visible).sum()))
        scores[key] = round(iou, 4)
        if spec['area'] > .01:
            major.append(iou)
        y, x = np.where(visible)
        bbox = [x.min(), y.min(), x.max()+1, y.max()+1] if len(y) else [0]*4
        print(f'{key:18s} {iou:.3f}  {visible.sum():6d}/{mask.sum():6d}  '
              f'{list(map(int, bbox))} vs {spec["bbox"]}')
    print('MEAN', np.mean(list(scores.values())), '>1%', np.mean(major))
    output.with_suffix('.json').write_text(json.dumps(dict(
        iou=scores, mean_major=np.mean(major), triangles=count,
        open_meshes=defects, misses=int((image < 0).sum())), indent=2))


if __name__ == '__main__':
    main(*map(Path, sys.argv[sys.argv.index('--')+1:]))

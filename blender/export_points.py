"""blender -b FILE.blend -P blender/export_points.py -- OUT.npz : area-weighted surface samples per node."""
import sys

import bpy
import numpy as np

rng = np.random.default_rng(0)
out = {}
bpy.context.view_layer.update()
for o in bpy.context.scene.objects:
    if o.type != "MESH" or o.get("role") == "shadow" or o.get("kind", "object") not in ("object", 0) and "node_id" not in o:
        continue
    me = o.data
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    M = np.array(o.matrix_world)
    v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    t = np.empty(len(me.loop_triangles) * 3, int)
    me.loop_triangles.foreach_get("vertices", t)
    t = v[t.reshape(-1, 3)]
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    if a.sum() <= 0:
        continue
    k = rng.choice(len(t), 8000, p=a / a.sum())
    r = rng.random((8000, 2))
    r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    p = t[k, 0] + r[:, :1] * (t[k, 1] - t[k, 0]) + r[:, 1:] * (t[k, 2] - t[k, 0])
    out.setdefault(o.get("node_id", o.name), []).append((a.sum(), p))
res = {}
for n, l in out.items():       # merge parts in proportion to their area
    w = np.array([x[0] for x in l])
    m = np.maximum((w / w.sum() * 8000).astype(int), 1)
    res[n] = np.concatenate([p[:c] for (_, p), c in zip(l, m)]).astype(np.float32)
np.savez(sys.argv[sys.argv.index("--") + 1], **res)
print("POINTS_OK", len(res))

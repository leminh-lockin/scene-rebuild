"""weld_check.py: blender -b SCENE.blend -P scripts/weld_check.py
Joins all parts of each furniture object, merges vertices at 0.01 mm and counts open edges and edges with over two faces."""
import bmesh
import bpy

deps = bpy.context.evaluated_depsgraph_get()
bad = n = 0
for root in bpy.data.objects:
    if not root.get('sr_id') or root.get('sr_kind') != 'furniture':
        continue
    bm = bmesh.new()
    for ob in [root, *root.children_recursive]:
        if ob.type != 'MESH' or (ob is not root and ob.get('sr_id')):
            continue
        me = ob.evaluated_get(deps).to_mesh()
        me.transform(ob.matrix_world)
        bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    o = sum(len(e.link_faces) < 2 for e in bm.edges)
    m = sum(len(e.link_faces) > 2 for e in bm.edges)
    n += 1
    bad += bool(o or m)
    print('WELD', root['sr_id'], 'open', o, 'over2', m)
print('WELD total', n, 'bad', bad)

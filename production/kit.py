"""Small metre-based Blender construction kit for production scenes.

All primitives take local coordinates relative to a tagged assembly. Dimensions
are full extents (except radii). Rotation tuples are XYZ Euler angles in radians.
"""
import json
from math import cos, sin, tau, pi, radians
import bpy
from mathutils import Vector, Matrix
import numpy as np


def root(ctx, id, at=(0, 0, 0), yaw=0, inferred=False):
    group = bpy.data.objects.new(id, None)
    if not inferred:
        spec = next(item for item in ctx.scene["objects"] if item["id"] == id)
        group["sr_id"], group["sr_kind"] = id, spec["kind"]
        group["description"] = spec["name"]
    group.empty_display_type = 'PLAIN_AXES'
    group.empty_display_size = .06
    group.location, group.rotation_euler.z = at, radians(yaw)
    ctx.collections["inferred" if inferred else "scene"].objects.link(group)
    return group


def child(parent, name, data, at=(0, 0, 0), rot=None):
    ob = bpy.data.objects.new(name, data)
    parent.users_collection[0].objects.link(ob)
    ob.parent, ob.location = parent, at
    if rot is not None:
        ob.rotation_euler = rot
    return ob


def attach(child, support):
    """Parent an independently tagged assembly without moving or rescaling it."""
    bpy.context.view_layer.update()
    # Keep the local channels intact. An existing scaled parent can introduce
    # shear which cannot be represented by the child's rotation and scale.
    previous = Matrix.Identity(4)
    if child.parent:
        previous = child.parent.matrix_world @ child.matrix_parent_inverse
    child.parent = support
    child.matrix_parent_inverse = support.matrix_world.inverted() @ previous
    return child


def asset(ctx, id):
    """Import a solver-placed GLB, keeping its UVs, normals and PBR materials.

    Blender already performs the GLTF Y-up conversion. Bake the entire imported
    hierarchy before calculating a single floor-centred pivot for all pieces.
    """
    path = ctx.assets_dir / (id + ".glb")
    pose = path.with_suffix(".json")
    if not (path.is_file() and pose.is_file()):
        return None
    placement = json.loads(pose.read_text())
    old = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    bpy.context.view_layer.update()
    imported = [ob for ob in bpy.data.objects if ob not in old]
    parts = [(ob, ob.matrix_world.copy()) for ob in imported
             if ob.type == 'MESH' and len(ob.data.polygons)]
    if not parts:
        for ob in imported:
            bpy.data.objects.remove(ob, do_unlink=True)
        return None
    group = root(ctx, id, placement["location"], placement["yaw_deg"])
    group.scale = placement["scale"]
    meshes = []
    lower = np.full(3, np.inf)
    upper = -lower
    for ob, transform in parts:
        me = ob.data.copy() if ob.data.users > 1 else ob.data
        me.transform(transform)
        me.validate(verbose=False, clean_customdata=False)
        coords = np.empty(len(me.vertices)*3, np.float32)
        me.vertices.foreach_get("co", coords)
        lower = np.minimum(lower, coords.reshape(-1, 3).min(0))
        upper = np.maximum(upper, coords.reshape(-1, 3).max(0))
        meshes.append(me)
    offset = (lower + upper) * .5
    offset[2] = lower[2]
    for me in meshes:
        me.transform(Matrix.Translation(-Vector(offset)))
        child(group, id + " • scan", me)
    for ob in imported:
        bpy.data.objects.remove(ob, do_unlink=True)
    # Close seams between texture islands and small scan holes in one edit.
    bpy.ops.object.select_all(action='DESELECT')
    for ob in group.children:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = group.children[0]
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=.000001)
    bpy.ops.mesh.delete_loose()
    bpy.ops.mesh.fill_holes(sides=0)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    return group


def linear(rgb):
    """sRGB byte triplet to scene-linear RGBA."""
    return tuple((v/255/12.92 if v < 10.315 else ((v/255+.055)/1.055)**2.4)
                 for v in rgb) + (1.,)


def material(name, color, rough=.45, metal=0., coat=0., glow=0.):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get('Principled BSDF')
    mat.diffuse_color = linear(color)
    for key, val in [('Base Color', linear(color)), ('Roughness', rough),
                     ('Metallic', metal), ('Coat Weight', coat),
                     ('Coat Roughness', rough*.55), ('Emission Color', linear(color)),
                     ('Emission Strength', glow)]:
        bs.inputs[key].default_value = val
    return mat


def pbr(ctx, name, color, library, metres, average, rough=.5, normal=.35, coat=0.):
    """Tint a measured CC0 set by its mean linear luminance, preserving grain.

    Use the same metric mapping on all three channels. The scalar luminance
    avoids amplifying noise in the blue channel of very dark wood and hides.
    """
    mat = material(name, color, rough, coat=coat)
    mat["repeat_m"] = metres
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    def node(kind, x, y):
        n = nt.nodes.new('ShaderNode' + kind)
        n.location = x, y
        return n
    def link(a, output, b, socket):
        nt.links.new(a.outputs[output], b.inputs[socket])
    uv = node('TexCoord', -1300, 0)
    scale = node('VectorMath', -1100, 0)
    scale.operation = 'SCALE'
    scale.inputs['Scale'].default_value = 1/metres
    link(uv, 'UV', scale, 0)
    for key, y in [('base', 400), ('rough', 60), ('normal', -280)]:
        f = ctx.materials_dir / library / (key + '.jpg')
        tex = node('TexImage', -880, y)
        tex.image = bpy.data.images.load(str(f), check_existing=True)
        tex.image.name = library + ' • ' + key
        if key != 'base':
            tex.image.colorspace_settings.name = 'Non-Color'
        link(scale, 0, tex, 'Vector')
        if key == 'base':
            lum = node('RGBToBW', -570, y)
            tint = node('VectorMath', -390, y)
            tint.operation = 'SCALE'
            tint.inputs[0].default_value = [x/average for x in linear(color)[:3]]
            link(tex, 'Color', lum, 0)
            link(lum, 0, tint, 'Scale')
            link(tint, 0, bs, 'Base Color')
        elif key == 'rough':
            gain = node('Math', -390, y)
            gain.operation = 'MULTIPLY'
            gain.inputs[1].default_value = rough
            link(tex, 'Color', gain, 0)
            link(gain, 0, bs, 'Roughness')
        else:
            bump = node('NormalMap', -390, y)
            bump.inputs['Strength'].default_value = normal
            link(tex, 'Color', bump, 'Color')
            link(bump, 0, bs, 'Normal')
    return mat


def glass(name, color=(238, 247, 246), opacity=.2, rough=.1):
    """Thin architectural glass with an unobstructed path for sky lighting."""
    mat = material(name, color, rough, metal=.18, coat=.4)
    nt = mat.node_tree
    bs = nt.nodes.get('Principled BSDF')
    bs.inputs['Transmission Weight'].default_value = .76
    mix = nt.nodes.new('ShaderNodeMixShader')
    mix.inputs[0].default_value = opacity
    clear = nt.nodes.new('ShaderNodeBsdfTransparent')
    clear.inputs[0].default_value = linear(color)
    out = nt.nodes.get('Material Output')
    clear.location, mix.location, out.location = (20, 340), (390, 240), (630, 240)
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(bs.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return mat


def metric_uv(me, verts, faces, offset):
    """Box projection, per face, in metres. Shared edges can have UV seams."""
    v = np.array(verts) + np.array(offset)
    n = np.empty(3*len(faces), np.float32)
    me.polygons.foreach_get('normal', n)
    axes = abs(n.reshape(-1, 3)).argmax(1)
    idx = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', idx)
    a = np.repeat(axes, [len(f) for f in faces])
    uv = np.stack([v[idx, (a == 0).astype(int)], v[idx, np.where(a == 2, 1, 2)]], 1)
    me.uv_layers.new().data.foreach_set('uv', uv.astype(np.float32).ravel())


def mesh(parent, name, verts, faces, mat, at=(0, 0, 0), rot=None,
         bevel=0, seg=3, smooth=False, uvs=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    if mat:
        me.materials.append(mat)
        if uvs is not None:
            layer = me.uv_layers.new()
            layer.data.foreach_set('uv', np.array([uvs[i] for f in faces for i in f],
                                                   dtype=np.float32).ravel())
        elif "repeat_m" in mat:
            metric_uv(me, verts, faces, at)
    ob = child(parent, name, me, at, rot)
    if smooth:
        me.polygons.foreach_set('use_smooth', np.ones(len(faces), dtype=bool))
    if bevel:
        mod = ob.modifiers.new('Soft edges', 'BEVEL')
        mod.width, mod.segments = bevel, seg
        mod.harden_normals = True
        mod.limit_method = 'ANGLE'
    return ob


def box(parent, name, at, dims, mat, b=0, rot=None, seg=3):
    x, y, z = [d*.5 for d in dims]
    verts = [(i, j, k) for k in (-z, z) for j in (-y, y) for i in (-x, x)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3),
             (0, 4, 6, 2), (1, 3, 7, 5)]
    return mesh(parent, name, verts, faces, mat, at, rot, min(b, .99*min(x, y, z)), seg)


def skin(n, count, closed=False):
    faces = []
    for i in range(count if closed else count-1):
        a, c = i*n, ((i+1) % count)*n
        faces.extend((a+j, a+(j+1)%n, c+(j+1)%n, c+j) for j in range(n))
    if not closed:
        faces.extend([tuple(reversed(range(n))), tuple(range(n*(count-1), n*count))])
    return faces


def lathe(parent, name, at, profile, mat, n=24, rot=None, b=0):
    """Profile consists of (height, radius) pairs from bottom to top."""
    verts = [(r*cos(tau*i/n), r*sin(tau*i/n), z) for z, r in profile for i in range(n)]
    ob = mesh(parent, name, verts, skin(n, len(profile)), mat, at, rot, b, 2, True)
    for f in ob.data.polygons[-2:]:
        f.use_smooth = False
    return ob


def cyl(parent, name, at, r, h, mat, rot=None, b=0, n=24):
    return lathe(parent, name, at, [(-h/2, r), (h/2, r)], mat, n, rot, b)


def ball(parent, name, at, dims, mat, rot=None, n=16, rings=10):
    x, y, z = [d*.5 for d in dims]
    verts = []
    for j in range(1, rings):
        a = pi*j/rings
        verts.extend((x*sin(a)*cos(tau*i/n), y*sin(a)*sin(tau*i/n), -z*cos(a)) for i in range(n))
    faces = skin(n, rings-1)[:-2]
    top = len(verts)
    verts += [(0, 0, z), (0, 0, -z)]
    for i in range(n):
        faces += [(top+1, (i+1)%n, i), (top, top-n+i, top-n+(i+1)%n)]
    return mesh(parent, name, verts, faces, mat, at, rot, smooth=True)


def tube(parent, name, pts, r, mat, n=8, closed=False):
    """Sweep a circular profile along a 3D path, using parallel transport."""
    p = [Vector(v) for v in pts]
    verts = []
    u = None
    for i, v in enumerate(p):
        left = p[i-1] if i or closed else v
        right = p[(i+1) % len(p)] if i+1 < len(p) or closed else v
        tangent = ((right-v).normalized() + (v-left).normalized()).normalized()
        if u is None:
            u = tangent.orthogonal().normalized()
        w = tangent.cross(u).normalized()
        u = w.cross(tangent)
        verts.extend(tuple(v + r*(cos(tau*j/n)*u + sin(tau*j/n)*w)) for j in range(n))
    return mesh(parent, name, verts, skin(n, len(p), closed), mat, smooth=True)


def ring(parent, name, at, radius, wire, mat, axis=2, n=48, sides=8):
    p = []
    for i in range(n):
        v = list(at)
        v[(axis+1)%3] += radius*cos(tau*i/n)
        v[(axis+2)%3] += radius*sin(tau*i/n)
        p.append(v)
    return tube(parent, name, p, wire, mat, sides, True)


def light(parent, name, pos, target, watts, width, color, height=None):
    lamp = bpy.data.lights.new(name, 'AREA' if target else 'POINT')
    lamp.color, lamp.energy = color, watts
    ob = child(parent, name, lamp, pos)
    if target:
        lamp.shape = 'RECTANGLE'
        lamp.size, lamp.size_y = width, height or width
        ob.rotation_euler = (Vector(target)-Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
    else:
        lamp.shadow_soft_size = width
    return ob


def reskin(group, body, metal=None, foot=0.0):
    """Give a generated mesh the scene's own PBR material (metric box mapping) and metal feet below `foot` metres."""
    for ob in group.children:
        me = ob.data
        s = np.array(group.scale)
        co = np.empty(3*len(me.vertices), np.float32)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)*s
        faces = [p.vertices[:] for p in me.polygons]
        while me.uv_layers:
            me.uv_layers.remove(me.uv_layers[0])
        me.materials.clear()
        me.materials.append(body)
        metric_uv(me, co, faces, (0, 0, 0))
        if metal:
            me.materials.append(metal)
            top = np.array([co[list(f), 2].max() for f in faces])
            me.polygons.foreach_set('material_index', (top < foot).astype(np.int32))
        me.polygons.foreach_set('use_smooth', np.ones(len(faces), dtype=bool))
        me.update()
    return group


def rest_on(ctx, group, support, radius=.03, slide=True):
    """Drop onto a support, optionally aligning along the input ray first."""
    from mathutils.bvhtree import BVHTree
    bpy.context.view_layer.update()
    trees = [BVHTree.FromPolygons([ob.matrix_world @ v.co for v in ob.data.vertices],
                                  [p.vertices[:] for p in ob.data.polygons])
             for ob in support.children if ob.type == 'MESH']
    def cast(start, way):
        hits = [t.ray_cast(start, way) for t in trees]
        hits = [h for h in hits if h[0] is not None]
        return min(hits, key=lambda h: h[3])[0] if hits else None
    if slide:
        eye = Vector([row[3] for row in ctx.camera["cam_to_world"][:3]])
        seen = cast(eye, (group.location-eye).normalized())
        if seen is not None and (seen-group.location).length < .6:
            group.location.x, group.location.y = seen.x, seen.y
    x, y, z = group.location
    tops = [cast(Vector((x+dx, y+dy, 3)), Vector((0, 0, -1)))
            for dx, dy in ((0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius))]
    tops = [t.z for t in tops if t is not None]
    if tops:
        group.location.z = max(tops)
    return group


def partition_shell(ctx, objects):
    """Separate the unseen continuations, keeping both sides of each cut solid.

    The four planes of the input frustum are used only to assign provenance.
    The original meshes, local UVs and transforms are retained on both sides.
    """
    import bmesh
    bpy.context.view_layer.update()
    pose = np.array(ctx.camera['cam_to_world'])
    width, height = ctx.camera['width'], ctx.camera['height']
    sides = np.array([[1,0,0], [-1,0,width], [0,1,0], [0,-1,height]])
    planes = sides @ np.array(ctx.camera['K']) @ pose[:3,:3].T
    planes /= np.linalg.norm(planes, axis=1, keepdims=True)
    inferred, scene = ctx.collections['inferred'], ctx.collections['scene']
    graph = bpy.context.evaluated_depsgraph_get()
    for ob in objects:
        if ob.type != 'MESH' or not ob.parent:
            continue
        world = ob.matrix_world.copy()
        bounds = np.array([world @ Vector(v) for v in ob.bound_box])
        test = (bounds-pose[:3,3]) @ planes.T
        if test.min() >= 0:
            continue
        if np.any(test.max(0) <= 0):
            inferred.objects.link(ob)
            scene.objects.unlink(ob)
            continue
        # Evaluate bevels and lining before cutting so no seam is introduced.
        bm = bmesh.new()
        bm.from_object(ob, graph)
        origin = world.inverted() @ Vector(pose[:3,3])
        changed = False
        for axis in planes:
            normal = (world.to_3x3().transposed() @ Vector(axis)).normalized()
            distances = [(v.co-origin).dot(normal) for v in bm.verts]
            if not distances or min(distances) >= -.00001:
                continue
            if max(distances) < .00001:
                inferred.objects.link(ob)
                scene.objects.unlink(ob)
                break
            for outside, part in [(True, bm.copy()), (False, bm)]:
                cut = bmesh.ops.bisect_plane(part,
                    geom=list(part.verts)+list(part.edges)+list(part.faces),
                    plane_co=origin, plane_no=normal, dist=1e-6,
                    clear_outer=outside, clear_inner=not outside)
                edges = [e for e in cut['geom_cut'] if isinstance(e, bmesh.types.BMEdge)
                         and e.is_boundary]
                bmesh.ops.holes_fill(part, edges=edges)
                if outside:
                    piece = bpy.data.meshes.new(ob.name+' continuation')
                    for mat in ob.data.materials:
                        piece.materials.append(mat)
                    part.to_mesh(piece)
                    part.free()
                    extra = bpy.data.objects.new(piece.name, piece)
                    inferred.objects.link(extra)
                    extra.parent = ob.parent
                    extra.matrix_basis = ob.matrix_basis.copy()
            changed = True
        if changed:
            ob.modifiers.clear()
            bm.to_mesh(ob.data)
            ob.data.update()
        bm.free()

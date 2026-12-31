"""Headless, CPU-only game export. Invoked by scenerebuild.optimization.game."""
import json
import math
import os
import sys
import traceback
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import barycentric_transform
from mathutils.bvhtree import BVHTree


CELL = 48       # texture pixels


def join_nodes(scene):
    """Evaluate parts before detaching them, keeping each main part's pivot."""
    graph = bpy.context.evaluated_depsgraph_get()
    groups = {}
    for obj in scene.objects:
        if obj.type == "MESH":
            key = obj.get("node_id", obj.name)
            groups.setdefault((key, obj.get("role") == "shadow"), []).append(obj)
    if not groups:
        raise ValueError("Scene has no mesh nodes")
    # Shadow decals stay separate (transparent, no collider) and come last, so that
    # indices of solid nodes agree between full, collider and source-view lists.
    groups = dict(sorted(groups.items(), key=lambda kv: kv[1][0].get("role") == "shadow"))
    solid = {key for key, decal in groups if not decal}
    named = {}
    for (key, decal), group in groups.items():
        name = key
        while decal and (name == key or name in solid or name in named):
            name += "_shadow"            # never the id of another node
        named[name] = group
    groups = named
    parts = {}
    for key, group in groups.items():
        group.sort(key=lambda obj: ("kind" not in obj, obj.name != key))
        parts[key] = []
        for obj in group:
            evaluated = obj.evaluated_get(graph)
            mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True,
                                                   depsgraph=graph)
            copy = bpy.data.objects.new(obj.name, mesh)
            copy.matrix_world = evaluated.matrix_world.copy()
            parts[key].append(copy)

    # A separate scene keeps authoring objects, cameras and lights out of every export.
    scratch = bpy.data.scenes.new("Game")
    bpy.context.window.scene = scratch
    nodes = {}
    for key, copies in parts.items():
        root = copies[0]
        for obj in copies:
            scratch.collection.objects.link(obj)
            obj.select_set(True)
        bpy.context.view_layer.objects.active = root
        if len(copies) > 1:
            bpy.ops.object.join()
        root.select_set(False)
        root["node_id"] = key
        for name in ("kind", "label", "support", "provenance", "confidence", "geometry", "role"):
            if name in groups[key][0]:
                root[name] = groups[key][0][name]
        above = groups[key][0].parent
        if above and above.get("node_id") and above["node_id"] != groups[key][0].get("node_id"):
            root["parent_node"] = above["node_id"]
        root["part_provenance"] = [obj.get("provenance", "") for obj in groups[key]]
        if not root.data.polygons:
            raise ValueError(f"Node {key} has no faces")
        nodes[key] = root
    bpy.context.view_layer.update()
    return nodes


def make_unlit():
    # Match edit_scene.py's glTF unlit pattern, using the baked branch of Relight.
    for mat in bpy.data.materials:
        tree = mat.node_tree
        if not tree or mat.get("mode") == "pbr":
            continue
        if mat.get("mode") == "shadow":
            shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
            shader.inputs["Base Color"].default_value = (0, 0, 0, 1)
            image = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
            tree.links.new(image.outputs["Color"], shader.inputs["Alpha"])
            output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
            tree.links.new(shader.outputs[0], output.inputs["Surface"])
            continue
        emission = next((n for n in tree.nodes if n.type == "EMISSION"), None)
        if emission:
            color = emission.inputs["Color"]
        elif mat.get("mode") == "baked":
            shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not shader:
                continue
            color = shader.inputs["Base Color"]
        else:
            continue
        bg = tree.nodes.new("ShaderNodeBackground")
        if color.links:
            tree.links.new(color.links[0].from_socket, bg.inputs["Color"])
        else:
            bg.inputs["Color"].default_value = color.default_value
        output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
        tree.links.new(bg.outputs[0], output.inputs["Surface"])


def camera_rays(scene):
    camera = scene.objects.get("SourceCamera") or scene.camera
    if not camera or camera.data.type not in ("PERSP", "ORTHO"):
        return None, []
    render = scene.render
    scale = 240 / max(render.resolution_x, render.resolution_y)
    width = max(1, round(render.resolution_x * scale))
    height = max(1, round(render.resolution_y * scale))
    frame = camera.data.view_frame(scene=scene)
    left, right = min(p.x for p in frame), max(p.x for p in frame)
    bottom, top = min(p.y for p in frame), max(p.y for p in frame)
    rotation = camera.matrix_world.to_quaternion()
    origin = camera.matrix_world.translation
    forward = rotation @ Vector((0, 0, -1))
    near, far = camera.data.clip_start, camera.data.clip_end
    rays = []
    for y in range(height):
        for x in range(width):
            point = Vector((left + (right - left) * (x + 0.5) / width,
                            bottom + (top - bottom) * (y + 0.5) / height, frame[0].z))
            if camera.data.type == "ORTHO":
                start = origin + rotation @ Vector((point.x, point.y, 0))
                direction = forward
            else:
                start = origin
                direction = rotation @ point.normalized()
            cosine = direction.dot(forward)
            rays.append((start + direction * (near / cosine), direction,
                         (far - near) / cosine, cosine))
    return dict(camera=camera.name, width=width, height=height), rays


def cast(nodes, rays):
    """One world-space BVH per level, with a face-to-node table for occlusion."""
    ids = np.full(len(rays), -1, dtype=np.int32)
    depth = np.zeros(len(rays))
    coords_uv = np.full((len(rays), 2), np.nan)
    if not rays:
        return ids, depth, coords_uv
    vertices, faces, owners, corner_uv = [], [], [], []
    offset = 0
    for index, obj in enumerate(nodes.values()):
        if obj.get("role") == "shadow":
            continue
        mesh = obj.data
        coords = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", coords)
        matrix = np.asarray(obj.matrix_world)
        vertices.append(coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        faces.append(triangles.reshape(-1, 3) + offset)
        owners.append(np.full(len(mesh.loop_triangles), index, np.int32))
        # Atlas position in pixels, so drift means the same thing for every texture.
        uv = np.full((len(mesh.loops), 2), np.nan)
        if mesh.uv_layers.active:
            flat = np.empty(len(mesh.loops) * 2, np.float32)
            mesh.uv_layers.active.data.foreach_get("uv", flat)
            uv = flat.reshape(-1, 2)
        loops = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("loops", loops)
        slot = np.empty(len(mesh.loop_triangles), np.int32)
        mesh.loop_triangles.foreach_get("material_index", slot)
        sizes = np.array([texture_size(m) for m in mesh.materials] or [(np.nan, np.nan)])
        corner_uv.append(uv[loops].reshape(-1, 3, 2) * sizes[np.minimum(slot, len(sizes) - 1)][:, None])
        offset += len(mesh.vertices)
    tree = BVHTree.FromPolygons(np.concatenate(vertices), np.concatenate(faces), all_triangles=True)
    owners, corner_uv = np.concatenate(owners), np.concatenate(corner_uv)
    points, tris = np.concatenate(vertices), np.concatenate(faces)
    for i, (start, direction, limit, cosine) in enumerate(rays):
        hit, _, face, distance = tree.ray_cast(start, direction, limit)
        if face is not None:
            ids[i] = owners[face]
            depth[i] = distance * cosine
            if np.isfinite(corner_uv[face]).all():
                a, b, c = (Vector(points[k]) for k in tris[face])
                coords_uv[i] = barycentric_transform(hit, a, b, c, *(Vector((*q, 0)) for q in corner_uv[face]))[:2]
    return ids, depth, coords_uv


def texture_size(mat):
    """Pixel size of the material's first image; NaN if it has none."""
    for node in (mat.node_tree.nodes if mat and mat.node_tree else ()):
        if node.type == "TEX_IMAGE" and node.image:
            return tuple(node.image.size)
    return (np.nan, np.nan)


def deviation(source, result, index=None):
    before, after = source[0], result[0]
    a, b = (before >= 0, after >= 0) if index is None else (before == index, after == index)
    overlap = a & b
    union = np.count_nonzero(a | b)
    error = np.abs(source[1][overlap] - result[1][overlap])
    drift = np.linalg.norm(source[2][overlap] - result[2][overlap], axis=1)
    drift = drift[np.isfinite(drift)]
    return dict(texture_drift_px_p95=float(np.percentile(drift, 95)) if drift.size else None,
                visible_pixels_before=int(a.sum()), visible_pixels_after=int(b.sum()),
                silhouette_error=float(np.count_nonzero(a ^ b) / union) if union else None,
                depth_mae=float(error.mean()) if error.size else None)


def protected(edge, layers):
    if not edge.is_manifold or edge.seam:
        return True
    a, b = edge.link_loops
    if a.face.material_index != b.face.material_index:
        return True
    if a.vert == b.vert:
        return any(a[layer].uv != b[layer].uv or
                   a.link_loop_next[layer].uv != b.link_loop_next[layer].uv
                   for layer in layers)
    return any(a[layer].uv != b.link_loop_next[layer].uv or
               a.link_loop_next[layer].uv != b[layer].uv
               for layer in layers)


def prepare(obj):
    """Dissolve coplanar interiors, then lock feature vertices for edge collapse."""
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.normal_update()
    # Adding a BMesh layer can reallocate elements. Do it before collecting vertices.
    group = obj.vertex_groups.new(name="Collapsible")
    weights = bm.verts.layers.deform.verify()
    layers = list(bm.loops.layers.uv.values())
    locked = set()
    planar, frame = [], set()
    # A photo projected on a plane is not linear in UV, so big flat triangles slide the texture.
    # Dissolve only inside cells of the texture and keep the cell corners.
    sizes = [texture_size(m) for m in mesh.materials]
    cells = {}
    if layers:
        for face in bm.faces:
            size = sizes[min(face.material_index, len(sizes) - 1)] if sizes else (np.nan, np.nan)
            if np.isfinite(size[0]):
                uv = sum((loop[layers[0]].uv for loop in face.loops), Vector((0, 0))) / len(face.loops)
                cells[face] = (int(uv.x * size[0] // CELL), int(uv.y * size[1] // CELL))
    bends = 0.0
    for edge in bm.edges:
        fixed = protected(edge, layers)
        if fixed:
            locked.update(edge.verts)
        if edge.is_manifold:
            angle = edge.calc_face_angle()
            bends += angle * edge.calc_length()
            if angle < 0.0005 and not fixed:
                one, two = edge.link_faces
                if cells.get(one) == cells.get(two):
                    planar.append(edge)
                else:
                    frame.update(edge.verts)
    complexity = bends / max(obj.dimensions.length, 1e-8)
    if planar:
        bmesh.ops.dissolve_limit(bm, angle_limit=0.0005, use_dissolve_boundaries=False,
                                 edges=planar, verts=[v for v in bm.verts if v not in locked],
                                 delimit={"UV", "SEAM", "MATERIAL", "NORMAL"})
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    locked.update(v for v in frame if v.is_valid)
    # Retain a face from each material even on small, disconnected closed parts.
    if len(mesh.materials) > 1:
        slots = set()
        for face in bm.faces:
            if face.material_index not in slots:
                locked.update(face.verts)
                slots.add(face.material_index)
    for vertex in bm.verts:
        if vertex not in locked:
            vertex[weights][group.index] = 1.0
    bm.to_mesh(mesh)
    mesh.update()
    bm.free()
    return complexity


def allocate(sizes, weights, budget):
    """Weighted shares with capacity limits and integer remainder distribution."""
    targets = {key: 1 for key in sizes}
    remaining = min(budget, sum(sizes.values())) - len(sizes)
    active = {key: sizes[key] - 1 for key in sizes if sizes[key] > 1}
    while remaining > 0 and active:
        scale = remaining / sum(weights[key] for key in active)
        shares = {key: weights[key] * scale for key in active}
        capped = [key for key in active if shares[key] >= active[key]]
        if capped:
            for key in capped:
                targets[key] += active[key]
                remaining -= active.pop(key)
            continue
        for key, share in shares.items():
            targets[key] += int(share)
            remaining -= int(share)
        order = sorted(active, key=lambda key: shares[key] % 1, reverse=True)
        for key in order[:remaining]:
            targets[key] += 1
        break
    return targets


def reduce_mesh(obj, target):
    size = len(obj.data.loop_triangles)
    if size <= target or size <= 4:
        return
    modifier = obj.modifiers.new("Collapse", "DECIMATE")
    modifier.vertex_group = obj.vertex_groups[0].name
    modifier.ratio = target / size
    modifier.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def fit_budget(nodes, weights, budget):
    """Reassign excess to other nodes when protected geometry blocks a collapse."""
    active = dict(nodes)
    shares = {}
    remaining = budget
    while active:
        sizes = {key: len(obj.data.loop_triangles) for key, obj in active.items()}
        targets = allocate(sizes, weights, remaining)
        shares.update(targets)
        blocked = []
        for key, obj in active.items():
            reduce_mesh(obj, targets[key])
            if len(obj.data.loop_triangles) > targets[key]:
                blocked.append(key)
        if sum(len(obj.data.loop_triangles) for obj in active.values()) <= remaining:
            break
        for key in blocked:
            remaining -= len(active.pop(key).data.loop_triangles)
    return shares


def export(path, nodes):
    for obj in nodes.values():
        obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              use_active_scene=True,
                              export_extras=True, export_animations=False, export_yup=True,
                              export_vertex_color="MATERIAL", export_shared_accessors=False)
    for obj in nodes.values():
        obj.select_set(False)


def colliders(nodes):
    boxes = {}
    for key, obj in nodes.items():
        corners = np.array(obj.bound_box)
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        # Give flat walls and floors a nonzero collision thickness.
        half = np.maximum((hi - lo) / 2, max((hi - lo).max() * 0.001, 1e-5))
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2)
        for vert in bm.verts:
            vert.co = (lo + hi) / 2 + half * np.array(vert.co)
        mesh = bpy.data.meshes.new("UCX_" + key)
        bm.to_mesh(mesh)
        bm.free()
        box = bpy.data.objects.new("UCX_" + key, mesh)
        bpy.context.scene.collection.objects.link(box)
        box.matrix_world = obj.matrix_world.copy()
        box["node_id"] = key
        boxes[key] = box
    bpy.context.view_layer.update()
    return boxes


def summarize(filename, nodes, before, source, result):
    rows = {}
    for index, (key, obj) in enumerate(nodes.items()):
        row = dict(triangles_before=before[key], triangles_after=len(obj.data.loop_triangles))
        if len(source[0]):
            row.update(deviation(source, result, index))
        rows[key] = row
    total = {key: sum(row[key] for row in rows.values())
             for key in ("triangles_before", "triangles_after")}
    if len(source[0]):
        total.update(deviation(source, result))
    return dict(file=filename, nodes=rows, total=total)


def main():
    job_path = Path(sys.argv[sys.argv.index("--") + 1])
    job = json.loads(job_path.read_text())
    out = job_path.parent
    view, rays = camera_rays(bpy.context.scene)
    nodes = join_nodes(bpy.context.scene)
    make_unlit()
    before = {key: len(obj.data.loop_triangles) for key, obj in nodes.items()}
    source = cast(nodes, rays)
    boxes = colliders({k: o for k, o in nodes.items() if o.get("role") != "shadow"})
    export(out / "colliders.glb", boxes)
    report = dict(source_view=view, budget_triangles=job["budget_triangles"], lods=[],
                  colliders=summarize("colliders.glb", boxes, before, source, cast(boxes, rays)))
    budget = job["budget_triangles"]
    weights = {}
    for level, ratio in enumerate(job["lods"]):
        target = max(1, round(budget * ratio))
        if not weights and target < sum(before.values()):
            for index, (key, obj) in enumerate(nodes.items()):
                pixels = np.count_nonzero(source[0] == index)
                complexity = prepare(obj)
                weights[key] = math.sqrt(1 + pixels) * math.sqrt(1 + complexity)
        shares = fit_budget(nodes, weights, target) if weights else before
        filename = f"LOD{level}.glb"
        export(out / filename, nodes)
        entry = summarize(filename, nodes, before, source, cast(nodes, rays))
        entry.update(level=level, ratio=ratio, budget_triangles=target,
                     within_budget=entry["total"]["triangles_after"] <= target)
        for key, row in entry["nodes"].items():
            row["target_triangles"] = shares[key]
        report["lods"].append(entry)
    (out / "report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    # In restricted headless environments PulseAudio can hang during Blender shutdown.
    # All exports are closed before exiting this dedicated worker.
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    print("OPTIMIZE_OK", flush=True)
    os._exit(0)

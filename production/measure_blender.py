"""Blender worker for production.measure. Its job and outputs stay in a temp directory."""

import json
import math
import os
from pathlib import Path
import sys
import traceback
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])
LEGACY_ARCHITECTURE = {"architecture", "ground", "floor", "wall", "ceiling", "building", "background"}
WELD_DISTANCE = 1e-5
RAY_EPSILON = 1e-5


def _data(collection, attribute, dtype, components=1):
    shape = (len(collection), components) if components > 1 else (len(collection),)
    result = np.empty(shape, dtype=dtype)
    collection.foreach_get(attribute, result.ravel())
    return result


def _linked(socket):
    return [link for link in socket.links if link.is_valid and not link.is_muted] if socket else []


def _upstream(socket, context=(), seen=None):
    """Follow links through group interfaces, beginning at an input socket."""
    if seen is None:
        seen = set()
    for link in _linked(socket):
        node, output = link.from_node, link.from_socket
        key = (output.as_pointer(), tuple(group.as_pointer() for group in context))
        if key in seen:
            continue
        seen.add(key)
        if node.type == "GROUP" and node.node_tree:
            interface = next((n for n in node.node_tree.nodes
                              if n.type == "GROUP_OUTPUT" and n.is_active_output), None)
            if interface:
                target = next((pin for pin in interface.inputs if pin.identifier == output.identifier), None)
                yield from _upstream(target, (*context, node), seen)
        elif node.type == "GROUP_INPUT" and context:
            target = next((pin for pin in context[-1].inputs if pin.identifier == output.identifier), None)
            yield from _upstream(target, context[:-1], seen)
        else:
            yield node, context
            for pin in node.inputs:
                yield from _upstream(pin, context, seen)


def _surface_nodes(material):
    if not material or not material.use_nodes:
        return []
    output = material.node_tree.get_output_node("CYCLES")
    return list(_upstream(output.inputs.get("Surface"))) if output else []


def _material_failures(nodes):
    principled = [node for node, _ in nodes if node.type == "BSDF_PRINCIPLED"]
    roughness = [node.inputs["Roughness"] for node in principled]
    failures = []
    if not any(_linked(pin) or 0.0 <= pin.default_value <= 1.0 for pin in roughness):
        failures.append("no surface Principled BSDF with roughness")
    for node, context in nodes:
        if node.type == "EMISSION":
            pins = (node.inputs.get("Color"), node.inputs.get("Strength"))
        elif node.type == "BSDF_PRINCIPLED":
            colour = node.inputs.get("Emission Color") or node.inputs.get("Emission")
            pins = (colour, node.inputs.get("Emission Strength"))
        else:
            continue
        if any(n.type in {"TEX_IMAGE", "TEX_ENVIRONMENT"} for pin in pins
               for n, _ in _upstream(pin, context)):
            failures.append("image-driven emission")
            break
    return failures


@dataclass
class TextureAlpha:
    pixels: np.ndarray
    closest: bool
    extension: str

    def sample(self, uv):
        h, w = self.pixels.shape
        # Normalize UVs before computing the texel centres for bilinear lookup.
        u, v = uv.x, uv.y
        if self.extension == "REPEAT":
            u, v = u % 1, v % 1
        elif self.extension == "MIRROR":
            u, v = 1 - abs(u % 2 - 1), 1 - abs(v % 2 - 1)
        elif self.extension == "CLIP" and not (0 <= u <= 1 and 0 <= v <= 1):
            return 0.0

        def texel(x, y):
            if self.extension == "REPEAT":
                return self.pixels[y % h, x % w]
            if self.extension == "CLIP" and not (0 <= x < w and 0 <= y < h):
                return 0.0
            return self.pixels[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]

        if self.closest:
            return texel(math.floor(u * w), math.floor(v * h))
        x, y = u * w - 0.5, v * h - 0.5
        i, j = math.floor(x), math.floor(y)
        dx, dy = x - i, y - j
        return ((1 - dx) * (1 - dy) * texel(i, j) + dx * (1 - dy) * texel(i + 1, j)
                + (1 - dx) * dy * texel(i, j + 1) + dx * dy * texel(i + 1, j + 1))


class Cutouts:
    """Support one surface Principled shader with direct image alpha and UVs."""

    def __init__(self):
        self.images = {}
        self.supported = set()
        self.unsupported = set()

    def inspect(self, material, nodes, mesh):
        principled = [(node, context) for node, context in nodes if node.type == "BSDF_PRINCIPLED"]
        with_alpha = []
        for node, context in principled:
            pin = node.inputs.get("Alpha")
            if pin and (_linked(pin) or pin.default_value < 1):
                with_alpha.append((pin, context))
        if not with_alpha and not any(node.type in {"BSDF_TRANSPARENT", "HOLDOUT"} for node, _ in nodes):
            return None
        result = None
        if len(principled) == len(with_alpha) == 1 and not any(
            node.type in {"MIX_SHADER", "ADD_SHADER", "BSDF_TRANSPARENT", "HOLDOUT"}
            for node, _ in nodes
        ):
            pin, context = with_alpha[0]
            links = _linked(pin)
            if not links:
                result = (None, float(pin.default_value))
            elif not context:
                image, uv_name = self._image_uv(links[0])
                if image:
                    layers = mesh.uv_layers
                    uv = (layers.get(uv_name) if uv_name else
                          next((layer for layer in layers if layer.active_render), layers.active))
                    if uv:
                        key = image.image.as_pointer()
                        if key not in self.images:
                            pixels = np.empty(len(image.image.pixels), dtype=np.float32)
                            image.image.pixels.foreach_get(pixels)
                            self.images[key] = pixels.reshape(image.image.size[1], image.image.size[0], -1)[..., 3].copy()
                        texture = TextureAlpha(self.images[key], image.interpolation == "Closest", image.extension)
                        result = (texture, _data(uv.uv, "vector", np.float32, 2))
        if result is None:
            self.unsupported.add(material.name)
        else:
            self.supported.add(material.name)
        return result

    @staticmethod
    def _image_uv(link):
        image = link.from_node
        if (image.type != "TEX_IMAGE" or link.from_socket.name != "Alpha"
                or image.projection != "FLAT" or image.interpolation not in {"Closest", "Linear"}
                or not image.image or image.image.source not in {"FILE", "GENERATED"}
                or image.image.channels != 4 or not all(image.image.size)):
            return None, None
        vectors = _linked(image.inputs.get("Vector"))
        if not vectors:
            return image, None
        source = vectors[0]
        if source.from_node.type == "UVMAP" and not source.from_node.from_instancer:
            return image, source.from_node.uv_map
        if source.from_node.type == "TEX_COORD" and source.from_socket.name == "UV" and not source.from_node.from_instancer:
            return image, None
        return None, None

    def report(self):
        return {
            "rule": "Alpha < 0.5 passes through for constant or directly UV-mapped Principled alpha. "
                    "Other transparency graphs are treated as opaque.",
            "supported_materials": sorted(self.supported),
            "unsupported_materials": sorted(self.unsupported),
        }


def _is_closed(mesh, basis):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-7):
            bmesh.ops.transform(bm, verts=list(bm.verts), matrix=Matrix(basis.tolist()).to_4x4())
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=WELD_DISTANCE)
        # boundary, wire, and non-manifold edges all fail this test.
        return bool(bm.faces) and all(len(edge.link_faces) == 2 for edge in bm.edges)
    finally:
        bm.free()


@dataclass
class MeshPart:
    group: int
    vertices: np.ndarray
    triangles: np.ndarray
    open_side: int
    alpha: dict
    slots: np.ndarray | None
    loops: np.ndarray | None

    def passes(self, triangle, hit):
        if not self.alpha:
            return False
        cutout = self.alpha.get(self.slots[triangle])
        if cutout is None:
            return False
        texture, uv = cutout
        if texture is None:
            return uv < 0.5
        a, b, c = map(Vector, self.vertices[self.triangles[triangle]])
        values = [Vector((u, v, 0)) for u, v in uv[self.loops[triangle]]]
        coords = barycentric_transform(hit, a, b, c, *values)
        return texture.sample(coords) < 0.5


class RayMesh:
    def __init__(self, parts):
        self.parts = parts
        self.tree = None
        if parts:
            counts = [len(part.triangles) for part in parts]
            self.part_starts = np.cumsum([0, *counts[:-1]]).tolist()
            self.part_indices = np.repeat(np.arange(len(parts), dtype=np.int32), counts).tolist()
            vertices = np.concatenate([part.vertices for part in parts])
            starts = np.cumsum([0, *[len(part.vertices) for part in parts[:-1]]])
            triangles = np.concatenate([part.triangles + start for part, start in zip(parts, starts)])
            self.tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)

    def cast(self, origin, direction, limit, clip_start=0.0):
        if self.tree is None:
            return None
        offset = 0.0
        start = origin
        while offset < limit:
            position, normal, face, distance = self.tree.ray_cast(start, direction, limit - offset)
            if face is None:
                return None
            part_index = self.part_indices[face]
            part = self.parts[part_index]
            total = distance + offset
            if total >= clip_start and not part.passes(face - self.part_starts[part_index], position):
                back = part.open_side != 0 and normal.dot(direction) * part.open_side > 0
                return part.group, total, back
            if offset == 0:
                direction = Vector(direction)
            offset = max(total + max(RAY_EPSILON, total * 2e-7), clip_start)
            start = origin + offset * direction
        return None


def _ancestry(obj):
    while obj is not None:
        yield obj
        obj = obj.parent


def _group(obj, instancer, listed):
    chain = list(_ancestry(obj))
    key = root = identity = legacy_kind = None
    if instancer:
        root = next((o for o in _ancestry(instancer) if o.get("sr_id") is not None), None)
        if root:
            key, identity = ("sr_id", root.name), str(root["sr_id"])
    if root is None:
        # The same tag explicitly copied onto a child still identifies one root.
        tagged = [o for o in chain if o.get("sr_id") is not None]
        if tagged:
            identity = str(tagged[0]["sr_id"])
            root = tagged[0]
            for ancestor in tagged[1:]:
                if str(ancestor["sr_id"]) != identity:
                    break
                root = ancestor
            key = ("sr_id", root.name)
        else:
            legacy = [o for o in chain if o.get("node_id") is not None]
            root = obj
            key = ("object", obj.name)
            if legacy:
                root = legacy[0]
                node_id = root["node_id"]
                for ancestor in legacy[1:]:
                    if ancestor["node_id"] != node_id:
                        break
                    root = ancestor
                key = ("node_id", root.name)
                legacy_kind = root.get("kind")
        if instancer:
            key = (*key, instancer.name)
    kind = listed.get(identity) or root.get("sr_kind") or obj.get("sr_kind") or legacy_kind or root.get("kind")
    architecture = kind in LEGACY_ARCHITECTURE if kind else None
    name = root.name if not instancer or root in list(_ancestry(instancer)) else f"{instancer.name}/{root.name}"
    return key, name, identity, architecture


def _mesh_materials(obj, mesh):
    slots = list(mesh.materials)
    for i, slot in enumerate(obj.material_slots):
        if i < len(slots) and slot.link == "OBJECT":
            slots[i] = slot.material
    return slots


def _see_through(nodes):
    """Can this shader let the camera look through it (transparent, holdout or alpha below one)?"""
    for node, _ in nodes:
        pin = node.inputs.get("Alpha") if node.type == "BSDF_PRINCIPLED" else None
        clear = node.inputs.get("Transmission Weight") if node.type == "BSDF_PRINCIPLED" else None
        if clear and not _linked(clear) and clear.default_value > 0.5:
            return True
        if node.type in {"BSDF_TRANSPARENT", "HOLDOUT", "BSDF_GLASS", "BSDF_REFRACTION"} or (pin and (_linked(pin) or pin.default_value < 1)):
            return True
    return False


def _geometry(depsgraph, listed, cutouts, check_materials, skip_shadows=True):
    """Read render-evaluated geometry, including object instances and modifiers."""
    groups, indices, parts = [], {}, []
    for instance in depsgraph.object_instances:
        obj = instance.object
        if (obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}
                or not instance.show_self or not obj.visible_camera
                or (skip_shadows and obj.get("role") == "shadow")):   # only preview-v1 has such helpers
            continue
        key, name, identity, architecture = _group(
            obj, instance.parent if instance.is_instance else None, listed
        )
        # Copy RNA instance data before touching any additional geometry.
        transform = np.array(instance.matrix_world, dtype=np.float32)
        basis = transform[:3, :3]
        mesh = obj.data if obj.type == "MESH" else obj.to_mesh(
            preserve_all_data_layers=True, depsgraph=depsgraph
        )
        try:
            if mesh is None or not mesh.polygons:
                continue
            triangles = _data(mesh.loop_triangles, "vertices", np.int32, 3)
            if not len(triangles):
                continue
            index = indices.get(key)
            if index is None:
                index = len(groups)
                indices[key] = index
                groups.append({"name": name, "sr_id": identity, "architecture": architecture,
                               "closed_failures": [], "photo_failures": [], "area": 0.0, "clear": 0.0})
            group = groups[index]
            if group["architecture"] is None:
                group["architecture"] = architecture
            closed = _is_closed(mesh, basis)
            if not closed:
                group["closed_failures"].append(f"{obj.name}: mesh is not watertight")
            vertices = _data(mesh.vertices, "co", np.float32, 3) @ basis.T + transform[:3, 3]
            face_slots = _data(mesh.polygons, "material_index", np.int32)
            materials = _mesh_materials(obj, mesh)
            alpha = {}
            corner = vertices[triangles]
            areas = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1)
            tri_slots = face_slots[_data(mesh.loop_triangles, "polygon_index", np.int32)]
            group["area"] += float(areas.sum())
            for slot in np.unique(face_slots):
                material = materials[slot] if slot < len(materials) else None
                nodes = _surface_nodes(material)
                cutout = cutouts.inspect(material, nodes, mesh)
                if cutout is not None:
                    alpha[slot] = cutout
                if _see_through(nodes):
                    group["clear"] += float(areas[tri_slots == slot].sum())
                if check_materials and group["architecture"] is not True:
                    label = f"{obj.name} / {material.name if material else 'no material'}"
                    group["closed_failures"].extend(f"{label}: {why}" for why in _material_failures(nodes))
                    if material and material.get("sr_photo"):
                        group["photo_failures"].append(f"{label}: sr_photo material")
            slots = loops = None
            if alpha:
                slots = face_slots[_data(mesh.loop_triangles, "polygon_index", np.int32)]
                if any(texture is not None for texture, _ in alpha.values()):
                    loops = _data(mesh.loop_triangles, "loops", np.int32, 3)
            open_side = 0 if closed else (1 if np.linalg.det(basis) >= 0 else -1)
            parts.append(MeshPart(index, vertices, triangles, open_side, alpha, slots, loops))
        finally:
            if obj.type != "MESH":
                obj.to_mesh_clear()
    for group in groups:
        area, clear = group.pop("area"), group.pop("clear")
        if check_materials and group["architecture"] is not True and area and clear > 0.85 * area:
            group["closed_failures"].append(f"{group['name']}: {clear / area:.0%} of its surface is see-through")
    return groups, parts


def _capture(scene, layer, source, job, cutouts):
    """Use a render depsgraph so render-only subdivision and visibility apply."""
    result = {}

    class GeometryEngine(bpy.types.RenderEngine):
        bl_idname = "SR_MEASURE_GEOMETRY"
        bl_label = "SceneRebuild measurement geometry"

        def render(self, depsgraph):
            try:
                if source is not None:
                    camera = source.evaluated_get(depsgraph)
                    result["camera"] = _camera(camera, depsgraph.scene_eval)
                result["geometry"] = _geometry(
                    depsgraph, job.get("listed", {}), cutouts, job["mode"] == "measure",
                    skip_shadows=job.get("match") != "ids"
                )
            except Exception as exc:
                result["error"] = exc

    bpy.utils.register_class(GeometryEngine)
    try:
        scene.render.engine = GeometryEngine.bl_idname
        bpy.ops.render.render(layer=layer)
    finally:
        scene.render.engine = "CYCLES"
        bpy.utils.unregister_class(GeometryEngine)
    if "error" in result:
        raise result["error"]
    if "geometry" not in result:
        raise RuntimeError("Blender did not supply a render dependency graph")
    return result


def _camera(camera, scene):
    """Read the normalized OpenCV intrinsics of the actual .blend camera."""
    if camera.data.type != "PERSP":
        raise ValueError("measurement requires a perspective camera")
    frame = np.array(camera.data.view_frame(scene=scene))
    x, y = frame[:, 0] / -frame[:, 2], frame[:, 1] / frame[:, 2]
    left, right, top, bottom = x.min(), x.max(), y.min(), y.max()
    intrinsics = np.array([[1 / (right - left), 0, -left / (right - left)],
                           [0, 1 / (bottom - top), -top / (bottom - top)],
                           [0, 0, 1]])
    pose = np.array(camera.matrix_world.normalized()) @ OPENCV
    return pose, intrinsics, camera.data.clip_start, camera.data.clip_end


def _specified_camera(spec):
    intrinsics = np.asarray(spec["K"], dtype=float)
    pose = np.asarray(spec["cam_to_world"], dtype=float)
    if intrinsics.shape != (3, 3) or pose.shape != (4, 4):
        raise ValueError("camera requires a 3x3 K and 4x4 cam_to_world")
    if (not np.isfinite(intrinsics).all() or not np.isfinite(pose).all()
            or not np.allclose(intrinsics[2], [0, 0, 1])
            or not np.allclose(intrinsics[[0, 1], [1, 0]], 0)
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0):
        raise ValueError("camera requires positive focal lengths and zero skew")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or np.linalg.det(rotation) <= 0):
        raise ValueError("cam_to_world requires a rigid OpenCV camera transform")
    start, end = float(spec.get("clip_start", 0.01)), float(spec.get("clip_end", 10000))
    if not math.isfinite(end) or not 0 < start < end:
        raise ValueError("camera requires 0 < clip_start < clip_end")
    return pose, np.diag([1 / spec["width"], 1 / spec["height"], 1]) @ intrinsics, start, end


def _resolution(job, width):
    return width, max(1, round(width * job["height"] / job["width"]))


def _directions(intrinsics, size):
    w, h = size
    x = ((np.arange(w) + 0.5) / w - intrinsics[0, 2]) / intrinsics[0, 0]
    y = ((np.arange(h) + 0.5) / h - intrinsics[1, 2]) / intrinsics[1, 1]
    local = np.stack(np.broadcast_arrays(x, y[:, None], 1.0), axis=2)
    norms = np.linalg.norm(local, axis=2)
    return local / norms[..., None], norms


def _yaw(degrees):
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _absolute(yaw_deg, pitch_deg):
    """OpenCV camera rotation: yaw 0 looks along +X, pitch up is positive, no roll."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    forward = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    right = np.array([math.sin(y), -math.cos(y), 0.0])
    return np.column_stack([right, np.cross(forward, right), forward])


def _poses(base, pivot, median, job, architecture):
    origin, rotation = base[:3, 3], base[:3, :3]
    result = []
    for yaw in job["yaws"]:
        turn = _yaw(yaw)
        proposed = origin if yaw == 0 else pivot + turn @ (origin - pivot)
        position = proposed
        hit_record = None
        if yaw != 0 and architecture.tree is not None:
            line = Vector(proposed - pivot)
            hit = architecture.cast(Vector(pivot), line.normalized(), line.length, RAY_EPSILON)
            if hit is not None:
                _, distance, _ = hit
                position = pivot + np.array(line.normalized()) * distance * 0.95
                hit_record = {"hit_distance_m": distance, "pullback_m": line.length - distance * 0.95,
                              "proposed_position": proposed.tolist()}
        result.append(_pose("orbit", f"yaw_{yaw:+03d}", yaw, position, turn @ rotation, hit_record))
    if job["mode"] == "measure":
        walk = job.get("walk")
        if walk is None:
            direction = rotation[:, 2]
            walk = [(*tuple(origin + direction * t * 0.45 * median), yaw)
                    for t, yaw in zip(np.linspace(0, 1, 8), np.linspace(-30, 30, 8))]
        for i, key in enumerate(walk):
            if job.get("walk") is None:   # built-in walk: yaw relative to the input camera
                position, yaw = np.array(key[:3], dtype=float), float(key[3])
                turned = _yaw(yaw) @ rotation
            else:   # camera.json: absolute [x, y, z, yaw_deg, pitch_deg], as production.render uses
                values = np.array(key, dtype=float)
                if values.shape != (5,) or not np.isfinite(values).all():
                    raise ValueError("walk poses must contain finite [x,y,z,yaw_deg,pitch_deg] values")
                position, yaw = values[:3], float(values[3])
                turned = _absolute(yaw, float(values[4]))
            result.append(_pose("walk", f"walk_{i:02d}", yaw, position, turned))
    return result


def _pose(kind, name, yaw, position, rotation, hit=None):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, position
    return {"name": name, "kind": kind, "yaw_deg": yaw, "cam_to_world": matrix.tolist(),
            "architecture_pullback": hit}


def _rays(local, norms, pose, clip, outdoor, mesh):
    h, w = norms.shape
    origin = Vector(pose[:3, 3])
    world = local @ pose[:3, :3].T
    ids = np.full(h * w, -1, dtype=np.int32)
    depth = np.full(h * w, np.nan, dtype=np.float32)
    holes = (world[..., 2] <= 0).ravel() if outdoor else np.ones(h * w, dtype=bool)
    start, end = clip
    for i, (ray, norm) in enumerate(zip(world.reshape(-1, 3).tolist(), norms.ravel().tolist())):
        hit = mesh.cast(origin, ray, end * norm, start * norm)
        if hit is not None:
            ids[i], depth[i], holes[i] = hit
    return ids.reshape(h, w), depth.reshape(h, w), holes.reshape(h, w)


def _crop(parts, base, intrinsics, shape, clip_start):
    h, w = shape
    low = np.min([part.vertices.min(axis=0) for part in parts], axis=0)
    high = np.max([part.vertices.max(axis=0) for part in parts], axis=0)
    bounds = np.array([(x, y, z) for x in (low[0], high[0])
                       for y in (low[1], high[1]) for z in (low[2], high[2])])
    cam = (bounds - base[:3, 3]) @ base[:3, :3]
    if cam[:, 2].max() < clip_start:
        return slice(0, 0), slice(0, 0)
    if cam[:, 2].min() <= clip_start:
        return slice(None), slice(None)
    uv = (cam @ intrinsics.T)[:, :2] / cam[:, 2, None] * [w, h]
    x0, y0 = np.clip(np.floor(uv.min(axis=0)), [0, 0], [w, h]).astype(int)
    x1, y1 = np.clip(np.ceil(uv.max(axis=0)), [0, 0], [w, h]).astype(int)
    return slice(y0, y1), slice(x0, x1)


def _isolated(path, groups, parts, local, norms, base, intrinsics, clip, listed):
    indices = [i for i, group in enumerate(groups) if group["sr_id"] in listed]
    masks = np.lib.format.open_memmap(path, mode="w+", dtype=bool, shape=(len(indices), *norms.shape))
    by_group = {index: [] for index in indices}
    for part in parts:
        if part.group in by_group:
            by_group[part.group].append(part)
    for i, index in enumerate(indices):
        groups[index]["isolated_index"] = i
        subset = by_group[index]
        crop = _crop(subset, base, intrinsics, norms.shape, clip[0])
        if norms[crop].size:
            labels, _, _ = _rays(local[crop], norms[crop], base, clip, False, RayMesh(subset))
            masks[i][crop] = labels >= 0
    del masks


def _render_camera(scene, layer, intrinsics, clip, size, job):
    w, h = size
    focal_x, focal_y = intrinsics[0, 0] * w, intrinsics[1, 1] * h
    data = bpy.data.cameras.new("Measurement camera")
    data.type = "PERSP"
    data.sensor_fit, data.sensor_width = "HORIZONTAL", 36
    data.lens = focal_x / w * 36
    data.shift_x = 0.5 - intrinsics[0, 2]
    data.shift_y = (intrinsics[1, 2] - 0.5) * h / w * focal_x / focal_y
    data.clip_start, data.clip_end = clip
    camera = bpy.data.objects.new("Measurement camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = w, h, 100
    render.pixel_aspect_x = max(1.0, focal_y / focal_x)
    render.pixel_aspect_y = max(1.0, focal_x / focal_y)
    render.use_border = render.use_multiview = render.film_transparent = False
    render.use_persistent_data = job["mode"] == "truth"
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    if hasattr(render.image_settings, "color_management"):
        render.image_settings.color_management = "FOLLOW_SCENE"
    scene.display_settings.display_device = "sRGB"
    view = scene.view_settings
    view.view_transform, view.look = "Standard", "None"
    view.exposure, view.gamma = 0.0, 1.0
    view.use_curve_mapping = False
    if hasattr(view, "use_white_balance"):
        view.use_white_balance = False
    cycles = scene.cycles
    cycles.device, cycles.samples, cycles.use_denoising = "CPU", job["samples"], True
    scene.view_layers[layer].cycles.use_denoising = True
    cycles.seed = 0
    cycles.use_animated_seed = False
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.03
    if hasattr(cycles, "use_layer_samples"):
        cycles.use_layer_samples = "IGNORE"
    if hasattr(cycles, "denoising_use_gpu"):
        cycles.denoising_use_gpu = False
    cycles.denoiser = "OPENIMAGEDENOISE"
    return camera


def main():
    job_path = Path(sys.argv[sys.argv.index("--") + 1])
    job = json.loads(job_path.read_text())
    output = Path(job["out"])
    scene = bpy.context.scene
    layer = bpy.context.view_layer.name
    if not scene.view_layers[layer].use:
        layer = next((view_layer.name for view_layer in scene.view_layers if view_layer.use), layer)
        scene.view_layers[layer].use = True
    scene.render.threads_mode, scene.render.threads = "FIXED", job["threads"]
    scene.render.use_compositing = scene.render.use_sequencer = False
    for marker in scene.timeline_markers:
        if marker.camera is not None:
            marker.camera = None
    source = None
    if job["mode"] == "measure":
        source = scene.objects.get("InputCamera") or scene.camera
        if source is None or source.type != "CAMERA":
            raise ValueError("the .blend has neither InputCamera nor a scene camera")
        scene.camera = source
        camera_name = source.name
    else:
        camera_name = "supplied camera"
        if scene.camera is None:
            placeholder = bpy.data.objects.new("Geometry camera", bpy.data.cameras.new("Geometry camera"))
            scene.collection.objects.link(placeholder)
            scene.camera = placeholder
    cutouts = Cutouts()
    capture = _capture(scene, layer, source, job, cutouts)
    groups, parts = capture["geometry"]
    if source is not None:
        base, intrinsics, *clip = capture["camera"]
    else:
        base, intrinsics, *clip = _specified_camera(job["camera"])
    local, norms = _directions(intrinsics, _resolution(job, job["ray_width"]))
    main_bvh = RayMesh(parts)
    outdoor = job.get("outdoor", False)

    median = job["median_depth"]
    poses = job.get("poses")
    base_rays = None
    if poses is None:
        base_rays = _rays(local, norms, base, clip, outdoor, main_bvh)
        if median is None:
            z = base_rays[1] / norms
            valid = z[np.isfinite(z) & (z > 0)]
            if not valid.size:
                raise ValueError("the truth camera sees no depth; supply median_depth to define the orbit pivot")
            median = float(np.median(valid))
        centre_ray = base[:3, :3] @ np.linalg.solve(intrinsics, [0.5, 0.5, 1.0])
        pivot = base[:3, 3] + median * centre_ray
        arch = RayMesh([part for part in parts if groups[part.group]["architecture"]])
        poses = _poses(base, pivot, median, job, arch)
        del arch
    else:
        pivot = None

    if job.get("match") == "ids":
        _isolated(output / "isolated.npy", groups, parts, local, norms, base, intrinsics, clip, job["listed"])

    render_size = _resolution(job, job["render_width"])
    camera = _render_camera(scene, layer, intrinsics, clip, render_size, job)
    views, near = [], clip[0]
    for i, pose in enumerate(poses):
        matrix = np.array(pose["cam_to_world"])
        clip[0] = camera.data.clip_start = pose.get("clip_start", near)
        ids, depth, holes = (base_rays if i == 0 and base_rays is not None
                             else _rays(local, norms, matrix, clip, outdoor, main_bvh))
        views.append({**pose, "holes": float(holes.mean())})
        if i == 0 or job["mode"] == "truth":
            stem = output / f"view_{i:02d}"
            np.savez(stem.with_suffix(".npz"), ids=ids, depth=depth, z=depth / norms, holes=holes)
            camera.matrix_world = Matrix((matrix @ OPENCV).tolist())
            scene.render.filepath = str(stem.with_suffix(".png"))
            bpy.ops.render.render(write_still=True, layer=layer)
    report = {"camera": camera_name, "median_depth_m": median, "views": views,
              "pivot": pivot.tolist() if pivot is not None else None,
              "groups": groups, "triangles": sum(len(part.triangles) for part in parts),
              "alpha_cutouts": cutouts.report(),
              "images_outside_library": sorted(i.name for i in bpy.data.images if i.users and i.type == "IMAGE"
                                               and "models/materials" not in i.filepath)}
    (output / "worker.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    print("MEASURE_OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    # Work is flushed to disk. Some headless builds hang shutting down audio.
    os._exit(0)

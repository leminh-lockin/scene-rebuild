"""Build a scene inside Blender from the pure-Python layout."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from city.cam import Cam
from city.layout import ASPECT, LIGHT_GROUPS, fit_box, layout

MODULES = {**{name: name for name in ("tower", "near", "ground")},
           "landmark": "mega", "scanned": "scanned", "link": "links", "train": "links", "sign": "signs",
           **dict.fromkeys(("person", "tree", "plant", "flyer", "boat", "airship"), "life"),
           **dict.fromkeys(("sky", "moon", "key_light"), "air")}
GROUPS = dict(tower="windows", near="street", landmark="accent", sign="signs",
              key_light="key", moon="key", sky="sky")
BODY = {"dark": (.012, .019, .031), "concrete": (.046, .058, .078),
        "glass": (.016, .038, .057), "white": (.15, .16, .18),
        "wood": (.067, .030, .016), "green": (.025, .049, .028)}
WINDOW = {"warm": (1., .53, .23), "cool": (.30, .66, 1.), "white": (.81, .87, 1.),
          "teal": (.22, .80, .88), "pink": (1., .34, .60), "mixed": (.92, .70, .43)}


def optional_module(name):
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name or name.startswith(exc.name + "."):
            return None
        raise


def color(hex_code):
    rgb = [int(hex_code[i:i+2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in rgb)


def material(name, base, lamp=None, floors=0, columns=0, lit=.5, pattern=""):
    cached = bpy.data.materials.get(name)
    if cached:
        return cached
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*base, 1)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()

    def node(kind, **inputs):
        n = nodes.new(kind)
        for key, val in inputs.items():
            put(n.inputs[key], val)
        return n

    def put(socket, val):
        if isinstance(val, bpy.types.NodeSocket):
            links.new(val, socket)
        else:
            socket.default_value = val

    def math(op, a, b=0):
        n = node("ShaderNodeMath")
        n.operation = op
        put(n.inputs[0], a)
        put(n.inputs[1], b)
        return n.outputs[0]

    def mix(fac, a, b):
        return node("ShaderNodeMixRGB", Fac=fac, Color1=a, Color2=b).outputs[0]

    emit = (*base, 1)
    if lamp and floors:
        uv = node("ShaderNodeSeparateXYZ", Vector=node("ShaderNodeTexCoord").outputs["UV"])
        u, v = uv.outputs[:2]
        wu, wv = math("MULTIPLY", u, columns), math("MULTIPLY", v, floors)
        obj = node("ShaderNodeObjectInfo")
        coords = node("ShaderNodeCombineXYZ", X=math("FLOOR", wu), Y=math("FLOOR", wv),
                      Z=obj.outputs["Random"])
        noise = node("ShaderNodeTexWhiteNoise", Vector=coords.outputs[0]).outputs["Value"]
        ux, vy = math("FRACT", wu), math("FRACT", wv)
        mullion = math("MULTIPLY", math("GREATER_THAN", ux, .09), math("LESS_THAN", ux, .85))
        floor = math("MULTIPLY", math("GREATER_THAN", vy, .24), math("LESS_THAN", vy, .78))
        on = math("MULTIPLY", math("LESS_THAN", noise, lit), math("MULTIPLY", mullion, floor))
        on = math("MULTIPLY", on, math("ADD", .22, math("MULTIPLY", noise, .57)))
        lamps = mix(math("LESS_THAN", noise, lit * .23), (*lamp, 1), (.35, .57, .76, 1))
        lamps = mix(math("LESS_THAN", vy, .30), lamps, (.94, .79, .58, 1))
        face = node("ShaderNodeSeparateXYZ", Vector=node("ShaderNodeNewGeometry").outputs["Normal"])
        side = math("ABSOLUTE", face.outputs["X"])
        wall = mix(side, (*base, 1), (*(c*.53 for c in base), 1))
        spandrel = math("LESS_THAN", vy, .08)
        wall = mix(spandrel, wall, (*(c*1.7 for c in base), 1))
        emit = mix(on, wall, lamps)
        if pattern in ("split_tower", "cantilever", "frame_tower", "twist_tower"):
            center = math("ABSOLUTE", math("SUBTRACT", u, .5))
            seam_color = (*lamp, 1)
            if pattern == "twist_tower":
                path = math("MULTIPLY", math("SINE", math("MULTIPLY", v, 7)), .12)
                edge = math("ABSOLUTE", math("SUBTRACT", math("SUBTRACT", u, .5), path))
                seam = math("LESS_THAN", edge, .014)
                emit = mix(math("GREATER_THAN", edge, .24), emit, wall)
            elif pattern == "frame_tower":
                panel = math("MAXIMUM", math("MULTIPLY", center, 3.5), math("ABSOLUTE", math("SUBTRACT", v, .61)))
                emit = mix(math("LESS_THAN", panel, .36), emit, (.010, .028, .050, 1))
                seam = math("LESS_THAN", math("ABSOLUTE", math("SUBTRACT", panel, .36)), .009)
            else:
                slant = math("MULTIPLY", v, .33 if pattern == "cantilever" else -.19)
                rib = math("ADD", slant, .05 if pattern == "cantilever" else .29)
                edge = math("ABSOLUTE", math("SUBTRACT", center, rib))
                seam = math("LESS_THAN", edge, .009)
                emit = mix(math("GREATER_THAN", center, math("ADD", rib, .10)), emit, wall)
                if pattern == "split_tower":
                    seam = math("MAXIMUM", seam, math("LESS_THAN", center, .019))
                else:
                    floors = math("FRACT", math("MULTIPLY", v, 12))
                    rails = math("MULTIPLY", math("LESS_THAN", floors, .045), math("LESS_THAN", center, rib))
                    seam = math("MAXIMUM", seam, rails)
            emit = mix(seam, emit, seam_color)
        emit = mix(math("GREATER_THAN", v, -1), (*base, 1), emit)
    elif lamp:
        emit = (*lamp, 1)
    depth = node("ShaderNodeCameraData").outputs["View Z Depth"]
    haze = math("SUBTRACT", 1., math("EXPONENT", math("MULTIPLY", math("MAXIMUM", depth, 0), -.00026)))
    emit = mix(haze, emit, (.025, .055, .105, 1))
    shader = node("ShaderNodeEmission", Color=emit)
    links.new(shader.outputs[0], node("ShaderNodeOutputMaterial").inputs["Surface"])
    return mat


def boxes(name, pieces):
    """One mesh for a fallback foreground slab or a chain of track boxes."""
    vertices, faces, materials, indices = [], [], [], []
    for center, dims, mat, rotation in pieces:
        if mat not in materials:
            materials.append(mat)
        base = len(vertices)
        yaw, pitch = rotation if isinstance(rotation, tuple) else (rotation, 0)
        c, s = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        w, depth, h = np.asarray(dims) / 2
        for x, y, z in ((-w, -depth, -h), (w, -depth, -h), (w, depth, -h), (-w, depth, -h),
                        (-w, -depth, h), (w, -depth, h), (w, depth, h), (-w, depth, h)):
            horizontal = cp*x - sp*z
            vertices.append(tuple(np.array(center) + (c*horizontal-s*y, s*horizontal+c*y, sp*x+cp*z)))
        faces.extend(tuple(base + j for j in face) for face in
                     ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)))
        indices.extend([materials.index(mat)] * 6)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    uv = mesh.uv_layers.new()
    for mat in materials:
        mesh.materials.append(mat)
    for face, index in zip(mesh.polygons, indices):
        face.material_index = index
        for loop, coord in zip(face.loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))):
            uv.data[loop].uv = coord if abs(face.normal.z) < .6 else (-100, -100)
    return bpy.data.objects.new(name, mesh)


def fallback(scene, part, args):
    if part == "sky":
        world = bpy.data.worlds.new("Night sky")
        nodes, links = world.node_tree.nodes, world.node_tree.links
        coords = nodes.new("ShaderNodeTexCoord")
        axis = nodes.new("ShaderNodeSeparateXYZ")
        links.new(coords.outputs["Normal"], axis.inputs[0])
        height = nodes.new("ShaderNodeMath")
        height.operation = "MULTIPLY"
        links.new(axis.outputs["Z"], height.inputs[0])
        height.inputs[1].default_value = -3.5
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (.035, .067, .112, 1)
        ramp.color_ramp.elements[1].color = (.002, .006, .018, 1)
        links.new(height.outputs[0], ramp.inputs[0])
        clouds = nodes.new("ShaderNodeTexNoise")
        clouds.inputs["Scale"].default_value = 9
        clouds.inputs["Detail"].default_value = 4
        links.new(coords.outputs["Normal"], clouds.inputs["Vector"])
        cloud_mix = nodes.new("ShaderNodeMixRGB")
        cloud_mix.blend_type = "MULTIPLY"
        cloud_mix.inputs["Fac"].default_value = .42
        links.new(ramp.outputs[0], cloud_mix.inputs["Color1"])
        links.new(clouds.outputs["Fac"], cloud_mix.inputs["Color2"])
        links.new(cloud_mix.outputs[0], nodes["Background"].inputs["Color"])
        scene.world = world
        return world
    if part == "key_light":
        key = bpy.data.lights.new("Night key", "SUN")
        key.energy = .22
        key.color = (.42, .57, .85)
        obj = bpy.data.objects.new("Night key", key)
        obj.rotation_euler = (.48, -.41, -.35)
        return obj
    if part == "moon":
        return None
    if part == "ground":
        kind = args["kind"]
        extent = args["extent"]
        palettes = dict(street=(.019, .023, .034), water=(.012, .041, .071), park=(.018, .038, .032))
        base = material("Fallback ground " + kind, palettes.get(kind, palettes["street"]))
        obj = boxes(part, [((0, 0, -.6), (extent*2, extent*2, 1), base, 0)])
        for key in ("water", "park"):
            for poly in args[key + "_polygons"]:
                mesh = bpy.data.meshes.new(key)
                mesh.from_pydata([(x, y, -.04) for x, y in poly], [], [range(len(poly))])
                mesh.materials.append(material("Fallback ground " + key, palettes[key]))
                child = bpy.data.objects.new(key, mesh)
                child.parent = obj
        return obj
    if part == "train":
        return None  # the fallback link draws its own
    if part == "link":
        w = args["width"]
        points = np.asarray(args["points"])
        rail = material("Fallback track", (.05, .055, .072))
        glow = material("Fallback track " + args["glow"], (.1, .1, .1), color(args["glow"]))
        pieces = []
        for a, b in zip(points[:-1], points[1:]):
            delta = b - a
            length = np.linalg.norm(delta[:2])
            if length < .001:
                continue
            yaw = np.arctan2(delta[1], delta[0])
            across = np.array([-np.sin(yaw), np.cos(yaw), 0])
            slope = (yaw, np.arctan2(delta[2], length))
            mid = (a + b) / 2
            length_3d = np.linalg.norm(delta)
            pieces.append((mid - (0, 0, .55), (length_3d + .14, w, 1.1), rail, slope))
            for side in (-.46, .46):
                pieces.append((mid + across*w*side, (length_3d + .1, .23, .15), glow, slope))
            if args["kind"] == "rail":
                steel = material("Fallback steel", (.135, .158, .19))
                for side in (-.19, .19):
                    pieces.append((mid + across*w*side, (length_3d + .15, .12, .10), steel, slope))
            if args["piers"]:
                for point in np.linspace(a, b, max(2, int(length/45) + 1)):
                    h = point[2] - args["floor_z"]
                    if h > 0:
                        pieces.append((point - (0, 0, h/2), (w*.22, w*.22, h), rail, yaw))
        if args["train"] and len(points) > 1:
            a, b = points[len(points)//2-1:len(points)//2+1]
            delta = b - a
            yaw = np.arctan2(delta[1], delta[0])
            slope = (yaw, np.arctan2(delta[2], np.linalg.norm(delta[:2])))
            train = material("Fallback train", (.095, .125, .16), WINDOW["warm"], 2, 14, .88)
            for t in (.20, .50, .80):
                mid = a + t*(b-a)
                pieces.append((mid + (0, 0, 1.5), (np.linalg.norm(delta)*.27, w*.56, 3), train, slope))
            forward = delta / max(np.linalg.norm(delta), .001)
            across = np.array([-np.sin(yaw), np.cos(yaw), 0])
            headlight = material("Fallback train headlight", (.13, .2, .3), (1.8, 2.2, 3.0))
            nose = a + .066*delta - .10*forward + (0, 0, 1.05)
            for side in (-.17, .17):
                pieces.append((nose + across*w*side, (.33, .35, .31), headlight, slope))
        return boxes(part, pieces)
    if part in ("tower", "landmark", "near"):
        w, dep = args["width"], args["depth"]
        h = args.get("height", args.get("floors", 1) * 3.4)
        lamp = WINDOW[args.get("window", args.get("light", "warm"))]
        style = args.get("kind", args.get("family", "slab"))
        if part == "landmark":
            lamp = color(args["accent"])
        floors = args.get("floors", min(65, max(4, round(h/3.5))))
        lit = args.get("lit", .68)
        cols = max(4, min(52, round(w / (.95 if part == "near" else 2.8))))
        if part == "near":
            floors = max(4, round(h / 2.3))
        mat = material(f"Fallback facade {style} {args['body']} {lamp} {cols} {floors} {lit}",
                       BODY[args["body"]], lamp, floors, cols, lit, style if part == "landmark" else "")
        return boxes(part, [((0, 0, h/2), (w, dep, h), mat, 0)])
    if part == "sign":
        w, h = args["width"], args["height"]
        glow = color(args["color"])
        plate = material("Fallback sign " + args["color"], (.038, .023, .032), glow,
                         8 if args["direction"] == "vertical" else 3, 3 if w < h else 8, .73)
        return boxes(part, [((0, 0, h/2), (w, .08, h), plate, 0)])
    dims, rgb = {
        "person": ((.37, .31, 1.64), (.10, .071, .06)),
        "tree": ((2.5, 2.2, 4.1), (.040, .075, .045)),
        "plant": ((.84, .82, .62), (.048, .11, .053)),
        "flyer": ((4.8, 2.4, .65), (.23, .62, .88)),
        "boat": ((6.6, 2.1, 1.12), (.62, .44, .21)),
        "airship": ((39, 12, 8.2), (.43, .55, .61)),
    }[part]
    return boxes(part, [((0, 0, dims[2]/2), dims, material("Fallback " + part, rgb), 0)])


def fallback_look(scene):
    tree = bpy.data.node_groups.new("Fallback night look", "CompositorNodeTree")
    scene.compositing_node_group = tree
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    render = tree.nodes.new("CompositorNodeRLayers")
    glow = tree.nodes.new("CompositorNodeGlare")
    glow.inputs["Type"].default_value = "Fog Glow"
    glow.inputs["Threshold"].default_value = .27
    glow.inputs["Strength"].default_value = .25
    glow.inputs["Size"].default_value = .24
    output = tree.nodes.new("NodeGroupOutput")
    tree.links.new(render.outputs["Image"], glow.inputs["Image"])
    tree.links.new(glow.outputs["Image"], output.inputs["Image"])


def clear_foreground(obj, cam):
    """No lamp post or other upright of the floor nearer than 25 m in the middle 80 % of the picture."""
    import bmesh

    def before(v):
        return (v.co.x ** 2 + v.co.y ** 2) ** .5 < 25 and abs(v.co.x) < .8 * cam.tan_x * max(v.co.y, 0) + 1.5

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    gone = [f for f in bm.faces if max(v.co.z for v in f.verts) > .6 and all(before(v) for v in f.verts)]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.to_mesh(obj.data)
    bm.free()


def object_vertices(obj, matrix=None):
    if matrix is None:
        matrix = obj.matrix_basis
    points = [matrix @ v.co for v in obj.data.vertices] if obj.type == "MESH" else []
    for child in obj.children:
        points.extend(object_vertices(child, matrix @ child.matrix_parent_inverse @ child.matrix_basis))
    return points


def set_camera(scene, cam):
    data = bpy.data.cameras.new("City camera")
    data.sensor_fit = "HORIZONTAL"
    data.angle = np.deg2rad(cam.fov)
    data.clip_start = .08
    data.clip_end = 25000
    obj = bpy.data.objects.new("City camera", data)
    scene.collection.objects.link(obj)
    obj.location = (0, 0, cam.height)
    obj.rotation_euler = (np.pi/2 + cam.pitch, 0, 0)
    scene.camera = obj
    scene.render.resolution_x, scene.render.resolution_y = 1920, round(1920/cam.aspect)
    scene.render.resolution_percentage = 100


def build(form, seed=0, scene=None, meshes=None):
    scene = scene or bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(scene.collection.children):
        if col.get("city_role"):
            bpy.data.collections.remove(col)
    cam = Cam(form, ASPECT)
    set_camera(scene, cam)
    scene.render.engine = "CYCLES"
    scene.view_settings.view_transform = "Standard"
    view_layer = scene.view_layers[0]
    view_layer.use_pass_z = view_layer.use_pass_object_index = True
    for group in LIGHT_GROUPS:
        if group not in view_layer.lightgroups:
            view_layer.lightgroups.add(name=group)

    items = layout(form, seed)
    for k, item in enumerate([i for i in items if i["role"] == "landmark"]):
        if str(k) in (meshes or {}):
            item["mesh"] = {**item["args"], **meshes[str(k)]}
    modules = {name: optional_module("city.kit." + name) for name in sorted(set(MODULES.values()))}
    framed = {part: iter(form.get(key, [])) for part, key in
              (("landmark", "landmarks"), ("near", "near"), ("sign", "signs"))}
    cache, collections, prototypes = {}, {}, {}

    def source_tree(source):
        prototypes[source.as_pointer()] = source
        return source, tuple(source_tree(child) for child in source.children)

    def link_object(tree, col, item, parent=None):
        source, children = tree
        obj = source.copy()
        col.objects.link(obj)
        obj.parent = parent
        obj.pass_index = item["id"]
        if not obj.lightgroup:
            obj.lightgroup = GROUPS.get(item["part"], "street")
        for child in children:
            link_object(child, col, item, obj)
        return obj

    for item in items:
        part, args, role = item["part"], item["args"], item["role"]
        maker = "scanned" if "mesh" in item else part
        args = item.get("mesh", args)
        key = (maker, json.dumps(args, sort_keys=True))
        if key not in cache:
            module = modules[MODULES[maker]]
            source = getattr(module, maker)(**args, **({"scene": scene} if part in ("sky", "moon") else {})) if module else fallback(scene, part, args)
            if isinstance(source, bpy.types.Object):
                raw = np.asarray(object_vertices(source)) if part in ("tower", "landmark", "sign", "near") else None
                tree = source_tree(source)
            else:
                raw = tree = None
            cache[key] = source, raw, tree
        source, raw, tree = cache[key]
        if isinstance(source, bpy.types.World):
            scene.world = source
        if not isinstance(source, bpy.types.Object):
            continue
        if role not in collections:
            collections[role] = bpy.data.collections.new(role)
            scene.collection.children.link(collections[role])
            collections[role]["city_role"] = role
        obj = link_object(tree, collections[role], item)
        obj.name = f"{item['id']:05d} {role}"
        obj["city_role"] = role
        obj["city_layer"] = item["layer"]
        if part == "ground":
            clear_foreground(obj, cam)
        xyz, scale = np.array(item["xyz"]), np.array(item["scale"])
        if raw is not None and len(raw):
            lo, hi = raw.min(axis=0), raw.max(axis=0)
            if part == "tower":
                nominal = (args["width"], args["depth"], args["floors"]*3.4)
                scale *= np.array(nominal) / np.maximum(hi-lo, 1e-6)
                xyz -= np.array([(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]]) * scale
            elif role in framed and item.get("fixed"):
                next(framed[role])          # already in metres
            elif role in framed:
                spec = next(framed[role])
                y_mid = (lo[1]+hi[1])/2
                sy = min(1, args.get("depth", .25) / max(hi[1]-lo[1], 1e-6))
                vertices = raw.copy()
                vertices[:, 1] = (vertices[:, 1] - y_mid) * sy
                xyz, scale = map(np.array, fit_box(cam, vertices, spec["box"], spec["d"]))
                xyz[1] -= y_mid * sy
                scale[1] = sy
        obj.location += Vector(xyz)
        obj.rotation_euler.z += item["yaw"]
        obj.scale = tuple(np.asarray(obj.scale) * scale)
    for source in prototypes.values():
        bpy.data.objects.remove(source, do_unlink=True)
    if scene.world:
        scene.world.lightgroup = "sky"
    air = modules["air"]
    if air:
        air.wet(form.get("look", {}))
    if modules["life"]:
        modules["life"].drape(scene, form.get("life", {}).get("plants", 0), seed)
    look = optional_module("city.look")
    if look:
        scene["look"] = json.dumps(form.get("look", {}))
        look.to_blender(scene, form.get("look", {}))
    else:
        fallback_look(scene)
    counts, index = Counter(), []
    for i in items:   # the ruler's format; the k-th landmark, near part, sign and link of the form keep their number
        role = i["role"]
        if role in ("landmark", "near", "sign", "link"):
            counts[role] += 1
            role = f"{role}:{counts[role] - 1}"
        index.append({"id": i["id"], "role": role, "name": role})
    scene["city_ids"] = json.dumps(index)
    scene["city_layout_sha256"] = layout_sha256(items)
    scene["city_missing_kit"] = ", ".join(k for k, module in modules.items() if module is None)
    bpy.context.view_layer.update()
    return items


def layout_sha256(items):
    return sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def load_form(path):
    reader = """
import json, sys
try:
    from city.form import defaults, load
except ModuleNotFoundError as exc:
    if exc.name != 'city.form':
        raise
    import yaml
    with open(sys.argv[1], encoding='utf-8') as f:
        form = yaml.safe_load(f)
else:
    form = defaults(load(sys.argv[1]))
print(json.dumps(form))
"""
    python = Path(os.environ.get("CITY_PYTHON", ROOT / ".venv/bin/python"))
    return json.loads(subprocess.check_output([python, "-B", "-c", reader, str(Path(path).resolve())],
                                              cwd=ROOT, text=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("form")
    parser.add_argument("blend", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--meshes", type=Path, help="JSON: number of a landmark -> {path, yaw} of an image-to-3D mesh")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    start = perf_counter()
    items = build(load_form(args.form), args.seed, meshes=json.loads(args.meshes.read_text()) if args.meshes else None)
    args.blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))
    meshes = {obj.data for obj in bpy.context.scene.objects if obj.get("city_role") in ("tower", "extension", "sign_host")}
    print(f"Build {perf_counter()-start:.2f} s | {len(items)} items | "
          f"{sum(i['role'] == 'tower' for i in items)} district buildings | {len(meshes)} tower meshes", flush=True)


if __name__ == "__main__":
    main()

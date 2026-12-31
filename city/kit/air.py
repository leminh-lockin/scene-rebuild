"""The air: world, moon, key light, light shafts and far clouds. The compositor (city/look.py) paints
the sky, the visible moon and the haze, so what is here only lights the city and shows in reflections.
Objects are returned unlinked and carry their light group.

key_dir = [azimuth, elevation] in degrees, towards the light: azimuth 0 = ahead (+Y), 90 = right (+X).
"""
import math
import random

import bpy
from mathutils import Vector

AMBIENT = {'night': (0.05, 0.072, 0.12), 'dusk': (0.11, 0.08, 0.14),
           'dawn': (0.15, 0.11, 0.12), 'day': (0.55, 0.68, 0.9)}
SUN = {'night': 0.45, 'dusk': 0.9, 'dawn': 1.0, 'day': 3.5}
CLOUD = {'night': '#1a2336', 'dusk': '#3a2436', 'dawn': '#4a3438', 'day': '#7c8698'}


def sky(scene, look):
    """Dim ambient world in group 'sky', black to the camera, and far clouds added to the scene."""
    world = bpy.data.worlds.new('air')
    nodes, links = _nodes(world)
    back = nodes.new('ShaderNodeBackground')
    back.inputs['Color'].default_value = (*AMBIENT[look.get('time', 'night')], 1)
    path = nodes.new('ShaderNodeLightPath')
    hide = nodes.new('ShaderNodeMath')
    hide.operation = 'SUBTRACT'
    hide.inputs[0].default_value = 1
    links.new(path.outputs['Is Camera Ray'], hide.inputs[1])
    links.new(hide.outputs[0], back.inputs['Strength'])
    links.new(back.outputs[0], nodes.new('ShaderNodeOutputWorld').inputs[0])
    world.lightgroup = 'sky'
    scene.world = world
    scene.collection.objects.link(clouds(color=CLOUD[look.get('time', 'night')]))
    return world


def key_light(look):
    """Moon light at night, else the sun; group 'key'. White: the look tints it."""
    az, el = (math.radians(a) for a in look.get('key_dir', (-50, 35)))
    lamp = bpy.data.lights.new('key', 'SUN')
    lamp.energy = SUN[look.get('time', 'night')]
    lamp.angle = math.radians(0.6)
    obj = bpy.data.objects.new('key', lamp)
    towards = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    obj.rotation_euler = towards.to_track_quat('Z', 'Y').to_euler()
    obj.lightgroup = 'key'
    return obj


def wet(look):
    """look['wet'] 0..1 polishes the ground, the water and the plain walls and decks: 0.5 leaves them as
    they were made, 1 mirrors the lamps and signs, 0 is matt."""
    factor = 1.7 - 1.4 * float(look.get('wet', 0.5))
    for mat in bpy.data.materials:
        if not mat.name.startswith(('ground', 'water', 'body')) or 'wet' in mat or not mat.node_tree:
            continue
        mat['wet'] = factor
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        for bsdf in [n for n in nodes if n.type == 'BSDF_PRINCIPLED']:
            rough = bsdf.inputs['Roughness']
            if rough.is_linked:
                source = rough.links[0].from_socket
                links.new(_math(nodes, links, 'MULTIPLY', source, factor), rough)
            else:
                rough.default_value = min(rough.default_value * factor, 1.0)


def moon(look, scene=None, distance=6000.0):
    """A disc for reflections only, where look['moon'] sits in the picture; None if there is no moon."""
    if not look.get('moon'):
        return None
    x, y = (v / 1000 for v in look['moon'])
    if scene and scene.camera:
        cam = scene.camera
        right_top, _, left_bottom, left_top = cam.data.view_frame(scene=scene)
        ray = left_top + (right_top - left_top) * x + (left_bottom - left_top) * y
        origin, ray = cam.matrix_world.translation, (cam.matrix_world.to_3x3() @ ray).normalized()
    else:
        t = math.tan(math.radians(35))
        origin, ray = Vector(), Vector(((2 * x - 1) * t, 1, (1 - 2 * y) * t * 9 / 16)).normalized()
    r = distance * 0.02
    ring = [(r * math.cos(a), r * math.sin(a), 0) for a in (i * math.tau / 32 for i in range(32))]
    obj = _mesh('moon', ring, [tuple(range(32))], _glow((0.85, 0.9, 1.0), 1.2), 'sky')
    obj.location = origin + ray * distance
    obj.rotation_euler = (-ray).to_track_quat('Z', 'Y').to_euler()
    obj.visible_camera = False
    return obj


def beams(points, color, length=350.0, width=3.0, strength=0.5):
    """Thin light shafts going up from `points`; they add light and hide nothing. Group 'accent'."""
    verts, faces, uvs = [], [], []
    for p in points:
        for dx, dy in ((1, 0), (0, 1)):
            i = len(verts)
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                s = (u - 0.5) * width * (1 + 2 * v)
                verts.append((p[0] + dx * s, p[1] + dy * s, p[2] + v * length))
                uvs.append((u, v))
            faces.append((i, i + 1, i + 2, i + 3))
    mat, nodes, links, uv = _uv_material('beam')
    edge = _math(nodes, links, 'SINE', _math(nodes, links, 'MULTIPLY', uv.outputs['X'], math.pi))
    fade = _math(nodes, links, 'SUBTRACT', 1, uv.outputs['Y'])
    amount = _math(nodes, links, 'MULTIPLY', _math(nodes, links, 'POWER', edge, 2),
                   _math(nodes, links, 'MULTIPLY', _math(nodes, links, 'POWER', fade, 1.5), strength))
    emit = nodes.new('ShaderNodeEmission')
    emit.inputs['Color'].default_value = (*_rgb(color), 1)
    links.new(amount, emit.inputs['Strength'])
    both = nodes.new('ShaderNodeAddShader')
    links.new(nodes.new('ShaderNodeBsdfTransparent').outputs[0], both.inputs[0])
    links.new(emit.outputs[0], both.inputs[1])
    links.new(both.outputs[0], nodes.new('ShaderNodeOutputMaterial').inputs[0])
    obj = _mesh('beams', verts, faces, mat, 'accent', uvs)
    obj.visible_shadow = False
    return obj


def clouds(count=7, color='#56678c', seed=0, distance=7000.0):
    """Soft cards far ahead, in group 'sky'. Never more than 45 % opaque, so they write no depth.
    Keep count under Cycles' 8 transparent bounces, or overlaps turn black."""
    rng = random.Random(seed)
    verts, faces, uvs = [], [], []
    for n in range(count):
        cx, cy = rng.uniform(-0.9, 0.9) * distance, distance + n * 15
        cz = rng.uniform(0.08, 0.35) * distance
        w, h = rng.uniform(1500, 3500), rng.uniform(250, 600)
        i = len(verts)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            verts.append((cx + (u - 0.5) * w, cy, cz + (v - 0.5) * h))
            uvs.append((u + 2 * n, v))
        faces.append((i, i + 1, i + 2, i + 3))
    mat, nodes, links, uv = _uv_material('cloud')
    u = _math(nodes, links, 'FRACT', _math(nodes, links, 'MULTIPLY', uv.outputs['X'], 0.5))
    du = _math(nodes, links, 'SINE', _math(nodes, links, 'MULTIPLY', u, math.tau))
    du = _math(nodes, links, 'MAXIMUM', du, 0)
    dv = _math(nodes, links, 'SINE', _math(nodes, links, 'MULTIPLY', uv.outputs['Y'], math.pi))
    tex = nodes.new('ShaderNodeTexNoise')
    tex.inputs['Scale'].default_value = 0.003
    tex.inputs['Detail'].default_value = 6
    links.new(nodes.new('ShaderNodeNewGeometry').outputs['Position'], tex.inputs['Vector'])
    puff = _math(nodes, links, 'MULTIPLY', _math(nodes, links, 'SUBTRACT', tex.outputs['Fac'], 0.42), 4)
    puff = _math(nodes, links, 'MINIMUM', _math(nodes, links, 'MAXIMUM', puff, 0), 1)
    a = _math(nodes, links, 'MULTIPLY', _math(nodes, links, 'MULTIPLY', du, dv), puff)
    a = _math(nodes, links, 'MULTIPLY', a, 0.45)
    emit = nodes.new('ShaderNodeEmission')
    emit.inputs['Color'].default_value = (*_rgb(color), 1)
    mix = nodes.new('ShaderNodeMixShader')
    links.new(a, mix.inputs[0])
    links.new(nodes.new('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[1])
    links.new(emit.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes.new('ShaderNodeOutputMaterial').inputs[0])
    obj = _mesh('clouds', verts, faces, mat, 'sky', uvs)
    obj.visible_shadow = obj.visible_diffuse = False
    return obj


def _rgb(color):
    c = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c)


def _nodes(owner):
    if not owner.node_tree:
        owner.use_nodes = True
    owner.node_tree.nodes.clear()
    return owner.node_tree.nodes, owner.node_tree.links


def _uv_material(name):
    mat = bpy.data.materials.new(name)
    nodes, links = _nodes(mat)
    uv = nodes.new('ShaderNodeSeparateXYZ')
    links.new(nodes.new('ShaderNodeUVMap').outputs[0], uv.inputs[0])
    return mat, nodes, links, uv


def _math(nodes, links, op, *args):
    node = nodes.new('ShaderNodeMath')
    node.operation = op
    for socket, a in zip(node.inputs, args):
        if isinstance(a, bpy.types.NodeSocket):
            links.new(a, socket)
        else:
            socket.default_value = a
    return node.outputs[0]


def _glow(rgb, strength):
    mat = bpy.data.materials.new('moon')
    nodes, links = _nodes(mat)
    emit = nodes.new('ShaderNodeEmission')
    emit.inputs['Color'].default_value = (*rgb, 1)
    emit.inputs['Strength'].default_value = strength
    links.new(emit.outputs[0], nodes.new('ShaderNodeOutputMaterial').inputs[0])
    return mat


def _mesh(name, verts, faces, mat, group, uvs=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    if uvs:
        layer = mesh.uv_layers.new()
        for loop in mesh.loops:
            layer.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.lightgroup = group
    return obj

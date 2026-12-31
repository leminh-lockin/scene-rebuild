"""scene.json -> native .blend. blender -b -P blender/build_scene.py -- RUN_DIR OUT.blend"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix


def image(root, rel, cache={}):
    if rel not in cache:
        im = bpy.data.images.load(os.path.join(root, rel))
        im.pack()
        cache[rel] = im
    return cache[rel]


def make_material(root, m):
    mat = bpy.data.materials.new(m["name"])
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if m["mode"] == "shadow":
        al = nt.nodes.new("ShaderNodeTexImage")
        al.image, al.extension = image(root, m["texture"]), "EXTEND"
        al.image.colorspace_settings.name = "Non-Color"
        tr, bk, mx = (nt.nodes.new("ShaderNode" + k) for k in ("BsdfTransparent", "Emission", "MixShader"))
        bk.inputs["Color"].default_value = (0, 0, 0, 1)
        # real lights cast their own shadows, so this one fades out when relighting
        sw, sb = nt.nodes.new("ShaderNodeValue"), nt.nodes.new("ShaderNodeMath")
        sw.name = sw.label = "Relight"
        sw.outputs[0].default_value = 0
        mu = nt.nodes.new("ShaderNodeMath")
        sb.operation, mu.operation = "SUBTRACT", "MULTIPLY"
        sb.inputs[0].default_value = 1
        nt.links.new(sw.outputs[0], sb.inputs[1])
        nt.links.new(sb.outputs[0], mu.inputs[0])
        nt.links.new(al.outputs["Color"], mu.inputs[1])
        nt.links.new(mu.outputs[0], mx.inputs[0])
        nt.links.new(tr.outputs[0], mx.inputs[1])
        nt.links.new(bk.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
        mat["provenance"], mat["mode"] = m["provenance"], "shadow"
        return mat
    col = None
    if m["texture"]:
        col = nt.nodes.new("ShaderNodeTexImage")
        col.image = image(root, m["texture"])
        col.extension = "EXTEND"
    elif m["use_vertex_color"]:
        col = nt.nodes.new("ShaderNodeVertexColor")
        col.layer_name = "Col"
    if m["mode"] == "baked":
        # source light is already in the texture, so it must not be lit twice
        sh = nt.nodes.new("ShaderNodeEmission")
        inp = sh.inputs["Color"]
    else:
        sh = nt.nodes.new("ShaderNodeBsdfPrincipled")
        sh.inputs["Roughness"].default_value = m["roughness"]
        sh.inputs["Metallic"].default_value = m["metallic"]
        inp = sh.inputs["Base Color"]
    if col:
        nt.links.new(col.outputs["Color"], inp)
    else:
        inp.default_value = (*m["base_color"], 1)
    if m["mode"] == "baked":
        # value 0: source appearance (default); 1: approximate PBR lit by the scene's lights
        sw = nt.nodes.new("ShaderNodeValue")
        sw.name = sw.label = "Relight"
        sw.outputs[0].default_value = 0
        pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
        pb.inputs["Roughness"].default_value = m["roughness"]
        pb.inputs["Specular IOR Level"].default_value = 0.2
        mix = nt.nodes.new("ShaderNodeMixShader")
        src = col
        if m.get("albedo"):
            src = nt.nodes.new("ShaderNodeTexImage")
            src.image, src.extension = image(root, m["albedo"]), "EXTEND"
        if src:
            nt.links.new(src.outputs["Color"], pb.inputs["Base Color"])
        else:
            pb.inputs["Base Color"].default_value = (*m["base_color"], 1)
        if m.get("emissive"):
            em = nt.nodes.new("ShaderNodeTexImage")
            em.image, em.extension = image(root, m["emissive"]), "EXTEND"
            em.image.colorspace_settings.name = "Non-Color"
            nt.links.new(col.outputs["Color"], pb.inputs["Emission Color"])
            nt.links.new(em.outputs["Color"], pb.inputs["Emission Strength"])
        nt.links.new(sw.outputs[0], mix.inputs[0])
        nt.links.new(sh.outputs[0], mix.inputs[1])
        nt.links.new(pb.outputs[0], mix.inputs[2])
        sh = mix
    nt.links.new(sh.outputs[0], out.inputs["Surface"])
    mat["provenance"] = m["provenance"]
    mat["mode"] = m["mode"]
    return mat


def make_mesh(root, name, part, mats):
    d = np.load(os.path.join(root, part["mesh"]))
    v, f = d["vertices"], d["faces"]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    if "uvs" in d:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", d["uvs"][f.ravel()].ravel())
    if "colors" in d:
        c = d["colors"]
        lin = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
        a = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.c_[lin, np.ones(len(c))].astype(np.float32).ravel())
    if me.validate():
        print("WARNING mesh repaired", name)
    me.materials.append(mats[part["material"]])
    return me


def main():
    root, out = (os.path.abspath(p) for p in sys.argv[sys.argv.index("--") + 1:][:2])
    s = json.load(open(os.path.join(root, "scene.json")))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.name = s["name"]
    cols = {}
    for c in ("Structure", "Buildings", "Objects", "Background", "Generated"):
        cols[c] = bpy.data.collections.new(c)
        sc.collection.children.link(cols[c])
    mats = {m["name"]: make_material(root, m) for m in s["materials"]}
    objs = {}
    for n in s["nodes"]:
        col = cols["Generated" if all(p["provenance"] == "generated" for p in n["parts"]) else "Objects" if n["kind"] == "object" else "Buildings" if n["kind"] == "building" else "Background" if n["kind"] == "background" else "Structure"]
        main_ob = None
        for i, p in enumerate(n["parts"]):
            nm = n["id"] if i == 0 else f"{n['id']}__{p['provenance']}_{i}"
            ob = bpy.data.objects.new(nm, make_mesh(root, nm, p, mats))
            col.objects.link(ob)
            ob["provenance"], ob["confidence"], ob["node_id"] = p["provenance"], p["confidence"], n["id"]
            ob["geometry"] = p.get("geometry", "")
            if mats[p["material"]]["mode"] == "shadow":
                ob["role"] = "shadow"
                ob.visible_shadow = False
            if main_ob is None:
                main_ob = ob
                ob.location = n["location"]
                ob["kind"], ob["label"], ob["support"] = n["kind"], n["name"], n["support"] or ""
            else:
                ob.parent = main_ob          # moving the node moves observed and inferred parts
        objs[n["id"]] = main_ob
    bpy.context.view_layer.update()
    for n in s["nodes"]:
        if n["parent"]:
            ch, pa = objs[n["id"]], objs[n["parent"]]
            ch.parent = pa
            ch.matrix_parent_inverse = pa.matrix_world.inverted()

    c = s["camera"]
    K, W, H = c["K"], c["width"], c["height"]
    cd = bpy.data.cameras.new("SourceCamera")
    cd.sensor_fit, cd.sensor_width = "HORIZONTAL", 36
    cd.lens = K[0][0] / W * 36
    cd.shift_x = -(K[0][2] - W / 2) / W
    cd.shift_y = (K[1][2] - H / 2) / W * K[0][0] / K[1][1]   # shift is in square-pixel sensor units
    cd.clip_start, cd.clip_end = 0.01, 10000
    cam = bpy.data.objects.new("SourceCamera", cd)
    cam.matrix_world = Matrix((np.array(c["cam_to_world"]) @ np.diag([1., -1., -1., 1.])).tolist())
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.resolution_percentage = 100
    sc.render.pixel_aspect_y = K[0][0] / K[1][1] if K[0][0] > K[1][1] else 1
    sc.render.pixel_aspect_x = K[1][1] / K[0][0] if K[1][1] > K[0][0] else 1
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 16
    sc.view_settings.view_transform = "Standard"

    w = bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    sky = s["provenance"].get("sky_texture")
    if sky:
        nt = w.node_tree
        tc, mp = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = image(root, sky)
        # Blender's equirect centre is +X with u growing towards -Y; our centre is +Y, u towards +X
        mp.inputs["Rotation"].default_value[2] = -math.pi / 2
        nt.links.new(tc.outputs["Generated"], mp.inputs[0])
        nt.links.new(mp.outputs[0], env.inputs[0])
        nt.links.new(env.outputs[0], bg.inputs[0])
    else:
        bg.inputs[0].default_value = (*s["world_color"], 1)
    if s["provenance"].get("light"):
        sc["estimated_light"] = json.dumps(s["provenance"]["light"])
    sc["scenerebuild_version"] = s["version"]
    sc["units"] = s["units"]
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    print("BUILD_OK", len(objs))


main()

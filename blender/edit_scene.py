"""blender -b FILE.blend -P blender/edit_scene.py -- JOB.json
JOB: {"out": path, "object": id|null, "move": [x,y,z], "rotate_z": deg, "scale": s, "delete": bool,
      "color": [r,g,b]|null, "glb": path|null, "inspect": bool}"""
import json
import math
import sys

import bpy

job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
nodes = {}
for o in bpy.context.scene.objects:
    if "node_id" in o:
        nodes.setdefault(o["node_id"], []).append(o)
bpy.context.view_layer.update()


def root(name):
    if name not in nodes:
        sys.exit(f"EDIT_ERROR no object '{name}'. Available: {', '.join(sorted(nodes))}")
    return next(o for o in nodes[name] if o.name == name)


def main():
    if job.get("inspect"):
        rows = []
        for n, parts in sorted(nodes.items()):
            r = root(n)
            pts = [p.matrix_world @ v.co for p in parts for v in p.data.vertices]
            lo = [min(p[i] for p in pts) for i in range(3)]
            hi = [max(p[i] for p in pts) for i in range(3)]
            rows.append({"id": n, "kind": r.get("kind"), "support": r.get("support") or None,
                         "location": [round(x, 3) for x in r.matrix_world.translation],
                         "size": [round(b - a, 3) for a, b in zip(lo, hi)],
                         "triangles": {p["provenance"]: sum(len(q.data.polygons) for q in parts if q["provenance"] == p["provenance"])
                                       for p in parts}})
        print("INSPECT_JSON " + json.dumps({"nodes": rows, "units": bpy.context.scene.get("units"),
                                            "blender": bpy.app.version_string}))
        return
    if job.get("relight"):
        from mathutils import Vector
        r = job["relight"]
        est = json.loads(bpy.context.scene.get("estimated_light", "{}"))
        d = Vector(est.get("direction", (0.3, -0.5, 0.8)))
        if r.get("azimuth") is not None or r.get("elevation") is not None:
            az = math.radians(r["azimuth"]) if r.get("azimuth") is not None else math.atan2(d.x, d.y)
            el = math.radians(r["elevation"]) if r.get("elevation") is not None else math.asin(d.z)
            d = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
        for mat in bpy.data.materials:
            if mat.node_tree and "Relight" in mat.node_tree.nodes:
                mat.node_tree.nodes["Relight"].outputs[0].default_value = 1
        old = bpy.data.objects.get("EstimatedSun")
        if old:
            bpy.data.objects.remove(old)
        l = bpy.data.lights.new("EstimatedSun", "SUN")
        l.energy = math.pi * (r["sun"] if r.get("sun") is not None else est.get("sun", 0.5))
        l.angle, l.color = math.radians(6), r.get("color") or (1, 1, 1)
        o = bpy.data.objects.new("EstimatedSun", l)
        bpy.context.scene.collection.objects.link(o)
        o.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        # ambient light for surfaces; the camera still sees the original sky
        nt = bpy.context.scene.world.node_tree
        bg = nt.nodes["Background"]
        for n in [n for n in nt.nodes if n.name.startswith("Ambient")]:
            nt.nodes.remove(n)
        amb, lp, mix = nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMixShader")
        amb.name, lp.name, mix.name = "Ambient", "AmbientPath", "AmbientMix"
        a = r["ambient"] if r.get("ambient") is not None else est.get("ambient", 0.6)
        amb.inputs[0].default_value, amb.inputs[1].default_value = (1, 1, 1, 1), a
        nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
        nt.links.new(amb.outputs[0], mix.inputs[1])
        nt.links.new(bg.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_WORLD").inputs["Surface"])
        bpy.ops.wm.save_as_mainfile(filepath=job["out"], compress=True)
    if job.get("object"):
        o = root(job["object"])
        if job.get("delete"):
            # things resting on it keep their place in the world
            for c in list(o.children):
                if c.get("node_id") != job["object"]:
                    m = c.matrix_world.copy()
                    c.parent = None
                    c.matrix_world = m
            for p in nodes[job["object"]]:
                bpy.data.objects.remove(p)
        else:
            m = o.matrix_world.copy()
            m.translation = [a + b for a, b in zip(m.translation, job.get("move") or (0, 0, 0))]
            o.matrix_world = m
            o.rotation_euler[2] += math.radians(job.get("rotate_z") or 0)
            o.scale = [s * (job.get("scale") or 1) for s in o.scale]
            if job.get("color"):
                for p in nodes[job["object"]]:
                    if p.get("role") == "shadow":
                        continue
                    mat = p.data.materials[0].copy()
                    p.data.materials[0] = mat
                    nt = mat.node_tree
                    for sh in [n for n in nt.nodes if n.type in ("EMISSION", "BSDF_PRINCIPLED")]:
                      inp = sh.inputs["Color" if sh.type == "EMISSION" else "Base Color"]
                      mix = nt.nodes.new("ShaderNodeMix")
                      mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
                      mix.inputs[0].default_value = 1
                      if inp.links:
                          nt.links.new(inp.links[0].from_socket, mix.inputs[6])
                      else:
                          mix.inputs[6].default_value = inp.default_value
                      mix.inputs[7].default_value = (*job["color"], 1)
                      nt.links.new(mix.outputs[2], inp)
        bpy.ops.wm.save_as_mainfile(filepath=job["out"], compress=True)
    if job.get("glb"):
        # glTF has no emission-only surface: use base colour plus the unlit extension's node pattern
        for mat in bpy.data.materials:
            nt = mat.node_tree
            if mat.get("mode") == "shadow":
                pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
                pb.inputs["Base Color"].default_value = (0, 0, 0, 1)
                al = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
                nt.links.new(al.outputs["Color"], pb.inputs["Alpha"])
                nt.links.new(pb.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
                continue
            em = next((n for n in nt.nodes if n.type == "EMISSION"), None) if nt else None
            if not em:
                continue
            bg = nt.nodes.new("ShaderNodeBackground")
            src = em.inputs["Color"]
            if src.links:
                nt.links.new(src.links[0].from_socket, bg.inputs["Color"])
            else:
                bg.inputs["Color"].default_value = src.default_value
            out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
            nt.links.new(bg.outputs[0], out.inputs["Surface"])
        bpy.ops.export_scene.gltf(filepath=job["glb"], export_format="GLB", export_cameras=True,
                                  export_extras=True, export_yup=True, export_vertex_color="MATERIAL")
    print("EDIT_OK")


main()

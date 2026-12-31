"""CPU-only game export from a self-contained authoring scene."""
import json
import struct

import numpy as np
import pytest
from PIL import Image

from scenerebuild.export import blend
from scenerebuild.optimization.game import optimize


BUILD = """
import bpy, os, sys
path, texture = sys.argv[-2:]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.object.camera_add(location=(0, 0, 8))
scene.camera = bpy.context.object
scene.render.resolution_x = scene.render.resolution_y = 256
baked = bpy.data.materials.new("baked")
baked["mode"] = "baked"
baked.use_nodes = True
tree = baked.node_tree
image = tree.nodes.new("ShaderNodeTexImage")
image.image = bpy.data.images.load(texture)
image.image.pack()
emission = tree.nodes.new("ShaderNodeEmission")
tree.links.new(image.outputs["Color"], emission.inputs["Color"])
tree.links.new(emission.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
pbr = bpy.data.materials.new("pbr")
pbr.use_nodes = True

for key, x in [("flat", -1.2), ("curved", 1.2)]:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, location=(x, 0, 0))
    grid = bpy.context.object
    grid["node_id"], grid["kind"], grid["provenance"] = key, "object", "observed"
    grid.data.materials.append(baked)
    # Two UV islands meeting at x=0, with no explicit seam flags.
    for face in grid.data.polygons:
        for i in face.loop_indices:
            uv = grid.data.uv_layers.active.data[i].uv
            uv.x = uv.x * 0.5 + (0.5 if face.center.x > 0 else 0)
    if key == "curved":
        grid["support"] = "flat"
        for vert in grid.data.vertices:
            vert.co.z = 0.4 * (vert.co.x ** 2 + vert.co.y ** 2)
    else:
        bpy.ops.mesh.primitive_cube_add(size=0.4)
        cube = bpy.context.object
        cube.parent = grid
        cube.location = (0, 0, 0.5)
        cube["node_id"], cube["provenance"] = key, "inferred"
        cube.data.materials.append(pbr)
bpy.ops.wm.save_as_mainfile(filepath=path)
print("SCENE_OK", flush=True)
os._exit(0)
"""


@pytest.fixture(scope="module")
def profile(tmp_path_factory):
    try:
        blend.blender_path()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    root = tmp_path_factory.mktemp("game")
    source, texture = root / "tiny.blend", root / "test.png"
    Image.new("RGB", (16, 8), "orange").save(texture)
    blend.run(["-noaudio", "--python-exit-code", 1, "--python-expr", BUILD,
               "--", source, texture], "SCENE_OK", timeout=20)
    original = source.read_bytes()
    texture.unlink()
    out = root / "game"
    report = optimize(source, out, budget_triangles=450, lods=(1.0, 0.6, 0.4))
    assert source.read_bytes() == original
    assert json.loads((out / "report.json").read_text()) == report
    return out, report


def read_glb(path):
    data = path.read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON")
    return json.loads(data[20:20 + length]), data[28 + length:]


def test_lods_and_metadata(profile):
    out, report = profile
    assert report["source_view"]["width"] == 240
    assert len(report["lods"]) == 3
    previous = 1036
    for level, entry in enumerate(report["lods"]):
        assert entry["file"] == f"LOD{level}.glb"
        path = out / entry["file"]
        gltf, _ = read_glb(path)
        nodes = {n["extras"]["node_id"]: n for n in gltf["nodes"] if "mesh" in n}
        assert len(gltf["meshes"]) == 2
        assert nodes.keys() == entry["nodes"].keys() == {"flat", "curved"}
        assert nodes["curved"]["extras"]["support"] == "flat"
        assert nodes["flat"]["extras"]["kind"] == "object"
        assert nodes["flat"]["extras"]["provenance"] == "observed"
        assert nodes["flat"]["translation"][0] == pytest.approx(-1.2)
        assert len(gltf["meshes"][nodes["flat"]["mesh"]]["primitives"]) == 2
        materials = {m["name"]: m for m in gltf["materials"]}
        assert "KHR_materials_unlit" in materials["baked"]["extensions"]
        assert "KHR_materials_unlit" not in materials["pbr"].get("extensions", {})
        total = entry["total"]
        assert total["triangles_before"] == 1036
        assert total["triangles_after"] < previous
        previous = total["triangles_after"]
        assert entry["within_budget"] == (level < 2)
        if not entry["within_budget"]:
            # The last budget is below the combined floor of the two protected grids.
            assert total["triangles_after"] > entry["budget_triangles"]
        assert total["file_size_bytes"] == path.stat().st_size
        assert total["materials"] == 2 and total["textures"] == 1
        assert total["texture_memory_bytes"] == 16 * 8 * 4
        assert total["vertices"] == sum(row["vertices"] for row in entry["nodes"].values())
        assert total["silhouette_error"] < 0.01
        assert total["depth_mae"] > 0
        assert 0 <= total["texture_drift_px_p95"] < 1
        for key, node in nodes.items():
            row = entry["nodes"][key]
            primitives = gltf["meshes"][node["mesh"]]["primitives"]
            assert row["triangles_after"] == sum(
                gltf["accessors"][p["indices"]]["count"] // 3 for p in primitives)
            assert row["vertices"] == sum(
                gltf["accessors"][p["attributes"]["POSITION"]]["count"] for p in primitives)
            assert row["file_size_bytes"] > 0
            assert row["visible_pixels_before"] > 0
            assert row["texture_memory_bytes"] == total["texture_memory_bytes"]


def test_open_edges_and_uv_islands(profile):
    out, report = profile
    for entry in report["lods"]:
        gltf, binary = read_glb(out / entry["file"])
        for node in gltf["nodes"]:
            primitives = gltf["meshes"][node["mesh"]]["primitives"]
            grid = next(p for p in primitives if "TEXCOORD_0" in p["attributes"])

            def attribute(name, width):
                accessor = gltf["accessors"][grid["attributes"][name]]
                view = gltf["bufferViews"][accessor["bufferView"]]
                start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
                return np.frombuffer(binary, "<f4", accessor["count"] * width, start).reshape(-1, width)

            xy = attribute("POSITION", 3)[:, [0, 2]]
            u = attribute("TEXCOORD_0", 2)[:, 0]
            for t in np.linspace(-1, 1, 17):
                for point in [(t, 1), (t, -1), (1, t), (-1, t)]:
                    assert np.any(np.all(xy == point, axis=1))
                seam = u[(xy[:, 0] == 0) & (xy[:, 1] == t)]
                assert {0.25, 0.75} <= set(seam)


def test_colliders(profile):
    out, report = profile
    entry = report["colliders"]
    gltf, _ = read_glb(out / entry["file"])
    assert {node["name"] for node in gltf["nodes"]} == {"UCX_flat", "UCX_curved"}
    assert entry["total"]["triangles_after"] == 24
    assert entry["total"]["materials"] == entry["total"]["textures"] == 0


def test_source_fits_first_lod(profile):
    out, _ = profile
    report = optimize(out.parent / "tiny.blend", out.parent / "full",
                      budget_triangles=1100, lods=(1.0, 0.4))
    first, second = report["lods"]
    assert first["total"]["triangles_after"] == first["total"]["triangles_before"] == 1036
    assert first["total"]["depth_mae"] == first["total"]["silhouette_error"] == 0
    assert second["total"]["triangles_after"] <= 440


def test_invalid_budget_and_lods(tmp_path):
    path = tmp_path / "input.blend"
    path.touch()
    with pytest.raises(ValueError, match="budget_triangles"):
        optimize(path, tmp_path, budget_triangles=0)
    with pytest.raises(ValueError, match="lods"):
        optimize(path, tmp_path, lods=(0.4, 1.0))


def test_shadow_decal_stays_a_separate_transparent_node(profile, tmp_path):
    out, _ = profile
    script = """
import bpy, os
o = bpy.data.objects.new("s", next(x for x in bpy.data.objects if x.get("node_id") == "flat").data.copy())
bpy.context.scene.collection.objects.link(o)
o.location, o["node_id"], o["role"] = (-1.2, 0, 0.01), "flat", "shadow"
m = bpy.data.materials.new("shade"); m["mode"] = "shadow"; m.use_nodes = True
t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images[0]
o.data.materials.clear(); o.data.materials.append(m)
bpy.ops.wm.save_as_mainfile(filepath=%r)
print("DECAL_OK", flush=True); os._exit(0)
""" % str(tmp_path / "decal.blend")
    blend.run([out.parent / "tiny.blend", "-noaudio", "--python-exit-code", 1, "--python-expr", script], "DECAL_OK", timeout=20)
    report = optimize(tmp_path / "decal.blend", tmp_path / "game", budget_triangles=5000, lods=(1.0,))
    gltf, _ = read_glb(tmp_path / "game/LOD0.glb")
    assert {n["extras"]["node_id"] for n in gltf["nodes"] if "mesh" in n} == {"flat", "curved", "flat_shadow"}
    shade = next(m for m in gltf["materials"] if m["name"] == "shade")
    assert shade["alphaMode"] == "BLEND"
    assert report["lods"][0]["nodes"]["flat_shadow"]["visible_pixels_after"] == 0
    assert set(report["colliders"]["nodes"]) == {"flat", "curved"}

"""CPU regression scenes for production.measure."""

import json

import numpy as np
from PIL import Image
import pytest

from production import measure as measuring
from production import render
from scenerebuild.export.blend import blender_path, run

WIDTH, HEIGHT = 480, 300
K = [[372, 0, 258], [0, 372, 144], [0, 0, 1]]
POSE = [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 1.7], [0, 0, 0, 1]]
BOXES = [
    ("room", "architecture", (-4.0, -2, -0.1), (4.0, 8.0, 5.0)),
    ("red", "furniture", (-1.3, 2.7, 0.1), (-0.05, 3.9, 1.9)),
    ("blue", "furniture", (-0.4, 4.6, 0.1), (1.45, 5.8, 2.3)),
]

BUILD = """
import json
import os
from pathlib import Path
import sys
import traceback

import bpy
from mathutils import Matrix, Vector


def main():
    root = Path(sys.argv[sys.argv.index("--") + 1])
    spec = json.loads((root / "fixture.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    r = sc.render
    r.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 32
    sc.cycles.use_denoising = True
    r.threads_mode, r.threads = "FIXED", 6
    sc.view_settings.view_transform = "Standard"
    r.resolution_x, r.resolution_y, r.resolution_percentage = spec["width"], spec["height"], 100
    sc.world = bpy.data.worlds.new("Neutral ambient")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.65, 0.65, 0.65, 1)
    camera_data = bpy.data.cameras.new("Camera optics")
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.lens = spec["K"][0][0] * 36 / r.resolution_x
    camera_data.shift_x = 0.5 - spec["K"][0][2] / r.resolution_x
    camera_data.shift_y = (spec["K"][1][2] - r.resolution_y / 2) / r.resolution_x
    camera = bpy.data.objects.new("InputCamera", camera_data)
    sc.collection.objects.link(camera)
    camera.matrix_world = Matrix(spec["cam_to_world"]) @ Matrix.Diagonal((1, -1, -1, 1))
    sc.camera = camera

    def material(name, rgb, glow):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        node = mat.node_tree.nodes.get("Principled BSDF")
        node.inputs["Base Color"].default_value = (*rgb, 1)
        node.inputs["Roughness"].default_value = 0.65
        node.inputs["Emission Color"].default_value = (*rgb, 1)
        node.inputs["Emission Strength"].default_value = glow
        return mat

    colours = [(0.24, 0.26, 0.30), (0.85, 0.025, 0.035), (0.03, 0.12, 0.85)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]

    def mesh_object(name, verts, faces, mat):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.materials.append(mat)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        sc.collection.objects.link(obj)
        return obj

    def coordinates(low, high):
        x, y, z = low
        X, Y, Z = high
        return [(x,y,z),(X,y,z),(X,Y,z),(x,Y,z),(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)]

    for (name, kind, low, high), rgb in zip(spec["boxes"], colours):
        verts = coordinates(low, high)
        polygons = faces
        if name == "blue":
            # Model the seams from a split-vertex mesh export.
            verts = [verts[index] for face in faces for index in face]
            polygons = [tuple(range(4 * i, 4 * i + 4)) for i in range(len(faces))]
        obj = mesh_object(name, verts, polygons, material(name, rgb, 0.75))
        owner = obj
        if name == "blue":
            owner = bpy.data.objects.new("Blue root", None)
            sc.collection.objects.link(owner)
            obj.parent = owner
        owner["sr_id"], owner["sr_kind"] = name, kind

    # Map the pane to the sole transparent texel in front of both objects.
    # Treating it as opaque would replace both silhouettes and change depth order.
    alpha_material = material("UV cutout", (1, 1, 1), 0)
    texture = alpha_material.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.new("Cutout", 2, 2, alpha=True)
    texture.interpolation = "Closest"
    texture.image.pixels[:] = [1, 1, 1, 0] + [1, 1, 1, 1] * 3
    texture.image.pack()
    alpha_material.node_tree.links.new(texture.outputs["Alpha"],
                                       alpha_material.node_tree.nodes.get("Principled BSDF").inputs["Alpha"])
    pane = mesh_object("Cutout pane", [(-3, 1.0, -1), (3, 1.0, -1), (3, 1.0, 4), (-3, 1.0, 4)],
                       [(0, 1, 2, 3)], alpha_material)
    render_uv = pane.data.uv_layers.new(name="Render UV")
    for loop in render_uv.uv:
        loop.vector = (0.25, 0.25)
    edit_uv = pane.data.uv_layers.new(name="Edit UV", do_init=False)
    for loop in edit_uv.uv:
        loop.vector = (0.75, 0.75)
    pane.data.uv_layers.active = edit_uv
    pane.data.uv_layers["Render UV"].active_render = True

    # Make a competing scene camera; production must prefer InputCamera.
    other = bpy.data.objects.new("Scene camera", camera_data.copy())
    sc.collection.objects.link(other)
    other.matrix_world = camera.matrix_world.copy()
    other.location.x += 2
    r.image_settings.file_format = "PNG"
    r.filepath = str(root / "photo.png")
    bpy.ops.render.render(write_still=True)
    sc.camera = other
    sc.timeline_markers.new("Competing camera", frame=sc.frame_current).camera = other
    bpy.context.view_layer.cycles.use_denoising = False
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "clean.blend"), compress=True)

    # Scaling around yaw 0's camera preserves its image geometry but changes
    # every truth ray distance by exactly 25 percent.
    anchor = Vector((0, 0, 1.7))
    roots = [obj for obj in sc.objects if obj.type != "CAMERA" and obj.parent is None]
    for obj in roots:
        obj.location = anchor + 1.25 * (obj.location - anchor)
        obj.scale *= 1.25
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "scaled.blend"), compress=True)
    for obj in roots:
        obj.location = anchor + (obj.location - anchor) / 1.25
        obj.scale /= 1.25

    red = bpy.data.objects["red"]
    red.location.x += 2.65
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "shifted.blend"), compress=True)
    red.location.x -= 2.65
    open_faces = [tuple(reversed(face)) for i, face in enumerate(faces) if i != 4]
    red.data = mesh_object("shell temporary", coordinates(*spec["boxes"][1][2:]), open_faces,
                           red.data.materials[0]).data
    bpy.data.objects.remove(bpy.data.objects["shell temporary"], do_unlink=True)
    shell_material = red.data.materials[0]
    shell_material["sr_photo"] = 1
    image_node = shell_material.node_tree.nodes.new("ShaderNodeTexImage")
    image_node.image = texture.image
    shell_material.node_tree.links.new(image_node.outputs["Color"],
                                       shell_material.node_tree.nodes.get("Principled BSDF").inputs["Emission Color"])
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "shell.blend"), compress=True)
    bpy.data.objects.remove(red, do_unlink=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "missing.blend"), compress=True)
    bpy.data.objects.remove(bpy.data.objects["room"], do_unlink=True)
    bpy.data.objects.remove(bpy.data.objects["InputCamera"], do_unlink=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "outdoor.blend"), compress=True)


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
print("FIXTURES_OK", flush=True)
os._exit(0)
"""


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _reference(directory):
    """Analytic box intersections at the centres of the original photo pixels."""
    u, v = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    local = np.stack([(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], np.ones_like(u)], axis=-1)
    matrix = np.array(POSE)
    direction = local @ matrix[:3, :3].T
    origin = matrix[:3, 3]
    depths = []
    for _, _, low, high in BOXES:
        a, b = (np.array(low) - origin) / direction, (np.array(high) - origin) / direction
        start = np.minimum(a, b).max(axis=2)
        stop = np.maximum(a, b).min(axis=2)
        depths.append(np.where((stop >= start) & (stop > 0), np.where(start > 0, start, stop), np.inf))
    depths = np.stack(depths)
    depth, ids = depths.min(axis=0), depths.argmin(axis=0)
    np.savez(directory / "depth.npz", points=(local * depth[..., None]).astype(np.float32),
             valid=np.isfinite(depth))
    objects = []
    for i, (name, kind, _, _) in enumerate(BOXES):
        mask = ids == i
        filename = f"{name}.png"
        mask_value = 1 if name == "blue" else 255
        Image.fromarray(np.uint8(mask) * mask_value).save(directory / filename)
        y, x = np.where(mask)
        objects.append({"id": name, "name": name, "kind": kind, "mask": filename,
                        "bbox": [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
                        "area": float(mask.mean()), "asset": name})
    scene = {"width": WIDTH, "height": HEIGHT, "objects": objects, "photo": str(directory / "photo.png"),
             "removed": [{"name": "example passer-by", "why": "removed in production"}]}
    _write_json(directory / "scene.json", scene)
    return scene


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    try:
        blender_path()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    directory = tmp_path_factory.mktemp("production-measure")
    camera = {"width": WIDTH, "height": HEIGHT, "K": K, "cam_to_world": POSE, "metres_per_unit": 1}
    _write_json(directory / "camera.json", camera)
    _write_json(directory / "fixture.json", {**camera, "boxes": BOXES})
    script = directory / "build.py"
    script.write_text(BUILD, encoding="utf-8")
    run(["--factory-startup", "-t", 6, "--python-exit-code", 1, "-P", script, "--", directory],
        "FIXTURES_OK", timeout=30)
    return directory, camera, _reference(directory)


@pytest.fixture(scope="module")
def reports(fixture):
    directory, camera, _ = fixture
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(measuring, "RAY_WIDTH", 160)
        patch.setattr(measuring, "RENDER_WIDTH", 192)
        patch.setattr(measuring, "SAMPLES", 8)
        reports = {
            name: measuring.measure(directory / f"{name}.blend", directory)
            for name in ("clean", "missing", "shell")
        }
        try:
            _write_json(directory / "camera.json", {**camera, "walk": [[0, 0, 1.7, 90, 0], [0.5, 1, 1.5, 30, -10]]})
            reports["shifted"] = measuring.measure(directory / "shifted.blend", directory, match="iou")
        finally:
            _write_json(directory / "camera.json", camera)
    return reports


def test_missing_open_and_shifted_regressions(reports):
    clean, missing, shell, shifted = (reports[key] for key in ("clean", "missing", "shell", "shifted"))
    assert clean["camera"] == "InputCamera"
    assert clean["survival"] == clean["closed"] == 1
    assert clean["architecture"]["survival"] == 1
    assert clean["outline"] > 0.96 and clean["outline_large"] > 0.96
    assert clean["depth_order"] > 0.97
    assert clean["depth_order_pairs"]["total"] == 20_000
    assert clean["colour"] < 2
    assert clean["holes"] == 0
    blue = clean["objects"][2]
    assert 0.25 <= blue["unoccluded_iou"] < blue["outline_iou"]
    assert "UV cutout" in clean["settings"]["alpha_cutouts"]["supported_materials"]

    assert missing["survival"] == missing["closed"] == 0.5
    assert missing["outline"] < clean["outline"]
    assert missing["depth_order"] < clean["depth_order"] - 0.05
    assert missing["colour"] > clean["colour"] + 0.5
    assert missing["holes"] == 0
    assert missing["architecture"]["surviving"] == 1
    assert missing["closed_failures"]["red"] == ["no matched mesh"]
    assert missing["objects"][1]["outline_iou"] == 0
    assert missing["objects"][1]["colour_delta_e76"] > clean["objects"][1]["colour_delta_e76"] + 10

    assert shell["closed"] == 0.5
    reasons = " ".join(shell["closed_failures"]["red"])
    assert all(reason in reasons for reason in ("not watertight", "sr_photo", "image-driven emission"))
    assert shell["survival"] == 1
    assert shell["views"][0]["holes"] > 0.05
    assert shell["holes"] > clean["holes"]
    assert shell["depth_order"] < clean["depth_order"]

    assert shifted["survival"] == 0.5
    assert shifted["objects"][1]["outline_iou"] == 0
    assert shifted["objects"][2]["matched_object"] == "Blue root"
    assert shifted["outline"] < clean["outline"]
    assert shifted["depth_order"] < clean["depth_order"]
    assert shifted["colour"] > clean["colour"] + 0.5


def test_orbit_and_walk_preserve_projection(reports):
    clean = reports["clean"]
    orbits = clean["views"][:7]
    assert [view["yaw_deg"] for view in orbits] == [0, -15, 15, -30, 30, -45, 45]
    assert orbits[0]["architecture_pullback"] is None
    np.testing.assert_allclose(orbits[0]["cam_to_world"], POSE, atol=1e-6)
    pivot = np.array([*clean["pivot"], 1])
    pulled = 0
    for view in orbits:
        camera_point = np.linalg.solve(view["cam_to_world"], pivot)[:3]
        pixel = np.array(K) @ camera_point
        np.testing.assert_allclose(pixel[:2] / pixel[2], [WIDTH / 2, HEIGHT / 2], atol=2e-4)
        if hit := view["architecture_pullback"]:
            distance = np.linalg.norm(np.array(view["cam_to_world"])[:3, 3] - pivot[:3])
            assert distance == pytest.approx(hit["hit_distance_m"] * 0.95)
            pulled += 1
    assert pulled > 0

    walk = clean["views"][7:]
    assert len(walk) == 8
    assert [walk[0]["yaw_deg"], walk[-1]["yaw_deg"]] == [-30, 30]
    positions = np.array([view["cam_to_world"] for view in walk])[:, :3, 3]
    assert np.linalg.norm(positions[-1] - positions[0]) == pytest.approx(clean["median_depth_m"] * 0.45)
    np.testing.assert_allclose(
        positions[-1] - positions[0], [0, clean["median_depth_m"] * 0.45, 0], atol=1e-6
    )
    specified_walk = reports["shifted"]["views"][7:]
    assert [view["yaw_deg"] for view in specified_walk] == [90, 30]
    assert np.array(specified_walk[-1]["cam_to_world"])[:3, 3] == pytest.approx([0.5, 1, 1.5])
    # Same absolute convention as the renderer: yaw 0 along +X, pitch up positive.
    for view, key in zip(specified_walk, [[0, 0, 1.7, 90, 0], [0.5, 1, 1.5, 30, -10]]):
        rendered = render.resolve_walk({"walk": [key]}, 1, 1)["poses"][0]
        np.testing.assert_allclose(view["cam_to_world"], rendered, atol=1e-9)
    np.testing.assert_allclose(np.array(specified_walk[0]["cam_to_world"])[:3, 2], [0, 1, 0], atol=1e-9)


def test_outdoor_misses_and_fallback_camera(fixture, monkeypatch):
    directory, _, scene = fixture
    monkeypatch.setattr(measuring, "RAY_WIDTH", 64)
    monkeypatch.setattr(measuring, "RENDER_WIDTH", 64)
    monkeypatch.setattr(measuring, "SAMPLES", 2)
    try:
        _write_json(directory / "scene.json", {**scene, "outdoor": True})
        outdoor = measuring.measure(directory / "outdoor.blend", directory)
    finally:
        _write_json(directory / "scene.json", scene)
    assert outdoor["camera"] == "Scene camera"
    assert outdoor["views"][0]["holes"] == pytest.approx(0.51, abs=0.15)


def test_compare_cli(reports, tmp_path, capsys):
    clean, missing = reports["clean"], reports["missing"]
    assert clean["settings"]["images_outside_library"]   # the fixture paints with its own image
    accepted, reasons = measuring.compare(missing, clean)
    assert not accepted and any("material library" in reason for reason in reasons)
    clean, missing = (dict(report, photo_crops_allowed=True) for report in (clean, missing))
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    _write_json(first, missing)
    _write_json(second, clean)
    assert measuring.main(["--compare", str(first), str(second)]) == 0
    assert "ACCEPT" in capsys.readouterr().out
    assert measuring.main(["--compare", str(second), str(first)]) == 1
    assert "worse" in capsys.readouterr().out
    assert measuring.main(["--compare", str(first), str(first)]) == 1
    assert "No measure improved" in capsys.readouterr().out
    at_boundary = dict(missing, colour=missing["colour"] - measuring.TOLERANCES["colour"])
    assert measuring.compare(missing, at_boundary)[0] is False


def test_truth_same_poses_without_alignment(fixture, monkeypatch):
    directory, camera, _ = fixture
    monkeypatch.setattr(measuring, "RAY_WIDTH", 64)
    monkeypatch.setattr(measuring, "RENDER_WIDTH", 64)
    monkeypatch.setattr(measuring, "SAMPLES", 2)
    distances = []

    def lpips_stub(a, b):
        assert a.dtype == b.dtype == np.float32
        distance = float(np.mean(np.abs(a - b)))
        distances.append(distance)
        return distance

    result = measuring.measure_truth(directory / "scaled.blend", directory / "clean.blend",
                                     camera, lpips_fn=lpips_stub)
    assert len(result["views"]) == len(distances) == 7
    assert result["lpips"] == pytest.approx(np.mean(distances))
    assert 0 < result["ssim"] < 0.99
    assert np.isfinite(result["psnr"])
    assert result["median_relative_depth_error"] > 0
    assert result["views"][0]["median_relative_depth_error"] == pytest.approx(0.25, abs=1e-5)
    assert result["views"][0]["depth_coverage"] == 1
    assert [view["yaw_deg"] for view in result["views"]] == [0, -15, 15, -30, 30, -45, 45]

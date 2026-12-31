"""Build a game profile from a native authoring scene using headless Blender."""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scenerebuild.export import blend


def _texture_indices(value):
    """Include textures in material extensions as well as core glTF slots."""
    if isinstance(value, dict):
        for name, child in value.items():
            if name.endswith("Texture") and isinstance(child, dict) and "index" in child:
                yield child["index"]
            else:
                yield from _texture_indices(child)


def _export_stats(path, entry):
    # Count the actual GLB payload, including any extra vertices at UV and normal splits.
    with path.open("rb") as stream:
        magic, version, size, length, chunk = struct.unpack("<4sIII4s", stream.read(20))
        if (magic, version, chunk) != (b"glTF", 2, b"JSON") or size != path.stat().st_size:
            raise ValueError(f"Invalid GLB {path}")
        gltf = json.loads(stream.read(length))
        binary = stream.tell() + 8
        views = gltf["bufferViews"]
        memory = {}
        for image in gltf.get("images", []):
            index = image["bufferView"]
            view = views[index]
            stream.seek(binary + view.get("byteOffset", 0))
            with Image.open(io.BytesIO(stream.read(view["byteLength"]))) as source:
                memory[index] = 4 * source.width * source.height

    def counts(materials, buffers):
        textures = {i for m in materials for i in _texture_indices(gltf["materials"][m])}
        images = {gltf["images"][gltf["textures"][i]["source"]]["bufferView"] for i in textures}
        return dict(materials=len(materials), textures=len(textures),
                    texture_memory_bytes=sum(memory[i] for i in images),
                    file_size_bytes=sum(views[i]["byteLength"] for i in buffers | images))

    all_materials, all_buffers, seen = set(), set(), set()
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        key = node["extras"]["node_id"]
        if key in seen:
            raise ValueError(f"Duplicate node {key} in {path}")
        seen.add(key)
        stats = entry["nodes"][key]
        primitives = gltf["meshes"][node["mesh"]]["primitives"]
        materials, accessors = set(), set()
        vertices = triangles = 0
        for primitive in primitives:
            if "material" in primitive:
                materials.add(primitive["material"])
            accessors.update(primitive["attributes"].values())
            accessors.add(primitive["indices"])
            vertices += gltf["accessors"][primitive["attributes"]["POSITION"]]["count"]
            triangles += gltf["accessors"][primitive["indices"]]["count"] // 3
        if triangles != stats["triangles_after"]:
            raise ValueError(f"Triangle count mismatch for {key} in {path}")
        stats["vertices"] = vertices
        buffers = {gltf["accessors"][i]["bufferView"] for i in accessors}
        stats.update(counts(materials, buffers))
        all_materials.update(materials)
        all_buffers.update(buffers)
    if seen != entry["nodes"].keys():
        raise ValueError(f"Missing mesh nodes in {path}: {entry['nodes'].keys() - seen}")
    entry["total"].update(counts(all_materials, all_buffers))
    entry["total"]["vertices"] = sum(row["vertices"] for row in entry["nodes"].values())
    entry["total"]["file_size_bytes"] = size


def optimize(blend_in, out_dir, budget_triangles=60000, lods=(1.0, 0.4, 0.12)) -> dict:
    """Write LOD0.glb, subsequent LODs, colliders.glb and report.json.

    Ratios scale the triangle budget. Protected geometry can impose a higher
    minimum: collapsing borders and UV seams was tried and visibly warps the
    projected textures. Each LOD has a nodes mapping and a total. Vertices count GLB
    positions including attribute splits. Node file sizes count
    referenced binary payload including shared images. Totals use the full GLB
    size. Texture memory assumes RGBA8 without mipmaps, once per distinct image.
    """
    source = Path(blend_in).resolve(strict=True)
    out = Path(out_dir).resolve()
    ratios = tuple(float(ratio) for ratio in lods)
    if not isinstance(budget_triangles, int) or isinstance(budget_triangles, bool) or budget_triangles < 1:
        raise ValueError("budget_triangles must be a positive integer")
    if not ratios or not all(0 < ratio <= 1 for ratio in ratios) or any(
            a < b for a, b in zip(ratios, ratios[1:])):
        raise ValueError("lods must be non-increasing ratios in (0, 1]")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        job = staging / "job.json"
        job.write_text(json.dumps(dict(budget_triangles=budget_triangles, lods=ratios)))
        blend.run(["--disable-autoexec", "-noaudio", source, "--python-exit-code", 1,
                   "-P", blend.ROOT / "blender/optimize_scene.py", "--", job], "OPTIMIZE_OK")
        report_path = staging / "report.json"
        report = json.loads(report_path.read_text())
        entries = [*report["lods"], report["colliders"]]
        for entry in entries:
            _export_stats(staging / entry["file"], entry)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for path in [*(staging / entry["file"] for entry in entries), report_path]:
            path.replace(out / path.name)
    return report

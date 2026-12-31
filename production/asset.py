"""Generate a textured GLB from a masked crop or four views of an object."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import struct

from .comfy import ComfyError, node, publish_file, run_cli, seed_arg


GENERATORS = {
    "trellis2": ("trellis_2_int8_convrot.safetensors", "dino_v3_vit_l.safetensors"),
    "pixal3d": ("pixal3d_int8_convrot.safetensors", "dino_v3_L_naf_fp32.safetensors"),
    "pixal3d-mv": ("pixal3d_multiview_int8_convrot.safetensors", "dino_v3_L_naf_fp32.safetensors"),
}
VIEW_ORDER = ("front", "left", "back", "right")
SHAPE_VAE = "trellis_2_shape_vae_bf16.safetensors"
TEXTURE_VAE = "trellis_2_texture_vae_bf16.safetensors"
CROP_SIZE = 1024
ATLAS_SIZE = 2048
PIXAL_FOV = 49.13
PIXAL_MULTIVIEW_FOV = 20.0
STAGES = {
    "conditioning": ("image", "mask", "crop", *VIEW_ORDER, "vision", "condition"),
    "structure": ("model", "shape_vae", "structure_cfg", "structure_rescale", "structure_shift",
                  "structure_latent", "structure_sample", "structure_decode"),
    "shape": ("shape_cfg", "shape_model", "shape_stage", "shape_sample", "upsample",
              "upsample_sample", "shape_decode"),
    "texture": ("texture_vae", "texture_stage", "texture_sample", "texture_decode"),
    "mesh_cleanup": ("remesh", "fill_holes", "decimate", "smooth"),
    "unwrap": ("unwrap",),
    "bake": ("bake", "material"),
    "export": ("save",),
}


def _sample(model, cond, latent, seed, steps, cfg, scheduler="normal"):
    return node("KSampler", model=[model, 0], positive=[cond, 0], negative=[cond, 1],
                latent_image=latent, seed=seed, steps=steps, cfg=cfg,
                sampler_name="euler", scheduler=scheduler, denoise=1.0)


def build_graph(image, mask, generator, resolution, seed, faces, *, views=None):
    """Adapt the shipped single-view and multi-view Pixal3D/Trellis2 workflows."""
    model, vision = GENERATORS[generator]
    if resolution not in (512, 1024):
        raise ValueError("asset resolution must be 512 or 1024")
    if not 1 <= faces <= 50_000_000:
        raise ValueError("face target must be between 1 and 50000000")
    graph = {"vision": node("CLIPVisionLoader", clip_name=vision)}
    if generator == "pixal3d-mv":
        if views is None or len(views) != len(VIEW_ORDER) or image is not None or mask is not None:
            raise ValueError("pixal3d-mv requires --views FRONT LEFT BACK RIGHT")
        # The template feeds preframed views to its fixed 20-degree camera rig.
        for side, path in zip(VIEW_ORDER, views):
            graph[side] = node("LoadImage", image=path)
        graph["condition"] = node("Pixal3DMultiViewConditioning", clip_vision_model=["vision", 0],
                                  fov=PIXAL_MULTIVIEW_FOV, **{side: [side, 0] for side in VIEW_ORDER})
    else:
        if image is None or mask is None or views is not None:
            raise ValueError(f"{generator} requires --image and --mask")
        graph["image"] = node("LoadImage", image=image)
        graph["mask"] = node("LoadImageMask", image=mask, channel="red")
        graph["crop"] = node("ImageCropToMask", images=["image", 0], masks=["mask", 0],
                             width=CROP_SIZE, height=CROP_SIZE, pad_factor=1.1, grow_mask=0,
                             background="#000000")
        condition_inputs = {"clip_vision_model": ["vision", 0], "image": ["crop", 0]}
        if generator == "pixal3d":
            # The template's FOV widget is the fallback when MoGe is unavailable.
            graph["condition"] = node("Pixal3DConditioning", camera_angle_x=PIXAL_FOV, **condition_inputs)
        else:
            graph["condition"] = node("Trellis2Conditioning", **condition_inputs)

    graph.update({
        "model": node("UNETLoader", unet_name=model, weight_dtype="default"),
        "shape_vae": node("VAELoader", vae_name=SHAPE_VAE),
        "texture_vae": node("VAELoader", vae_name=TEXTURE_VAE),
        "structure_cfg": node("CFGOverride", model=["model", 0], cfg=1.0,
                              start_percent=0.667, end_percent=1.0),
        "structure_rescale": node("RescaleCFG", model=["structure_cfg", 0], multiplier=0.7),
        "structure_shift": node("ModelSamplingSD3", model=["structure_rescale", 0], shift=5.0),
        "structure_latent": node("EmptyTrellis2LatentStructure", batch_size=1),
        "structure_sample": _sample("structure_shift", "condition", ["structure_latent", 0], seed, 12, 7.5),
        "structure_decode": node("VaeDecodeStructureTrellis2", samples=["structure_sample", 0],
                                 vae=["shape_vae", 0], resolution="32"),
        "shape_cfg": node("CFGOverride", model=["model", 0], cfg=1.0,
                          start_percent=0.769, end_percent=1.0),
        "shape_model": node("RescaleCFG", model=["shape_cfg", 0], multiplier=0.5),
        "shape_stage": node("Trellis2ShapeStage", positive=["condition", 0], negative=["condition", 1],
                            voxel=["structure_decode", 0]),
        "shape_sample": _sample("shape_model", "shape_stage", ["shape_stage", 2], seed, 20, 7.5),
    })
    condition = "shape_stage"
    shape = ["shape_sample", 0]
    if resolution == 1024:
        graph["upsample"] = node("Trellis2UpsampleStage", positive=[condition, 0], negative=[condition, 1],
                                 shape_latent=shape, vae=["shape_vae", 0], target_resolution=resolution)
        graph["upsample_sample"] = _sample("shape_model", "upsample", ["upsample", 2], seed, 12, 7.5, "simple")
        condition, shape = "upsample", ["upsample_sample", 0]

    graph.update({
        "shape_decode": node("VaeDecodeShapeTrellis", samples=shape, vae=["shape_vae", 0]),
        "texture_stage": node("Trellis2TextureStage", positive=[condition, 0], negative=[condition, 1],
                              shape_latent=shape),
        "texture_sample": _sample("model", "texture_stage", ["texture_stage", 2], seed, 12, 1.0),
        "texture_decode": node("VaeDecodeTextureTrellis", samples=["texture_sample", 0],
                               vae=["texture_vae", 0], shape_subdivides=["shape_decode", 1]),
        "remesh": node("RemeshMesh", mesh=["shape_decode", 0], resolution=768, sign_mode="solid",
                       band=1.0, project_back=0.0, fix_poles=False, smooth_iters=20,
                       drop_small_components=0.01, precluster_max_verts=20_000_000,
                       **{"sign_mode.fill": 20.0, "sign_mode.qef": False}),
        "fill_holes": node("FillHoles", mesh=["remesh", 0], max_perimeter=0.03,
                           weld_epsilon_rel=1e-5, max_vertices=16, fill_chains=False),
        "decimate": node("DecimateMesh", mesh=["fill_holes", 0], target_face_count=faces,
                         placement_mode="midpoint"),
        "smooth": node("MeshSmoothNormals", mesh=["decimate", 0], crease_angle=180.0),
        "unwrap": node("UnwrapMesh", mesh=["smooth", 0], segmenter="pec", resolution=ATLAS_SIZE,
                       padding=1, weld_distance=0.0002),
        "bake": node("BakeTextureFromVoxel", mesh=["unwrap", 0], voxel_colors=["texture_decode", 0],
                     reference_mesh=["shape_decode", 0], texture_size=ATLAS_SIZE),
        "material": node("ApplyTextureToMesh", mesh=["unwrap", 0], base_color=["bake", 0],
                         metallic=["bake", 1], roughness=["bake", 2]),
        "save": node("SaveGLB", mesh=["material", 0], filename_prefix="asset"),
    })
    return graph


def _triangle_count(path):
    """Check the exported GLB's mesh and embedded PBR maps and count its triangles."""
    try:
        with path.open("rb") as stream:
            magic, version, total = struct.unpack("<4sII", stream.read(12))
            length, chunk_type = struct.unpack("<I4s", stream.read(8))
            if (magic, version, chunk_type) != (b"glTF", 2, b"JSON") or total != path.stat().st_size:
                raise ValueError("invalid GLB header")
            if not 0 < length <= total - 20:
                raise ValueError("invalid GLB JSON chunk length")
            document = json.loads(stream.read(length))
        mesh, = document["meshes"]
        primitive, = mesh["primitives"]
        if primitive.get("mode", 4) != 4 or "TEXCOORD_0" not in primitive["attributes"]:
            raise ValueError("expected UV-mapped triangles")
        pbr = document["materials"][primitive["material"]]["pbrMetallicRoughness"]
        for key in ("baseColorTexture", "metallicRoughnessTexture"):
            texture = document["textures"][pbr[key]["index"]]
            if "bufferView" not in document["images"][texture["source"]]:
                raise ValueError(f"{key} must be embedded")
        indices = document["accessors"][primitive["indices"]]["count"]
        if indices <= 0 or indices % 3:
            raise ValueError("expected a nonempty triangle index buffer")
        return indices // 3
    except (KeyError, IndexError, TypeError, ValueError, struct.error) as exc:
        raise ComfyError(f"Invalid asset GLB {path}: {exc}") from exc


def _prepare_inputs(image_path, mask_path):
    from PIL import Image, ImageOps

    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        if any(getattr(item, "n_frames", 1) != 1 for item in (image, mask)):
            raise ValueError("the crop and mask must each contain one frame")
        image = ImageOps.exif_transpose(image).convert("RGB")
        mask = ImageOps.exif_transpose(mask).convert("L")
        if image.size != mask.size:
            raise ValueError(f"crop {image.size} and mask {mask.size} must have the same dimensions")
        peak = mask.getextrema()[1]
        if peak == 0:
            raise ValueError("mask contains no visible foreground. Use a white-on-black grayscale mask.")
        if peak <= 204:
            # The template finds the bounding box from pixels above 204.
            mask = mask.point([min(255, round(value * 255 / peak)) for value in range(256)])

    inputs = {}
    for name, item in (("crop.png", image), ("mask.png", mask)):
        # A black border prevents the crop node from inverting edge-touching masks.
        buffer = BytesIO()
        ImageOps.expand(item, border=1, fill=0).save(buffer, format="PNG")
        inputs[name] = buffer.getvalue()
    return inputs


def _prepare_views(paths):
    from PIL import Image, ImageOps

    inputs = {}
    for side, path in zip(VIEW_ORDER, paths):
        with Image.open(path) as source:
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError(f"Expected a single-frame {side} view in {path}")
            view = ImageOps.exif_transpose(source).convert("RGBA")
        dimension = max(view.size)
        square = Image.new("RGB", (dimension, dimension))
        square.paste(view, ((dimension - view.width) // 2, (dimension - view.height) // 2), view)
        buffer = BytesIO()
        square.save(buffer, format="PNG")
        inputs[f"{side}.png"] = buffer.getvalue()
    return inputs


def _run_job(args, execute):
    if args.output.suffix.lower() != ".glb":
        raise ValueError("output must end in .glb")
    image = "crop.png" if args.image is not None else None
    mask = "mask.png" if args.mask is not None else None
    views = [f"{side}.png" for side in VIEW_ORDER] if args.views is not None else None
    graph = build_graph(image, mask, args.generator, args.resolution, args.seed, args.faces, views=views)
    inputs = _prepare_views(args.views) if views else _prepare_inputs(args.image, args.mask)
    result = execute(graph, inputs)
    glb = result.single_file("save", ".glb")
    missing_timings = graph.keys() - result.node_seconds.keys()
    if missing_timings:
        raise ComfyError(f"Missing timings for {', '.join(sorted(missing_timings))}. See {result.run_dir}")
    model, vision = GENERATORS[args.generator]
    settings = {
        "generator": args.generator, "resolution": args.resolution,
        "seed": args.seed, "faces": args.faces, "texture_size": ATLAS_SIZE,
        "model": model, "vision_encoder": vision, "shape_vae": SHAPE_VAE, "texture_vae": TEXTURE_VAE,
    }
    if views:
        settings["views"] = {side: str(path.resolve()) for side, path in zip(VIEW_ORDER, args.views)}
        settings["horizontal_fov_degrees"] = PIXAL_MULTIVIEW_FOV
    else:
        settings["image"] = str(args.image.resolve())
        settings["mask"] = str(args.mask.resolve())
        if args.generator == "pixal3d":
            settings["horizontal_fov_degrees"] = PIXAL_FOV
    manifest = {
        "settings": settings,
        "seconds_per_stage": {
            stage: round(sum(result.node_seconds[node_id] for node_id in node_ids if node_id in graph), 4)
            for stage, node_ids in STAGES.items()
        },
        "triangle_count": _triangle_count(glb),
        "comfy_run": str(result.run_dir),
    }
    sidecar = result.run_dir / "asset.json"
    sidecar.write_text(json.dumps(manifest, indent=2) + "\n")
    publish_file(glb, args.output)
    publish_file(sidecar, args.output.with_suffix(".json"))
    print(f"{args.output} and {args.output.with_suffix('.json')}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--mask", type=Path, help="White foreground on a black background")
    parser.add_argument("--views", type=Path, nargs=4, metavar=("FRONT", "LEFT", "BACK", "RIGHT"),
                        help="Views on black or transparent backgrounds for pixal3d-mv")
    parser.add_argument("--generator", choices=GENERATORS, required=True)
    parser.add_argument("--resolution", type=int, choices=(512, 1024), required=True)
    parser.add_argument("--seed", type=seed_arg, required=True)
    parser.add_argument("--faces", type=int, default=60_000)
    parser.add_argument("-o", "--output", type=Path, required=True)
    return run_cli(parser, argv, "production.asset", _run_job)


if __name__ == "__main__":
    raise SystemExit(main())

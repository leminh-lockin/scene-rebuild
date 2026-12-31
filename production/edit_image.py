"""Edit or generate an image with FLUX Klein."""

import argparse
from pathlib import Path
import re

from .comfy import ComfyError, node, publish_file, run_cli, seed_arg


MODELS = {
    "flux2": ("flux-2-klein-4b-fp8.safetensors", "qwen_3_4b_fp4_flux2.safetensors"),
    "flux3": ("flux-3-image-klein-INT8-ConvRot.safetensors",
              "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors"),
}
FLUX_VAE = "flux2-vae.safetensors"
MAX_SIZE = 16384  # ComfyUI's latent dimension limit.


def size_arg(value):
    match = re.fullmatch(r"(\d+)[xX](\d+)", value)
    if match is None:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT")
    width, height = map(int, match.groups())
    if not 1 <= width <= MAX_SIZE or not 1 <= height <= MAX_SIZE:
        raise argparse.ArgumentTypeError(f"dimensions must be between 1 and {MAX_SIZE}")
    return width, height


def build_graph(images, prompt, seed, size, model="flux2"):
    """Flatten the shipped FLUX Klein distilled image-edit workflows."""
    if model == "flux2" and len(images) not in (1, 2):
        raise ValueError("FLUX.2 edit requires one or two reference images")
    if model == "flux3" and len(images) > 3:
        raise ValueError("FLUX.3 supports up to three reference images")
    unet, encoder = MODELS[model]
    width, height = size
    latent_width = (width + 15) // 16 * 16
    latent_height = (height + 15) // 16 * 16
    graph = {
        "model": node("UNETLoader", unet_name=unet, weight_dtype="default"),
        "clip": node("CLIPLoader", clip_name=encoder, type=model, device="default"),
        "vae": node("VAELoader", vae_name=FLUX_VAE),
        "prompt": node("CLIPTextEncode", text=prompt, clip=["clip", 0]),
        "latent": node("EmptyFlux2LatentImage", width=latent_width, height=latent_height, batch_size=1),
    }
    if model == "flux3" and not images:
        graph["negative_prompt"] = node("CLIPTextEncode", text="", clip=["clip", 0])
    else:
        graph["negative_prompt"] = node("ConditioningZeroOut", conditioning=["prompt", 0])
    if model == "flux2":
        _add_flux2_sampler(graph, images, seed, latent_width, latent_height)
    else:
        _add_flux3_sampler(graph, images, seed)

    graph["decode"] = node("VAEDecode", samples=["sample", 0], vae=["vae", 0])
    output = ["decode", 0]
    if (width, height) != (latent_width, latent_height):
        graph["crop"] = node("ImageCropV2", image=output, crop_region={
            "x": (latent_width - width) // 2, "y": (latent_height - height) // 2,
            "width": width, "height": height,
        })
        output = ["crop", 0]
    graph["save"] = node("SaveImage", images=output, filename_prefix="edit")
    return graph


def _add_flux2_sampler(graph, images, seed, latent_width, latent_height):
    positive, negative = ["prompt", 0], ["negative_prompt", 0]
    for index, image in enumerate(images, start=1):
        load, scale, encode = f"load_{index}", f"scale_{index}", f"encode_{index}"
        graph[load] = node("LoadImage", image=image)
        graph[scale] = node("ImageScaleToTotalPixels", image=[load, 0],
                            upscale_method="nearest-exact", megapixels=1.0, resolution_steps=1)
        graph[encode] = node("VAEEncode", pixels=[scale, 0], vae=["vae", 0])
        positive_id, negative_id = f"positive_ref_{index}", f"negative_ref_{index}"
        graph[positive_id] = node("ReferenceLatent", conditioning=positive, latent=[encode, 0])
        graph[negative_id] = node("ReferenceLatent", conditioning=negative, latent=[encode, 0])
        positive, negative = [positive_id, 0], [negative_id, 0]

    graph.update({
        "noise": node("RandomNoise", noise_seed=seed),
        "sampler": node("KSamplerSelect", sampler_name="euler"),
        "schedule": node("Flux2Scheduler", steps=4, width=latent_width, height=latent_height),
        "guider": node("CFGGuider", model=["model", 0], positive=positive, negative=negative, cfg=1.0),
        "sample": node("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0],
                       sampler=["sampler", 0], sigmas=["schedule", 0], latent_image=["latent", 0]),
    })


def _add_flux3_sampler(graph, images, seed):
    positive, negative = ["prompt", 0], ["negative_prompt", 0]
    if images:
        references = {}
        for index, image in enumerate(images):
            load = f"load_{index + 1}"
            graph[load] = node("LoadImage", image=image)
            references[f"images.image{index}"] = [load, 0]
        graph["references"] = node("ReferenceMultiLatent", positive=positive, negative=negative,
                                   vae=["vae", 0], resolution="resize",
                                   **{"resolution.megapixels": 1.0}, **references)
        positive, negative = ["references", 0], ["references", 1]

    # The edit template also offers EmptyFlux2LatentImage for a custom canvas.
    graph["sample"] = node("KSampler", model=["model", 0], positive=positive, negative=negative,
                           latent_image=["latent", 0], seed=seed, steps=16, cfg=1.0,
                           sampler_name="euler", scheduler="simple", denoise=1.0)


def _run_job(args, execute):
    from PIL import Image

    if args.output.suffix.lower() != ".png":
        raise ValueError("output must end in .png")
    inputs = {f"reference_{index}{image.suffix.lower()}": image
              for index, image in enumerate(args.image, start=1)}
    graph = build_graph(list(inputs), args.prompt, args.seed, args.size, args.model)
    for image in inputs.values():
        with Image.open(image) as reference:
            if getattr(reference, "n_frames", 1) != 1:
                raise ValueError(f"Expected a single-frame reference in {image}")
    result = execute(graph, inputs)
    image = result.single_file("save", ".png")
    with Image.open(image) as rendered:
        if rendered.size != args.size:
            raise ComfyError(f"Expected image size {args.size}, got {rendered.size}. See {result.run_dir}")
    publish_file(image, args.output)
    print(args.output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="flux2")
    parser.add_argument("--image", type=Path, action="append", default=[],
                        help="Repeat for each reference. FLUX.2 takes 1–2 and FLUX.3 takes 0–3.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=seed_arg, required=True)
    parser.add_argument("--size", type=size_arg, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    return run_cli(parser, argv, "production.edit_image", _run_job)


if __name__ == "__main__":
    raise SystemExit(main())

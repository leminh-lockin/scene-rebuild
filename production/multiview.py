"""Write four image-edit jobs for the Pixal3D camera rig."""

import argparse
import json
from pathlib import Path

from .asset import VIEW_ORDER
from .comfy import seed_arg
from .edit_image import MODELS


CAMERA = {
    "front": "directly in front of the object (0° azimuth)",
    "left": "directly at the object's own left side (90° from the front)",
    "back": "directly behind the object (180° from the front)",
    "right": "directly at the object's own right side (90° from the front)",
}


def build_jobs(image, description, output, model, seed):
    reference = "<ref_image_0>" if model == "flux3" else "the reference image"
    jobs = []
    for side in VIEW_ORDER:
        prompt = (
            f"A studio product photograph of the same {description} shown in {reference}, "
            f"with the camera {CAMERA[side]}. The camera is level with the object's center "
            "at zero elevation, with a 20-degree horizontal field of view. Preserve the object's exact "
            "proportions, materials, colors, seams, wear, and asymmetric details. Show the whole "
            "object alone, centered on a seamless pure black background, without cast shadows, "
            "text, or other objects. Use even lighting and keep the same scale in every view, "
            "with roughly five percent margin on each side of the widest view."
        )
        jobs.append([
            "--model", model, "--image", str(image.resolve()), "--prompt", prompt,
            "--seed", str(seed), "--size", "1024x1024", "-o", str(output.resolve() / f"{side}.png"),
        ])
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True, help="Asset ID to identify the job list")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--describe", required=True)
    parser.add_argument("--model", choices=MODELS, default="flux2")
    parser.add_argument("--seed", type=seed_arg, default=42)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if not args.image.is_file():
            raise ValueError(f"Reference image does not exist: {args.image}")
        description = args.describe.strip()
        if not description:
            raise ValueError("--describe must contain an object description")
        jobs = build_jobs(args.image, description, args.output, args.model, args.seed)
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / "jobs.json"
        path.write_text(json.dumps(jobs, indent=2) + "\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{args.asset} view jobs written to {path}")


if __name__ == "__main__":
    main()

"""Queue entry point. The render worker runs in Blender's Python."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path.home() / ".local/opt/blender-5.3.1-linux-x64/blender"


def camera_move(value):
    mode, sep, number = value.partition(":")
    try:
        amount = float(number)
    except ValueError:
        amount = float("nan")
    if not sep or not float("-inf") < amount < float("inf"):
        raise argparse.ArgumentTypeError("use flight:T or yaw:DEG")
    if mode == "yaw" or (mode == "flight" and 0 <= amount <= 1):
        return mode, amount
    raise argparse.ArgumentTypeError("flight:T takes a fraction between 0 and 1")


def configure_device(scene, requested):
    if requested != "cpu":
        import bpy
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA") if requested == "auto" else (requested.upper(),):
            try:
                prefs.compute_device_type = backend
                devices = prefs.get_devices_for_type(backend)
            except (TypeError, RuntimeError, ValueError):
                continue
            if any(d.type == backend for d in devices):
                for device in prefs.devices:
                    device.use = device.type == backend
                scene.cycles.device = "GPU"
                return backend
        if requested != "auto":
            raise RuntimeError(f"No Cycles {requested.upper()} device found")
    scene.cycles.device = "CPU"
    return "CPU"


def pass_output(scene, path):
    import bpy
    from city import look
    from city.layout import LIGHT_GROUPS

    tree = scene.compositing_node_group
    if not tree:
        tree = bpy.data.node_groups.new("City passes", "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        scene.compositing_node_group = tree
        output = tree.nodes.new("NodeGroupOutput")
    else:
        output = None
    source = look.outputs(tree, scene)      # the light groups come out denoised
    render = tree.nodes["city_layers"]
    filenode = tree.nodes.new("CompositorNodeOutputFile")
    filenode.directory = str(path)
    filenode.file_name = "city-passes"
    filenode.format.file_format = "OPEN_EXR_MULTILAYER"
    filenode.format.color_depth = "32"
    filenode.save_as_render = False
    filenode.file_output_items.clear()
    sockets = {"depth": (source["depth"], "FLOAT"), "alpha": (source["alpha"], "FLOAT"),
               "height": (source["height"], "FLOAT"), "ids": (render.outputs["Object Index"], "FLOAT")}
    sockets.update({g: (source[g], "RGBA") for g in LIGHT_GROUPS})
    for key, (socket, kind) in sockets.items():
        filenode.file_output_items.new(kind, key)
        tree.links.new(socket, filenode.inputs[key])
    if output:
        tree.links.new(render.outputs["Image"], output.inputs["Image"])


def pack_passes(exr_path, out, horizon):
    import numpy as np
    import OpenEXR
    from city.layout import LIGHT_GROUPS

    with OpenEXR.File(str(exr_path), separate_channels=True) as source:
        channels = {name: channel for part in source.parts for name, channel in part.channels.items()}
        arrays = {}
        for name in ("depth", "alpha", "height", "ids"):
            data = next(channel.pixels for key, channel in channels.items() if key.split(".")[0] == name)
            arrays[name] = np.rint(data).astype(np.int32) if name == "ids" else data.astype(np.float32)
        for group in LIGHT_GROUPS:
            arrays[group] = np.stack([channels[f"{group}.{c}"].pixels for c in "RGB"], axis=-1)
    np.savez(out / "passes.npz", horizon=np.float32(horizon), **arrays)


def worker(args):
    import bpy
    from math import radians

    sys.path.insert(0, str(ROOT))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    device = configure_device(scene, args.device)
    scene.cycles.samples = args.samples
    # The compositor denoises each light group (look.outputs); it only needs the guide passes from Cycles.
    scene.cycles.use_denoising = False
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    for layer in scene.view_layers:
        layer.cycles.use_denoising = True
        layer.cycles.denoising_store_passes = True
        if args.passes:
            layer.use_pass_z = layer.use_pass_object_index = True
            from city.layout import LIGHT_GROUPS
            for name in LIGHT_GROUPS:
                if name not in layer.lightgroups:
                    layer.lightgroups.add(name=name)
    render = scene.render
    render.resolution_y = max(1, round(render.resolution_y * args.width / render.resolution_x))
    render.resolution_x = args.width
    render.resolution_percentage = 100
    if args.camera:
        mode, amount = args.camera
        yaw = 30 * amount if mode == "flight" else amount
        scene.camera.rotation_euler.z -= radians(yaw)
        if mode == "flight":
            scene.camera.location.y += 60 * amount
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    render.filepath = str(out / "beauty.png")
    render.image_settings.file_format = "PNG"
    render.image_settings.color_depth = "8"
    render.film_transparent = True
    from city import look
    if "look" in scene:   # the haze follows the camera and the size of the picture
        look.to_blender(scene, json.loads(scene["look"]))
    else:
        scene.cycles.use_denoising = True
    with TemporaryDirectory(prefix=".passes-", dir=out) as temp:
        if args.passes:
            pass_output(scene, Path(temp))
        start = perf_counter()
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError:
            if args.device != "auto" or device != "OPTIX":
                raise
            device = configure_device(scene, "cuda")
            bpy.ops.render.render(write_still=True)
        elapsed = perf_counter() - start
        if args.passes:
            exr = next(Path(temp).glob("*.exr"))
            pack_passes(exr, out, look.horizon_of(scene))
            (out / "scene.json").write_text(scene.get("city_ids", "{}") + "\n", encoding="utf-8")
    print(f"Render {elapsed:.2f} s | {render.resolution_x}×{render.resolution_y} | {device}", flush=True)
    return device


def render_job(args):
    env = os.environ.copy()
    no_sound = str(Path.home() / ".cache/sr-nosound")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (no_sound, env.get("LD_LIBRARY_PATH"))))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [str(BLENDER), "-b", "-t", "5", str(args.blend.resolve()), "--python-exit-code", "1",
               "-P", str(Path(__file__).resolve()), "--", "_worker", str(args.blend),
               str(args.out.resolve()), "--width", str(args.width), "--samples", str(args.samples),
               "--device", args.device]
    if args.passes:
        command.append("--passes")
    if args.camera:
        command.extend(("--camera", f"{args.camera[0]}:{args.camera[1]}"))

    query = ("nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits")
    monitor = args.device != "cpu" and shutil.which(query[0])
    peak = None
    with subprocess.Popen(command, cwd=ROOT, env=env) as render:
        while render.poll() is None:
            if monitor:
                try:
                    data = subprocess.check_output(query, stderr=subprocess.DEVNULL, text=True, timeout=2)
                except (OSError, subprocess.SubprocessError):
                    monitor = False
                else:
                    used = []
                    for line in data.splitlines():
                        pid, _, memory = line.partition(",")
                        if pid.strip() == str(render.pid) and memory.strip().isdigit():
                            used.append(int(memory.strip()))
                    peak = max(peak or 0, sum(used))
            try:
                render.wait(timeout=.25 if monitor else None)
            except subprocess.TimeoutExpired:
                continue
        if render.returncode:
            raise SystemExit(render.returncode)
    if args.device == "cpu":
        print("Peak GPU memory 0 MiB (CPU render)")
    elif peak is None:
        print("Peak GPU memory unavailable")
    else:
        print(f"Peak GPU memory {peak} MiB (sampled)")


def main():
    inner = "--" in sys.argv and "_worker" in sys.argv
    argv = sys.argv[sys.argv.index("--")+1:] if inner else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="python -m city.job")
    parser.add_argument("command", choices=("render", "_worker"))
    parser.add_argument("blend", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--camera", type=camera_move)
    parser.add_argument("--passes", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "optix", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.width <= 0 or args.samples <= 0:
        parser.error("--width and --samples must be positive")
    if inner:
        worker(args)
    else:
        render_job(args)


if __name__ == "__main__":
    main()

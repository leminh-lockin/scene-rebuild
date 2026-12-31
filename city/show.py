"""City showcase and blind vote.

For each picture, VIEWS.json maps its ID to:
    {"picture": "concept.jpg", "frontier": "frontier-dir",
     "local": "local-dir", "plain": "plain-dir"}
The three directories come from 'plain' and contain picture.png, left.png and
right.png. Pass the other two blends via --match on each run to share the
shortest safe camera moves. Manifest paths are relative to VIEWS.json.
"""

import argparse
import base64
from contextlib import contextmanager
import hashlib
from io import BytesIO
from itertools import product
import json
from math import ceil, hypot, isfinite, radians
import os
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import sys
from threading import Timer

from city.job import BLENDER, ROOT, configure_device

GPU_LOCK = ROOT / "runs/.gpu.lock"
VIEWS = ("picture", "left", "right")
METHODS = ("frontier", "local")
QUESTIONS = {"prefer": "Which would you rather have?", "likeness": "Which is closer to the picture?"}
SIDES = ("left", "right", "equal")


def ease(t):
    return t**3 * (10 + t * (-15 + 6 * t))


def flight_pose(t, side=0, rise=0):
    progress = ease(t)
    return (*flight_offset(progress, side, rise), 30 * progress)


def flight_offset(progress, side, rise):
    shift = ease(min(1, 4 * progress))
    return side * shift, 60 * progress, rise * shift


def safe_flight(clear):
    offsets = [(0, 0)]
    for distance in (6, 12, 24, 48, 96, 192):
        offsets.extend((side, rise) for side, rise in
                       ((0, distance), (distance, 0), (-distance, 0),
                        (distance, distance), (-distance, distance)))
    for side, rise in offsets:
        # The shift's peak slope is 7.5. Samples are at most half a metre apart.
        steps = ceil(2 * (60 + 7.5 * hypot(side, rise)))
        if all(clear(flight_offset(i / steps, side, rise), 6.25) for i in range(steps + 1)):
            return side, rise
    raise ValueError("No clear flight from the picture camera")


class CameraProbe:
    def __init__(self, scene, camera):
        import bpy
        from mathutils import Vector

        self.scene = scene
        self.graph = bpy.context.evaluated_depsgraph_get()
        self.data = camera.data
        self.matrix = camera.evaluated_get(self.graph).matrix_world.copy()
        self.origin = self.matrix.translation
        self.forward = self.matrix.to_3x3() @ Vector((0, 0, -1))
        self.ahead = self.forward.copy()
        self.ahead.z = 0
        if self.ahead.length < 1e-6:
            self.ahead = self.matrix.to_3x3() @ Vector((0, 1, 0))
            self.ahead.z = 0
        self.ahead.normalize()
        self.right = Vector((self.ahead.y, -self.ahead.x, 0))
        self.up = Vector((0, 0, 1))
        self.meshes = []
        self.bounds = None

    def point(self, offset):
        side, forward, rise = offset
        return self.origin + side * self.right + forward * self.ahead + rise * self.up

    def clear(self, offset, radius):
        import numpy as np
        from mathutils.bvhtree import BVHTree

        if self.bounds is None:
            from mathutils import Vector

            bounds = []
            for instance in self.graph.object_instances:
                obj = instance.object
                if obj.type != "MESH" or obj.hide_render or not obj.data.polygons:
                    continue
                matrix = instance.matrix_world.copy()
                corners = np.array([matrix @ Vector(corner) for corner in obj.bound_box])
                bounds.append((corners.min(axis=0), corners.max(axis=0)))
                self.meshes.append((obj.data, matrix))
            self.bounds = np.asarray(bounds).reshape(-1, 2, 3)
        origin = self.point(offset)
        low, high = self.bounds[:, 0], self.bounds[:, 1]
        xyz = np.asarray(origin)
        nearby = np.all((low <= xyz + radius) & (high >= xyz - radius), axis=1)
        for index in np.flatnonzero(nearby):
            entry = self.meshes[index]
            if isinstance(entry, tuple):
                mesh, matrix = entry
                entry = BVHTree.FromPolygons([matrix @ v.co for v in mesh.vertices],
                                             [p.vertices[:] for p in mesh.polygons])
                self.meshes[index] = entry
            if entry.find_nearest(origin, radius)[0] is not None:
                return False
            if np.all((low[index] < xyz) & (xyz < high[index])):
                directions = (self.up, -self.up, self.right, -self.right, self.ahead, -self.ahead)
                if all(normal is not None and normal.dot(direction) > 0
                       for direction in directions
                       for _, normal, _, _ in (entry.ray_cast(origin, direction),)):
                    return False
        return True

    def middle(self):
        from mathutils import Vector

        corners = self.data.view_frame(scene=self.scene)
        center = sum(corners, Vector()) / 4
        span = max(p.x for p in corners) - min(p.x for p in corners)
        height = max(p.y for p in corners) - min(p.y for p in corners)
        rotation = self.matrix.to_quaternion()
        depths = []
        for x, y in product(range(-2, 3), repeat=2):
            sample = center + Vector((span * x * .05, height * y * .05, 0))
            direction = rotation @ sample.normalized()
            origin = self.origin
            if self.data.type == "ORTHO":
                direction = self.forward.normalized()
                origin = origin + rotation @ Vector((sample.x, sample.y, 0))
            hit, location, *_ = self.scene.ray_cast(self.graph, origin, direction,
                                                     distance=self.data.clip_end)
            if hit:
                depths.append((location - origin).dot(self.forward.normalized()))
        return median(depths) if depths else 60.0

    def limit(self, move):
        from mathutils import Vector

        steps = max(1, ceil(Vector(move).length))
        for step in range(1, steps + 1):
            if not self.clear(tuple(v * step / steps for v in move), 1.25):
                return (step - 1) / steps
        return 1.0

    def set_pose(self, camera, pose):
        from mathutils import Quaternion

        camera.location = self.point(pose[:3])
        camera.rotation_mode = "QUATERNION"
        camera.rotation_quaternion = Quaternion(self.up, -radians(pose[3])) @ self.matrix.to_quaternion()


def picture_camera(scene, plain=False):
    camera = (scene.objects.get("InputCamera") if plain else None) or scene.camera
    if camera is None or camera.type != "CAMERA":
        raise ValueError("The scene has no picture camera")
    return camera


def plain_moves(probe):
    distance = probe.middle()
    return ((-.05 * distance, 0, 0, -12), (0, .10 * distance, 0, 8))


def plain_limits(scene):
    probe = CameraProbe(scene, picture_camera(scene, plain=True))
    return [probe.limit(move[:3]) for move in plain_moves(probe)]


@contextmanager
def render_slot(device):
    if device == "cpu":
        yield
        return
    import fcntl

    with GPU_LOCK.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        def timed_out():
            os.write(2, b"GPU slot expired. Run again to resume, or use --device cpu.\n")
            os._exit(124)

        timer = Timer(117, timed_out)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            fcntl.flock(lock, fcntl.LOCK_UN)


def prepare_render(scene, args, preserve=False):
    render = scene.render
    target = args.width
    if args.command == "flight":
        target = max(2, target // 2 * 2)
    height = round(target * render.resolution_y / render.resolution_x)
    if args.command == "flight":
        height = max(2, round(height / 2) * 2)
    render.resolution_x, render.resolution_y = target, max(1, height)
    render.resolution_percentage = 100
    render.use_file_extension = True
    render.image_settings.file_format = "PNG"
    if not preserve:
        render.image_settings.color_depth = "8"
    if render.engine == "CYCLES":
        scene.cycles.samples = args.samples
        configure_device(scene, "cpu" if args.device == "cpu" else "auto")
    elif render.engine == "BLENDER_EEVEE":
        if args.device == "cpu":
            raise ValueError("EEVEE needs --device gpu")
        scene.eevee.taa_render_samples = args.samples
    if args.device == "cpu":
        render.compositor_device = "CPU"


def refresh_look(scene, device):
    if "look" in scene:
        from city import look

        look.to_blender(scene, json.loads(scene["look"]))
    if device == "cpu":
        scene.render.compositor_denoise_device = "CPU"


def depth_output(scene, folder):
    import bpy

    layer = scene.view_layers[0]
    layer.use_pass_z = True
    tree = scene.compositing_node_group
    if tree is None:
        tree = bpy.data.node_groups.new("Flight depth", "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        scene.compositing_node_group = tree
        output = tree.nodes.new("NodeGroupOutput")
        render = tree.nodes.new("CompositorNodeRLayers")
        tree.links.new(render.outputs["Image"], output.inputs["Image"])
    else:
        render = tree.nodes.get("city_layers")
        if render is None:
            render = tree.nodes.new("CompositorNodeRLayers")
    render.layer = layer.name
    node = tree.nodes.new("CompositorNodeOutputFile")
    node.directory, node.file_name = str(folder), "depth"
    node.format.media_type = "IMAGE"
    node.format.file_format = "OPEN_EXR"
    node.format.color_depth = "32"
    node.save_as_render = False
    node.file_output_items.clear()
    node.file_output_items.new("RGBA", "z")
    tree.links.new(render.outputs["Depth"], node.inputs["z"])
    scene.render.use_compositing = True
    return node


def save_depth(exr, target):
    import bpy
    import numpy as np

    image = bpy.data.images.load(str(exr), check_existing=False)
    width, height = image.size
    pixels = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(pixels)
    depth = pixels.reshape(height, width, -1)[::-1, :, 0].copy()
    bpy.data.images.remove(image)
    depth[(depth <= 0) | (depth >= 1e9)] = np.inf
    partial = target.with_suffix(".part.npz")
    np.savez_compressed(partial, depth=depth)
    partial.replace(target)
    exr.unlink()


def render_png(scene, output):
    import bpy

    partial = output.with_suffix(".part.png")
    scene.render.filepath = str(partial)
    bpy.ops.render.render(write_still=True)
    partial.replace(output)


def depth_frames(total):
    count = min(10, total)
    return {round(i * (total - 1) / max(1, count - 1)): f"{i:02d}.npz" for i in range(count)}


def render_flight(scene, probe, camera, args):
    scene.render.use_persistent_data = True
    side, rise = safe_flight(probe.clear)
    print(f"Flight offset: {side} m sideways, {rise} m up", flush=True)
    total = round(args.seconds * args.fps)
    depths = depth_frames(total)
    for index in range(total):
        png = args.out / f"{index:06d}.png"
        depth = args.out / depths[index] if index in depths else None
        if png.is_file() and (depth is None or depth.is_file()):
            continue
        probe.set_pose(camera, flight_pose(index / max(1, total - 1), side, rise))
        with render_slot(args.device):
            refresh_look(scene, args.device)
            if depth:
                for exr in args.out.glob("depth*.exr"):
                    exr.unlink()
                node = depth_output(scene, args.out)
            render_png(scene, png)
            if depth:
                save_depth(next(args.out.glob("depth*.exr")), depth)
                tree = scene.compositing_node_group
                tree.nodes.remove(node)


DAWN = {
    "time": "dawn", "moon": None, "key_dir": [57, 12], "tint_key": "#ffd0a3",
    "gain_key": 1.4, "gain_sky": 1.35, "sky_low": "#edae89", "sky_high": "#5e83ae",
    "haze_low": "#daa28c", "haze_high": "#6788aa", "haze_gain": .95, "mist": .42,
    "canyon": .025, "glow": .12, "exposure": .1, "contrast": 1.12,
    "shadow_tint": "#c3d4ff", "highlight_tint": "#fff1dd",
}


def build_dawn(args):
    import bpy
    from city.build import build, load_form
    from city.look import DEFAULT

    form = load_form(args.source)
    values = {**DEFAULT, **form.get("look", {})}
    form["look"] = {**values, **DAWN, "gain_windows": max(.05, values["gain_windows"] * .22),
                    "gain_signs": max(.05, values["gain_signs"] * .45)}
    build(form)
    bpy.ops.file.pack_all()
    partial = args.out / "scene.part.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(partial), compress=True)
    partial.replace(args.out / "scene.blend")


def worker(args):
    import bpy

    limits = []
    if args.command == "plain" and args.match:
        for path in args.match:
            bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
            limits.append(plain_limits(bpy.context.scene))
        bpy.ops.wm.open_mainfile(filepath=str(args.source), load_ui=False, use_scripts=False)

    if args.command == "dawn":
        if (args.out / "scene.blend").exists():
            bpy.ops.wm.open_mainfile(filepath=str(args.out / "scene.blend"), load_ui=False, use_scripts=False)
        else:
            build_dawn(args)
    scene = bpy.context.scene
    source = picture_camera(scene, plain=args.command == "plain")
    probe = CameraProbe(scene, source)
    camera = bpy.data.objects.new("Show camera", source.data.copy())
    scene.collection.objects.link(camera)
    scene.camera = camera

    if args.command == "flight":
        with render_slot(args.device):
            prepare_render(scene, args)
        render_flight(scene, probe, camera, args)
        return

    poses = {"picture": (0, 0, 0, 0)}
    if args.command == "plain":
        moves = plain_moves(probe)
        limits.append([probe.limit(move[:3]) for move in moves])
        factors = [min(group) for group in zip(*limits)]
        print(f"Vote move fractions: {factors[0]:.3f}, {factors[1]:.3f}", flush=True)
        for name, pose, factor in zip(VIEWS[1:], moves, factors):
            poses[name] = (*(v * factor for v in pose[:3]), pose[3])  # a turn cannot hit anything: never shortened
    elif args.command == "stills":
        poses.update(wide_1=(-18, 55, 70, 15), wide_2=(42, 30, 19, -23))

    for name, pose in poses.items():
        output = args.out / f"{name}.png"
        if output.is_file():
            continue
        probe.set_pose(camera, pose)
        if name.startswith("wide"):
            camera.data.sensor_fit = "HORIZONTAL"
            camera.data.angle = radians(75)
        with render_slot(args.device):
            prepare_render(scene, args, preserve=args.command == "plain")
            refresh_look(scene, args.device)
            render_png(scene, output)


def blender_job(args, folder):
    env = os.environ.copy()
    no_sound = str(Path.home() / ".cache/sr-nosound")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (no_sound, env.get("LD_LIBRARY_PATH"))))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(folder)
    command = [str(BLENDER), "-b", "-t", "5", "--disable-autoexec"]
    if args.command == "dawn":
        command.append("--factory-startup")
    else:
        command.append(str(args.source))
    command += ["--python-exit-code", "1", "--python-expr",
                f"import sys; sys.path.insert(0, {str(ROOT)!r}); from city.show import main; main()",
                "--", args.command, str(args.source), str(folder), "--width", str(args.width),
                "--samples", str(args.samples), "--device", args.device]
    if args.command == "flight":
        command += ["--seconds", str(args.seconds), "--fps", str(args.fps)]
    for path in getattr(args, "match", []):
        command += ["--match", str(path)]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def render_job(args):
    args.source = args.source.resolve(strict=True)
    args.out = args.out.resolve()
    if args.command == "plain":
        args.match = [p.resolve(strict=True) for p in args.match]
    flight = args.command == "flight"
    folder = args.out.with_name(f".{args.out.name}.frames") if flight else args.out
    folder.mkdir(parents=True, exist_ok=True)
    settings = {key: getattr(args, key) for key in ("command", "width", "samples", "fps", "seconds")
                if hasattr(args, key)}
    settings["sources"] = [[str(path), path.stat().st_size, path.stat().st_mtime_ns]
                           for path in [args.source, *getattr(args, "match", [])]]
    manifest = folder / ".render.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError(f"{folder} already holds renders with different inputs or settings")
    if not manifest.exists():
        partial = manifest.with_suffix(".part")
        partial.write_text(json.dumps(settings))
        partial.replace(manifest)
    blender_job(args, folder)
    if flight:
        partial = args.out.with_suffix(".part.mp4")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate",
                        str(args.fps), "-i", str(folder / "%06d.png"), "-c:v", "libx264",
                        "-threads", "5", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(partial)], check=True)
        partial.replace(args.out)
        depth_dir = args.out.parent / "flight"
        depth_dir.mkdir(exist_ok=True)
        for name in depth_frames(round(args.seconds * args.fps)).values():
            partial = depth_dir / f".{name}.part"
            shutil.copyfile(folder / name, partial)
            partial.replace(depth_dir / name)


def jpeg(path, width, quality):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((width, width), Image.Resampling.LANCZOS)
        image.info.clear()
        data = BytesIO()
        image.save(data, "JPEG", quality=quality, optimize=True)
        return data.getvalue()


def sheet(picture, frontier, local, plain, out):
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    labels = ("Picture", "Our scene, frontier form", "Our scene, local form", "Plain Codex")
    canvas = Image.new("RGB", (1648, 1048), "#17191e")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=23)
    for index, (path, label) in enumerate(zip((picture, frontier, local, plain), labels)):
        x, y = 16 + index % 2 * 816, 16 + index // 2 * 516
        draw.text((x, y), label, font=font, fill="white")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((800, 466), Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (800 - image.width) // 2, y + 37 + (466 - image.height) // 2))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92, optimize=True)


def ballot_pairs(manifest):
    rows = json.loads(manifest.read_text())
    if not isinstance(rows, dict) or len(rows) != 4:
        raise ValueError("VIEWS.json must contain four pictures")
    pairs = list(product(sorted(rows), VIEWS, METHODS))
    rng = random.Random(79)
    rng.shuffle(pairs)
    swaps = [False, True] * (len(pairs) // 2)
    rng.shuffle(swaps)
    display, key = [], []
    for (picture, view, method), swap in zip(pairs, swaps):
        row = rows[picture]
        left, right = ("plain", method) if swap else (method, "plain")
        base = manifest.resolve().parent
        display.append((base / row["picture"], base / row[left] / f"{view}.png",
                        base / row[right] / f"{view}.png"))
        key.append({"picture": picture, "view": view, "method": method, "left": left, "right": right})
    return display, key


VOTE_HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene vote</title>
<style>
body { background:#15171b; color:#f3f3f5; font:16px system-ui; margin:0 }
main { max-width:1180px; margin:auto; padding:14px }
header, nav { display:flex; justify-content:space-between; align-items:center; gap:8px }
.reference { display:block; margin:12px auto; max-height:30vh }
img { max-width:100%; object-fit:contain; background:#0d0e10 }
.candidates { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:12px }
.candidates img { width:100%; max-height:42vh }
fieldset { margin:12px 0; border:1px solid #73757d }
label { display:inline-block; padding:5px 12px 5px 0; cursor:pointer }
button { background:#2d323b; color:inherit; border:1px solid #858995; padding:7px 12px; cursor:pointer }
:focus-visible { outline:3px solid #f9c855; outline-offset:2px }
</style>
<main>
<header><span id="progress" role="status"></span><button id="save">Download votes</button></header>
<img class="reference" id="reference" alt="Picture">
<div class="candidates">
<img id="left" alt="Left scene">
<img id="right" alt="Right scene">
</div>
<form id="questions"></form>
<nav><button id="prev">Previous pair</button><button id="next">Next pair</button></nav>
<p>Use P and N to change pairs. Use Q, W, E for the first question and A, S, D for the second.</p>
<p id="storage" role="status"></p>
</main>
<script>
const data = __DATA__;
const questions = __QUESTIONS__;
const sides = ["left", "right", "equal"];
const byId = id => document.getElementById(id);
const store = "scene-vote-" + data.id;
let state = {index:0, answers:data.pairs.map(() => ({}))};
try {
  const saved = localStorage.getItem(store);
  if (saved) state = JSON.parse(saved);
} catch (_) {
  byId("storage").textContent = "This browser cannot save progress here. Download your votes before closing.";
}
const fields = Object.keys(questions);
for (const [field, question] of Object.entries(questions)) {
  const set = document.createElement("fieldset");
  const legend = document.createElement("legend");
  legend.textContent = question;
  set.append(legend);
  for (const side of sides) {
    const label = document.createElement("label");
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = field;
    radio.value = side;
    radio.id = field + "-" + side;
    radio.addEventListener("change", () => {
      state.answers[state.index][field] = side;
      saveProgress();
    });
    label.append(radio, side[0].toUpperCase() + side.slice(1));
    set.append(label);
  }
  byId("questions").append(set);
}
function saveProgress() {
  const done = state.answers.filter(answer => fields.every(key => answer[key])).length;
  byId("progress").textContent = `Pair ${state.index + 1} of ${data.pairs.length} · ${done} answered`;
  try {
    localStorage.setItem(store, JSON.stringify(state));
  } catch (_) {
    byId("storage").textContent = "This browser cannot save progress here. Download your votes before closing.";
  }
}
function show() {
  ["reference", "left", "right"].forEach((id, i) => {
    byId(id).src = "data:image/jpeg;base64," + data.images[data.pairs[state.index][i]];
  });
  for (const radio of byId("questions").querySelectorAll("input")) {
    radio.checked = state.answers[state.index][radio.name] === radio.value;
  }
  byId("prev").setAttribute("aria-disabled", String(state.index === 0));
  byId("next").setAttribute("aria-disabled", String(state.index === data.pairs.length - 1));
  saveProgress();
}
function go(delta) {
  state.index = Math.max(0, Math.min(data.pairs.length - 1, state.index + delta));
  show();
}
byId("prev").onclick = () => go(-1);
byId("next").onclick = () => go(1);
byId("save").onclick = () => {
  const file = new Blob([JSON.stringify({id:data.id, answers:state.answers}, null, 2)],
                        {type:"application/json"});
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = "votes.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.altKey || event.metaKey) return;
  const key = event.key.toLowerCase();
  if (key === "p" || key === "n") go(key === "p" ? -1 : 1);
  const answer = "qweasd".indexOf(key);
  if (key.length === 1 && answer >= 0) {
    event.preventDefault();
    const radio = byId(fields[Math.floor(answer / 3)] + "-" + sides[answer % 3]);
    radio.click();
    radio.focus();
  }
});
show();
</script>
"""


def vote(manifest, out):
    display, key = ballot_pairs(manifest)
    display = [[p.resolve() for p in pair] for pair in display]
    paths = dict.fromkeys(p for pair in display for p in pair)
    indices = {p: i for i, p in enumerate(paths)}
    pairs = [[indices[p] for p in pair] for pair in display]
    for width, quality in ((1400, 87), (1100, 80), (850, 74), (600, 68)):
        images = [base64.b64encode(jpeg(p, width, quality)).decode("ascii") for p in paths]
        data = {"pairs": pairs, "images": images}
        payload = json.dumps(data, separators=(",", ":"))
        identifier = hashlib.sha256(payload.encode()).hexdigest()
        data["id"] = identifier
        html = VOTE_HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")))
        html = html.replace("__QUESTIONS__", json.dumps(QUESTIONS))
        if len(html.encode()) < 25_000_000:
            break
    else:
        raise ValueError("Could not fit the ballot in 25 MB")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    key_path = out.with_name("vote_key.json")
    key_path.write_text(json.dumps({"id": identifier, "pairs": key}, indent=2) + "\n")
    print(f"{len(pairs)} blind pairs | {out.stat().st_size:,} bytes | key: {key_path.name}")


def count(votes, key):
    if votes["id"] != key["id"]:
        raise ValueError("The votes and key belong to different ballots")
    answers = votes["answers"]
    if len(answers) != len(key["pairs"]):
        raise ValueError("The votes and key have different pair counts")

    def tally():
        return {q: dict.fromkeys(("ours", "plain", "equal", "missing"), 0) for q in QUESTIONS}

    pictures, views = {}, {}
    for pair, answer in zip(key["pairs"], answers):
        method = pair["method"]
        picture_group = pictures.setdefault(pair["picture"], {}).setdefault(method, tally())
        view_group = views.setdefault(pair["view"], {}).setdefault(method, tally())
        for q in QUESTIONS:
            side = answer.get(q)
            if side is None:
                choice = "missing"
            elif side == "equal":
                choice = "equal"
            elif side in SIDES:
                choice = "plain" if pair[side] == "plain" else "ours"
            else:
                raise ValueError(f"Unknown answer: {side}")
            picture_group[q][choice] += 1
            view_group[q][choice] += 1
    losses = sum(group["frontier"]["prefer"]["plain"] >= 2 for group in pictures.values())
    return pictures, views, losses


def print_count(votes, key):
    pictures, views, losses = count(json.loads(votes.read_text()), json.loads(key.read_text()))
    for label, groups in (("Picture", pictures), ("View", views)):
        for name, methods in sorted(groups.items()):
            for method, tally in sorted(methods.items()):
                print(f"{label} {name} | {method}")
                for q, question in QUESTIONS.items():
                    totals = ", ".join(f"{n} {side}" for side, n in tally[q].items())
                    print(f"  {question} {totals}")
    print(f"Plain Codex preferred in most frontier views for {losses} of {len(pictures)} pictures.")
    print("KIT TOO WEAK" if losses >= 3 else "KIT TOO WEAK rule did not trigger.")


def main(argv=None):
    inner = argv is None and "--" in sys.argv
    if inner:
        argv = sys.argv[sys.argv.index("--") + 1:]
    parser = argparse.ArgumentParser(prog="python -m city.show", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("flight", "stills", "dawn", "plain"):
        cmd = commands.add_parser(name)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("out", type=Path)
        cmd.add_argument("--width", type=int, default=1280 if name == "flight" else 1920)
        cmd.add_argument("--samples", type=int, default=12)
        cmd.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
        if name == "flight":
            cmd.add_argument("--seconds", type=float, default=20)
            cmd.add_argument("--fps", type=int, default=24)
        if name == "plain":
            cmd.add_argument("--match", action="append", type=Path, default=[],
                             help="Other blend in the vote. Repeat to share safe moves with multiple scenes.")
    for name, arguments in (("sheet", ("picture", *METHODS, "plain", "out")),
                            ("vote", ("manifest", "out")), ("count", ("votes", "key"))):
        cmd = commands.add_parser(name)
        for argument in arguments:
            cmd.add_argument(argument, type=Path)
    args = parser.parse_args(argv)
    command = args.command
    if command == "sheet":
        sheet(args.picture, args.frontier, args.local, args.plain, args.out)
    elif command == "vote":
        vote(args.manifest, args.out)
    elif command == "count":
        print_count(args.votes, args.key)
    else:
        if args.width < 2 or args.samples < 1:
            parser.error("--width must be at least 2 and --samples must be positive")
        if command == "flight" and (
            not isfinite(args.seconds) or args.seconds <= 0 or args.fps < 1
            or args.seconds * args.fps < .5
        ):
            parser.error("The duration and frame rate must give at least one frame")
        if inner:
            worker(args)
        else:
            try:
                render_job(args)
            except (ValueError, subprocess.CalledProcessError) as exc:
                parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

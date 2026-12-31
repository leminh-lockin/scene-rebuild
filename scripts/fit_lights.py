"""Blender side: one linear render per lamp group (and the sky), all else dark -> OUT/<name>.npy (float RGB).

blender -b SCENE.blend -P scripts/fit_lights.py -- OUT WIDTH SAMPLES   (GPU: run under the shared lock)"""
import sys
from pathlib import Path

import bpy
import numpy as np

out, width, samples = Path(sys.argv[-3]), int(sys.argv[-2]), int(sys.argv[-1])
out.mkdir(parents=True, exist_ok=True)
s = bpy.context.scene
s.camera = s.objects["InputCamera"]
s.render.resolution_percentage = round(100 * width / s.render.resolution_x)
s.cycles.samples, s.cycles.use_denoising = samples, True
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "OPTIX"
p.get_devices()
for d in p.devices:
    d.use = d.type == "OPTIX"
s.cycles.device = "GPU"
s.render.image_settings.file_format, s.render.image_settings.color_depth = "OPEN_EXR", "32"
sky = s.world.node_tree.nodes["Background"]
power = sky.inputs["Strength"].default_value
groups = {}
for o in s.objects:
    if o.type == "LIGHT":
        groups.setdefault(o.name.split(".")[0], []).append((o.data, o.data.energy))
glow = [(n.inputs["Emission Strength"], n.inputs["Emission Strength"].default_value) for m in bpy.data.materials if m.node_tree
        for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED" and n.inputs["Emission Strength"].default_value > 0]
for name in ["sky", "glow", *groups]:
    sky.inputs["Strength"].default_value = power if name == "sky" else 0
    for pin, v in glow:
        pin.default_value = v if name == "glow" else 0
    for g, lamps in groups.items():
        for data, e in lamps:
            data.energy = e if g == name else 0
    s.render.filepath = str(out / f"{name}.exr")
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(s.render.filepath)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    np.save(out / f"{name}.npy", a.reshape(h, w, 4)[::-1, :, :3])
print("LIGHTS_OK", list(groups))

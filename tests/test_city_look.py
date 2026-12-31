"""Tests of city/look.py and city/kit/air.py.

Proof (GPU, holds the shared lock): .venv/bin/python tests/test_city_look.py
Inside Blender:                     blender -b -P tests/test_city_look.py -- OUT_DIR W H SAMPLES LOOKS.json
"""
import fcntl
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BLENDER = Path.home() / '.local/opt/blender-5.3.1-linux-x64/blender'
LOCK = str(ROOT / 'runs/.gpu.lock')

try:
    import bpy
except ImportError:
    bpy = None


# ---------------------------------------------------------------- inside Blender: the stand-in city

def material(name, base, emission=None, strength=0.0, pattern=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (*base, 1)
    bsdf.inputs['Roughness'].default_value = 0.4
    if emission:
        bsdf.inputs['Emission Color'].default_value = (*emission, 1)
        bsdf.inputs['Emission Strength'].default_value = strength
    if pattern:                                     # rows and columns of windows, from world position
        def math_(op, a, b=None):
            n = nodes.new('ShaderNodeMath')
            n.operation = op
            for socket, v in zip(n.inputs, (a, b)):
                if isinstance(v, bpy.types.NodeSocket):
                    links.new(v, socket)
                elif v is not None:
                    socket.default_value = v
            return n.outputs[0]
        sep = nodes.new('ShaderNodeSeparateXYZ')
        links.new(nodes.new('ShaderNodeNewGeometry').outputs['Position'], sep.inputs[0])
        row = math_('GREATER_THAN', math_('FRACT', math_('DIVIDE', sep.outputs['Z'], 3.6)), 0.5)
        along = math_('ADD', sep.outputs['X'], sep.outputs['Y'])
        col = math_('GREATER_THAN', math_('FRACT', math_('DIVIDE', along, 3.0)), 0.35)
        cell = nodes.new('ShaderNodeCombineXYZ')
        for socket, (v, size) in zip(cell.inputs, ((along, 3.0), (sep.outputs['Z'], 3.6))):
            links.new(math_('FLOOR', math_('DIVIDE', v, size)), socket)
        white = nodes.new('ShaderNodeTexWhiteNoise')
        links.new(cell.outputs[0], white.inputs['Vector'])
        lit = math_('MULTIPLY', math_('MULTIPLY', row, col), math_('GREATER_THAN', white.outputs['Value'], 0.5))
        links.new(math_('MULTIPLY', lit, strength), bsdf.inputs['Emission Strength'])
    return mat


def box(name, x, y, z, sx, sy, sz, mat, group):
    verts = [(x + i * sx / 2, y + j * sy / 2, z + k * sz) for i in (-1, 1) for j in (-1, 1) for k in (0, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.lightgroup = group
    bpy.context.scene.collection.objects.link(obj)


def stand_in(look, width, height, samples, gpu):
    from city.kit import air
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    if gpu:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'OPTIX'
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == 'OPTIX'
        scene.cycles.device = 'GPU'
    cam = bpy.data.cameras.new('cam')
    cam.angle, cam.clip_end, cam.shift_y = 1.22, 20000, -0.1
    scene.camera = bpy.data.objects.new('cam', cam)
    scene.camera.location = (0, 0, 220)
    scene.camera.rotation_euler = (1.5708, 0, 0)
    scene.collection.objects.link(scene.camera)

    dark = (0.06, 0.07, 0.09)
    walls = [material(n, dark, c, 1.5, True) for n, c in
             (('warm', (1.0, 0.6, 0.28)), ('cool', (0.55, 0.75, 1.0)), ('teal', (0.3, 0.85, 0.8)))]
    signs = [material('red', dark, (1.0, 0.08, 0.05), 5.0), material('cyan', dark, (0.1, 0.8, 1.0), 4.0),
             material('white', dark, (1.0, 0.95, 0.9), 3.0)]
    road = material('road', (0.05, 0.05, 0.06), (1.0, 0.5, 0.18), 2.0)
    box('ground', 0, 4000, -2, 9000, 8200, 2, material('ground', (0.04, 0.045, 0.055)), 'key')
    rng = random.Random(3)
    for i in range(1100):
        d = 150 * 24 ** (i / 1100) * rng.uniform(0.9, 1.1)
        x = rng.uniform(-0.8, 0.8) * d
        if abs(x) < 16 + d * 0.015:
            continue
        sx, tall = rng.uniform(14, 34), rng.uniform(20, 120) * (1 + rng.random() ** 4 * 2) * min(1, 0.45 + d / 900)
        box(f'b{i}', x, d, 0, sx, sx, tall, rng.choice(walls), 'windows')
        if i % 9 == 0:
            box(f's{i}', x + sx * 0.3, d - sx / 2 - 1, tall * 0.35, 4 + d / 400, 1, tall * 0.5, rng.choice(signs), 'signs')
        if i % 11 == 0:
            box(f'm{i}', x, d, tall, 0.4 + d / 2500, 0.4, 35, material(f'mast{i}', dark), 'key')
    for k in range(70):
        box(f'r{k}', rng.uniform(-9, 9), 100 + k * k * 0.8, 0, 3, 8 + k / 3, 0.6, road, 'street')
    box('tower', 130, 1500, 0, 90, 90, 640, material('tower', dark, (0.5, 1.0, 0.95), 2.0, True), 'accent')
    box('far', -1000, 4000, 0, 260, 200, 900, walls[1], 'windows')
    box('rail', -0.62, 1.1, 218.6, 0.05, 0.05, 1.0, material('rail', (0.3, 0.2, 0.15)), 'street')     # 1 m away
    box('deck', -48, 90, 188, 26, 60, 2, material('deck', (0.4, 0.4, 0.42)), 'street')
    lamp = bpy.data.lights.new('lamp', 'POINT')
    lamp.energy, lamp.color = 4000, (1.0, 0.65, 0.35)
    o = bpy.data.objects.new('lamp', lamp)
    o.location, o.lightgroup = (-40, 80, 198), 'street'
    scene.collection.objects.link(o)

    air.sky(scene, look)
    bpy.context.view_layer.update()
    for o in (air.key_light(look), air.moon(look, scene), air.beams([(-250, 1100, 0), (420, 1900, 0)], '#8fe8ff')):
        if o:
            scene.collection.objects.link(o)
    return scene


def dump_passes(scene, tree, out, tag):
    """File Output nodes beside the look, so that passes and picture come from the same render."""
    from city import look as L
    source = L.outputs(tree, scene)
    for name, socket in source.items():
        node = tree.nodes.new('CompositorNodeOutputFile')
        node.directory, node.file_name = str(out), f'{tag}_{name}_'
        node.format.media_type = 'IMAGE'
        node.format.file_format = 'OPEN_EXR'
        node.format.color_depth = '32'
        node.save_as_render = False
        kind = 'FLOAT' if name in ('alpha', 'depth', 'height') else 'RGBA'
        node.file_output_items.new(kind, 'p')
        tree.links.new(socket, node.inputs['p'])


def read_exr(path):
    im = bpy.data.images.load(str(path))
    im.colorspace_settings.is_data = True
    w, h = im.size
    a = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, im.channels)[::-1].copy()
    bpy.data.images.remove(im)
    return a


def blender_main(out, width, height, samples, looks_file, gpu):
    from city import look as L
    out = Path(out)
    for i, lk in enumerate(json.loads(Path(looks_file).read_text())):
        scene = stand_in(lk, width, height, samples, gpu)
        tree = L.to_blender(scene, lk)
        dump_passes(scene, tree, out, f'l{i}')
        s = scene.render.image_settings
        s.file_format, s.color_mode, s.color_depth = 'PNG', 'RGB', '16'
        scene.render.filepath = str(out / f'blender{i}.png')
        bpy.ops.render.render(write_still=True)
        passes = {'horizon': L.horizon_of(scene)}
        for name in (*L.GROUPS, 'alpha', 'depth', 'height'):
            found = sorted(out.glob(f'l{i}_{name}_*.exr'))
            assert found, (name, [p.name for p in out.iterdir()])
            a = read_exr(found[0])
            passes[name] = a[..., 0] if name in ('alpha', 'depth', 'height') else a[..., :3]
        np.savez(out / f'passes{i}.npz', **passes)
        result = bpy.data.images.load(str(out / f'blender{i}.png'))
        result.colorspace_settings.is_data = True
        rgba = np.empty(width * height * result.channels, np.float32)
        result.pixels.foreach_get(rgba)
        np.save(out / f'blender{i}.npy', rgba.reshape(height, width, -1)[::-1, :, :3])


# ---------------------------------------------------------------- outside: compare

def random_look(seed):
    from city import look as L
    rng = random.Random(seed)
    hexc = lambda lo, hi: '#' + ''.join(f'{rng.randint(lo, hi):02x}' for _ in range(3))
    lk = dict(L.DEFAULT)
    for k in L.NUMBERS:
        if k.startswith('gain_'):
            lk[k] = 2 ** rng.uniform(-1.3, 1.3)
    lk.update(time=rng.choice(L.RANGES['time']), haze_start=rng.uniform(0, 400),
              haze_dist=10 ** rng.uniform(2.6, 3.8), haze_power=rng.uniform(0.5, 2), haze_gain=rng.uniform(0.3, 2),
              tint_windows=hexc(150, 255), tint_street=hexc(150, 255), tint_key=hexc(120, 255),
              haze_low=hexc(20, 160), haze_high=hexc(5, 110), sky_low=hexc(20, 180), sky_high=hexc(0, 100),
              glow=rng.uniform(0, 1), exposure=rng.uniform(-1, 1), contrast=rng.uniform(0.7, 1.5),
              saturation=rng.uniform(0.4, 1.6), shadow_tint=hexc(150, 255), highlight_tint=hexc(170, 255),
              grain=rng.uniform(0, 0.08), vignette=rng.uniform(0, 0.8),
              mist=rng.uniform(0, 3), mist_height=10 ** rng.uniform(1.3, 2.4), canyon=rng.uniform(0, 1),
              canyon_color=hexc(30, 255), moon=[rng.uniform(100, 900), rng.uniform(40, 200)] if seed % 2 else None,
              key_dir=[rng.uniform(-180, 180), rng.uniform(10, 70)])
    return lk


def run_blender(out, looks, width, height, samples, gpu):
    looks_file = Path(out) / 'looks.json'
    looks_file.write_text(json.dumps(looks))
    cmd = [str(BLENDER), '-b', '--factory-startup', '-t', '5', '--python-exit-code', '1', '-P', __file__, '--',
           str(out), str(width), str(height), str(samples), str(looks_file)] + (['gpu'] if gpu else [])
    if gpu:
        cmd = ['flock', LOCK] + cmd
    env = {**os.environ, 'LD_LIBRARY_PATH': str(Path.home() / '.cache/sr-nosound')}
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def compare(out, i, lk):
    from city import look as L
    passes = dict(np.load(Path(out) / f'passes{i}.npz'))
    mine = L.apply(passes, lk, grain=True).numpy()
    theirs = np.load(Path(out) / f'blender{i}.npy')
    diff = np.abs(mine - theirs)
    return mine, theirs, diff


def proof():
    import torch
    from PIL import Image, ImageDraw
    from city import look as L
    looks = [{**L.DEFAULT, 'moon': None}] + [random_look(s) for s in range(1, 6)]
    rows = []
    with tempfile.TemporaryDirectory(dir=ROOT / 'docs/kit') as out:
        run_blender(out, looks, 640, 360, 24, True)      # under two minutes of GPU lock
        print('look       mean diff   99.9%     max     (0..1 sRGB, 640x360)')
        worst = 0
        for i, lk in enumerate(looks):
            mine, theirs, diff = compare(out, i, lk)
            worst = max(worst, diff.mean())
            print(f'{"DEFAULT" if i == 0 else f"random {i}":<10} {diff.mean():.6f}   {np.quantile(diff, 0.999):.4f}   '
                  f'{diff.max():.4f}')
            row = np.concatenate([theirs, mine, np.clip(diff * 20, 0, 1)], 1)
            im = Image.fromarray((row * 255 + 0.5).astype(np.uint8)).resize((1440, 270), Image.LANCZOS)
            draw = ImageDraw.Draw(im)
            for k, text in enumerate(('Blender compositor', 'torch apply()', 'difference x20')):
                draw.text((k * 480 + 6, 4), f'{text}  {"DEFAULT" if i == 0 else f"random {i}"}', fill=(255, 255, 0))
            rows.append(im)
        sheet = Image.new('RGB', (1440, 270 * len(rows)))
        for i, im in enumerate(rows):
            sheet.paste(im, (0, 270 * i))
        sheet.save(ROOT / 'docs/kit/look.jpg', quality=88)
        Image.fromarray((compare(out, 0, looks[0])[0] * 255 + 0.5).astype(np.uint8)).save(
            os.environ.get('LOOK_FULL', str(Path(out) / 'full.png')))
        print(f'worst mean difference {worst:.6f} (limit 0.01)')
        passes = dict(np.load(Path(out) / 'passes0.npz'))

    with open(LOCK, 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        small = {'horizon': float(passes.pop('horizon'))}
        for k, v in passes.items():           # nearest for depth, box filter for light
            v = torch.from_numpy(v).cuda()
            small[k] = v[::2, ::2] if k in ('depth', 'height') else torch.nn.functional.avg_pool2d(
                v.reshape(360, 640, -1).permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0).squeeze(-1)
        print(f'speed on {torch.cuda.get_device_name()}, {small["depth"].shape[1]}x{small["depth"].shape[0]}:')
        for n in (1, 16, 64):
            batch = [random_look(s) for s in range(n)]
            batch = batch if n > 1 else batch[0]
            L.apply(small, batch)
            torch.cuda.synchronize()
            start, done = time.time(), 0
            while time.time() - start < 2:
                L.apply(small, batch)
                torch.cuda.synchronize()
                done += n
            print(f'  batch {n:>2}: {done / (time.time() - start):7.0f} looks/s (looks given as dicts)')
        base = L.pack([random_look(s) for s in range(64)], 'cuda')
        tensors = {k: base[k] for k in L.NUMBERS}
        tensors.update({k: torch.rand(64, 3, device='cuda') for k in L.COLORS}, moon=None)
        start, done = time.time(), 0
        while time.time() - start < 2:
            L.apply(small, tensors)
            torch.cuda.synchronize()
            done += 64
        print(f'  batch 64: {done / (time.time() - start):7.0f} looks/s (one look of tensors)')
        print(f'  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')


# ---------------------------------------------------------------- tests (no GPU)

if bpy is None:
    import pytest
    import torch

    from city import look as L

    def toy(h=36, w=64):
        rng = np.random.default_rng(0)
        passes = {g: rng.random((h, w, 3)).astype(np.float32) * 0.5 for g in L.GROUPS}
        depth = np.full((h, w), np.inf, np.float32)
        depth[h // 3:] = np.linspace(4000, 2, h - h // 3, dtype=np.float32)[:, None]
        for g in L.GROUPS:
            passes[g][~np.isfinite(depth)] = 0
        height = np.linspace(200, 0, h, dtype=np.float32)[:, None].repeat(w, 1)
        return {**passes, 'depth': depth, 'height': height}

    def test_ranges_and_default():
        assert set(L.RANGES) == set(L.DEFAULT)
        for k in L.NUMBERS:
            lo, hi, _ = L.RANGES[k]
            assert lo <= L.DEFAULT[k] <= hi, k

    def test_batch_is_each_look():
        looks = [random_look(s) for s in range(1, 5)]
        out = L.apply(toy(), looks)
        assert out.shape == (4, 36, 64, 3) and out.min() >= 0 and out.max() <= 1
        for i, lk in enumerate(looks):
            assert torch.allclose(out[i], L.apply(toy(), lk), atol=1e-5)

    def test_gradients_are_finite_and_used():
        lk = dict(L.DEFAULT, moon=torch.tensor([500.0, 100.0], requires_grad=True), haze_power=0.6)
        for k in L.NUMBERS:
            lk[k] = torch.tensor(float(lk[k]), requires_grad=True)
        for k in L.COLORS:
            lk[k] = torch.tensor([0.5, 0.45, 0.6], requires_grad=True)
        L.apply(toy(), lk, grain=True).square().mean().backward()
        for k in (*L.NUMBERS, *L.COLORS, 'moon'):
            assert lk[k].grad is None if k == 'wet' else torch.isfinite(lk[k].grad).all(), k
        for k in ('mist', 'canyon', 'canyon_color', 'gain_key', 'haze_dist', 'sky_high', 'glow', 'exposure', 'tint_windows'):
            assert lk[k].grad.abs().sum() > 0, k

    PLAIN = dict(mist=0, canyon=0, glow=0, contrast=1, saturation=1, shadow_tint='#808080', highlight_tint='#808080',
                 vignette=0, exposure=0)

    def test_sky_ramp_and_haze():
        passes = toy()
        lk = dict(L.DEFAULT, **PLAIN, sky_low='#806040', sky_high='#102030', haze_low='#405060',
                  haze_high='#405060', haze_start=0, haze_dist=100, haze_power=2)
        out = L.apply(passes, lk)
        low, high = (L._linear(torch, torch.tensor(c) / 255) for c in ((0x80, 0x60, 0x40), (0x10, 0x20, 0x30)))
        r = (0.5 - 0.5 / 36) / 0.5
        assert torch.allclose(out[0, 0], L._srgb(low + (high - low) * r), atol=1e-3)
        assert torch.allclose(out[12, 0], torch.tensor([0x40, 0x50, 0x60]) / 255, atol=0.01)   # 3 km: all haze
        assert torch.allclose(out, L.apply(passes, dict(lk, moon=None)))

    def test_alpha_covers_and_edges_have_no_halo():
        passes = {'depth': np.full((9, 9), np.inf, np.float32), 'windows': np.zeros((9, 9, 3), np.float32)}
        passes['depth'][5:] = 1000
        alpha = np.zeros((9, 9), np.float32)
        alpha[5:], alpha[4] = 1, 0.5            # half covered roof edge whose depth says sky
        lk = dict(L.DEFAULT, **PLAIN, haze_low='#909090', haze_high='#909090', sky_low='#909090',
                  sky_high='#909090', haze_start=0, haze_dist=1000, haze_power=1)
        col = L.apply({**passes, 'alpha': alpha}, lk)[:, 4, 0]
        assert col[8] < col[4] < col[0]         # between the building and the sky, not beyond either

    def test_bright_colours_keep_their_hue():
        passes = {'depth': np.full((9, 9), 10, np.float32), 'signs': np.zeros((9, 9, 3), np.float32)}
        passes['signs'][:] = (3.0, 0.6, 0.12)          # hot orange-red neon
        r, g, b = L.apply(passes, dict(L.DEFAULT, **PLAIN))[4, 4]
        assert r > 0.95 and g < 0.65 and b < g          # not burnt out to yellow or white

    def test_mist_lies_low():
        passes = {'depth': np.full((9, 2), 800, np.float32), 'height': np.zeros((9, 2), np.float32)}
        passes['height'][:, 0], passes['height'][:, 1] = 30, 200
        lk = dict(L.DEFAULT, **dict(PLAIN, mist=2), mist_height=40, haze_low='#808080', haze_high='#808080')
        low, high = L.apply(passes, lk)[4].mean(1)
        assert low > high + 0.1

    def test_looks_the_same_at_both_sizes():
        def scene(k):
            p = {'depth': np.full((18 * k, 32 * k), np.inf, np.float32),
                 'signs': np.zeros((18 * k, 32 * k, 3), np.float32)}
            p['signs'][6 * k:12 * k, 14 * k:18 * k] = 4
            p['depth'][6 * k:12 * k, 14 * k:18 * k] = 50
            return p
        lk = dict(L.DEFAULT, glow=1)
        small, big = L.apply(scene(10), lk), L.apply(scene(20), lk)
        big = torch.nn.functional.avg_pool2d(big.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
        assert (small - big).abs().mean() < 0.006

    @pytest.mark.skipif(not BLENDER.exists(), reason='no Blender')
    def test_blender_gives_the_same_picture(tmp_path):
        lk = random_look(1)
        run_blender(tmp_path, [lk], 192, 108, 2, False)
        mine, theirs, diff = compare(tmp_path, 0, lk)
        assert theirs.std() > 0.05 and diff.mean() < 0.01, diff.mean()


if __name__ == '__main__':
    if bpy is None:
        proof()
    else:
        args = sys.argv[sys.argv.index('--') + 1:]
        blender_main(args[0], int(args[1]), int(args[2]), int(args[3]), args[4], 'gpu' in args[5:])

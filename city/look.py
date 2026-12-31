"""The look (FORM.md section 5): one linear formula, in torch and as Blender compositor nodes.

passes: {group: HxWx3 linear, denoised (premultiplied by alpha), 'depth': HxW metres (inf or >= 1e9 = sky),
'alpha': HxW coverage of geometry (without it, alpha = depth is finite; half covered roof edges then
come out wrong), 'height': HxW world z in metres (without it there is no mist and no canyon glow),
'horizon': picture y of eye level, 0..1000 (default 500)}. apply() returns display sRGB in 0..1.
'wet', 'time' and 'key_dir' act on the scene, not on the picture: city/kit/air.py.
"""
import math

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:          # Blender's Python: to_blender() works with numpy alone
    torch = F = None

GROUPS = ('windows', 'signs', 'street', 'accent', 'key', 'sky')
TINTED = ('windows', 'street', 'key')
# Calibration on the built city, so that a gain of 1 is a balanced night.
GROUP_SCALE = {'windows': 0.85, 'signs': 1.0, 'street': 0.4, 'accent': 0.6, 'key': 4.0, 'sky': 3.0}
TINT = 0.4                      # how far a tint colour goes: 1 would colour the light fully
SKY_DEPTH = 1e9
CANYON_LEN = 350.0              # metres of air until the street glow has built up
MIST_RISE = 30.0               # the mist lies above this height; at the ground only MIST_FOOT of it
MIST_FOOT = 0.12
MIST_LEN = 500.0                # metres of mist at its thickest, at mist = 1, for one optical depth
GLOW_FROM, GLOW_CAP, GLOW_WEIGHT, GLOW_SIGMAS = 0.8, 3.0, 0.6, (0.003, 0.02)  # sigma: share of width
KNEE = 0.6
WHITE_FROM, WHITE_SPAN, WHITE_MOST = 1.5, 10.0, 0.7     # very bright cores turn pale
LUMA = (0.2126, 0.7152, 0.0722)
MOON_RGB, MOON_RADIUS = (0.95, 1.0, 1.12), 0.012

RANGES = {
    'time': ('night', 'dusk', 'dawn', 'day'),
    **{f'gain_{g}': (0.05, 20.0, 'log') for g in GROUPS},
    **{f'tint_{g}': 'hex' for g in TINTED},
    'haze_start': (0.0, 500.0, 'lin'), 'haze_dist': (100.0, 10000.0, 'log'),
    'haze_power': (0.5, 2.0, 'lin'), 'haze_gain': (0.0, 3.0, 'lin'),
    'mist': (0.0, 4.0, 'lin'), 'mist_height': (10.0, 400.0, 'log'),
    'canyon': (0.0, 2.0, 'lin'), 'canyon_color': 'hex',
    'haze_low': 'hex', 'haze_high': 'hex', 'sky_low': 'hex', 'sky_high': 'hex',
    'glow': (0.0, 1.0, 'lin'), 'exposure': (-4.0, 4.0, 'lin'), 'contrast': (0.5, 2.0, 'lin'),
    'saturation': (0.0, 2.0, 'lin'), 'shadow_tint': 'hex', 'highlight_tint': 'hex',
    'grain': (0.0, 0.1, 'lin'), 'vignette': (0.0, 1.0, 'lin'), 'wet': (0.0, 1.0, 'lin'),
    'moon': 'point', 'key_dir': ((-180.0, 180.0), (0.0, 90.0)),
}

# A night like concept picture 09, tuned on the city built from forms/09.f.yaml.
DEFAULT = {
    'time': 'night',
    'gain_windows': 1.6, 'gain_signs': 1.3, 'gain_street': 1.1, 'gain_accent': 2.0, 'gain_key': 1.6,
    'gain_sky': 1.4,
    'tint_windows': '#e4eeff', 'tint_street': '#ffe2c4', 'tint_key': '#9cbcff',
    'haze_start': 120.0, 'haze_dist': 1500.0, 'haze_power': 1.3, 'haze_gain': 1.0,
    'mist': 1.7, 'mist_height': 55.0, 'canyon': 0.12, 'canyon_color': '#ff7438',
    'haze_low': '#4e647e', 'haze_high': '#1b2739', 'sky_low': '#34465e', 'sky_high': '#0a111c',
    'glow': 0.4, 'exposure': 0.2, 'contrast': 1.26, 'saturation': 0.9,
    'shadow_tint': '#b8c8e4', 'highlight_tint': '#f8f6ff',
    'grain': 0.012, 'vignette': 0.2, 'wet': 0.7, 'moon': None, 'key_dir': [-130.0, 40.0],
}

NUMBERS = [k for k, v in RANGES.items() if isinstance(v, tuple) and len(v) == 3 and isinstance(v[2], str)]
COLORS = [k for k, v in RANGES.items() if v == 'hex']


# Functions with `xp` run on torch (the search) and on numpy (Blender has no torch).

def _linear(xp, c):
    return xp.where(c <= 0.04045, c / 12.92, ((xp.clip(c, 0.04045, None) + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    c = c.clamp(0, 1)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.clamp_min(0.0031308) ** (1 / 2.4) - 0.055)


def _color(xp, v, device):
    """'#rrggbb' or sRGB floats (3,) or (N,3) -> linear (N,3)."""
    if isinstance(v, str):
        v = [int(v[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return _linear(xp, _array(xp, v, device).reshape(-1, 3))


def _array(xp, v, device):
    if xp is np:
        return np.asarray(v, np.float32)
    return torch.as_tensor(v, dtype=torch.float32, device=device)


def pack(look, device='cpu', xp=None):
    """A look, or a list of looks, or a look whose values are tensors of N -> tensors with a leading N."""
    xp = xp or torch
    looks = look if isinstance(look, (list, tuple)) else [look]
    looks = [{**DEFAULT, **x} for x in looks]
    num = lambda v: _array(xp, v, device)
    p = {}
    for k in NUMBERS:
        p[k] = xp.concatenate([num(x[k]).reshape(-1) for x in looks])
    for k in COLORS:
        p[k] = xp.concatenate([_color(xp, x[k], device) for x in looks])
    moons, on = [], []
    for x in looks:
        m = num([0, 0] if x['moon'] is None else x['moon']).reshape(-1, 2)
        moons.append(m)
        on.append(num([float(x['moon'] is not None)] * m.shape[0]))
    p['moon'], p['moon_on'] = xp.concatenate(moons), xp.concatenate(on)
    n = max(v.shape[0] for v in p.values())
    return {k: xp.broadcast_to(v, (n, *v.shape[1:])) for k, v in p.items()}


def _unit(xp, t):
    return t / xp.clip(t.sum(1)[:, None] / 3, 1e-4, None)


def _tint(xp, c):
    """A colour -> a multiplier near 1: its hue at mean 1, taken part of the way."""
    return 1 + TINT * (_unit(xp, c) - 1)


def weights(p, xp=None):
    """(N, groups, 3): gain times tint."""
    xp = xp or torch
    one = xp.ones_like(p['tint_key'])
    return xp.stack([GROUP_SCALE[g] * p[f'gain_{g}'][:, None] * (_tint(xp, p[f'tint_{g}']) if g in TINTED else one)
                     for g in GROUPS], 1)


def maps(p, h, w, horizon, device='cpu', xp=None):
    """Everything that depends only on the pixel position: sky (with moon), haze colour, vignette."""
    xp = xp or torch
    y = (xp.arange(h, dtype=xp.float32, device=device) + 0.5) / h
    x = (xp.arange(w, dtype=xp.float32, device=device) + 0.5) / w
    hz = horizon / 1000
    r = xp.clip((hz - y) / max(hz, 1e-3), 0, 1)[None, None, :, None]
    c = lambda k: p[k][:, :, None, None]
    n = p['glow'].shape[0]
    sky = xp.broadcast_to(c('sky_low') + (c('sky_high') - c('sky_low')) * r, (n, 3, h, w))
    haze = xp.broadcast_to(c('haze_low') + (c('haze_high') - c('haze_low')) * r, (n, 3, h, w))
    haze = haze * p['haze_gain'][:, None, None, None]
    if p['moon_on'].any():
        dx = x[None, None, :] * w - p['moon'][:, 0, None, None] / 1000 * w
        dy = y[None, :, None] * h - p['moon'][:, 1, None, None] / 1000 * h
        d = xp.sqrt(dx * dx + dy * dy + 1e-6)
        rad = MOON_RADIUS * w
        on = p['moon_on'][:, None, None, None]
        disc = xp.clip(rad - d + 0.5, 0, 1)[:, None] * on
        halo = 0.12 * xp.exp(-xp.clip(d - rad, 0, None) / (3 * rad))[:, None] * on
        moon = _array(xp, MOON_RGB, device)[None, :, None, None]
        sky = sky * (1 - disc) + moon * (disc + halo * (1 - disc))
    u, v = 2 * x - 1, 2 * y - 1
    r2 = (u[None, :] ** 2 + v[:, None] ** 2) / 2
    vignette = 1 - p['vignette'][:, None, None, None] * r2[None, None]
    return sky, haze, vignette


def noise(h, w):
    """The grain pattern, -1..1."""
    return (np.random.default_rng(7).random((h, w)) * 2 - 1).astype(np.float32)


def kernel(sigma):
    r = max(1, math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / max(sigma, 1e-3)) ** 2)
    return (k / k.sum()).astype(np.float32)


def _blur(x, sigma):
    """Separable Gaussian, zero outside the picture (as the compositor's Convolve node)."""
    n, c, h, w = x.shape
    k = torch.from_numpy(kernel(sigma)).to(x.device)
    r = len(k) // 2
    x = x.reshape(1, n * c, h, w)
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(n * c, 1, 1, -1), padding=(0, r), groups=n * c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).expand(n * c, 1, -1, 1), padding=(r, 0), groups=n * c)
    return x.reshape(n, c, h, w)


def apply(passes, look, grain=False, device=None):
    """Passes and a look -> HxWx3 sRGB; a batch of N looks -> NxHxWx3. Grain is off for the search."""
    depth = torch.as_tensor(passes['depth'], dtype=torch.float32)
    device = torch.device(device) if device else depth.device
    depth = depth.to(device)
    h, w = depth.shape
    looks = look if isinstance(look, (list, tuple)) else [look]
    if any(torch.is_tensor(v) for x in looks for v in x.values()):
        p = pack(look, device)
    else:          # plain numbers: pack on the CPU, move once
        p = {k: torch.from_numpy(np.array(v)).to(device) for k, v in pack(look, xp=np).items()}
    n = p['glow'].shape[0]

    images = [torch.as_tensor(passes[g], dtype=torch.float32, device=device)[..., :3] if g in passes
              else torch.zeros(h, w, 3, device=device) for g in GROUPS]
    fg = torch.einsum('ngc,ghwc->nchw', weights(p), torch.stack(images))

    finite = torch.isfinite(depth) & (depth < SKY_DEPTH)
    alpha = passes.get('alpha')
    alpha = finite.float() if alpha is None else torch.as_tensor(alpha, dtype=torch.float32, device=device)
    # Depth and height are one sample, so they count only where the pixel is half covered or more (soft
    # clouds write them in a few stray pixels). Elsewhere: the nearest trusted value next to it, else sky.
    solid = finite & (alpha >= 0.5)

    def fill(v):
        v = torch.where(solid, v, torch.full_like(depth, 1e10))
        near = -F.max_pool2d(-v[None, None], 3, stride=1, padding=1)[0, 0]
        return torch.where(solid, v, near)[None, None]

    z = fill(depth)
    height = passes.get('height')
    height = (torch.full_like(z, 1e10) if height is None
              else fill(torch.as_tensor(height, dtype=torch.float32, device=device)))
    height = height.clamp_min(0)
    alpha = alpha[None, None]

    one = lambda k: p[k][:, None, None, None]
    col = lambda k: p[k][:, :, None, None]
    sky, haze, vignette = maps(p, h, w, float(passes.get('horizon', 500)), device)
    past = (z - one('haze_start')).clamp_min(1e-6)
    lift = (height / MIST_RISE).clamp(MIST_FOOT, 1)
    tau = ((past / one('haze_dist')) ** one('haze_power')
           + one('mist') * lift * torch.exp(-height / one('mist_height')) * past / MIST_LEN)
    air = z < SKY_DEPTH
    t = torch.where(air, torch.exp(-tau), torch.ones_like(tau))     # light over the sky stays
    rise = lift * torch.exp(-height / (0.5 * one('mist_height'))) * (1 - torch.exp(-z / CANYON_LEN))
    glowing = col('canyon_color') * one('canyon') * rise
    lin = fg * t + (haze * (1 - t) + glowing) * alpha + sky * (1 - alpha)

    m = lin.amax(1, keepdim=True)
    bright = lin * ((m - GLOW_FROM).clamp(0, GLOW_CAP) / m.clamp_min(1e-6))
    if (p['glow'] > 0).any() or p['glow'].requires_grad:
        lin = lin + one('glow') * GLOW_WEIGHT * sum(_blur(bright, s * w) for s in GLOW_SIGMAS)

    luma = torch.tensor(LUMA, device=device)[None, :, None, None]
    x = lin.clamp_min(0) * torch.exp2(one('exposure'))
    y = (x * luma).sum(1, keepdim=True)
    x = x * (y.clamp_min(1e-6) / 0.18) ** (one('contrast') - 1)     # on luminance: the hue stays
    y = (x * luma).sum(1, keepdim=True)
    x = (y + (x - y) * one('saturation')).clamp_min(0)
    s = (x * luma).sum(1, keepdim=True)
    s = s / (s + 0.18)
    low, high = (_tint(torch, p[k])[:, :, None, None] for k in ('shadow_tint', 'highlight_tint'))
    x = x * (low + (high - low) * s)
    m = x.amax(1, keepdim=True)
    top = m.clamp_max(KNEE) + (1 - KNEE) * (1 - torch.exp(-(m - KNEE).clamp_min(0) / (1 - KNEE)))
    x = x * (top / m.clamp_min(1e-6))                               # the largest channel rolls off
    x = x + (top - x) * ((m - WHITE_FROM) / WHITE_SPAN).clamp(0, 1) * WHITE_MOST
    if grain:
        x = x * (1 + 2 * one('grain') * torch.from_numpy(noise(h, w)).to(device))
    out = _srgb(x * vignette).permute(0, 2, 3, 1)
    single = not isinstance(look, (list, tuple)) and n == 1
    return out[0] if single else out


def horizon_of(scene):
    """Picture y (0..1000) of eye level for the scene camera."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    m = scene.camera.matrix_world
    ahead = m.to_3x3() @ Vector((0, 0, -1))
    ahead.z = 0
    if ahead.length < 1e-3:
        return -10000.0
    point = m.translation + ahead.normalized() * 1e5
    return (1 - world_to_camera_view(scene, scene.camera, point).y) * 1000


def outputs(tree, scene, denoise=True):
    """Sockets for every pass in `tree`: {'alpha', 'depth', 'height', and each light group, denoised}.
    The same nodes feed the look and the saved passes, so torch sees what Blender composites."""
    layer = scene.view_layers[0]
    layer.use_pass_z = layer.use_pass_position = True
    layer.cycles.denoising_store_passes = True
    for g in GROUPS:
        if g not in layer.lightgroups:
            layer.lightgroups.add(name=g)
    render = tree.nodes.get('city_layers')
    if not render:
        render = tree.nodes.new('CompositorNodeRLayers')
        render.name, render.scene = 'city_layers', scene
    out = {'alpha': render.outputs['Alpha'], 'depth': render.outputs['Depth']}
    z = tree.nodes.get('city_height')
    if not z:
        z = tree.nodes.new('ShaderNodeSeparateXYZ')
        z.name = 'city_height'
        tree.links.new(render.outputs['Position'], z.inputs[0])
    out['height'] = z.outputs['Z']
    for g in GROUPS:
        noisy = render.outputs['Combined_' + g]
        if not denoise:
            out[g] = noisy
            continue
        node = tree.nodes.get('denoise_' + g)
        if not node:
            node = tree.nodes.new('CompositorNodeDenoise')
            node.name = 'denoise_' + g
            tree.links.new(noisy, node.inputs['Image'])
            tree.links.new(render.outputs['Denoising Albedo'], node.inputs['Albedo'])
            tree.links.new(render.outputs['Denoising Normal'], node.inputs['Normal'])
            node.inputs['Prefilter'].default_value = 'Fast'
            node.inputs['Quality'].default_value = 'Balanced'
        out[g] = node.outputs[0]
    return out


def to_blender(scene, look, grain=True, denoise=True):
    """Set up the compositor of `scene` with the same formula. Call again after a change of size or camera."""
    import bpy
    look = {**DEFAULT, **look}
    look.update({k: float(look[k]) for k in NUMBERS})
    pct = scene.render.resolution_percentage / 100
    w, h = int(scene.render.resolution_x * pct), int(scene.render.resolution_y * pct)
    scene.render.compositor_denoise_device = 'AUTO'
    scene.render.film_transparent = True
    scene.render.use_compositing = True
    scene.render.compositor_precision = 'FULL'
    scene.render.dither_intensity = 0
    view = scene.view_settings
    view.view_transform, view.look, view.exposure, view.gamma = 'Standard', 'None', 0, 1
    view.use_curve_mapping = False
    scene.display_settings.display_device = 'sRGB'
    bpy.context.view_layer.update()

    p = pack(look, xp=np)
    horizon = horizon_of(scene) if scene.camera else 500
    sky, haze, vignette = (m[0].transpose(1, 2, 0) for m in maps(p, h, w, horizon, xp=np))

    old = bpy.data.node_groups.get('city_look')
    if old:
        bpy.data.node_groups.remove(old)
    tree = bpy.data.node_groups.new('city_look', 'CompositorNodeTree')
    tree.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    scene.compositing_node_group = tree

    def node(kind, **props):
        nd = tree.nodes.new(kind)
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def put(socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math_(op, *args):
        nd = node('ShaderNodeMath', operation=op)
        for socket, a in zip(nd.inputs, args):
            put(socket, float(a) if isinstance(a, (int, float)) else a)
        return nd.outputs[0]

    def vec(op, a, b=None):
        nd = node('ShaderNodeVectorMath', operation=op)
        for socket, v in zip(nd.inputs, (a, b)):
            if v is None:
                continue
            put(socket, (v,) * 3 if isinstance(v, (int, float)) else v)
        return nd.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']

    def scale(a, s):
        nd = node('ShaderNodeVectorMath', operation='SCALE')
        put(nd.inputs[0], a)
        put(nd.inputs['Scale'], s if isinstance(s, bpy.types.NodeSocket) else float(s))
        return nd.outputs['Vector']

    def add(a, b):
        return vec('ADD', a, b)

    def mul(a, b):
        return vec('MULTIPLY', a, b)

    def lerp(a, b, f):
        return add(a, scale(vec('SUBTRACT', b, a), f))

    def image(name, array):
        name = 'look_' + name
        if name in bpy.data.images:
            bpy.data.images.remove(bpy.data.images[name])
        iy, ix = array.shape[:2]
        im = bpy.data.images.new(name, ix, iy, float_buffer=True, is_data=True)
        rgba = np.ones((iy, ix, 4), np.float32)
        rgba[..., :3] = array[::-1] if array.ndim == 3 else array[::-1, :, None]
        im.pixels.foreach_set(rgba.ravel())
        im.pack()
        return node('CompositorNodeImage', image=im).outputs['Image']

    source = outputs(tree, scene, denoise)
    fg = None
    for g, weight in zip(GROUPS, weights(p, np)[0].tolist()):
        term = mul(source[g], tuple(weight))
        fg = term if fg is None else add(fg, term)

    # not a + (b - a) * f anywhere here: 1e10 swallows the metres in float32
    depth, alpha = source['depth'], source['alpha']
    solid = math_('MULTIPLY', math_('LESS_THAN', depth, SKY_DEPTH), math_('GREATER_THAN', alpha, 0.49999))
    other = math_('SUBTRACT', 1, solid)

    def fill(value):
        trusted = math_('MULTIPLY_ADD', value, solid, math_('MULTIPLY', 1e10, other))
        erode = node('CompositorNodeDilateErode')
        erode.inputs['Size'].default_value = -1
        put(erode.inputs['Mask'], trusted)
        return math_('MULTIPLY_ADD', trusted, solid, math_('MULTIPLY', erode.outputs[0], other))

    def decay(a, length):                   # exp(-a / length)
        return math_('EXPONENT', math_('MULTIPLY', a, -1 / length))

    z = fill(depth)
    height = math_('MAXIMUM', fill(source['height']), 0)
    past = math_('MAXIMUM', math_('SUBTRACT', z, look['haze_start']), 1e-6)
    tau = math_('POWER', math_('DIVIDE', past, look['haze_dist']), look['haze_power'])
    lift = math_('MINIMUM', math_('MAXIMUM', math_('DIVIDE', height, MIST_RISE), MIST_FOOT), 1)
    mist = math_('MULTIPLY', math_('MULTIPLY', math_('MULTIPLY', decay(height, look['mist_height']), lift), past),
                 look['mist'] / MIST_LEN)
    t = math_('EXPONENT', math_('MULTIPLY', math_('ADD', tau, mist), -1))
    t = math_('MAXIMUM', t, math_('GREATER_THAN', z, SKY_DEPTH * 0.999))
    rise = math_('MULTIPLY', math_('MULTIPLY', decay(height, 0.5 * look['mist_height']), lift),
                 math_('SUBTRACT', 1, decay(z, CANYON_LEN)))
    glowing = scale(tuple((p['canyon_color'][0] * look['canyon']).tolist()), rise)
    veil = add(scale(image('haze', haze), math_('SUBTRACT', 1, t)), glowing)
    lin = add(scale(fg, t), scale(veil, alpha))
    lin = add(lin, scale(image('sky', sky), math_('SUBTRACT', 1, alpha)))

    def split(v):
        nd = node('ShaderNodeSeparateXYZ')
        put(nd.inputs[0], v)
        return nd.outputs

    def biggest(v):
        r, g, b = split(v)
        return math_('MAXIMUM', math_('MAXIMUM', r, g), b)

    if look['glow'] > 0:
        m = biggest(lin)
        over = math_('MINIMUM', math_('MAXIMUM', math_('SUBTRACT', m, GLOW_FROM), 0), GLOW_CAP)
        bright = scale(lin, math_('DIVIDE', over, math_('MAXIMUM', m, 1e-6)))
        halo = None
        for i, share in enumerate(GLOW_SIGMAS):
            k = kernel(share * w)
            conv = node('CompositorNodeConvolve')
            put(conv.inputs['Image'], bright)
            conv.inputs['Kernel Data Type'].default_value = 'Color'
            put(conv.inputs['Color Kernel'], image(f'kernel{i}', np.outer(k, k)))
            conv.inputs['Normalize Kernel'].default_value = False
            halo = conv.outputs[0] if halo is None else add(halo, conv.outputs[0])
        lin = add(lin, scale(halo, look['glow'] * GLOW_WEIGHT))

    x = scale(vec('MAXIMUM', lin, 0), 2.0 ** look['exposure'])
    y = math_('MAXIMUM', vec('DOT_PRODUCT', x, LUMA), 1e-6)
    x = scale(x, math_('POWER', math_('DIVIDE', y, 0.18), look['contrast'] - 1))
    y = vec('DOT_PRODUCT', x, LUMA)
    grey = scale((1.0, 1.0, 1.0), y)
    x = vec('MAXIMUM', lerp(grey, x, look['saturation']), 0)
    s = vec('DOT_PRODUCT', x, LUMA)
    s = math_('DIVIDE', s, math_('ADD', s, 0.18))
    low, high = (tuple(_tint(np, p[k])[0].tolist()) for k in ('shadow_tint', 'highlight_tint'))
    x = mul(x, add(low, scale(tuple(b - a for a, b in zip(low, high)), s)))
    m = biggest(x)
    over = math_('MAXIMUM', math_('SUBTRACT', m, KNEE), 0)
    top = math_('ADD', math_('MINIMUM', m, KNEE),
                math_('MULTIPLY', math_('SUBTRACT', 1, decay(over, 1 - KNEE)), 1 - KNEE))
    x = scale(x, math_('DIVIDE', top, math_('MAXIMUM', m, 1e-6)))
    pale = math_('MINIMUM', math_('MAXIMUM', math_('DIVIDE', math_('SUBTRACT', m, WHITE_FROM), WHITE_SPAN), 0), 1)
    white = scale((1.0, 1.0, 1.0), top)
    x = lerp(x, white, math_('MULTIPLY', pale, WHITE_MOST))
    if grain and look['grain'] > 0:
        x = scale(x, math_('MULTIPLY_ADD', image('grain', noise(h, w)), 2 * look['grain'], 1))
    x = mul(x, image('vignette', np.repeat(vignette, 3, axis=2)))
    put(node('NodeGroupOutput').inputs[0], x)
    return tree

"""Signs with real glowing text on a lit plate."""
import random
import unicodedata

import bpy
from mathutils import Vector

from . import life

CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
LATIN_FONT = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
TURNED = set("ー－—~〜～（）()「」『』【】")
PLATES = {"dark": None, "red": ("#8e1219", 0.3), "blue": ("#10356e", 0.3)}
LETTERS, FRAME = 0.9, 0.5


def is_cjk(ch):
    o = ord(ch)
    return 0x1100 <= o <= 0x11FF or 0x2E80 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF \
        or 0xFF00 <= o <= 0xFFEF or o >= 0x20000


def font_for(word):
    # arrows and other symbols are in the CJK font, not in Noto Sans
    return CJK_FONT if any(is_cjk(c) or 0x2190 <= ord(c) <= 0x2BFF for c in word) else LATIN_FONT


def _unit(path, cache):
    """Blender scales a font by its line height; bring CJK to 0.96 wide-tall and capitals to 0.73."""
    if path not in cache:
        sample, size = ("国", 0.9) if path == CJK_FONT else ("H", 0.73)
        cache[path] = size / _extent(_tessellate(sample, path)[0], 1)[1]
    return cache[path]


def glyphs(text, cache=None):
    """(verts, faces) of one run of text: 1 em = 1, baseline at y = 0, x from 0, thickness along z."""
    cache = {} if cache is None else cache
    if text in cache:
        return cache[text]
    path = font_for(text)
    verts, faces = _tessellate(text, path)
    k = _unit(path, cache)
    left = min((v[0] for v in verts), default=0.0)
    cache[text] = ([((x - left) * k, y * k, z) for x, y, z in verts], faces)
    return cache[text]


def _tessellate(text, path):
    cu = bpy.data.curves.new("glyphs", "FONT")
    cu.body = text
    cu.font = bpy.data.fonts.load(path, check_existing=True)
    cu.size, cu.extrude, cu.resolution_u = 1.0, 0.025, 3
    ob = bpy.data.objects.new("glyphs", cu)
    scene = bpy.context.scene.collection
    scene.objects.link(ob)
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    scene.objects.unlink(ob)
    verts = [tuple(v.co) for v in me.vertices]
    faces = [tuple(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    bpy.data.meshes.remove(me)
    return verts, faces


def _extent(verts, i):
    return (min(v[i] for v in verts), max(v[i] for v in verts)) if verts else (0.0, 0.0)


def _place(verts, dx, dy, turn=False):
    if turn:
        (a, b), (c, d) = _extent(verts, 0), _extent(verts, 1)
        mx, my = (a + b) / 2, (c + d) / 2
        verts = [(mx + (y - my), my - (x - mx), z) for x, y, z in verts]
    return [(x + dx, y + dy, z) for x, y, z in verts]


def _horizontal(lines, cache):
    """Parts [(verts, faces)] in em units, centred lines, top line first."""
    parts, y = [], 0.0
    for line in lines:
        row, x = [], 0.0
        for word in line.split():
            v, f = glyphs(word, cache)
            row.append((_place(v, x, y), f))
            x += _extent(v, 0)[1] + 0.34
        shift = -(x - 0.34) / 2
        parts += [(_place(v, shift, 0), f) for v, f in row]
        y -= 1.28
    return parts


def _wrap(words, rows):
    """Words into `rows` lines of about equal length."""
    target, lines = sum(map(len, words)) / rows, [""]
    for word in words:
        if lines[-1] and len(lines[-1]) + len(word) / 2 > target and len(lines) < rows:
            lines.append("")
        lines[-1] = (lines[-1] + " " + word).strip()
    return lines


def _cells(line, stacked):
    out = []
    for word in line.split():
        if stacked or any(map(is_cjk, word)):
            out += list(unicodedata.normalize("NFC", word))
        else:
            out.append(word)
        out.append("")
    return out[:-1]


def _vertical(lines, stacked, spread, cache):
    """CJK lines are columns, read right to left; other text is one column, a word per row."""
    if all(any(map(is_cjk, line)) for line in lines):
        columns = [_cells(line, stacked) for line in lines][::-1]
    else:
        columns = [_cells(" ".join(lines), stacked)]
    parts, x = [], 0.0
    for cells in columns:
        width = max([1.0] + [_extent(glyphs(c, cache)[0], 0)[1] for c in cells if c])
        y = 0.0
        for c in cells:
            if not c:
                y -= 0.4
                continue
            v, f = glyphs(c, cache)
            (a, b), (lo, hi) = _extent(v, 0), _extent(v, 1)
            cjk = is_cjk(c[0])
            step = (1.08 if cjk else 1.32) * spread
            dy = y - step / 2 - ((lo + hi) / 2 if cjk and c not in "、。，．" else 0.36)
            parts.append((_place(v, x + width / 2 - (a + b) / 2, dy, c in TURNED), f))
            y -= step
        x += width + 0.3
    return parts


def _fit(parts, w, h):
    xs = [x for v, _ in parts for x in _extent(v, 0)]
    ys = [y for v, _ in parts for y in _extent(v, 1)]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    return min(w / bw, h / bh), (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, bw, bh


def layout(text, direction, w, h, cache=None):
    """Glyph parts and the scale that fits them into w x h metres."""
    cache = {} if cache is None else cache
    lines = [s.strip() for s in unicodedata.normalize("NFC", text).split("\n") if s.strip()] or ["·"]
    if direction != "vertical":
        options = [lines]
        words = " ".join(lines).split()
        for rows in range(2, min(len(words), 4) + 1):
            options.append(_wrap(words, rows))
        parts = max((_horizontal(o, cache) for o in options), key=lambda p: _fit(p, w, h)[0])
        return parts, _fit(parts, w, h)
    best = _vertical(lines, False, 1.0, cache)
    stacked = False
    letters = _vertical(lines, True, 1.0, cache)
    if _fit(letters, w, h)[0] > 1.6 * _fit(best, w, h)[0]:
        best, stacked = letters, True
    s, _, _, _, bh = _fit(best, w, h)
    spread = min(1.3, max(1.0, h / (s * bh)))
    if spread > 1.02:
        best = _vertical(lines, stacked, spread, cache)
    return best, _fit(best, w, h)


def sign(text, width, height, direction="horizontal", color="#ffffff", plate="dark", seed=0):
    """A sign width x height metres, origin bottom centre, text facing -Y, back closed.

    direction: horizontal or vertical (upright letters stacked). plate: none, dark, red, blue.
    """
    M = life.Mesh()
    add_sign(M, text, width, height, direction, color, plate, seed)
    return M.obj(f"sign_{seed}", "signs")


def add_sign(M, text, width, height, direction, color, plate, seed):
    """The same sign put into an existing mesh, at M.T."""
    rng = random.Random(seed)
    small = min(width, height)
    t = min(max(small * 0.08, 0.08), 0.9)
    bar = max(small * 0.022, 0.025)
    lit, letters = life.glow(color, FRAME), life.glow(color, LETTERS)
    margin = small * (0.11 if plate != "none" else 0.0)
    if plate != "none":
        face = life.paint("#0b0e14", 0.22, 0.4) if PLATES.get(plate) is None else life.glow(*PLATES[plate])
        M.box((0, 0, height / 2), (width, t, height), life.mat("body", "dark"), skip=("-y",))
        M.face([(-width / 2, -t / 2, 0), (width / 2, -t / 2, 0), (width / 2, -t / 2, height),
                (-width / 2, -t / 2, height)], face)
        y, d = -t / 2 - bar * 0.4, bar * 1.6
        for z in (bar / 2, height - bar / 2):
            M.box((0, y, z), (width, d, bar), lit)
        for x in (-width / 2 + bar / 2, width / 2 - bar / 2):
            M.box((x, y, height / 2), (bar, d, height - 2 * bar), lit)
        style = rng.randrange(3)
        if style == 1:
            inner = small * 0.055
            for z in (inner, height - inner):
                M.box((0, -t / 2, z), (width - 2 * inner, bar * 0.6, bar * 0.35), lit)
        elif style == 2:
            for sx in (-1, 1):
                for z in (margin * 0.55, height - margin * 0.55):
                    M.box((sx * (width / 2 - margin * 0.55), -t / 2, z), (bar * 1.8, bar, bar * 1.8), lit)
        for x in (-width * 0.3, width * 0.3):
            M.box((x, t * 0.8, height / 2), (bar * 2, t * 0.6, height * 0.9), life.mat("body", "dark"))
    parts, (s, cx, cy, _, _) = layout(text, direction, width - 2 * margin, height - 2 * margin)
    depth = 0.05 * s
    front = -(t / 2 if plate != "none" else 0.0) - depth / 2 - min(bar * 0.3, 0.05)
    for verts, faces in parts:
        n = len(M.v)
        M.v += [tuple(M.T @ Vector(((x - cx) * s, front - z * s, height / 2 + (y - cy) * s)))
                for x, y, z in verts]
        for f in faces:
            M._index([n + i for i in f], letters)

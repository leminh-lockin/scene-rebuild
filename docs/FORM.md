# The form and the contracts of `city/` (run 004)

The reader says **what it sees and where in the picture**. Code turns that into metres. The form never holds code.

## 1. Coordinates
- Picture point: `[x, y]`, 0 to 1000 on both axes, origin top left. Box: `[x0, y0, x1, y1]`.
- World: metres, Z up, city floor at z = 0. The camera stands at `(0, 0, camera.height)` and looks along **+Y**; +X is right. No roll, no yaw.
- `d` = distance along +Y (not along the ray), in metres.
- `city/cam.py` (numpy only, no bpy): `Cam(form, aspect)` with `pitch` (from `horizon` and `fov`), `point(x, y, d) -> xyz`, `project(xyz) -> (x, y, depth)`, `ground(x, y) -> xyz or None`, `width_at(x0, x1, d)`. Every module uses it. Tests: project(point(x,y,d)) gives x, y back.

## 2. Fields (JSON inside, YAML on disk). Everything has a default; lists may be empty
| Block | Fields |
|---|---|
| `camera` | `height` 2..500 m above the city floor; `fov` 30..100 (horizontal, degrees); `horizon` -300..1300 (picture y of eye level) |
| `layers` | `near_end` 15..150, `mid_end` 200..1500, `far_end` 1000..8000 (metres) |
| `ground` | `kind` street, water, park, mixed; `water` list (max 3) of polygons with 3 to 8 picture points; `park` the same |
| `districts` (1..6) | `x` [x0, x1]; `d` [d0, d1] metres; `tops` [y_high, y_low] = picture y between which the roofs end; `family` and `family2` from FAMILIES; `density` 0..1; `lit` 0..1 share of lit windows; `window` from WINDOW; `body` from BODY; `neon` 0..1 street-level signs |
| `landmarks` (max 8) | `kind` from LANDMARK; `box`; `d`; `body`; `window`; `accent` hex colour of its own light; `lean` -30..30 degrees; `variant` 0..5; `note` max 80 letters |
| `links` (max 8) | `kind` road, rail, footbridge, arch_bridge, tube; `points` 2 to 6 picture points; `d0`, `d1` distance of first and last point (between them 1/d is interpolated along the length); `width` 2..40 m; `glow` hex; `train` true/false; `piers` true/false |
| `near` (max 4) | `kind` terrace, facade, market, railing, branches, corner; `side` left, right, bottom; `box`; `d` 3..150; `light` WINDOW; `body` BODY; `people` 0..60 |
| `signs` (max 16) | `box`; `d`; `text` (max 40 letters, `\n` allowed); `dir` vertical, horizontal; `color` hex; `plate` none, dark, red, blue; `host` tower, own, near (tower: put it on what stands there; own: build a slab tower behind it down to the ground; near: on the near frame) |
| `life` | `people` 0..500, `trees` 0..400, `plants` 0..1, `flyers` 0..40, `boats` 0..30, `airships` 0..3 |
| `look` | the numbers of section 5 |

FAMILIES: slab, glass, deco, stepped, twist, spire, block, podium, old_roof.
LANDMARK: tower, twist_tower, frame_tower, split_tower, spire_tower, cantilever, leaf_tower, ring, disc, dome, shell_hall, pagoda, waterfall_deck, orbital.
WINDOW: warm, cool, white, teal, pink, mixed. BODY: dark, concrete, glass, white, wood, green (planted).

## 3. `city/form.py`
`load(path)`, `save(form, path)` (YAML), `defaults(form)` fills gaps, `check(form) -> list of one-line errors` ("districts[1].lit is 1.4; it must be 0 to 1"), `json_schema()` for a constrained reader, `sample(seed) -> form` a believable random night city, `mark(true, guess) -> dict` (exam marks, section 7). No bpy.

## 4. The kit: `city/kit/*.py` (bpy)
- Each part is a function `part(name, ..., seed=0, lod=1) -> bpy.types.Object` (one joined mesh; not linked to a scene; children only if unavoidable). Origin at the **bottom centre**, Z up, front towards **-Y**. Sizes in metres. Same arguments, same mesh. LOD 0 = closer than 150 m, 1 = middle, 2 = far (< 300 faces).
- Windows are a **shader** on a facade UV in metres (u along the wall, v up), never one mesh per window, except at LOD 0 where frames, slabs and balconies are real.
- `city/kit/mats.py` owns all materials. `facade(body, window, lit)`, `body(body)`, `neon(hex)`, `lamp(window)`, `glass()`, `water()`, `ground(kind)`, `leaf(color)`, `skin()`. Emission strengths are 1.0 at reference; the look scales them.
- **Light groups** (Cycles, set on the object): `windows`, `signs`, `street` (street level, decks, lamps), `accent` (landmark light), `key` (moon or sun), `sky` (world). Every emitting object gets one.
- Every part has a preview: `blender -b -P city/kit/preview.py -- MODULE FUNCTION out.png`.
- No picture pixels. Fonts: `/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc` and Noto Sans for Vietnamese (check that every accent is drawn).

## 5. The look: `city/look.py`
One **linear** formula, written twice with the same result: in torch (for the search) and as a Blender 5.3 compositor node group (for the file).
1. `L = sum over groups of gain_g * tint_g * pass_g` (gains 0.05..20; tints are RGB with mean 1).
2. Haze by depth z: `t = exp(-(max(z - haze_start, 0) / haze_dist) ** haze_power)`; `L = L * t + haze_color * haze_gain * (1 - t)`; `haze_color` goes from `haze_low` (at and under the horizon) to `haze_high` (top of the picture). Sky pixels: vertical ramp from `sky_low` to `sky_high`.
   - Mist and canyon glow use the world height of each pixel. `mist` 0..4 is how thick the ground mist is (0 = none) and `mist_height` 10..400 m is how high it reaches. `canyon` 0..2 is the strength of the glow that rises from the streets and `canyon_color` (hex) its colour.
3. Glow: add `glow * (blur(bright part, small) + blur(bright part, large))`.
4. `exposure`, `contrast` around 0.18, `saturation`, `shadow_tint`, `highlight_tint` (both light tints that multiply the colour, not dark colours), soft shoulder (written out as a formula; view transform Standard), `grain`, `vignette`.
`city/look.py` has `apply(passes, look) -> image` (torch, differentiable), `to_blender(scene, look)`, `DEFAULT`, `RANGES`. The form's look defaults are a copy of `DEFAULT` (a test keeps them equal), so `city/form.py` needs no torch. Proof: mean difference of the two < 0.01 on a real render.

## 6. Builder: `city/build.py` (Blender) and `city/job.py` (the queue entry, `python -m city.job CMD ...`)
`blender -b --factory-startup -P city/build.py -- form.yaml out.blend [--seed 0]`. No AI. Layout first (`city/layout.py`, no bpy: form -> list of `{id, part, args, xyz, yaw, scale, layer, role}`), then instances. Things in the picture end where the form says: a landmark fills its box, a district's roofs end between its `tops`, and nothing of a district hides a landmark, a link or a sign that is nearer than it says. The city goes on behind and beside the picture (camera path: 60 m forward, 30 degrees of turn) without holes. At least 400 buildings where the form has a city.
`city/job.py render FILE.blend OUT_DIR --width W --samples N [--passes] [--camera flight:T | yaw:DEG]`: beauty PNG, and with `--passes` the light groups, depth (metres), object ids and `scene.json` (ids to roles) as npz.

## 7. Exam marks (`mark`)
- **Choices:** share right over all fixed-list fields, after matching lists.
- **Numbers:** mean relative error, each divided by the range of the field (log scale for `d`, `height`, layer ends), clipped at 1.
- **Lists** (landmarks, links, signs, near, districts): matched by box or region overlap (Hungarian). Report recall, precision, mean overlap. A missed item counts as error 1 for all its fields, an invented one as half of that.
- **Form error** = mean of the block errors (camera, layers, ground, districts, landmarks, links, near, signs, life, look), equal weights.

## 8. The ruler (`city/ruler.py PICTURE BUILD_DIR things.json`), all errors, 0 is best
outline (1 - mean IoU of the ten largest things against their masks), landmark position (centre distance / 1000), depth order (share of wrong pairs against Depth Anything V2 on 2,000 random pairs), colour (CIE Lab distance of a 3 x 3 grid and of near, middle, far masks, /100), brightness histogram, style (distance of Gram matrices of a fixed VGG or DINO, scaled), holes along the flight, plus GPU peak, seconds and paid tokens. **Scene error** = mean of outline, position, depth order, colour, brightness, style.

# Production mode: shared interfaces

The photo is a reference, never a texture (exceptions: `flat` things after straightening). Preview mode (`scenerebuild/`, `blender/`, tag `preview-v1`) is frozen: import from it if useful, never edit it.

**World.** Blender, metres, Z up, floor at z=0. The input camera is an object named `InputCamera`. Its pose and intrinsics come from `camera.json`.

**Scene folder** `production/scenes/<name>/`
- `camera.json`: `{"width","height","K":3x3 in photo pixels,"cam_to_world":4x4 OpenCV camera (x right, y down, z forward), metres, "metres_per_unit"}`
- `scene.json`: `{"photo":path from the scene folder,"width","height","removed":[{"name","why"}],"objects":[{"id":"sofa_orange","name":"orange leather sofa","kind":"architecture|furniture|prop|flat|plant","bbox":[x0,y0,x1,y1],"mask":"masks/sofa_orange.png","area":share of picture,"asset":"id shared by identical pieces"}]}`. Masks are 8-bit PNGs at photo size, visible pixels only.
- `depth.npz`: `points` (H,W,3) OpenCV camera space in metres, `valid` (H,W).
- `build.py` defines `build(ctx)` and may import `bpy, bmesh, mathutils, math, random, numpy, json`, `production.kit` and `production.street_kit`. The runner checks both kits before launching Blender. `ctx` gives `dir`, `assets_dir`, `textures_dir`, `materials_dir` (58 CC0 sets: `<id>/{base,rough,normal,height,ao}.jpg`, `hdri/*.hdr`), `camera`, `scene`, `collections["scene"|"inferred"]`, `input_camera`.

**Tags in the .blend.** Each listed thing has one root object with custom property `sr_id` = its id (children inherit it). `sr_kind` as above. Things invented beyond the photo go in collection `inferred`; everything else in `scene`. Projected photo textures must set `sr_photo=1` on the material.

**Commands** (Blender is `scenerebuild.export.blend`'s executable; Python is `.venv/bin/python`)
- `python -m production.run build <scene dir> -o out.blend [--preview]`: check imports, build, save, small CPU preview.
- `python -m production.measure out.blend <scene dir> -o report.json [--match ids|iou]`
- `python -m production.queue add|run|status`: the only door to the GPU.

**Street parts.** Share one `production.street_kit.palette(ctx)` across the scene. Each part takes a parent, that palette and a local mounting point in metres. Façades face −Y. The contact sheet shows two examples of each part.

```sh
python -m production.run build production/scenes/street_kit_demo -o outputs/production/street_kit_demo.blend --preview
```

**Image edits and assets**

- `production.edit_image` defaults to `--model flux2` with one or two `--image` references. Choose `--model flux3` to use zero to three references. FLUX.3 prompts can refer to the ordered inputs as `<ref_image_0>`, `<ref_image_1>`, and `<ref_image_2>`.
- `production.multiview` writes `jobs.json` for four 1024 × 1024 views. Each edit uses the source crop as a reference. Choose `--model flux3` when preparing a FLUX.3 comparison.
- `production.asset --generator pixal3d-mv --views FRONT LEFT BACK RIGHT` uses the template's 20° camera rig with the production GLB export pipeline. Supply centered views at the same scale, with black or transparent backgrounds. The multiview checkpoint belongs at `ComfyUI/models/diffusion_models/pixal3d_multiview_int8_convrot.safetensors`.
- Both GPU commands accept `--batch jobs.json` in place of their usual arguments. The file contains a JSON array of CLI argument arrays. Relative paths use the working directory. The batch uses one ComfyUI server, publishes each successful job's files before the next job, reports errors by job number, and exits with status 1 if a job fails. Each prompt is archived under `runs/comfy/batch-*/job-*/prompt.json` with its staged inputs in the batch directory's `input/`.

Prepare, queue, and run the view edits, then queue the GLB once all four views exist.

```sh
python -m production.multiview --asset sofa_orange --image crop.png \
  --describe "brown-orange leather three-seat sofa" -o dir
python -m production.queue add edit_image --name sofa-views --timeout 60 -- --batch dir/jobs.json
python -m production.queue run --idle 0
python -m production.queue add asset --name sofa-mesh --timeout 60 -- \
  --generator pixal3d-mv --views dir/front.png dir/left.png dir/back.png dir/right.png \
  --resolution 1024 --seed 42 -o dir/sofa_orange.glb
python -m production.queue run --idle 0
```

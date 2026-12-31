# SceneRebuild

**One photo in. A Blender scene that you can walk through and edit out.**

![Left: the photo. Then the scene from the same place, and from 15° to the left and right. Top row: the first method. Bottom row: the current method.](demo/03_before_after_15.jpg)

This is a finished learning project. It works well on one living room and fairly well on two more scenes. It fails on others, and this page shows those too.

## What it does

- It rebuilds a room or a street from **one** picture as real 3D objects. The photo is not glued onto the walls and furniture.
- Every object is separate. You can move the sofa, and its shadow moves too.
- You can change the light, for example from day to evening.
- It measures its own result: outlines, colours, holes and depth.

See [`demo/`](demo/README.md) for the pictures, the video and the `.blend` file.

## How it works

1. **Look.** Vision models estimate the camera, the depth and the outline of each object in the photo.
2. **List.** Every object gets a name, a kind and a mask (the exact pixels that it covers).
3. **Build.** Each scene has its own Python program, `production/scenes/<name>/build.py`. It makes the walls, furniture, materials and lamps in Blender. The living-room program has 2,064 lines. A few soft things, such as the sofas, start from a mesh made by an image-to-3D model.
4. **Measure.** A second program compares the scene with the photo and looks for holes from 15 camera positions.
5. **Repeat.** Change the program, build again, and keep the change only if it helps.

**Step 3 is not automatic.** Each program was written for one picture. A new photo needs a new program. There is no button that turns any photo into a scene like this one.

The older method (`scenerebuild/`) is automatic and takes about a minute, but it falls apart when the camera moves. It is the top row in the picture above.

`city/` holds a third experiment: a model fills in a form about a city picture, and code builds the city from the form. It was stopped before it was finished.

## Results

| Test | First method | Current method | Verdict |
|---|---|---|---|
| **Living room** (real photo) | outline match 0.22, up to 27.7% of a view is holes | outline match 0.91, no holes | **Works** |
| **Old street** (real photo) | outline match 0.32, up to 32.0% holes | outline match 0.87, no holes | **Works**, but colours are far off (8.8) |
| **Classroom** (true 3D scene known) | depth error 0.044, picture error 0.395 | depth error 0.027, picture error 0.382 | **Better**, but it loses on PSNR at every angle |
| **Barbershop** (true 3D scene known) | depth error 0.224, picture error 0.415 | depth error 0.323, picture error 0.479 | **FAILED: worse than the first method** |
| **Blind vote**, 24 pairs, one voter | preferred 1 time | preferred 23 times | Current method, but the voter owns the project |
| **Run 003 A:** do these tools help an AI builder? 8 scenes | without the tools: closer to the truth in 3 | with the tools: closer in 5 | **Unclear.** The rule needed 7 of 8 |
| **Run 003 B:** does matching the photo better harm the hidden sides? | – | 7 of 185 edits (3.8%) | **No**, not often |
| **City picture 09** (form experiment) | – | outline match 0.57, goal 0.60 | **Failed its goal**, stopped |

How to read it:
- **Outline match** goes from 0 to 1, and higher is better. It covers objects larger than 1% of the photo. The two methods were matched to the photo in different ways, so do not read the gap as exact.
- **Depth error** and **picture error** (LPIPS) are means over four hidden views, 30° and 45° to each side. Lower is better. **PSNR** is an older pixel-by-pixel score.
- The rule "better means lower depth error and lower LPIPS" was fixed *after* the first scores of the Classroom were known.
- The first method keeps the photo's own colours, so it wins on colour (living room 1.1 against 5.7, lower is better).

### Why the Barbershop failed

![Barbershop: photo, 45° left, straight, 45° right](docs/images/barbershop_before_after_45.jpg)

It looks good from the front. In the test view 45° to the left, the camera ends up right against a cabinet of the new scene. The view is blocked, and the errors there are the largest of all. In the sheet above, the camera was moved closer so that it stays inside the room. The test did not allow that.

More about Run 003: [`reports/RUN-003.md`](reports/RUN-003.md).

## Limits

- **One photo hides a lot.** The backs of objects and everything behind the camera are guesses. They are in a separate collection named `inferred`.
- **A lot of work per scene.** The living room took about 100 numbered versions.
- **Few tests.** Four scenes were built with the current method. That is too few for a general claim.
- **"No holes" is not "correct".** A wall in the wrong place also closes a hole.
- **Small mesh faults.** Every part is a closed mesh. When the parts of one piece of furniture are joined, 12 of 13 pieces are clean. The glass table still has ten bad edges.
- **Weak spots in the living room:** the orange sofa looks too smooth, and the floor has streaks instead of a stone pattern.
- **Not tested:** people, mirrors, video, and import into a game engine.
- **Not for sale as it is.** The camera and depth model (MoGe-1) is for non-commercial use.

## How to run it

You need Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and [Blender 5.3.1](https://download.blender.org/release/Blender5.3/). It was made on a laptop with 8 GB of GPU memory. The steps below do not need a GPU.

```sh
uv venv --python 3.12
uv pip install --torch-backend cu130 -r requirements.lock.txt
export BLENDER=/path/to/blender-5.3.1-linux-x64/blender

# the seven texture sets of the living room (free, CC0)
.venv/bin/python scripts/fetch_materials.py beige_wall_001 brown_leather dark_wood \
  dirty_carpet large_floor_tiles_02 oak_veneer_03 rough_linen

# build the living room, with one small test picture next to it
.venv/bin/python -m production.run build production/scenes/livingroom -o out/livingroom.blend --preview

# measure it against the photo
.venv/bin/python -m production.measure out/livingroom.blend production/scenes/livingroom -o out/report.json
```

For the other scenes, run `scripts/fetch_materials.py` without names. It gets all the textures (about 520 MB).

**To start from a new photo** you also need the vision models, which are not included. See [`docs/PRODUCTION.md`](docs/PRODUCTION.md) and [`docs/LICENSES.md`](docs/LICENSES.md). This part was not checked in a clean copy.

Run the tests with `.venv/bin/python -m pytest`.

**What was checked:** in a clean copy, the textures downloaded, the living room was built, and the tests passed (333 passed, 4 skipped). The tests used a Python environment that already had the same package versions. A full install from zero found all the packages, but the download was too slow to finish.

## Folders

| Folder | What is inside |
|---|---|
| `demo/` | the living room, and one failure |
| `production/` | the current method: scenes, building parts, measuring |
| `scenerebuild/`, `blender/` | the first, automatic method |
| `city/`, `forms/` | the city experiment (not finished) |
| `reports/` | the raw numbers behind the table |

## Licences and credits

The code is under the [GNU AGPL-3.0](LICENSE). The pictures, the video and the 3D scene are **not**: they are made from other people's photos and keep those licences.

The living-room photo is ["A standard living room in Accra"](https://commons.wikimedia.org/wiki/File:A_standard_living_room_in_Accra.jpg) by **Kwameghana**, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The full list is in [`docs/LICENSES.md`](docs/LICENSES.md).

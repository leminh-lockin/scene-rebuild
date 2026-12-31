import json
import shutil

import numpy as np
import pytest
from PIL import Image

from city import ruler, things

H, W = 360, 640
# id, role, x0, y0, x1, y1, metres, colour
BOXES = [(1, "building", 0, 150, 90, 300, 300, (40, 50, 70)),
         (2, "building", 100, 180, 170, 300, 500, (70, 45, 60)),
         (3, "landmark:0", 190, 40, 270, 300, 250, (50, 110, 130)),
         (4, "landmark:1", 330, 80, 400, 300, 400, (150, 100, 40)),
         (5, "landmark:2", 450, 60, 560, 300, 150, (90, 60, 140)),
         (6, "building", 580, 200, 640, 300, 200, (50, 80, 50))]


def scene(shift=0, recolour=0.0, lost=()):
    """A night street: sky, ground and boxes with windows. Returns picture, depth, ids, scene list."""
    y = np.arange(H)[:, None] * np.ones((1, W))
    picture = np.stack([8 + y / 20, 10 + y / 16, 25 + y / 8], -1)
    depth = np.full((H, W), np.inf, np.float32)
    ids = np.zeros((H, W), np.int32)
    depth[260:] = (4000 / (np.arange(260, H) - 250))[:, None]
    ids[260:] = 7
    picture[260:] = (28, 24, 22)
    for i, role, x0, y0, x1, y1, d, colour in sorted(BOXES, key=lambda b: -b[6]):
        if role in lost:
            continue
        x0, x1 = max(x0 + shift, 0), min(x1 + shift, W)
        if x1 <= x0:
            continue
        picture[y0:y1, x0:x1] = colour
        for row in range(y0 + 6, y1 - 6, 14):
            for col in range(x0 + 6, x1 - 6, 12):
                picture[row:row + 6, col:col + 5] = (250, 200, 120)
        depth[y0:y1, x0:x1] = d
        ids[y0:y1, x0:x1] = i
    picture = picture * (1 - recolour) + picture[..., [2, 0, 1]] * recolour
    listed = [{"id": b[0], "role": b[1], "name": f"box {b[0]}"} for b in BOXES if b[1] not in lost]
    listed.append({"id": 7, "role": "ground", "name": "ground"})
    return picture.round().astype(np.uint8), depth, ids, listed


def write_build(folder, *args, **kwargs):
    picture, depth, ids, listed = scene(*args, **kwargs)
    folder.mkdir(parents=True)
    Image.fromarray(picture).save(folder / "beauty.png")
    np.savez(folder / "passes.npz", depth=depth, ids=ids)
    (folder / "scene.json").write_text(json.dumps(listed))
    return folder


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("ruler")
    truth = write_build(root / "truth")
    things.main([str(truth / "beauty.png"), "--ids", str(truth / "passes.npz"),
                 "--scene", str(truth / "scene.json"), "-o", str(root / "things")])
    return root, truth


def marks(reference, name, **change):
    root, truth = reference
    build = write_build(root / name, **change)
    return ruler.measure(root / "things", truth / "beauty.png", build)


def test_things_from_ids(reference):
    root, truth = reference
    found = json.loads((root / "things/things.json").read_text())["things"]
    masks = np.load(root / "things/masks.npz")["masks"]
    assert len(found) == len(BOXES) == len(masks)  # the ground is not a thing
    assert all(t["role"] == "" for t in found)
    assert {t["true_role"] for t in found} == {b[1] for b in BOXES}
    assert (root / "things/overlay.png").exists()
    assert np.load(root / "things/depth.npy")[0, 0] == 0  # sky


def test_self_and_copy_are_zero(reference):
    root, truth = reference
    shutil.copytree(truth, root / "copy")
    shutil.copy(truth / "beauty.png", root / "picture.png")
    ruler.main([str(root / "things"), str(root / "picture.png"), str(root / "copy"), "-o", str(root / "m.json")])
    m = json.loads((root / "m.json").read_text())
    assert [m[k] for k in (*ruler.SCENE, "scene")] == [0] * 7
    assert m["holes"] is None


def test_scene_error_rises(reference):
    same = marks(reference, "same")["scene"]
    for name, steps in (("shift", [{"shift": s} for s in (8, 25, 60)]),
                        ("recolour", [{"recolour": r} for r in (0.2, 0.5, 1.0)]),
                        ("lost", [{"lost": [f"landmark:{i}" for i in range(n)]} for n in (1, 2, 3)])):
        series = [same] + [marks(reference, f"{name}{i}", **s)["scene"] for i, s in enumerate(steps)]
        assert all(a < b for a, b in zip(series, series[1:])), (name, series)


def test_named_role_and_other_size(reference):
    picture, depth, ids, listed = scene()
    mask = ids == 3
    right = ruler.match([mask], [{"role": "landmark:0"}], ids, listed)[0]
    wrong = ruler.match([mask], [{"role": "landmark:1"}], ids, listed)[0]
    absent = ruler.match([mask], [{"role": "sign:9"}], ids, listed)[0]
    assert right[0] == 1 and wrong[0] == 0 and absent[2] is None
    assert ruler.match([ids == 2], [{"role": ""}], ids, listed)[0][0] == 1  # one object of a shared role
    assert ruler.position_error([mask], [{"role": "sign:9"}], [absent]) == 1
    small = ruler.resized(ids, (W // 2, H // 2), Image.NEAREST)
    assert ruler.resized(small, (W, H), Image.NEAREST).shape == ids.shape


def test_parts():
    picture, depth, ids, _ = scene()
    near = things.inverse(depth)
    assert ruler.depth_order_error(near, near) == 0
    assert ruler.depth_order_error(near, 1 - near) == 1
    black, white = np.zeros((9, 9, 3), np.uint8), np.full((9, 9, 3), 255, np.uint8)
    assert ruler.brightness_error(black, white) == pytest.approx(1)
    assert ruler.colour_error(black, white) == pytest.approx(1, abs=1e-3)
    ground = np.where(np.arange(100)[:, None] > 50, 10.0, np.inf) * np.ones((1, 4))
    assert ruler.holes_error([ground]) == 0
    ground[90:] = np.inf
    assert ruler.holes_error([ground]) == pytest.approx(10 / 45)
    assert ruler.style_error(picture, picture.copy()) == 0
    noise = np.random.default_rng(0).integers(0, 256, picture.shape, np.uint8)
    assert ruler.style_error(picture, noise) > 0.5

"""Shadow separation: exact recomposition, and refusal when the prediction does not fit."""
import numpy as np

from scenerebuild.appearance.lighting import to_linear, to_srgb8
from scenerebuild.completion.shadow import separate

H, W = 160, 220


def scene():
    # the shadow ends inside the search reach; longer ones are truncated by design
    yy, xx = np.mgrid[:H, :W]
    floor = np.stack([150 + 20 * np.sin(xx / 9), 130 + 20 * np.sin(yy / 7), 110 + 0 * xx], -1)
    obj = (abs(xx - 90) < 20) & (abs(yy - 80) < 25)
    shade = np.where((abs(xx - 115) < 9) & (abs(yy - 85) < 18), 0.45, 1.0)
    photo = to_srgb8(to_linear(floor.astype(np.uint8)) * shade[..., None])
    photo[obj] = (200, 30, 30)
    hidden = np.pad(obj, 3, mode="edge")[3:-3, 3:-3]
    return floor.astype(np.uint8), photo, obj, hidden, shade


def test_shadow_is_found_and_recomposes_the_photo():
    floor, photo, obj, hidden, shade = scene()
    clean, maps, extra = separate(photo, [obj], hidden, np.zeros((H, W), int), lambda im, m: np.where(m[..., None], floor, im))
    core = (shade < 1) & ~hidden
    assert maps[0] is not None and maps[0][core].mean() < 0.65
    assert np.abs(clean[core].astype(float) - floor[core]).mean() < np.abs(photo[core].astype(float) - floor[core]).mean() / 3
    ok = ~hidden & (clean.max(-1) < 255)
    back = to_srgb8(to_linear(clean) * maps[0][..., None])
    assert np.abs(back[ok].astype(int) - photo[ok]).max() <= 3


def test_wrong_texture_prediction_is_refused():
    _, photo, obj, hidden, _ = scene()
    yy, xx = np.mgrid[:H, :W]
    wrong = np.where(((xx // 4 + yy // 4) % 2)[..., None], 250, 90).astype(np.uint8).repeat(3, -1)
    clean, maps, _ = separate(photo, [obj], hidden, np.zeros((H, W), int), lambda im, m: np.where(m[..., None], wrong, im))
    assert maps == [None] and np.array_equal(clean, photo)


def test_no_objects():
    floor, *_ = scene()
    clean, maps, extra = separate(floor, [], np.zeros((H, W), bool), np.zeros((H, W), int), None)
    assert maps == [] and extra == [] and np.array_equal(clean, floor)


def test_long_shadow_is_followed_past_the_ring():
    floor, _, obj, hidden, _ = scene()
    yy, xx = np.mgrid[:H, :W]
    shade = np.where((xx > 105) & (xx < 165) & (abs(yy - 85) < 10), 0.45, 1.0)
    photo = to_srgb8(to_linear(floor) * shade[..., None])
    photo[obj] = (200, 30, 30)
    _, maps, _ = separate(photo, [obj], hidden, np.zeros((H, W), int), lambda im, m: np.where(m[..., None], floor, im))
    assert maps[0][85, 155] < 0.6 and maps[0][20, 155] == 1

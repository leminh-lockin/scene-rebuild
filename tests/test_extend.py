"""Generated street continuation: placement, reproducibility and refusal."""
import numpy as np

from scenerebuild.scene.extend import facing_pair, street
from scenerebuild.scene.facade import Building, WallFrame, Window

UP = np.array([0, 0, 1.0])


def walls():
    out = []
    for x, n in ((-2.0, (1, 0, 0)), (3.0, (-1, 0, 0))):
        n = np.array(n, float)
        f = WallFrame(np.array([x, 0, 0]), np.cross(UP, n), n)
        s = np.sign(f.along[1])
        bl = []
        for a in (1.0, 4.0):
            x0, x1 = sorted((s * a, s * (a + 3)))
            w = [Window(x0 + i, x0 + i + .5, j + .3, j + .8, i == 0) for i in range(3) for j in range(3)]
            bl.append(Building(x0, x1, 3.0, 2.0, 3, w, (.5, .3, .2), .8))
        out.append((bl, f))
    return out


def ground():
    g = np.random.default_rng(0).uniform((-2, 1, 0), (3, 9, 0), (4000, 3))
    return g, np.where(g[:, :1] < 0, 200, 60).astype(np.uint8).repeat(3, 1)


def test_street_continues_behind_the_camera_only():
    blocks, road, st = street(walls(), (0, 0), *ground(), length=3, seed=1)
    assert st["street_width"] == 5 and st["storey"] == 1
    for mesh, b, _ in blocks:
        assert mesh.vertices[:, 1].max() <= 1.0 + 0.2        # never over the observed facades (from y = 1)
        x = mesh.vertices[:, 0]
        assert x.max() <= -2 + 0.2 or x.min() >= 3 - 0.2     # the road stays clear
        assert mesh.faces.max() < len(mesh.vertices)
    assert min(m.vertices[:, 1].min() for m, *_ in blocks) < -14
    assert road.vertices[:, 1].min() < -14 and np.ptp(road.colors[:, 0]) > 0.4
    v = road.vertices[road.faces]
    assert (np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])[:, 2] > 0).all()


def test_seed_controls_the_result():
    a, b, c = (street(walls(), (0, 0), *ground(), seed=s)[0] for s in (1, 1, 2))
    assert all(np.array_equal(p[0].vertices, q[0].vertices) for p, q in zip(a, b))
    # the fixture has one building type, so a seed can only vary shade and lit windows
    assert all(np.array_equal(p[0].colors, q[0].colors) for p, q in zip(a, b))
    assert any(p[0].colors.shape != q[0].colors.shape or not np.allclose(p[0].colors, q[0].colors) for p, q in zip(a, c))


def test_one_sided_view_is_refused():
    assert facing_pair(walls()[:1]) is None
    assert street(walls()[:1], (0, 0), *ground()) is None

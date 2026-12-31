import json

import numpy as np
import pytest
from skimage.metrics import structural_similarity

from scenerebuild.evaluation.metrics import (
    MetricsAccumulator,
    absrel,
    delta1,
    edit_score,
    hole_fraction,
    mask_iou,
    median_depth_scale,
    normal_angular_error,
    object_scores,
    psnr,
    rmse,
    ssim,
)


def test_psnr_rgb_mask_and_range():
    truth = np.zeros((1, 2, 3))
    pred = np.array([[[0, 0, 1], [1, 1, 1]]], dtype=float)
    assert psnr(pred, truth) == pytest.approx(10 * np.log10(1.5))
    assert psnr(pred, truth, [[True, False]], data_range=2) == pytest.approx(10 * np.log10(12))
    assert psnr(truth, truth) == np.inf
    pred[0, 1] = np.nan
    assert psnr(pred, truth) is None
    assert psnr(pred, truth, [[True, False]]) == pytest.approx(10 * np.log10(3))


def test_ssim_matches_skimage_and_hand_computed_constants():
    truth = np.zeros((7, 7, 3))
    pred = np.full_like(truth, 0.5)
    assert ssim(pred, truth) == pytest.approx(0.01**2 / (0.25 + 0.01**2))
    truth[3] = 0.8
    assert ssim(pred, truth) == pytest.approx(
        structural_similarity(truth, pred, channel_axis=-1, data_range=1)
    )
    assert ssim(truth[:3, :3], truth[:3, :3]) == pytest.approx(1)


def test_ssim_uses_only_complete_mask_windows():
    truth = np.zeros((9, 9))
    pred = np.full_like(truth, np.nan)
    mask = np.zeros(truth.shape, bool)
    mask[1:8, 1:8] = True
    pred[mask] = 0
    assert ssim(pred, truth, mask) == pytest.approx(1)
    mask[1, 1] = False
    assert ssim(pred, truth, mask) is None
    assert ssim(pred, truth) is None


@pytest.mark.parametrize("metric", [psnr, ssim, absrel, rmse, delta1, mask_iou, hole_fraction])
def test_empty_mask_is_undefined(metric):
    values = np.ones((7, 7))
    assert metric(values, values, np.zeros(values.shape, bool)) is None


def test_depth_metrics_by_hand_and_strict_threshold():
    pred, truth = [2, 5, 4, 9, 1], [1, 4, 4, np.inf, np.nan]
    assert absrel(pred, truth) == pytest.approx(1.25 / 3)
    assert rmse(pred, truth) == pytest.approx(np.sqrt(2 / 3))
    assert delta1(pred, truth) == pytest.approx(1 / 3)
    assert delta1([0.8], [1]) == 0
    assert hole_fraction(pred, truth) == 0


def test_source_depth_scale_is_robust_and_must_be_reused():
    pred, truth = [1, 2, 100, np.inf, 10], [2, 4, 6, 9, np.nan]
    scale = median_depth_scale(pred, truth)
    assert scale == 2
    assert median_depth_scale(pred, truth, [0, 0, 1, 0, 0]) == pytest.approx(0.06)
    assert absrel([1, 2], [2, 4]) == 0.5
    assert absrel([1, 2], [2, 4], scale=scale) == 0
    assert rmse([1, 2], [2, 4], scale=scale) == 0
    assert delta1([1, 2], [2, 4], scale=scale) == 1
    # Re-fitting in the novel view would hide the fourfold depth error there.
    assert rmse([2, 4], [1, 2], scale=scale) == pytest.approx(np.sqrt(22.5))
    assert delta1([2, 4], [1, 2], scale=scale) == 0
    assert rmse([2], [1], scale=None) is None


def test_all_sky_and_unknown_truth_are_undefined():
    truth, pred = [np.inf, np.inf, np.nan], [np.inf, 1, 1]
    for metric in (median_depth_scale, absrel, rmse, delta1, hole_fraction):
        assert metric(pred, truth) is None


def test_invalid_prediction_cannot_improve_depth_scores_by_omission():
    pred = [1, np.inf, np.nan, -np.inf, 0, -1, 123]
    truth = [1, 1, 1, 1, 1, 1, np.nan]
    assert median_depth_scale(pred, truth) == 1
    assert absrel(pred, truth) == np.inf
    assert rmse(pred, truth) == np.inf
    assert delta1(pred, truth) == pytest.approx(1 / 6)
    assert hole_fraction(pred, truth) == pytest.approx(5 / 6)
    assert median_depth_scale([np.nan], [1]) is None


def test_normal_error_is_oriented_and_penalizes_missing_predictions():
    pred = [[0, 0, -3], [0, -1, 0], [0, 0, 5], [0, 0, 0], [np.nan, 0, 1], [1, 0, 0]]
    truth = [[0, 0, -1]] * 5 + [[np.nan, 0, 0]]
    assert normal_angular_error(pred, truth) == pytest.approx((0 + 90 + 180 + 180 + 180) / 5)
    assert normal_angular_error(pred, truth, [1, 0, 0, 0, 0, 0]) == 0
    assert normal_angular_error(pred, truth, [0] * 6) is None


def test_mask_iou_by_hand_and_no_foreground():
    assert mask_iou([1, 1, 0, 0], [0, 1, 1, 0]) == pytest.approx(1 / 3)
    assert mask_iou([1, 1, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1]) == 1
    assert mask_iou([0, 0], [0, 0]) is None


def test_object_matching_permuted_ids_and_ignored_structure():
    pred = [[37, 37, 32], [32, 500, 0]]
    truth = [[32, 32, 37], [37, 0, 500]]
    assert object_scores(pred, truth, ignored_ids=(0, 500)) == dict(mean_iou=1, recall=1, precision=1)
    assert object_scores([["a", "wall"]], [["b", "wall"]], ignored_ids=("wall",)) == dict(
        mean_iou=1, recall=1, precision=1
    )


def test_object_matching_is_global():
    # Greedy would take 4/9 and leave zero. Hungarian takes 2/6 and 3/7.
    pred = [[10] * 4 + [20] * 2 + [10] * 3]
    truth = [[1] * 6 + [2] * 3]
    assert object_scores(pred, truth) == dict(mean_iou=pytest.approx((2 / 6 + 3 / 7) / 2),
                                              recall=0, precision=0)


def test_object_matching_split_false_positive_threshold_and_empty_sets():
    assert object_scores([[2, 3]], [[1, 1]]) == dict(mean_iou=0.25, recall=1, precision=0.5)
    assert object_scores([[2, 2, 2]], [[1, 9, 9]], ignored_ids=(9,)) == dict(
        mean_iou=pytest.approx(1 / 3), recall=0, precision=0
    )
    assert object_scores([[0]], [[3]]) == dict(mean_iou=0, recall=0, precision=None)
    assert object_scores([[3]], [[0]]) == dict(mean_iou=0, recall=None, precision=0)
    assert object_scores([[0]], [[0]]) == dict(mean_iou=None, recall=None, precision=None)


def test_unchanged_edit_is_exposed_by_the_did_nothing_baseline():
    original = np.array([[[1, 1, 1], [0, 0.2, 0.8], [0.4, 0.6, 0.8]]])
    truth = original.copy()
    truth[0, 0] = [0.2, 0.4, 0.8]
    exposed = [[True, False, False]]
    scores = edit_score(original, truth, original, exposed)
    assert scores["prediction"] == scores["did_nothing"] == dict(
        inside_mae=pytest.approx(1.6 / 3), outside_mae=0
    )
    assert scores["mean_colour"] == dict(inside_mae=pytest.approx(0), outside_mae=0)
    pred = truth.copy()
    pred[0, 1:] = 1
    assert edit_score(pred, truth, original, exposed)["prediction"] == dict(
        inside_mae=0, outside_mae=pytest.approx(3.2 / 6)
    )


def test_edit_keeps_unscorable_regions_explicit():
    image = [[1, 0]]
    assert edit_score(image, image, image, [[False, False]])["prediction"] == dict(
        inside_mae=None, outside_mae=0
    )
    assert edit_score(image, image, image, [[True, True]])["mean_colour"] == dict(
        inside_mae=None, outside_mae=None
    )


def test_edit_uses_unedited_context_for_damage_and_mean_colour():
    scores = edit_score([[0.3, 0.8]], [[0.3, 0.8]], [[0.9, 0.1]], [[True, False]])
    assert scores["prediction"] == dict(inside_mae=0, outside_mae=pytest.approx(0.7))
    assert scores["mean_colour"] == dict(inside_mae=pytest.approx(0.2), outside_mae=0)


def test_accumulator_serializes_scene_rows_and_missing_values(tmp_path):
    metrics = MetricsAccumulator()
    metrics.add("a", {"psnr": np.inf, "novel": {"rmse": np.float32(np.nan), "hole_fraction": None}})
    metrics.add("b", {"psnr": 10, "source_scale": np.float32(2), "novel": {"rmse": np.inf}})
    metrics.add("c", {})
    with pytest.raises(ValueError, match="duplicate"):
        metrics.add("a", {})
    path = tmp_path / "metrics.json"
    metrics.write_json(path)
    assert json.loads(path.read_text()) == {"scenes": [
        {"scene_id": "a", "psnr": "Infinity", "source_scale": None,
         "novel": {"rmse": None, "hole_fraction": None}},
        {"scene_id": "b", "psnr": 10, "source_scale": 2, "novel": {"rmse": "Infinity"}},
        {"scene_id": "c", "psnr": None, "source_scale": None, "novel": None},
    ]}

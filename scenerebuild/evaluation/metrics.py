"""CPU metrics for corresponding pixels. Arguments are prediction first.

Depth is OpenCV camera z, with +inf for sky and NaN for unknown truth. Only
finite positive truth depth contributes to depth scores. Fit a scale with
median_depth_scale once on the source view and pass it to every depth score
that accepts scale. The default 1.0 scores unaligned depth. None means a
score is undefined or unavailable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.optimize import linear_sum_assignment
from skimage.metrics import structural_similarity


def _pair(pred, truth, dtype=None):
    pred, truth = np.asarray(pred, dtype=dtype), np.asarray(truth, dtype=dtype)
    if pred.shape != truth.shape:
        raise ValueError("prediction and truth must have the same shape")
    return pred, truth


def _mask(mask, shape):
    if mask is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != shape:
        raise ValueError("mask must match the spatial shape")
    return mask


def _images(pred, truth):
    pred, truth = _pair(pred, truth, float)
    if pred.ndim not in (2, 3) or (pred.ndim == 3 and pred.shape[-1] == 0):
        raise ValueError("images must have shape (H, W) or (H, W, C)")
    return pred, truth


def _range(data_range):
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be finite and positive")


def psnr(pred, truth, mask=None, *, data_range=1.0):
    """Pixel PSNR in dB (+inf for exact agreement); tiny misregistrations can dominate."""
    pred, truth = _images(pred, truth)
    _range(data_range)
    select = _mask(mask, pred.shape[:2])
    pred, truth = pred[select], truth[select]
    if not pred.size or not (np.isfinite(pred).all() and np.isfinite(truth).all()):
        return None
    error = pred - truth
    peak = np.abs(error).max()
    if peak == 0:
        return np.inf
    # Normalize the errors before squaring to preserve tiny residuals.
    return float(20 * (np.log10(data_range) - np.log10(peak))
                 - 10 * np.log10(np.mean((error / peak) ** 2)))


def ssim(pred, truth, mask=None, *, data_range=1.0):
    """Mean skimage SSIM over fully selected windows; thin masked regions can be unscorable."""
    pred, truth = _images(pred, truth)
    _range(data_range)
    select = _mask(mask, pred.shape[:2])
    win_size = min(7, *select.shape)
    win_size -= (win_size % 2 == 0)
    if win_size < 3:
        return None
    centers = minimum_filter(select, size=win_size, mode="constant", cval=0)
    if not centers.any():
        return None
    if not (np.isfinite(pred[select]).all() and np.isfinite(truth[select]).all()):
        return None
    channel_axis = -1 if pred.ndim == 3 else None
    region = select[..., None] if channel_axis is not None else select
    _, score_map = structural_similarity(
        np.where(region, truth, 0), np.where(region, pred, 0),
        data_range=data_range, channel_axis=channel_axis, win_size=win_size, full=True,
    )
    return float(score_map[centers].mean())


def _geometry(depth):
    return np.isfinite(depth) & (depth > 0)


def median_depth_scale(source_pred, source_truth, mask=None):
    """Fit median paired truth/prediction on source geometry; selective coverage can bias it."""
    pred, truth = _pair(source_pred, source_truth, float)
    overlap = _mask(mask, truth.shape) & _geometry(truth) & _geometry(pred)
    if not overlap.any():
        return None
    with np.errstate(over="ignore", under="ignore"):
        scale = float(np.median(truth[overlap] / pred[overlap]))
    return scale if np.isfinite(scale) and scale > 0 else None


def _depth_pixels(pred, truth, mask, scale):
    pred, truth = _pair(pred, truth, float)
    select = _mask(mask, truth.shape) & _geometry(truth)
    if scale is None or not select.any():
        return None
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    with np.errstate(over="ignore", under="ignore"):
        pred = pred[select] * scale
    return pred, truth[select]


def absrel(pred, truth, mask=None, *, scale=1.0):
    """Mean absolute relative depth error; near-zero truth amplifies errors and any hole yields +inf."""
    pixels = _depth_pixels(pred, truth, mask, scale)
    if pixels is None:
        return None
    pred, truth = pixels
    if not _geometry(pred).all():
        return np.inf
    with np.errstate(over="ignore"):
        return float(np.mean(np.abs(pred - truth) / truth))


def rmse(pred, truth, mask=None, *, scale=1.0):
    """Depth RMSE in aligned scene units; large errors dominate and any hole yields +inf."""
    pixels = _depth_pixels(pred, truth, mask, scale)
    if pixels is None:
        return None
    pred, truth = pixels
    if not _geometry(pred).all():
        return np.inf
    error = pred - truth
    peak = np.abs(error).max()
    return float(peak * np.sqrt(np.mean((error / peak) ** 2))) if peak else 0.0


def delta1(pred, truth, mask=None, *, scale=1.0):
    """Fraction within the strict 1.25× depth threshold; all misses count equally, including holes."""
    pixels = _depth_pixels(pred, truth, mask, scale)
    if pixels is None:
        return None
    pred, truth = pixels
    valid = _geometry(pred)
    hi, lo = np.maximum(pred[valid], truth[valid]), np.minimum(pred[valid], truth[valid])
    with np.errstate(over="ignore"):
        return float(np.count_nonzero(hi / lo < 1.25) / truth.size)


def _has_normal(normals):
    return np.isfinite(normals).all(axis=-1) & np.any(normals != 0, axis=-1)


def normal_angular_error(pred, truth, mask=None):
    """Mean oriented angle in degrees in a common frame; missing predictions cost 180° like flips."""
    pred, truth = _pair(pred, truth, float)
    if pred.ndim < 2 or pred.shape[-1] != 3:
        raise ValueError("normals must have a trailing XYZ dimension")
    select = _mask(mask, truth.shape[:-1]) & _has_normal(truth)
    if not select.any():
        return None
    pred, truth = pred[select], truth[select]
    valid = _has_normal(pred)
    pred, truth = pred[valid], truth[valid]
    pred /= np.max(np.abs(pred), axis=-1, keepdims=True)
    truth /= np.max(np.abs(truth), axis=-1, keepdims=True)
    cross = np.linalg.norm(np.cross(pred, truth), axis=-1)
    dot = np.sum(pred * truth, axis=-1)
    angles = np.degrees(np.arctan2(cross, dot))
    return float((angles.sum() + 180 * np.count_nonzero(~valid)) / valid.size)


def mask_iou(pred, truth, mask=None):
    """Boolean-mask intersection over union; a jointly empty foreground gives no evidence."""
    pred, truth = _pair(pred, truth, bool)
    select = _mask(mask, truth.shape)
    union = np.count_nonzero((pred | truth) & select)
    return float(np.count_nonzero(pred & truth & select) / union) if union else None


def object_scores(pred, truth, *, ignored_ids=(0,)):
    """Hungarian max-total-IoU scores; mean IoU penalizes unmatched instances and can hide size effects.

    IDs are integers or strings. Ignored IDs create no instances on either map,
    but pixels they cover still count toward the area of objects on the other map.
    Mean IoU divides by the larger object count. Precision and recall use the
    matches with IoU >= 0.5 from that assignment, with None for zero denominators.
    """
    pred, truth = _pair(pred, truth)
    if any(ids.dtype.kind not in "iuUS" for ids in (pred, truth)):
        raise ValueError("instance IDs must be integers or strings")
    ignored_ids = set(ignored_ids)
    pred_ids, pred_idx, pred_area = np.unique(pred.ravel(), return_inverse=True, return_counts=True)
    true_ids, true_idx, true_area = np.unique(truth.ravel(), return_inverse=True, return_counts=True)
    keep_pred = np.fromiter((value not in ignored_ids for value in pred_ids), dtype=bool)
    keep_true = np.fromiter((value not in ignored_ids for value in true_ids), dtype=bool)
    n_pred, n_true = int(keep_pred.sum()), int(keep_true.sum())
    matches = np.empty(0)
    if n_pred and n_true:
        overlap = keep_pred[pred_idx] & keep_true[true_idx]
        rows = (np.cumsum(keep_pred) - 1)[pred_idx[overlap]]
        cols = (np.cumsum(keep_true) - 1)[true_idx[overlap]]
        inter = np.bincount(rows * n_true + cols, minlength=n_pred * n_true).reshape(n_pred, n_true)
        iou = inter / (pred_area[keep_pred, None] + true_area[None, keep_true] - inter)
        rows, cols = linear_sum_assignment(iou, maximize=True)
        matches = iou[rows, cols]
    hits = np.count_nonzero(matches >= 0.5)
    return {
        "mean_iou": float(matches.sum() / max(n_pred, n_true)) if n_pred or n_true else None,
        "recall": hits / n_true if n_true else None,
        "precision": hits / n_pred if n_pred else None,
    }


def hole_fraction(pred, truth, mask=None):
    """Fraction of true geometry missing in prediction; geometry hallucinated in sky goes unpenalized."""
    pred, truth = _pair(pred, truth, float)
    select = _mask(mask, truth.shape) & _geometry(truth)
    return float(np.mean(~_geometry(pred[select]))) if select.any() else None


def _mae(pred, truth):
    if truth.size == 0 or not (np.isfinite(pred).all() and np.isfinite(truth).all()):
        return None
    return float(np.mean(np.abs(pred - truth)))


def edit_score(pred, truth, unedited, exposed_mask):
    """Report regional colour MAE with baselines; pixel error can penalize plausible alternate fills.

    Compare inside the truth exposure mask against the edited target and
    outside it against the original. Mean colour fills only the exposure
    mask with the per-channel mean of the original pixels outside it.
    """
    pred, truth = _images(pred, truth)
    unedited, _ = _pair(unedited, truth, float)
    if exposed_mask is None:
        raise ValueError("the newly exposed truth mask is required")
    inside = _mask(exposed_mask, truth.shape[:2])
    target_inside, original_outside = truth[inside], unedited[~inside]
    # Use only the unchanged context to fit the per-channel constant baseline.
    mean_inside = None
    if original_outside.size and np.isfinite(original_outside).all():
        mean_inside = _mae(original_outside.mean(axis=0), target_inside)
    return {
        "prediction": {"inside_mae": _mae(pred[inside], target_inside),
                       "outside_mae": _mae(pred[~inside], original_outside)},
        "did_nothing": {"inside_mae": _mae(unedited[inside], target_inside),
                        "outside_mae": _mae(original_outside, original_outside)},
        "mean_colour": {"inside_mae": mean_inside,
                         "outside_mae": _mae(original_outside, original_outside)},
    }


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if np.isnan(value):
            return None
        if np.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    return value


class MetricsAccumulator:
    """Store one row per scene, with individual view scores allowed as nested fields.

    Missing top-level fields and NaN become JSON null. Defined infinite scores
    are strings so perfect PSNR and unbounded depth error remain distinguishable
    from missing values in strict JSON. The writer does no averaging.
    """

    def __init__(self):
        self._scenes = {}

    def add(self, scene_id, metrics):
        if scene_id in self._scenes:
            raise ValueError(f"duplicate scene ID: {scene_id}")
        if "scene_id" in metrics:
            raise ValueError("scene_id is reserved for the row identifier")
        self._scenes[scene_id] = _json_value(dict(metrics))

    def write_json(self, path):
        fields = dict.fromkeys(key for metrics in self._scenes.values() for key in metrics)
        rows = [{"scene_id": _json_value(scene_id), **fields, **metrics}
                for scene_id, metrics in self._scenes.items()]
        Path(path).write_text(json.dumps({"scenes": rows}, indent=2, allow_nan=False) + "\n",
                              encoding="utf-8")

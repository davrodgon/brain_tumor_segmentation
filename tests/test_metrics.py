"""Tests for src/utils/metrics.py and src/loss/DICE.py (merged_analysis §4.1, §4.4, §4.9).

All tests use small synthetic masks and run on CPU.
"""
import math

import numpy as np
import pytest
import torch
from scipy.spatial.distance import directed_hausdorff

from src.loss.DICE import DICE as DiceLoss
from src.utils.metrics import (
    DICE,
    HAUSSDORF,
    HAUSSDORF95,
    JACC,
    METRICS,
    PREC,
    SENS,
    calculate_metrics,
    dice_score,
    haussdorf_distance,
    jaccard_index,
    precision,
    sentitivity,
    specificity,
)

SHAPE = (12, 12, 12)


def empty():
    return np.zeros(SHAPE, dtype=bool)


def cube(lo, hi):
    mask = empty()
    mask[lo:hi, lo:hi, lo:hi] = True
    return mask


def points(*coords):
    mask = empty()
    for c in coords:
        mask[c] = True
    return mask


def counts(gt, seg):
    tp = float(np.sum(gt & seg))
    tn = float(np.sum(~gt & ~seg))
    fp = float(np.sum(~gt & seg))
    fn = float(np.sum(gt & ~seg))
    return tp, tn, fp, fn


def assert_value(actual, expected):
    if expected is None:
        assert math.isnan(actual), f"expected NaN, got {actual}"
    else:
        assert actual == pytest.approx(expected), f"expected {expected}, got {actual}"


# ---------------------------------------------------------------------------
# §4.9 — one convention for overlap metrics
#   zero denominator -> 1.0 if prediction and GT agree (both empty), NaN otherwise.
# ---------------------------------------------------------------------------
CASES = {
    #                   gt              seg             sens  prec  dice  jacc
    "empty/empty": (empty(), empty(), 1.0, 1.0, 1.0, 1.0),
    "empty-pred": (cube(2, 6), empty(), 0.0, None, 0.0, 0.0),
    "empty-gt": (empty(), cube(2, 6), None, 0.0, 0.0, 0.0),
    "perfect": (cube(2, 6), cube(2, 6), 1.0, 1.0, 1.0, 1.0),
    "disjoint": (cube(0, 3), cube(8, 11), 0.0, 0.0, 0.0, 0.0),
}


@pytest.mark.parametrize("gt,seg,sens,prec,dice,jacc", CASES.values(), ids=CASES.keys())
def test_overlap_metric_convention(gt, seg, sens, prec, dice, jacc):
    tp, tn, fp, fn = counts(gt, seg)
    assert_value(sentitivity(tp, fn, fp), sens)
    assert_value(precision(tp, fp, fn), prec)
    assert_value(dice_score(tp, fp, fn, gt, seg), dice)
    assert_value(jaccard_index(tp, fp, fn, gt, seg), jacc)


def test_specificity_zero_denominator_follows_convention():
    # GT and prediction both cover the whole volume: no negatives at all.
    assert specificity(tn=0., fp=0., fn=0.) == 1.0
    assert math.isnan(specificity(tn=0., fp=0., fn=3.))


@pytest.mark.parametrize("gt,seg,sens,prec,dice,jacc", CASES.values(), ids=CASES.keys())
def test_calculate_metrics_uses_convention(gt, seg, sens, prec, dice, jacc):
    out = calculate_metrics(ground_truth=gt[None], segmentation=seg[None], patient="p", regions=["et"])
    assert len(out) == 1
    row = out[0]
    assert set(METRICS) <= set(row)
    assert_value(row[SENS], sens)
    assert_value(row[PREC], prec)
    assert_value(row[DICE], dice)
    assert_value(row[JACC], jacc)


# ---------------------------------------------------------------------------
# §4.1 — Hausdorff distance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("percentile", [None, 95])
@pytest.mark.parametrize("gt,seg", [
    (empty(), empty()),
    (cube(2, 6), empty()),   # empty prediction used to score a perfect 0.0
    (empty(), cube(2, 6)),
], ids=["empty/empty", "empty-pred", "empty-gt"])
def test_hausdorff_empty_mask_is_nan(gt, seg, percentile):
    assert math.isnan(haussdorf_distance(gt, seg, percentile=percentile))


@pytest.mark.parametrize("percentile", [None, 95])
def test_hausdorff_perfect_prediction_is_zero(percentile):
    assert haussdorf_distance(cube(2, 6), cube(2, 6), percentile=percentile) == 0.0


def test_hausdorff_is_symmetric_on_known_point_sets():
    # seg ⊂ gt: the old one-directional seg -> gt distance was 0.
    gt = points((0, 0, 0), (0, 0, 9))
    seg = points((0, 0, 0))
    a, b = np.argwhere(seg), np.argwhere(gt)
    expected = max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0])
    assert expected == 9.0
    assert haussdorf_distance(gt, seg) == pytest.approx(expected)
    assert haussdorf_distance(seg, gt) == pytest.approx(expected)


def test_hausdorff_disjoint_known_value():
    gt = points((1, 1, 1))
    seg = points((1, 4, 5))
    assert haussdorf_distance(gt, seg) == pytest.approx(5.0)


def test_hausdorff_spacing_scales_to_mm():
    gt = points((0, 0, 0), (0, 0, 9))
    seg = points((0, 0, 0))
    assert haussdorf_distance(gt, seg) == pytest.approx(9.0)
    assert haussdorf_distance(gt, seg, spacing=(1., 1., 1.)) == pytest.approx(9.0)
    assert haussdorf_distance(gt, seg, spacing=(1., 1., 2.5)) == pytest.approx(22.5)
    # Anisotropic spacing only scales the axis it applies to.
    assert haussdorf_distance(gt, seg, spacing=(3., 3., 1.)) == pytest.approx(9.0)


def test_hd95_ignores_a_single_outlier():
    gt = cube(1, 9)
    seg = cube(1, 9)
    seg[11, 11, 11] = True  # one stray voxel far from the tumour
    hd = haussdorf_distance(gt, seg)
    hd95 = haussdorf_distance(gt, seg, percentile=95)
    assert hd == pytest.approx(np.linalg.norm([3, 3, 3]))
    assert hd95 < hd
    assert hd95 == pytest.approx(0.0)


def test_hd95_bounded_by_hd():
    rng = np.random.default_rng(0)
    gt = rng.random(SHAPE) > 0.7
    seg = rng.random(SHAPE) > 0.7
    hd = haussdorf_distance(gt, seg, spacing=(1., 2., 0.5))
    hd95 = haussdorf_distance(gt, seg, spacing=(1., 2., 0.5), percentile=95)
    assert 0 < hd95 <= hd


@pytest.mark.parametrize("percentile", [None, 95])
@pytest.mark.parametrize("spacing", [(1., 1., 1.), (1., 2., 0.5)])
def test_hausdorff_matches_monai(percentile, spacing):
    monai_metrics = pytest.importorskip("monai.metrics")
    gt = cube(2, 8)
    seg = cube(3, 10)
    seg[0, 0, 0] = True
    expected = monai_metrics.compute_hausdorff_distance(
        torch.from_numpy(seg)[None, None], torch.from_numpy(gt)[None, None],
        percentile=percentile, spacing=spacing,
    ).item()
    assert haussdorf_distance(gt, seg, spacing=spacing, percentile=percentile) == pytest.approx(expected, rel=1e-5)


def test_calculate_metrics_reports_hd_and_hd95():
    gt, seg = cube(2, 6), empty()
    row = calculate_metrics(ground_truth=gt[None], segmentation=seg[None], patient="p", regions=["wt"])[0]
    assert HAUSSDORF95 in METRICS
    assert math.isnan(row[HAUSSDORF])
    assert math.isnan(row[HAUSSDORF95])

    gt, seg = points((0, 0, 0), (0, 0, 9)), points((0, 0, 0))
    row = calculate_metrics(ground_truth=gt[None], segmentation=seg[None], patient="p", regions=["wt"],
                            spacing=(1., 1., 2.))[0]
    assert row[HAUSSDORF] == pytest.approx(18.0)


# ---------------------------------------------------------------------------
# §4.4 — DICE metric must work on CPU tensors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pred_on,expected", [(False, 1.0), (True, 0.0)])
def test_dice_metric_empty_target_on_cpu(pred_on, expected):
    criterion = DiceLoss(classes=["et"], do_sigmoid=False)
    target = torch.zeros(1, 1, 4, 4, 4)
    inputs = torch.zeros(1, 1, 4, 4, 4)
    if pred_on:
        inputs[0, 0, 0, 0, 0] = 1.
    (dice,), = criterion.metric(inputs, target)
    assert dice.device == inputs.device
    assert dice.item() == expected

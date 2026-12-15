"""Label <-> region conversion tests on synthetic BraTS labels {1, 2, 4}.

Synthetic data only, no dataset required. BraTS convention (merged_analysis §9):
ET = {4}, TC = {1, 4}, WT = {1, 2, 4}.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.miscellany import labels_to_regions, regions_to_labels


def make_synthetic_labels(shape=(8, 9, 10), seed=0):
    """A volume with all three BraTS labels: 1 (necrotic/non-enhancing core), 2 (edema),
    4 (enhancing tumour), plus background 0."""
    rng = np.random.default_rng(seed)
    labels = np.zeros(shape, dtype=np.uint8)
    z, y, x = shape
    labels[1:5, 1:5, 1:5] = 1
    labels[3:7, 3:7, 3:7] = 2
    labels[2:4, 2:4, 2:4] = 4
    # a few isolated voxels of each label
    for label in (1, 2, 4):
        idx = tuple(rng.integers(0, s, 3) for s in shape)
        labels[idx[0], idx[1], idx[2]] = label
    return labels


def test_labels_to_regions_semantics():
    labels = make_synthetic_labels()
    regions = labels_to_regions(labels, ("et", "tc", "wt"))

    assert regions.shape == (3,) + labels.shape
    et, tc, wt = regions[0].astype(bool), regions[1].astype(bool), regions[2].astype(bool)

    assert np.array_equal(et, labels == 4)
    assert np.array_equal(tc, np.isin(labels, [1, 4]))
    assert np.array_equal(wt, np.isin(labels, [1, 2, 4]))
    # the ET subset TC subset WT hierarchy holds by construction
    assert not np.any(np.logical_and(et, np.logical_not(tc)))
    assert not np.any(np.logical_and(tc, np.logical_not(wt)))


def test_regions_to_labels_three_regions():
    labels = make_synthetic_labels()
    regions = labels_to_regions(labels, ("et", "tc", "wt"))
    recovered = regions_to_labels(regions, ("et", "tc", "wt"))

    assert np.array_equal(recovered, labels)


def test_round_trip_labels_regions_labels():
    labels = make_synthetic_labels(seed=1)
    regions = labels_to_regions(labels, ("et", "tc", "wt"))
    recovered = regions_to_labels(regions, ("et", "tc", "wt"))
    regions_again = labels_to_regions(recovered, ("et", "tc", "wt"))

    assert np.array_equal(regions_again, regions)


def test_round_trip_other_region_orders():
    """The region order of the stack is a parameter; the round-trip must hold for any order."""
    labels = make_synthetic_labels(seed=2)
    for regions_tuple in [("wt", "tc", "et"), ("tc", "wt", "et"), ("et", "wt", "tc")]:
        regions = labels_to_regions(labels, regions_tuple)
        recovered = regions_to_labels(regions, regions_tuple)
        assert np.array_equal(recovered, labels), regions_tuple


def test_regions_to_labels_hierarchy_enforcement():
    """Overlapping predictions are resolved to the ET subset TC subset WT hierarchy:
    label 4 wins over 1, and 1 wins over 2."""
    shape = (4, 4, 4)
    et = np.zeros(shape, dtype=bool)
    tc = np.zeros(shape, dtype=bool)
    wt = np.zeros(shape, dtype=bool)

    et[0, 0, 0] = True
    # voxel predicted in all three regions -> must come out as label 4
    tc[0, 0, 0] = True
    wt[0, 0, 0] = True
    # voxel predicted in TC and WT only -> label 1
    tc[1, 1, 1] = True
    wt[1, 1, 1] = True
    # voxel predicted in WT only -> label 2
    wt[2, 2, 2] = True
    # voxel predicted in ET only (TC not predicted) -> still label 4
    et[3, 3, 3] = True

    segmentation = np.stack([et, tc, wt])
    label_map = regions_to_labels(segmentation, ("et", "tc", "wt"))

    assert label_map[0, 0, 0] == 4
    assert label_map[1, 1, 1] == 1
    assert label_map[2, 2, 2] == 2
    assert label_map[3, 3, 3] == 4
    assert label_map.sum() == 4 + 1 + 2 + 4


def test_single_region_round_trips():
    """A single-region model writes back the label of its region (et->4, tc->1, wt->2)."""
    labels = make_synthetic_labels(seed=3)

    for region, label in [("et", 4), ("tc", 1), ("wt", 2)]:
        regions = labels_to_regions(labels, (region,))
        recovered = regions_to_labels(regions, (region,))
        # the region mask is positive for every voxel of the region, so the recovered
        # label map is the region's label wherever the region is present
        expected = np.where(regions[0], label, 0).astype(recovered.dtype)
        assert np.array_equal(recovered, expected), region


def test_invalid_regions_raise():
    shape = (2, 2, 2)
    segmentation = np.zeros((2,) + shape, dtype=bool)
    with pytest.raises(ValueError):
        regions_to_labels(segmentation, ("et", "tc"))
    with pytest.raises(ValueError):
        regions_to_labels(np.zeros((1,) + shape, dtype=bool), ("bogus",))

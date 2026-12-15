"""Geometry round-trip tests: crop -> pad -> recover_initial_resolution.

Synthetic volumes only, no dataset and no GPU required. Mirrors the verification of
merged_analysis.md §5.5, which proved the round-trip recovers 100% of the tumour voxels
(IoU 1.0) with the repo's own functions, including when the boundary crop truncates.
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.BraTS_dataset import recover_initial_resolution
from src.utils.dataset import fit_brain_boundaries, random_pad_or_crop


def make_synthetic_volume(shape=(155, 240, 240), seed=0):
    """Background of zeros with an ellipsoid "brain" and a tumour inside it.

    The tumour is placed at a fixed offset from the brain centre so it always survives a
    boundary crop truncated to max_dims >= 32, and the brain touches the volume borders so
    the boundary crop truncates (merged_analysis §5.5's truncation case).
    """
    volume = np.zeros(shape, dtype=np.float32)
    z, y, x = shape
    zz, yy, xx = np.ogrid[:z, :y, :x]
    cz, cy, cx = z // 2, y // 2, x // 2
    ell = ((zz - cz) / (z * 0.55)) ** 2 + ((yy - cy) / (y * 0.55)) ** 2 + ((xx - cx) / (x * 0.55)) ** 2
    volume[ell <= 1.0] = 500.0
    volume[(ell > 0.9) & (ell <= 1.0)] = 10.0
    # tumour: a small cube of intensity 1000 near the brain centre
    tz, ty, tx = cz - 2, cy - 2, cx - 2
    volume[tz:tz + 5, ty:ty + 5, tx:tx + 5] = 1000.0
    tumour = volume == 1000.0
    return volume, tumour


def run_round_trip(shape, crop_or_pad, seed=0):
    """Reproduce the Brats.__getitem__ geometry chain and recover the initial resolution."""
    volume, tumour = make_synthetic_volume(shape=shape, seed=seed)

    # The dataloader stacks the sequences on axis 0; the mask travels with the sequences
    sequences = np.stack([volume])
    mask = np.stack([tumour.astype(np.float32)])

    original_shape = tuple(int(d) for d in volume.shape)

    cropped_indexes, (sequences, mask) = fit_brain_boundaries(sequences=sequences,
                                                              segmentation=mask,
                                                              max_dims=crop_or_pad)
    sequences, mask, random_indexes = random_pad_or_crop(sequences=sequences,
                                                         segmentation=mask,
                                                         target_size=crop_or_pad)

    assert sequences.shape == (1,) + tuple(crop_or_pad)

    recovered = recover_initial_resolution(image=mask,
                                           cropped_indexes=cropped_indexes,
                                           random_indexes=random_indexes,
                                           original_shape=original_shape)
    return tumour, recovered


def iou(a, b):
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return intersection / union if union else 1.0


@pytest.mark.parametrize("shape, crop_or_pad", [
    ((155, 240, 240), (155, 240, 240)),  # BraTS geometry, no crop needed
    ((155, 240, 240), (160, 224, 160)),  # training target: pad in Z, crop in Y/X
    ((155, 240, 240), (128, 128, 128)),  # crop smaller than the brain: boundary truncates
    ((128, 200, 200), (128, 200, 200)),  # non-BraTS source shape carried via original_shape
    ((96, 160, 160), (128, 192, 192)),   # source smaller than target: padding dominates
])
def test_crop_pad_recover_round_trip(shape, crop_or_pad):
    random.seed(7)
    np.random.seed(7)
    tumour, recovered = run_round_trip(shape=shape, crop_or_pad=crop_or_pad, seed=7)
    assert recovered.shape == (1,) + shape
    assert iou(tumour, recovered[0]) == 1.0


def test_boundary_crop_truncates_and_still_recovers():
    """When the brain is wider than max_dims, fit_brain_boundaries truncates the high end of
    every axis ([min, min + max_dims)). The reconstruction is exact for everything inside the
    kept window; voxels beyond it are lost by design (the crop indices record no information
    about them), which is why the tumour is placed fully inside the window here.
    """
    shape = (155, 240, 240)
    crop_or_pad = (64, 64, 64)  # far smaller than the ellipsoid: every dimension truncates
    random.seed(3)
    np.random.seed(3)

    volume, _ = make_synthetic_volume(shape=shape, seed=3)
    # clear the centred tumour and place a 5x5x5 one fully inside the kept window [0, 64)
    volume[volume == 1000.0] = 500.0
    volume[30:35, 30:35, 30:35] = 1000.0
    tumour = volume == 1000.0

    sequences = np.stack([volume])
    mask = np.stack([tumour.astype(np.float32)])
    original_shape = tuple(int(d) for d in volume.shape)

    cropped_indexes, (sequences, mask) = fit_brain_boundaries(sequences=sequences,
                                                              segmentation=mask,
                                                              max_dims=crop_or_pad)
    # the boundary crop must actually have been truncated in every dimension
    assert all((b - a) == c for (a, b), c in zip(cropped_indexes, crop_or_pad))

    sequences, mask, random_indexes = random_pad_or_crop(sequences=sequences,
                                                         segmentation=mask,
                                                         target_size=crop_or_pad)

    recovered = recover_initial_resolution(image=mask,
                                           cropped_indexes=cropped_indexes,
                                           random_indexes=random_indexes,
                                           original_shape=original_shape)

    assert recovered.shape == (1,) + shape
    assert tumour.sum() == 125
    # exact recovery inside the kept window, and nothing invented outside it
    window = (slice(0, 64), slice(0, 64), slice(0, 64))
    assert iou(tumour[window], recovered[0][window]) == 1.0
    outside = tumour.copy()
    outside[window] = False
    assert recovered[0][outside].sum() == 0


def test_recover_initial_resolution_default_shape_is_brats():
    """The original_shape fallback keeps the old (155, 240, 240) behaviour for old callers."""
    random.seed(1)
    np.random.seed(1)
    volume, tumour = make_synthetic_volume()
    sequences = np.stack([volume])
    mask = np.stack([tumour.astype(np.float32)])
    cropped_indexes, (sequences, mask) = fit_brain_boundaries(sequences=sequences,
                                                              segmentation=mask,
                                                              max_dims=(155, 240, 240))
    _, mask, random_indexes = random_pad_or_crop(sequences=sequences,
                                                 segmentation=mask,
                                                 target_size=(155, 240, 240))
    with_default = recover_initial_resolution(image=mask, cropped_indexes=cropped_indexes,
                                              random_indexes=random_indexes)
    with_explicit = recover_initial_resolution(image=mask, cropped_indexes=cropped_indexes,
                                               random_indexes=random_indexes,
                                               original_shape=(155, 240, 240))
    assert with_default.shape == with_explicit.shape == (1, 155, 240, 240)
    assert np.array_equal(with_default, with_explicit)


def test_dataloader_batch_carries_original_shape():
    """Brats.__getitem__ must expose original_shape so the reconstruction is not BraTS-only.

    Uses a fake in-memory patient: the on-disk lookups are patched so no NIfTI file is read.
    """
    from src.dataset.BraTS_Dataloader import Brats

    shape = (40, 48, 56)
    volume, tumour = make_synthetic_volume(shape=shape, seed=5)

    dataset = Brats(patients_path=[Path("FakePatient")],
                    sequences=["_t1"],
                    has_ground_truth=False,
                    regions=("wt",),
                    normalization=False,
                    clipping=False,
                    histogram_equalization=False,
                    crop_or_pad=(32, 32, 32),
                    fit_boundaries=True,
                    debug_mode=False)
    # Replace the on-disk lookups with the synthetic in-memory images
    dataset.data = [dict(id="FakePatient", t1=None, seg=None, grade="")]

    import src.dataset.BraTS_Dataloader as dataloader_module
    original_load = dataloader_module.load_nii

    def fake_load_nii(path):
        return np.asarray(seg) if path == "seg" else np.asarray(volume)

    dataloader_module.load_nii = fake_load_nii
    try:
        item = dataset[0]
    finally:
        dataloader_module.load_nii = original_load

    assert item["original_shape"] == shape
    # the non-augmented path hardcodes (160, 224, 160) (merged_analysis §4.3, Track C scope is
    # the shape plumbing only), so the crop/pad target of this test is that size
    assert tuple(item["sequences"].shape[1:]) == (160, 224, 160)

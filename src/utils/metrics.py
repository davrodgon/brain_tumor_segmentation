import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from numpy import logical_and as l_and, logical_not as l_not
from scipy.ndimage import binary_erosion, distance_transform_edt

HAUSSDORF = "Haussdorf distance"
HAUSSDORF95 = "Haussdorf distance 95"
DICE = "DICE"
SENS = "Sensitivity"
SPEC = "Specificity"
ACC = "Accuracy"
JACC = "Jaccard index"
PREC = "Precision"
METRICS = [HAUSSDORF, HAUSSDORF95, DICE, SENS, SPEC, ACC, JACC, PREC]


def calculate_metrics(
        ground_truth: np.ndarray,
        segmentation: np.ndarray,
        patient: str,
        regions: List[str],
        spacing: Sequence[float] = (1., 1., 1.)
) -> List[dict]:
    """
    This function computes the Jaccard index, Accuracy, Haussdorf (maximum and 95th percentile), DICE score,
    Sensitivity, Specificity and Precision.

    True Positive: Predicted presence of tumor and there were tumor in ground truth
    True Negative: Predicted not presence of tumor and there were not tumor in ground truth
    False Positive: Predicted presence of tumor and there were not tumor in ground truth
    False Negative: Predicted not presence of tumor and there were tumor in ground truth

    Params
    ******
        - ground_truth (torch.Tensor): Torch tensor ground truth of size 1*C*Z*Y*X
        - segmentation (torch.Tensor): Torch tensor predicted of size 1*C*Z*Y*X
        - patient (String): The patient ID
        - regions (List[String]): Regions to predict
        - spacing (Sequence[float]): Voxel spacing (mm) along Z, Y, X used for the Haussdorf distances. Defaults to
                                     1 mm isotropic (the BraTS resampled resolution)


    Returns
    *******
        - metrics (List[dict]): List of dict {metric:value} where each element of list represent every
                                label (ET, TC, WT)
    """

    assert segmentation.shape == ground_truth.shape, "Predicted segmentation and ground truth do not have the same size"

    metrics_list = []
    for i, region in enumerate([region.upper() for region in regions]):
        metrics = dict(
            patient_id=patient,
            region=region
        )

        # Ground truth and segmentation for region i-th (et, tc, wt)
        gt = ground_truth[i]
        seg = segmentation[i]

        #  cardinalities metrics tp, tn, fp, fn
        tp = float(np.sum(l_and(seg, gt)))
        tn = float(np.sum(l_and(l_not(seg), l_not(gt))))
        fp = float(np.sum(l_and(seg, l_not(gt))))
        fn = float(np.sum(l_and(l_not(seg), gt)))

        # If a region is not present in the ground truth some metrics are not defined
        if np.sum(gt) == 0:
            logging.info(f"{region} not present for {patient}")

        # Computing all metrics
        metrics[HAUSSDORF] = haussdorf_distance(gt, seg, spacing=spacing)
        metrics[HAUSSDORF95] = haussdorf_distance(gt, seg, spacing=spacing, percentile=95)
        metrics[DICE] = dice_score(tp, fp, fn, gt, seg)
        metrics[SENS] = sentitivity(tp, fn)
        metrics[SPEC] = specificity(tn, fp)
        metrics[ACC] = accuracy(tp, tn, fp, fn)
        metrics[JACC] = jaccard_index(tp, fp, fn, gt, seg)
        metrics[PREC] = precision(tp, fp)

        metrics_list.append(metrics)

    return metrics_list


def save_metrics(
        metrics: List[torch.Tensor],
        current_epoch: int,
        loss: float,
        regions: Tuple[str],
        save_folder: Path = None
):
    """
    This function is called after every validation epoch to store metrics into .txt file.


    Params:
    *******
        - metrics (torch.nn.Module): model used to compute the segmentation
        - current_epoch (int): number of current epoch
        - loss (float): averaged validation loss
        - classes (List[String]): regions to predict
        - save_folder (Path): path where the model state is saved

    Return:
    *******
        - It does not return anything. However, it generates a .txt file where the results got in the
        validation step are stored. filename = validation_error.txt
    """

    metrics = list(zip(*metrics))
    metrics = [torch.tensor(metric, device="cpu").numpy() for metric in metrics]
    metrics = {key: value for key, value in zip(regions, metrics)}
    logging.info(f"\nEpoch {current_epoch} -> "
                 f"Val: {[f'{key.upper()} : {np.nanmean(value):.4f}' for key, value in metrics.items()]} -> "
                 f"Average: {np.mean([np.nanmean(value) for key, value in metrics.items()]):.4f} "
                 f"\t Loss Average: {loss:.4f} "
                 )

    # Saving progress in a file
    with open(f"{save_folder}/validation_error.txt", mode="a") as f:
        print(f"Epoch {current_epoch} -> "
              f"Val: {[f'{key.upper()} : {np.nanmean(value):.4f}' for key, value in metrics.items()]} -> "
              f"Average: {np.mean([np.nanmean(value) for key, value in metrics.items()]):.4f}"
              f"\t Loss Average: {loss:.4f} ",
              file=f)


def sentitivity(tp: float, fn: float) -> float:
    """
    The sentitivity is intuitively the ability of the classifier to find all tumor voxels.
    """

    if tp == 0:
        sensitivity = np.nan
    else:
        sensitivity = tp / (tp + fn)

    return sensitivity


def specificity(tn: float, fp: float) -> float:
    """
    The specificity is intuitively the ability of the classifier to find all non-tumor voxels.
    """

    spec = tn / (tn + fp)

    return spec


def precision(tp: float, fp: float) -> float:
    if tp == 0:
        prec = np.nan
    else:
        prec = tp / (tp + fp)

    return prec


def accuracy(tp: float, tn: float, fp: float, fn: float) -> float:
    return (tp + tn) / (tp + tn + fp + fn)


def dice_score(tp: float, fp: float, fn: float, gt: np.ndarray, seg: np.ndarray) -> float:
    if np.sum(gt) == 0:
        dice = 1 if np.sum(seg) == 0 else 0
    else:
        dice = 2 * tp / (2 * tp + fp + fn)

    return dice


def jaccard_index(tp: float, fp: float, fn: float, gt: np.ndarray, seg: np.ndarray) -> float:
    if np.sum(gt) == 0:
        jac = 1 if np.sum(seg) == 0 else 0
    else:
        jac = tp / (tp + fp + fn)

    return jac


def haussdorf_distance(
        gt: np.ndarray,
        seg: np.ndarray,
        spacing: Sequence[float] = (1., 1., 1.),
        percentile: Optional[float] = None
) -> float:
    """
    Symmetric Haussdorf distance between the surfaces of two binary masks, in physical units.

    The surface of a mask is the set of its voxels removed by one binary erosion (default cross-shaped structuring
    element, volume border treated as background). For every surface voxel of one mask the Euclidean distance to the
    nearest surface voxel of the other mask is computed, scaled by ``spacing``, in both directions.

        - ``percentile=None``: classic Haussdorf distance, max(directed(seg -> gt), directed(gt -> seg)).
        - ``percentile=95``: HD95, the BraTS convention. Each direction is reduced with its 95th percentile and the
          maximum of both directions is returned. This matches ``monai.metrics.compute_hausdorff_distance`` (MONAI was
          not adopted directly because it needs batched one-hot torch tensors and returns ``inf`` for empty masks).

    Params
    ******
        - gt (np.ndarray): binary ground truth mask
        - seg (np.ndarray): binary predicted mask, same shape as ``gt``
        - spacing (Sequence[float]): voxel size along each axis (mm). Default 1 mm isotropic, i.e. voxel units
        - percentile (float, optional): percentile in [0, 100] used to reduce each direction; ``None`` -> maximum

    Returns
    *******
        - hd (float): distance in the units of ``spacing``. ``np.nan`` when either mask is empty: the distance is
                      undefined there. Note that an empty prediction for a non-empty ground truth is thus NaN, not a
                      perfect 0 -- and it is dropped by ``np.nanmean``, so count such misses via Dice/Sensitivity.
    """
    gt = np.asarray(gt, dtype=bool)
    seg = np.asarray(seg, dtype=bool)
    if not gt.any() or not seg.any():
        return np.nan

    distances = [_surface_distances(seg, gt, spacing), _surface_distances(gt, seg, spacing)]
    if percentile is None:
        return float(max(d.max() for d in distances))
    return float(max(np.percentile(d, percentile) for d in distances))


def _surface_distances(source: np.ndarray, target: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """
    Distance from every surface voxel of ``source`` to the nearest surface voxel of ``target`` (both non-empty).
    """
    source_surface = source ^ binary_erosion(source)
    target_surface = target ^ binary_erosion(target)
    distance_to_target = distance_transform_edt(~target_surface, sampling=spacing)
    return distance_to_target[source_surface]

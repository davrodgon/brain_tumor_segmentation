import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from SimpleITK import GetImageFromArray, WriteImage, ReadImage

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils.dataset import load_nii
from src.utils.miscellany import PROJECT_ROOT


def filter_label(img, label):
    img[img != label] = 0

    return img


def ensemble_label(imgs):
    """
    This function ensembles the label maps of several models by majority vote (mode), voxel by voxel.
    """
    stacked = np.stack(imgs, axis=0)
    n_models, z, y, x = stacked.shape

    # Vectorized majority vote: the per-voxel histogram is computed for all voxels at once with
    # apply_along_axis over the model axis, and argmax picks the most frequent label (the smallest
    # one on ties, as Counter.most_common did).
    histogram = np.apply_along_axis(np.bincount, 0, stacked.reshape(n_models, -1), minlength=5)
    ensemble = np.argmax(histogram, axis=0)

    return ensemble.reshape(z, y, x).astype(imgs[0].dtype)


def main():
    parser = argparse.ArgumentParser(description="Ensemble the label maps of several experiments by majority vote.")
    parser.add_argument('--paths', type=str, nargs="+", required=True,
                        help='Segmentation folders (*.nii.gz) to ensemble, in the order of the vote')
    parser.add_argument('--output', type=str, required=True,
                        help='Folder where the ensembled segmentations are stored')
    parser.add_argument('--reference', type=str, default=None,
                        help='NIfTI file whose geometry is copied to the outputs (default: the first input image)')
    parser.add_argument('--prefix', type=str, default="BraTS20_Validation_",
                        help='Prefix of the output filenames (default: BraTS20_Validation_)')
    arguments = parser.parse_args()

    # Paths are resolved from the repository root, not from the current working directory
    experiments_dir = PROJECT_ROOT / "experiments"
    datasets_dir = PROJECT_ROOT / "datasets"

    def resolve(p: str, base: Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (base / p).resolve()

    seg_lists = []
    for p in arguments.paths:
        folder = str(resolve(p, experiments_dir))
        found = sorted(glob.glob(f'{folder}/*.nii.gz'))
        if not found:
            raise FileNotFoundError(f"No .nii.gz segmentations found in '{folder}'")
        seg_lists.append(found)

    output_path = resolve(arguments.output, experiments_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if arguments.reference is not None:
        ref_image = ReadImage(str(resolve(arguments.reference, datasets_dir)))
    else:
        ref_image = ReadImage(seg_lists[0][0])

    for path_images in zip(*seg_lists):
        path_im1 = path_images[0]

        # if n != 27:
        #     continue

        patient_id = path_im1.split("_")[-1].split(".")[0]
        print(patient_id)

        labels = []
        for label in [1, 2, 4]:
            filtered = [filter_label(load_nii(path_im), label=label) for path_im in path_images]
            # if label == 1:
            #    labels.append(ensemble_label(imgs=filtered[:2]))
            # else:
            labels.append(ensemble_label(imgs=filtered))

        ensemble = labels[0] + labels[1] + labels[2]
        ensembled_segmentation = GetImageFromArray(ensemble, isVector=False)
        ensembled_segmentation.CopyInformation(ref_image)  # this step is crucial to maintain the orientation
        WriteImage(ensembled_segmentation, f"{output_path}/{arguments.prefix}{patient_id}.nii.gz")


if __name__ == "__main__":
    main()

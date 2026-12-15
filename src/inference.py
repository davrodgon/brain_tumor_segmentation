import sys
from os import path
sys.path.append(path.dirname(path.dirname(path.abspath(__file__))))
import argparse
import json
import logging
import shutil
from argparse import Namespace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset.BraTS_Dataloader import Brats
from src.utils.miscellany import PROJECT_ROOT, generate_segmentations, init_log, seed_everything
from src.utils.models import init_model_segmentation, load_checkpoint


def prepare_folder(folder: Path, force: bool):
    """
    This function prepares an output folder, removing it first when it is not empty.

    Params:
    *******
        - folder (Path): output folder to prepare
        - force (bool): when the folder exists and is not empty it is only removed if force is True

    """
    if folder.exists() and any(folder.iterdir()):
        if not force:
            raise FileExistsError(
                f"Output folder '{folder}' already exists and is not empty. Re-run with --force to remove it."
            )
        logging.info(f"Removing non-empty output folder {folder}")
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Generate the segmentations of a dataset with a trained experiment.")
    parser.add_argument('--experiment', type=str, default=None,
                        help='Experiment folder containing config_file.json and model_best.pth.tar '
                             f'(default: {PROJECT_ROOT / "experiments"})')
    parser.add_argument('--data', type=str, default=None,
                        help='Directory with the patients to segment (default: the path_dataset of the experiment)')
    parser.add_argument('--save_folder', type=str, default=None,
                        help='Folder where the segmentations are stored (default: <experiment>/Inference_<experiment name>)')
    parser.add_argument('--force', action='store_true',
                        help='Remove the output folders even when they are not empty')
    arguments = parser.parse_args()

    # Every default path is anchored to the repository root, not to the current working directory
    experiments_dir = PROJECT_ROOT / "experiments"
    datasets_dir = PROJECT_ROOT / "datasets"

    if arguments.experiment is None:
        raise ValueError("An experiment must be given with --experiment")
    experiment_name = Path(arguments.experiment)
    if not experiment_name.is_absolute():
        experiment_name = (experiments_dir / experiment_name).resolve()

    with open(f"{experiment_name}/config_file.json", "r") as read_file:
        args = json.load(read_file)
        args = Namespace(**args)

    args.postprocessing_threshold = 500
    args.pathdata = arguments.data if arguments.data is not None else args.path_dataset
    pathdata = Path(args.pathdata)
    if not pathdata.is_absolute():
        # Relative paths inside the experiment config are stored relative to the datasets directory
        pathdata = (datasets_dir / pathdata).resolve()
    args.pathdata = str(pathdata)
    if arguments.save_folder is not None:
        args.save_folder = Path(arguments.save_folder)
    else:
        args.save_folder = experiment_name / f"Inference_{experiment_name.name}"

    print(args.pathdata)

    seed_everything(seed=args.seed)
    prepare_folder(args.save_folder, force=arguments.force)

    args.seg_folder = args.save_folder / "segs"
    prepare_folder(args.seg_folder, force=arguments.force)

    init_log(log_name=f"{args.save_folder}/inference.log")
    logging.info(args)

    # Checking whether a GPU is available or
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    num_gpus = torch.cuda.device_count()

    # Implementing the model, turning it from cpu to gpu, and loading parameters
    if args.inverse_seq:
        args.sequences = 2 * args.sequences
    model = init_model_segmentation(architecture=args.architecture, sequences=args.sequences, regions=args.regions,
                                    width=args.width, deep_supervision=args.deep_supervision)
    load_checkpoint(f'{experiment_name}/model_best.pth.tar', model)
    model = model.to(device)

    # Loading dataset
    # Checking if the path where the images are exist
    pathdata = Path(args.pathdata).resolve()
    assert pathdata.exists(), f"Path '{pathdata}' it doesn't exist"
    pathdata = sorted([x for x in pathdata.iterdir() if x.is_dir()])
    dataset = Brats(patients_path=pathdata,
                    sequences=args.sequences,
                    has_ground_truth=False,
                    regions=args.regions,
                    normalization=args.normalization,
                    clipping=args.clipping,
                    low_percentile=args.low_norm,
                    high_percentile=args.high_norm,
                    crop_or_pad=args.crop_or_pad,
                    fit_boundaries=args.fit_boundaries,
                    histogram_equalization=args.histogram_equalization,
                    inverse_seq=args.inverse_seq,
                    debug_mode=False,
                    auto_cast_bool=args.auto_cast_bool)
    logging.info(f"Size of dataset: {len(dataset)}")
    data_loader = DataLoader(dataset, batch_size=1)

    # Generating segmentations
    generate_segmentations(data_loader, model, args, device=device)


if __name__ == "__main__":
    main()

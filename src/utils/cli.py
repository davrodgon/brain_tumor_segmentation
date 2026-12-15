"""
Shared CLI/config machinery for the four training entry points.

One build_parser() defines every argument once; load_parameters() merges a JSON
experiment config onto the parsed namespace so JSON keys override argparse
defaults and keys missing from the JSON fall back to those defaults (instead of
vanishing, as the old `arguments.__dict__ = json.load(f)` overwrite did).
"""
import argparse
import json
from src.utils.miscellany import PROJECT_ROOT
import os


def parse_oversampling(value):
    """Normalize the oversampling strategy read from CLI or JSON.

    "None"/""/"none" become None; anything else must be a known strategy.
    """
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("", "none"):
        return None
    valid = {'LGG', 'few_ET', 'both'}
    if value not in valid:
        raise ValueError(f"Unknown oversampling strategy {value!r}; choose from "
                         f"{sorted(valid)} or 'None'")
    return value


def parse_architecture(value):
    """Validate the architecture read from CLI or JSON against the shared registry."""
    # Imported here to avoid a circular import at module load time
    from src.utils.models import SEGMENTATION_ARCHITECTURES, CLASSIFICATION_ARCHITECTURES
    valid = SEGMENTATION_ARCHITECTURES | CLASSIFICATION_ARCHITECTURES
    if value not in valid:
        raise ValueError(f"Unknown architecture {value!r}; choose from {sorted(valid)}")
    return value


def build_parser():
    """Single argparse builder shared by train.py, train_folds.py,
    train_classifier.py and train_without_valset.py."""
    # Imported here to avoid a circular import at module load time
    # (src.utils.models imports nothing from this module today, but keeping the
    # edge one-way keeps the registry the single source of truth).
    from src.utils.models import SEGMENTATION_ARCHITECTURES

    parser = argparse.ArgumentParser(description='Brats Training')

    # Architecture parameters
    parser.add_argument('--architecture', default='BTSUNet',
                        choices=sorted(SEGMENTATION_ARCHITECTURES),
                        type=parse_architecture,
                        help=f'Model architecture (default: BTSUNet). Valid: '
                             f"{', '.join(sorted(SEGMENTATION_ARCHITECTURES))}")
    parser.add_argument('--width', default=48, type=int, choices=[12, 24, 48],
                        help='Width of first convolutional kernel. Doubled at each U-Level (default: 48)')
    parser.add_argument('--sequences', nargs="+", default=["_t1", "_t1ce", "_t2", "_flair"],
                        help='Sequences used for feeding the model (default: --sequences _t1 _t1ce _t2 _flair)')
    parser.add_argument('--regions', nargs="+", default=["et", "tc", "wt"],
                        help='Subregions to assess (default: --regions et tc wt)')
    parser.add_argument('--deep_supervision', action=argparse.BooleanOptionalAction, default=True,
                        help='Deep supervision on the models that support it (default: True)')
    # Hyperparameters
    parser.add_argument('--start_epoch', default=0, type=int,
                        help='Start epoch number (default: 0). Useful on restarts.)')
    parser.add_argument('--epochs', default=400, type=int,
                        help='Number of total epochs (default: 400)')
    parser.add_argument('--lr', '--learning-rate', default=1e-4, type=float, dest='lr',
                        help='Initial learning rate (default: 1e-4)')
    parser.add_argument('--optimizer', choices=['adam', 'sgd', 'ranger', 'adamw'], default='ranger',
                        help="Optimizer (default: Ranger)")
    parser.add_argument('--workers', default=12, type=int,
                        help='Number of data loading workers (default: 12)')
    parser.add_argument('--max_patience', default=20, type=int,
                        help='Epochs without validation improvement before early stopping (default: 20)')
    # Dataset settings
    parser.add_argument('--seed', default=9588,
                        help="Seed used to split the dataset in train-val-test sets")
    parser.add_argument('--batch_size', default=1, type=int,
                        help='Batch size (default: 1)')
    parser.add_argument('--path_dataset', default=str(PROJECT_ROOT / "datasets" / "BRATS2020" / "TrainingData"),
                        help='Path to the dataset TrainingData folder (default: ./../datasets/BRATS2020/TrainingData/)')
    parser.add_argument('--normalization', action=argparse.BooleanOptionalAction, default=True,
                        help='Boolean to decide weather the images are normalized or not')
    parser.add_argument('--clipping', action=argparse.BooleanOptionalAction, default=True,
                        help='Boolean to decide weather outlier voxels are clipped during normalization')
    parser.add_argument('--low_norm', default=1, type=int,
                        help='Lower percentile to clip the images in the normalization process')
    parser.add_argument('--high_norm', default=99, type=int,
                        help='Upper percentile to clip the images in the normalization process')
    parser.add_argument('--histogram_equalization', action=argparse.BooleanOptionalAction, default=False,
                        help='Boolean to decide weather histogram equalization is applied (default: False)')
    parser.add_argument('--crop_or_pad', nargs="+", default=[155, 240, 240],
                        help='Resolution of the images after random crops')
    parser.add_argument('--fit_boundaries', action=argparse.BooleanOptionalAction, default=True,
                        help='Boolean to decide weather removing as much as possible background before cropping')
    parser.add_argument('--inverse_seq', action=argparse.BooleanOptionalAction, default=False,
                        help='Boolean to decide weather using sequences and its inverses images')
    parser.add_argument('--oversampling', default=None, type=parse_oversampling,
                        help="Oversampling strategy: one of 'LGG', 'few_ET', 'both' or 'None' (default: None)")
    parser.add_argument('--production_training', action=argparse.BooleanOptionalAction, default=False,
                        help='Train on train+val+test with no held-out split (train_without_valset.py only)')
    # Loss and metrics settings
    parser.add_argument('--loss', choices=['dice', 'generalized_dice', 'TverskyLoss'], default='dice')
    # Others
    parser.add_argument('--devices', default="0", type=str,
                        help='Set the CUDA_VISIBLE_DEVICES env var from this string')
    parser.add_argument('--debug_mode', action=argparse.BooleanOptionalAction, default=False,
                        help='Short smoke run (1 epoch) (default: False)')
    parser.add_argument('--val', default=3, type=int,
                        help="how often to perform validation step (default: )")
    parser.add_argument('--com',
                        help="add a comment to this run!")
    parser.add_argument('--postprocessing', action=argparse.BooleanOptionalAction, default=False,
                        help='Postprocessing of the predicted segmentations (default: False)')
    parser.add_argument('--postprocessing_threshold', default=500, type=int,
                        help='Minimum ET voxel count to keep the ET label after postprocessing; 0 disables (default: 500)')
    parser.add_argument('--auto_cast_bool', action=argparse.BooleanOptionalAction, default=True,
                        help='Enable automatic mixed precision in the forward pass (default: True)')

    return parser


def load_parameters(filepath=None):
    """Parse the CLI, then merge the JSON experiment config (if it exists) onto
    the parsed namespace: JSON keys win, missing keys keep argparse defaults."""
    parser = build_parser()
    arguments = parser.parse_args()

    if filepath and os.path.exists(filepath):
        with open(filepath, 'r') as f:
            config = json.load(f)
        unknown = set(config) - set(vars(arguments))
        if unknown:
            raise ValueError(f"Unknown keys in config file '{filepath}': {sorted(unknown)}. "
                             f"Valid keys: {sorted(vars(arguments))}")
        for key, value in config.items():
            setattr(arguments, key, value)

    arguments.oversampling = parse_oversampling(arguments.oversampling)
    arguments.architecture = parse_architecture(arguments.architecture)
    valid_optimizers = {'adam', 'sgd', 'ranger', 'adamw'}
    if arguments.optimizer not in valid_optimizers:
        raise ValueError(f"Unknown optimizer {arguments.optimizer!r}; choose from {sorted(valid_optimizers)}")

    return arguments

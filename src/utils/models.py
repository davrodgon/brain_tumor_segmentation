import logging
import os
from pathlib import Path
from typing import List, Tuple

import torch
from monai.losses import DiceLoss, DiceFocalLoss, GeneralizedDiceLoss, DiceCELoss
from monai.networks.nets import UNet, VNet, SegResNet
from src.loss.ExperimentalDICE import ExperimentalDICE
from src.loss.RegionBasedDice import RegionBasedDiceLoss
from src.models.classifiers.BTSUNetClassifier import BTSUNetClassifier
from src.models.segmentator.BTSUNet import BTSUNet
from src.models.segmentator.ResidualUNet import resunet_3d
from src.models.segmentator.Unet3D import UNet3D
from src.models.segmentator.nnUNet2020 import nnUNet2020
from src.optimizers.ranger import Ranger

# Single registry of valid architectures, shared with the --architecture choices
# in src/utils/cli.py so the CLI and the constructors can never drift again.
SEGMENTATION_ARCHITECTURES = {
    '3DUNet',
    'monai_vnet',
    'monai_segresnet',
    'monai_unet',
    'ResidualUNet',
    'BTSUNet',
    'nnUNet2021',
}

CLASSIFICATION_ARCHITECTURES = {
    'BTSUNetClassifier',
}


def init_model_segmentation(
        architecture: str,
        sequences: List[str],
        regions: Tuple[str],
        width: int = 48,
        save_folder: Path = None,
        deep_supervision: bool = False
) -> torch.nn.Module:
    """
    This function implement the architecture chosen.

    Params:
    *******
        - architecture: architecture chosen

    Return:
    *******
        - et_present: it is true if the segmentation possess the ET region
        - img_segmentation: stack of images of the regions
    """

    logging.info(f"Creating {architecture} model")
    logging.info(f"Sequences for feeding the network: {len(sequences)} ({sequences})")

    if architecture == '3DUNet':
        model = UNet3D(sequences=len(sequences), regions=len(regions))
    elif architecture == 'monai_vnet':
        model = VNet(spatial_dims=3, in_channels=len(sequences), out_channels=len(regions), bias=False)
    elif architecture == 'monai_segresnet':
        model = SegResNet(in_channels=len(sequences), out_channels=len(regions), init_filters=24)
    elif architecture == 'monai_unet':
        model = UNet(spatial_dims=3, in_channels=len(sequences), out_channels=len(regions), channels=(24, 48, 96, 192),
                     strides=(1, 1, 1, 1))
    elif architecture == 'ResidualUNet':
        model = resunet_3d(sequences=len(sequences), regions=len(regions), witdh=width)
    elif architecture == 'BTSUNet':
        model = BTSUNet(sequences=len(sequences), regions=len(regions), width=width,
                        deep_supervision=deep_supervision)
    elif architecture == 'nnUNet2021':
        model = nnUNet2020(sequences=len(sequences), regions=len(regions))
    else:
        raise ValueError(f"The model selected does not exist. Please, chose some of the following "
                         f"architectures: {', '.join(sorted(SEGMENTATION_ARCHITECTURES))}")

    if count_parameters(model) == 0:
        raise ValueError(f"Model '{architecture}' was built with zero trainable parameters")

    # Saving the model scheme in a .txt file
    if save_folder is not None:
        model_file = save_folder / "model.txt"
        with model_file.open("w") as f:
            print(model, file=f)

    logging.info(model)
    logging.info(f"Total number of trainable parameters: {count_parameters(model)}")

    return model


def init_model_classification(
        architecture: str,
        sequences: List[str],
        classes: int,
        dense_neurons: int = 1280,
        width: int = 48,
        save_folder: Path = None
) -> torch.nn.Module:
    """
    This function implement the architecture chosen.

    Params:
    *******
        - architecture: architecture chosen

    Return:
    *******
        - et_present: it is true if the segmentation possess the ET region
        - img_segmentation: stack of images of the regions
    """

    logging.info(f"Creating {architecture} model")
    logging.info(f"Sequences for feeding the network: {len(sequences)} ({sequences})")

    if architecture == 'BTSUNetClassifier':
        model = BTSUNetClassifier(sequences=len(sequences), classes=classes, width=width,
                                  dense_neurons=dense_neurons)
    else:
        raise ValueError(f"The model selected does not exist. Please, chose some of the following "
                         f"architectures: {', '.join(sorted(CLASSIFICATION_ARCHITECTURES))}")

    if count_parameters(model) == 0:
        raise ValueError(f"Model '{architecture}' was built with zero trainable parameters")

    # Saving the model scheme in a .txt file
    if save_folder is not None:
        model_file = save_folder / "model.txt"
        with model_file.open("w") as f:
            print(model, file=f)

    logging.info(model)
    logging.info(f"Total number of trainable parameters: {count_parameters(model)}")

    return model


def count_parameters(model: torch.nn.Module) -> int:
    """
    This function counts the trainable parameters in a model.

    Params:
    *******
        - model (torch.nn.Module): Torch model

    Return:
    *******
        - Int: Number of parameters
    """

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(state: dict, checkpoint_path: Path):
    """
    This function saves a model state.

    Params:
    *******
        state (dict): Dict with information such as {epoch:value, optimizer:value, scheduler:value, ..}
        save_folder (Path): Path where the model state is saved

    """

    filename = f'{str(checkpoint_path)}/model_best.pth.tar'
    torch.save(state, filename)


def load_checkpoint(checkpoint_path: str, model: torch.nn.Module):
    """
    This function reloads a checkpoint previously generated.

    Params:
    *******
        - checkpoint_path (str): path where checkpoint is located
        - model (torch.nn.Module): model used to compute the segmentation

    """

    if os.path.isfile(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except Exception as e:
            raise RuntimeError(
                f"Could not load checkpoint '{checkpoint_path}' with weights_only=True "
                f"(the torch>=2.6 secure default). The file may contain pickled objects beyond "
                f"tensors; re-save it from a trusted source with torch.save on a dict of tensors. "
                f"Original error: {e}")
        epoch = checkpoint['epoch']
        try:
            model.load_state_dict(checkpoint['state_dict'])
        except RuntimeError as e:
            if "size mismatch" in str(e) and ("classifier.Out" in str(e) or "Out.weight" in str(e)):
                raise RuntimeError(
                    f"Size mismatch loading '{checkpoint_path}': this checkpoint was trained with the "
                    f"old 2-logit classifier head. The classifier now uses a single logit (classes=1), "
                    f"so pre-existing checkpoints are incompatible and the model must be retrained. "
                    f"Original error: {e}")
            raise
        logging.info(f"Loaded checkpoint '{checkpoint_path}'. Last epoch: {epoch}")
    else:
        raise ValueError(f"\n\t-> No checkpoint found at '{checkpoint_path}'")


def get_lr(optimizer):
    """
    This function takes a optimizer a input and gets the learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']


def optimizer_loading(
        model: torch.nn.Module,
        optimizer: str,
        learning_rate: float
) -> torch.optim:
    if optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, eps=1e-4)
    elif optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, nesterov=True)
    elif optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    elif optimizer == "ranger":
        optimizer = Ranger(model.parameters(), lr=learning_rate)
    else:
        raise ValueError(f"Unknown optimizer {optimizer!r}; choose from ['adam', 'sgd', 'ranger', 'adamw']")

    return optimizer


def loss_function_loading(loss_function: str = "dice") -> torch.nn.Module:
    if loss_function == 'dice':
        loss_function_criterion = DiceLoss(include_background=True, sigmoid=True, smooth_dr=1, smooth_nr=1,
                                           squared_pred=True)
    elif loss_function == "dice_focal":
        loss_function_criterion = DiceFocalLoss(include_background=True, sigmoid=True, squared_pred=True)
    elif loss_function == "generalized_dice":
        loss_function_criterion = GeneralizedDiceLoss(include_background=True, sigmoid=True)
    elif loss_function == "dice_crossentropy":
        loss_function_criterion = DiceCELoss(include_background=True, sigmoid=True, squared_pred=True)
    elif loss_function == "region_based_dice":
        loss_function_criterion = RegionBasedDiceLoss(weight_region=[2, 0.7, 0.3], include_background=True,
                                                      sigmoid=True)
    elif loss_function == "experimental_dice":
        loss_function_criterion = ExperimentalDICE(include_background=True, sigmoid=True, reduction="sum")
    elif loss_function == "jaccard":
        loss_function_criterion = DiceLoss(include_background=True, sigmoid=True, jaccard=True, reduction="sum")
    else:
        raise ValueError(f"Select a loss function allowed: ['dice', 'dice_focal', 'generalized_dice', "
                         f"'dice_crossentropy', 'region_based_dice', 'experimental_dice', 'jaccard'] "
                         f"(got {loss_function!r})")

    return loss_function_criterion

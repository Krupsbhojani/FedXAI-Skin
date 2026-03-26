"""EfficientNet-B0 model factory for federated skin cancer classification.

Provides build, parameter extraction, and parameter injection utilities
compatible with Flower's NumPyClient API.
"""

import logging
from collections import OrderedDict
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

logger = logging.getLogger(__name__)


def build_model(config: dict) -> nn.Module:
    """Build an EfficientNet-B0 with a custom classification head.

    Args:
        config: Configuration dict loaded from config.yaml.

    Returns:
        EfficientNet-B0 model with replaced classifier head. Device placement
        is NOT performed here — callers must call model.to(device).

    Notes:
        The ImageNet-pretrained backbone provides strong feature representations
        for skin lesion classification, as dermatology images share low-level
        texture features with natural images.
    """
    num_classes: int = config["num_classes"]

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Replace the classifier head
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(1280, num_classes),
    )

    if config.get("use_grad_checkpoint", False):
        logger.info("Enabling gradient checkpointing on model.features")
        for block in model.features:
            if hasattr(block, "register_forward_hook"):
                # Wrap individual blocks with gradient checkpointing
                # by monkey-patching forward to use torch.utils.checkpoint
                _enable_grad_checkpoint_on_block(block)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    logger.info(
        "Model built — total params: %d | trainable: %d",
        total_params,
        trainable_params,
    )

    return model


def _enable_grad_checkpoint_on_block(block: nn.Module) -> None:
    """Wrap a module's forward pass with torch.utils.checkpoint.

    Args:
        block: The nn.Module block to wrap.

    Notes:
        Gradient checkpointing trades compute for memory by recomputing
        activations during the backward pass instead of storing them.
    """
    original_forward = block.forward

    def checkpointed_forward(*args, **kwargs):
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs, **kwargs)
            return custom_forward
        if args and isinstance(args[0], torch.Tensor) and args[0].requires_grad:
            return torch.utils.checkpoint.checkpoint(
                create_custom_forward(block), *args
            )
        return original_forward(*args, **kwargs)

    block.forward = checkpointed_forward


def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    """Extract model weights as a list of numpy arrays for Flower.

    Args:
        model: PyTorch model.

    Returns:
        List of numpy arrays, one per state_dict entry, on CPU.

    Notes:
        Flower's NumPyClient API requires parameters as CPU numpy arrays.
        This function is called after every training round.
    """
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_model_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Inject Flower parameters back into a PyTorch model.

    Args:
        model: PyTorch model to update in-place.
        parameters: List of numpy arrays matching model.state_dict() keys.

    Notes:
        Uses strict loading to catch any shape mismatches early, preventing
        silent parameter misalignment during federated aggregation.
    """
    parameters_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict(
        {k: torch.tensor(v) for k, v in parameters_dict}
    )
    model.load_state_dict(state_dict, strict=True)

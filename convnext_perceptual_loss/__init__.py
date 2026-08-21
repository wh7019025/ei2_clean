# convnext_perceptual_loss/__init__.py
from .loss import (
    ConvNextPerceptualLoss,
    ConvNextType,
    make_dummy_data
)
from .vgg19_loss import VGG19PerceptualLoss

__version__ = "0.1.0"
__all__ = [
    "ConvNextPerceptualLoss",
    "ConvNextType",
    "make_dummy_data",
    "VGG19PerceptualLoss",
]

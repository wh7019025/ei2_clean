import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG19_Weights, vgg19


class VGG19PerceptualLoss(nn.Module):
    """VGG19 feature loss at relu1_2, relu2_2 and relu3_4."""

    FEATURE_NAMES = {
        3: "relu1_2",
        8: "relu2_2",
        17: "relu3_4",
    }

    def __init__(self, device, feature_weights=(1.0, 1.0, 1.0)):
        super().__init__()
        weights = torch.tensor(feature_weights, dtype=torch.float32)
        self.register_buffer("feature_weights", weights / weights.sum())
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        model = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        self.features = model.features[:18].eval()
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)
        self.to(device)

    def _normalize(self, image):
        image = image.repeat(1, 3, 1, 1) if image.shape[1] == 1 else image
        return (image.clamp(0.0, 1.0) - self.mean) / self.std

    def forward(self, prediction, target):
        prediction = self._normalize(prediction)
        target = self._normalize(target)
        losses = []
        feature_weight_index = 0
        for layer_index, layer in enumerate(self.features):
            prediction = layer(prediction)
            with torch.no_grad():
                target = layer(target)
            if layer_index in self.FEATURE_NAMES:
                losses.append(
                    self.feature_weights[feature_weight_index]
                    * F.mse_loss(prediction, target)
                )
                feature_weight_index += 1
        return torch.stack(losses).sum()

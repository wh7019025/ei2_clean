import torch.nn as nn
import torch.nn.functional as F

from models.convnext.dinov3 import DINOv3ConvNeXtEncoder


def make_scratch(in_channels, features):
    scratch = nn.Module()
    for index, channels in enumerate(in_channels, start=1):
        setattr(
            scratch,
            f"layer{index}_rn",
            nn.Conv2d(channels, features, 3, padding=1, bias=False),
        )
    return scratch


class ResidualConvUnit(nn.Module):
    """Original E19 residual unit, kept separate from later decoder changes."""

    def __init__(self, features):
        super().__init__()
        self.activation = nn.ReLU(False)
        self.conv1 = nn.Conv2d(features, features, 3, padding=1)
        self.conv2 = nn.Conv2d(features, features, 3, padding=1)
        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, tensor):
        residual = self.conv1(self.activation(tensor))
        residual = self.conv2(self.activation(residual))
        return self.skip_add.add(residual, tensor)


class FeatureFusionBlock(nn.Module):
    """Original E19 additive DPT fusion with bilinear upsampling."""

    def __init__(self, features):
        super().__init__()
        self.resConfUnit1 = ResidualConvUnit(features)
        self.resConfUnit2 = ResidualConvUnit(features)
        self.skip_add = nn.quantized.FloatFunctional()
        self.out_conv = nn.Conv2d(features, features, 1)

    def forward(self, *tensors, size=None):
        output = tensors[0]
        if len(tensors) == 2:
            output = self.skip_add.add(output, self.resConfUnit1(tensors[1]))
        output = self.resConfUnit2(output)
        modifier = {"scale_factor": 2} if size is None else {"size": size}
        output = F.interpolate(
            output, **modifier, mode="bilinear", align_corners=True
        )
        return self.out_conv(output)


class DPTLikeDecoder(nn.Module):
    """Exact E19 decoder topology without later PixelShuffle/detail branches."""

    def __init__(self, in_channels, features=256):
        super().__init__()
        self.scratch = make_scratch(in_channels, features)
        self.scratch.refinenet1 = FeatureFusionBlock(features)
        self.scratch.refinenet2 = FeatureFusionBlock(features)
        self.scratch.refinenet3 = FeatureFusionBlock(features)
        self.scratch.refinenet4 = FeatureFusionBlock(features)
        self.scratch.output_conv1 = nn.Conv2d(features, features // 2, 3, padding=1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid(),
            nn.Identity(),
        )

    def forward(self, features, height, width):
        # ==================== 阶段 1：逐级融合四尺度编码特征 ====================
        layer_1, layer_2, layer_3, layer_4 = features
        layer_1 = self.scratch.layer1_rn(layer_1)
        layer_2 = self.scratch.layer2_rn(layer_2)
        layer_3 = self.scratch.layer3_rn(layer_3)
        layer_4 = self.scratch.layer4_rn(layer_4)
        path_4 = self.scratch.refinenet4(layer_4, size=layer_3.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3, size=layer_2.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2, size=layer_1.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1)

        # ==================== 阶段 2：保持 E19 的最终双线性输出头 ====================
        output = self.scratch.output_conv1(path_1)
        output = F.interpolate(
            output, (height, width), mode="bilinear", align_corners=True
        )
        return self.scratch.output_conv2(output)


class E19Model(nn.Module):
    """DINOv3 ConvNeXt-Tiny plus the unchanged E19 DPT-like decoder."""

    def __init__(self):
        super().__init__()
        self.models = nn.ModuleDict()
        self.models["encoder"] = DINOv3ConvNeXtEncoder("convnexttiny")
        self.models["depth"] = DPTLikeDecoder(
            self.models["encoder"].num_ch_enc
        )

    def forward(self, tensor):
        features = self.models["encoder"](tensor)
        prediction = self.models["depth"](
            features, tensor.shape[2], tensor.shape[3]
        )
        return prediction, {("disp", 0): prediction}

import torch
import torch.nn as nn
from models.convnext.blocks import (
    _make_scratch,
    FeatureFusionBlock,
    make_pixel_shuffle_upsampler,
)


def _make_fusion_block(features, use_bn, size=None, learned_upsample=False):
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
        size=size,
        learned_upsample=learned_upsample,
    )


class DPTLikeDecoder(nn.Module):
    def __init__(self, in_channels=[256, 512, 1024, 1024], features=256, use_bn=False):
        super().__init__()
        self.scratch = _make_scratch(in_channels, features, groups=1, expand=False)
        self.scratch.refinenet1 = _make_fusion_block(
            features, use_bn, learned_upsample=True
        )
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

        head_features_1 = features
        head_features_2 = 32
        self.scratch.output_conv1 = nn.Conv2d(
            head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1
        )
        self.scratch.output_upsample = make_pixel_shuffle_upsampler(
            head_features_1 // 2
        )
        self.scratch.head_dropout = nn.Dropout2d(0.1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(head_features_2, 1, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
            nn.Identity(),
        )

    def forward(self, out_features, origin_h, origin_w):
        outputs = {}

        # ==================== 阶段 1：DPT 多尺度结构特征融合 ====================
        layer_1, layer_2, layer_3, layer_4 = out_features
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)

        # ==================== 阶段 2：PixelShuffle 上采样到原分辨率 ====================
        out = self.scratch.output_conv1(path_1)
        out = self.scratch.head_dropout(out)
        out = self.scratch.output_upsample(out)
        if out.shape[2:] != (origin_h, origin_w):
            raise ValueError(
                "PixelShuffle output must match the original image size: "
                f"got {out.shape[2:]}, expected {(origin_h, origin_w)}"
            )
        out = self.scratch.output_conv2(out)
        outputs[("disp", 0)] = out
        return outputs

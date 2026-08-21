from transformers import AutoModel
import torch.nn as nn
from models.convnext.decoder import DPTLikeDecoder


ENCODER_CKPT = {
    "convnextbase": ("facebook/dinov3-convnext-base-pretrain-lvd1689m", [128, 256, 512, 1024]),
    "convnextsmall": ("facebook/dinov3-convnext-small-pretrain-lvd1689m", [96, 192, 384, 768]),
    "convnexttiny": ("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", [96, 192, 384, 768]),
}


class DINOv3ConvNeXtEncoder(nn.Module):
    def __init__(self, encoder="convnexttiny"):
        super().__init__()
        if encoder not in ENCODER_CKPT:
            raise ValueError(f"Unknown encoder: {encoder}")
        ckpt, channels = ENCODER_CKPT[encoder]
        print(f"Using dinov3 {encoder} encoder")
        model = AutoModel.from_pretrained(ckpt)
        # transformers>=5 nests stages under model.model
        self.pretrained = model.stages if hasattr(model, "stages") else model.model.stages
        self.num_ch_enc = channels

    def forward(self, x):
        features = []
        out = x
        for stage in self.pretrained:
            out = stage(out)
            features.append(out)
        return features


class DPTLikeConvNeXt_md2(nn.Module):
    def __init__(self, encoder="convnexttiny"):
        super().__init__()
        self.models = nn.ModuleDict()
        self.models["encoder"] = DINOv3ConvNeXtEncoder(encoder=encoder)
        self.models["depth"] = DPTLikeDecoder(
            in_channels=self.models["encoder"].num_ch_enc,
            features=256,
            use_bn=False,
        )

    def forward(self, x):
        features = self.models["encoder"](x)
        outputs = self.models["depth"](features, x.shape[2], x.shape[3])
        return outputs[("disp", 0)], outputs

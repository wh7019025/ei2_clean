from pathlib import Path

from dataset.e_static_paper96 import EStaticPositiveTrainDataset, RepeatToLengthDataset
from experiments.e101_coco_random_motion_probability.data import (
    RandomMotionProbabilityCocoDataset,
)


class E101Real100Dataset(RepeatToLengthDataset):
    """Use only leakage-free positive E-Static samples during training."""

    def __init__(self, filelist_path, size=(256, 256)):
        # ==================== 阶段 1：保留 E101 的 COCO 验证协议 ====================
        if Path(filelist_path).stem != "train":
            synthetic = RandomMotionProbabilityCocoDataset(filelist_path, size=size)
            super().__init__(synthetic, len(synthetic))
            return

        # ==================== 阶段 2：用纯真实样本替换 E105 的 75/25 混合数据 ====================
        real = EStaticPositiveTrainDataset()
        super().__init__(real, 4 * len(real))

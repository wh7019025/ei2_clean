from pathlib import Path

from torch.utils.data import ConcatDataset

from dataset.e_static_paper96 import EStaticPositiveTrainDataset, RepeatToLengthDataset
from experiments.e101_coco_random_motion_probability.data import (
    RandomMotionProbabilityCocoDataset,
)


class E101MixedReal75Dataset(ConcatDataset):
    """Mix 75% leakage-free positive real crops with 25% E101 synthetic crops."""

    def __init__(self, filelist_path, size=(256, 256)):
        # ==================== 阶段 1：验证阶段保持纯 COCO 合成协议 ====================
        synthetic = RandomMotionProbabilityCocoDataset(filelist_path, size=size)
        datasets = [synthetic]

        # ==================== 阶段 2：训练阶段构造严格 real75 / synthetic25 ====================
        if Path(filelist_path).stem == "train":
            real = EStaticPositiveTrainDataset()
            epoch_unit = len(real)
            datasets = [
                RepeatToLengthDataset(synthetic, epoch_unit),
                RepeatToLengthDataset(real, 3 * epoch_unit),
            ]
        super().__init__(datasets)

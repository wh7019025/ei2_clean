from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from synthetic_data_pipeline.utils import (
    build_synthetic_count,
    render_fixed_count_frame,
    sample_bpr_operating_interval,
)
from project_config import COCO_ROOT


TRAIN_LAMBDA_MIN_RANGE = (0.0, 0.0)
TRAIN_LAMBDA_MAX_RANGE = (75.0, 90.0)
VALIDATION_LAMBDA_MIN = 0.0
VALIDATION_LAMBDA_MAX = 80.0
BPR = 100.0
EPSILON = 0.09404604
PHOTON_WINDOWS = 38
TRAIN_INACTIVE_RATE_RANGE = (0.30, 0.50)
VALIDATION_INACTIVE_RATE = 0.40
HOT_PIXEL_RATE = 0.001
MOTION_WINDOWS = 38
MOTION_SIGMA = 0.055
MOTION_EPSILON = 0.1
MOTION_LOG_FLOOR = 0.01
COUNT_SCALE = 32.0
HOT_VALUES_PATH = (
    Path(__file__).resolve().parents[1]
    / "synthetic_data_pipeline/assets/e_static_hot_values_p99_9.npy"
)


class CocoGrayNoiseDataset(Dataset):
    """Build E-Static-style positive count/32 inputs from COCO images."""

    TRAIN_INACTIVE_RANGE = TRAIN_INACTIVE_RATE_RANGE
    VALIDATION_INACTIVE = VALIDATION_INACTIVE_RATE
    TRAIN_LAMBDA_MIN = TRAIN_LAMBDA_MIN_RANGE
    TRAIN_LAMBDA_MAX = TRAIN_LAMBDA_MAX_RANGE
    VALIDATION_LAMBDA_MINIMUM = VALIDATION_LAMBDA_MIN
    VALIDATION_LAMBDA_MAXIMUM = VALIDATION_LAMBDA_MAX
    DECODE_SRGB = True
    LUMINANCE_CURVE = "linear"
    INACTIVE_DARK = None
    INACTIVE_BRIGHT = None

    def __init__(self, filelist_path, size=(256, 256)):
        self.size = size
        self.is_training = Path(filelist_path).stem == "train"
        with open(filelist_path, "r") as file_list:
            self.filelist = file_list.read().splitlines()
        self.to_tensor = transforms.ToTensor()
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.hot_values = np.load(HOT_VALUES_PATH)
        self.rng = None

    def __len__(self):
        return len(self.filelist)

    def __getitem__(self, idx):
        # ==================== 阶段 1：读取并缩放 COCO 图像 ====================
        image_path = Path(self.filelist[idx].strip())
        if not image_path.is_absolute():
            image_path = COCO_ROOT / image_path
        network_width, network_height = self.size
        image_color = cv2.imread(str(image_path))
        if image_color is None:
            raise FileNotFoundError(image_path)
        image_color = cv2.cvtColor(image_color, cv2.COLOR_BGR2RGB)
        image_color = cv2.resize(
            image_color, (network_width, network_height), interpolation=cv2.INTER_AREA
        )
        ground_truth = cv2.cvtColor(image_color, cv2.COLOR_RGB2GRAY)

        # ==================== 阶段 2：生成 E-Static 风格 count ====================
        input_image = self.generate_photon_events(image_color)

        # ==================== 阶段 3：转换网络输入和监督目标 ====================
        input_tensor = self.to_tensor(input_image)
        ground_truth_tensor = self.to_tensor(ground_truth)
        standardized_tensor = transforms.Normalize(
            mean=self.mean, std=self.std
        )(input_tensor)
        return {
            "image_std": standardized_tensor,
            "image": input_tensor,
            "gt": ground_truth_tensor,
            "image_path": str(image_path),
        }

    def _get_rng(self):
        """Create one independent persistent random stream per worker."""
        if self.rng is None:
            worker = torch.utils.data.get_worker_info()
            seed = torch.initial_seed() if worker is None else worker.seed
            self.rng = np.random.default_rng(seed % (2**32))
        return self.rng

    def generate_photon_events(self, rgb_image):
        # ==================== 阶段 1：选择 B_pr 工作区间与零掩码概率 ====================
        rng = self._get_rng()
        if self.is_training:
            lambda_min, lambda_max = sample_bpr_operating_interval(
                rng, self.TRAIN_LAMBDA_MIN, self.TRAIN_LAMBDA_MAX, BPR
            )
            inactive_rate = rng.uniform(*self.TRAIN_INACTIVE_RANGE)
        else:
            lambda_min = self.VALIDATION_LAMBDA_MINIMUM
            lambda_max = self.VALIDATION_LAMBDA_MAXIMUM
            inactive_rate = self.VALIDATION_INACTIVE

        # ==================== 阶段 2：沿原始 B_pr 曲线计算概率并采样 ====================
        counts = build_synthetic_count(
            rgb_image,
            self.hot_values,
            rng,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            bpr=BPR,
            epsilon=EPSILON,
            photon_windows=PHOTON_WINDOWS,
            inactive_rate=inactive_rate,
            hot_pixel_rate=HOT_PIXEL_RATE,
            motion_windows=MOTION_WINDOWS,
            motion_sigma=MOTION_SIGMA,
            motion_epsilon=MOTION_EPSILON,
            motion_log_floor=MOTION_LOG_FLOOR,
            decode_srgb=self.DECODE_SRGB,
            luminance_curve=self.LUMINANCE_CURVE,
            inactive_dark=self.INACTIVE_DARK,
            inactive_bright=self.INACTIVE_BRIGHT,
        )
        # ==================== 阶段 3：固定 count/32 正片渲染 ====================
        count_frame = render_fixed_count_frame(counts, COUNT_SCALE)
        return np.stack([count_frame] * 3, axis=2)


def get_coco_gray_dataloader(
    filelist_path,
    batch_size=8,
    shuffle=True,
    num_workers=4,
    size=(256, 256),
):
    dataset = CocoGrayNoiseDataset(filelist_path=filelist_path, size=size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from project_config import E_STATIC_CACHE_ROOT


CACHE_ROOT = E_STATIC_CACHE_ROOT
COUNT_MEAN_SCALE = 3.0
HOT_PIXEL_MEAN_SCALE = 5.0
PATCH_SIZE = 256
TRAIN_PATCHES_PER_IMAGE = 8
TEST_PATCHES_PER_IMAGE = 5
FIXED_COUNT_SCALE = 32.0


class EStaticCountDataset(Dataset):
    """Load real first-3M E-Static counts and aligned intensity targets."""

    def __init__(self, split):
        self.split = split
        self.is_training = split == "train"
        self.samples = sorted(
            sample_dir
            for sample_dir in (CACHE_ROOT / split).glob("*")
            if (sample_dir / "counts.npy").exists()
            and (sample_dir / "target.npy").exists()
        )
        if not self.samples:
            raise FileNotFoundError(
                f"No E-Static cache under {CACHE_ROOT / split}; run cache_e_static.py"
            )
        self.patches_per_image = (
            TRAIN_PATCHES_PER_IMAGE if self.is_training else TEST_PATCHES_PER_IMAGE
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.rng = None

    def __len__(self):
        return len(self.samples) * self.patches_per_image

    def _get_rng(self):
        if self.rng is None:
            worker = torch.utils.data.get_worker_info()
            seed = torch.initial_seed() if worker is None else worker.seed
            self.rng = np.random.default_rng(seed % (2**32))
        return self.rng

    def _crop_origin(self, index, height, width):
        """Use random train crops and deterministic spatial test crops."""
        maximum_y = height - PATCH_SIZE
        maximum_x = width - PATCH_SIZE
        if self.is_training:
            rng = self._get_rng()
            return rng.integers(0, maximum_y + 1), rng.integers(0, maximum_x + 1)
        quarter_y, three_quarter_y = maximum_y // 4, 3 * maximum_y // 4
        quarter_x, three_quarter_x = maximum_x // 4, 3 * maximum_x // 4
        positions = [
            (quarter_y, quarter_x),
            (quarter_y, three_quarter_x),
            (three_quarter_y, quarter_x),
            (three_quarter_y, three_quarter_x),
            (maximum_y // 2, maximum_x // 2),
        ]
        return positions[index % len(positions)]

    def __getitem__(self, index):
        # ==================== 阶段 1：读取真实 count 与对齐 GT ====================
        sample_dir = self.samples[index // self.patches_per_image]
        counts = np.load(sample_dir / "counts.npy", mmap_mode="r")
        target = np.load(sample_dir / "target.npy", mmap_mode="r")

        # ==================== 阶段 2：裁剪同一空间区域 ====================
        top, left = self._crop_origin(index, *counts.shape)
        count_patch = np.asarray(
            counts[top:top + PATCH_SIZE, left:left + PATCH_SIZE], dtype=np.float32
        )
        target_patch = np.asarray(
            target[top:top + PATCH_SIZE, left:left + PATCH_SIZE], dtype=np.float32
        )

        # ==================== 阶段 3：按当前真实数据协议归一化 count ====================
        count_patch = self._normalize_count_patch(counts, count_patch)
        input_tensor = torch.from_numpy(count_patch).unsqueeze(0).repeat(3, 1, 1)
        target_tensor = torch.from_numpy(target_patch / 255.0).unsqueeze(0)
        standardized_tensor = (input_tensor - self.mean) / self.std
        return {
            "image_std": standardized_tensor,
            "image": input_tensor,
            "gt": target_tensor,
            "image_path": str(sample_dir),
        }

    def _normalize_count_patch(self, counts, count_patch):
        """Apply the original P99-mean normalization used by real-only runs."""
        counts_array = np.asarray(counts)
        p99 = float(np.percentile(counts_array, 99.0))
        kept = counts_array[counts_array <= p99]
        count_mean = float(kept.mean()) if kept.size else 1.0
        count_patch[count_patch > count_mean * HOT_PIXEL_MEAN_SCALE] = 0.0
        count_scale = max(count_mean * COUNT_MEAN_SCALE, 1.0)
        return np.clip(count_patch / count_scale, 0.0, 1.0)


class EStaticFixedCountDataset(EStaticCountDataset):
    """Real E-Static patches with P99 hot-count removal followed by count/32."""

    def _normalize_count_patch(self, counts, count_patch):
        # ==================== 阶段 1：按完整样本 P99 移除异常高 count ====================
        p99 = float(np.percentile(np.asarray(counts), 99.0))
        count_patch[count_patch > p99] = 0.0

        # ==================== 阶段 2：执行固定 count/32 并裁剪显示范围 ====================
        return np.clip(count_patch / FIXED_COUNT_SCALE, 0.0, 1.0)

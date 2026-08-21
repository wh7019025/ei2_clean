import csv
from pathlib import Path

from torch.utils.data import ConcatDataset, Dataset

from dataset.e_static_dataloader import (
    CACHE_ROOT,
    PATCH_SIZE,
    EStaticFixedCountDataset,
)


PAPER96_SAMPLES = {
    "indoor": {30, 36, 37, 43, 44, 45, 83, 90, 91},
    "outdoor_2": {6},
    "outdoor_3": {3, 4, 13, 22},
    "outdoor_4": {2, 3},
}
LABEL_PATH = Path(__file__).resolve().parents[1] / (
    "assets/e_static_positive_degree_labels.csv"
)


def is_paper96_sample(group, sample):
    return group in PAPER96_SAMPLES and int(sample) in PAPER96_SAMPLES[group]


def resolve_cached_sample(group, sample):
    name = f"{group}__{int(sample)}"
    matches = [root / name for root in (CACHE_ROOT / "train", CACHE_ROOT / "test")]
    matches = [path for path in matches if (path / "counts.npy").exists()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one cached sample for {group}/{sample}: {matches}")
    return matches[0]


class EStaticPaper96Dataset(EStaticFixedCountDataset):
    """Six deterministic 256px crops from each of the 16 paper test images."""

    def __init__(self):
        # ==================== 阶段 1：复用固定 count/32 归一化状态 ====================
        super().__init__("test")

        # ==================== 阶段 2：按论文协议固定16张源图与96个 crop ====================
        self.samples = [
            resolve_cached_sample(group, sample)
            for group, sample_ids in PAPER96_SAMPLES.items()
            for sample in sorted(sample_ids)
        ]
        self.patches_per_image = 6

    def _crop_origin(self, index, height, width):
        maximum_y = height - PATCH_SIZE
        maximum_x = width - PATCH_SIZE
        positions = [
            (top, left)
            for top in (0, maximum_y)
            for left in (0, maximum_x // 2, maximum_x)
        ]
        return positions[index % len(positions)]


class EStaticPositiveTrainDataset(EStaticFixedCountDataset):
    """Positive real training samples with every Paper96 source image excluded."""

    def __init__(self):
        # ==================== 阶段 1：读取既有正负方向标签 ====================
        super().__init__("train")
        with LABEL_PATH.open() as csv_file:
            positive_names = {
                f"{row['group']}__{int(row['sample'])}"
                for row in csv.DictReader(csv_file)
                if row["polarity_label"] == "positive"
                and not is_paper96_sample(row["group"], row["sample"])
            }

        # ==================== 阶段 2：同时排除负向样本与 Paper96 测试源图 ====================
        self.samples = [path for path in self.samples if path.name in positive_names]


class RepeatToLengthDataset(Dataset):
    """Repeat a dataset deterministically to an exact target length."""

    def __init__(self, dataset, target_length):
        self.dataset = dataset
        self.target_length = target_length

    def __len__(self):
        return self.target_length

    def __getitem__(self, index):
        return self.dataset[index % len(self.dataset)]


class BalancedCocoPositiveRealDataset(ConcatDataset):
    """Exact 50:50 COCO/positive-real training mixture; COCO-only validation."""

    COCO_DATASET_CLASS = None

    def __init__(self, filelist_path, size=(256, 256)):
        # ==================== 阶段 1：构建当前合成数据分支 ====================
        if self.COCO_DATASET_CLASS is None:
            raise ValueError("COCO_DATASET_CLASS must be configured by the experiment")
        coco_dataset = self.COCO_DATASET_CLASS(filelist_path, size=size)
        datasets = [coco_dataset]

        # ==================== 阶段 2：训练时加入等长、无泄漏的正向真实分支 ====================
        if Path(filelist_path).stem == "train":
            real_dataset = EStaticPositiveTrainDataset()
            datasets.append(RepeatToLengthDataset(real_dataset, len(coco_dataset)))
        super().__init__(datasets)

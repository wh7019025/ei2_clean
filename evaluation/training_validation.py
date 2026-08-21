import csv

import numpy as np
import torch
from pytorch_msssim import ssim
from torch.utils.data import DataLoader

from dataset.e_static_dataloader import EStaticFixedCountDataset
from dataset.e_static_paper96 import EStaticPaper96Dataset
def calculate_batch_metrics(prediction, target):
    difference = prediction - target
    mse = difference.square().flatten(1).mean(1)
    return {
        "psnr": float((-10.0 * torch.log10(mse.clamp_min(1e-12))).mean()),
        "ssim": float(ssim(prediction, target, data_range=1.0, size_average=True)),
        "mae": float(difference.abs().mean()),
        "rmse": float(torch.sqrt(mse).mean()),
    }


class Outdoor4EpochValidator:
    """Evaluate the fixed outdoor_4 split and retain its best checkpoints."""

    DATASET_FACTORY = staticmethod(lambda: EStaticFixedCountDataset("test"))
    OUTPUT_FILENAME = "outdoor4_by_epoch.csv"
    METRIC_PREFIX = "Outdoor4"
    CHECKPOINT_PREFIX = "best_outdoor4"

    def __init__(self, excluded_samples=()):
        dataset = self.DATASET_FACTORY()
        self.loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        self.excluded_samples = set(excluded_samples)
        self.rows = []
        self.best_psnr = float("-inf")
        self.best_ssim = float("-inf")

    def __call__(self, model, device, epoch, run_root, writer):
        # ==================== 阶段 1：在固定 outdoor_4 裁剪上推理 ====================
        metric_rows = []
        with torch.inference_mode():
            for sample in self.loader:
                sample_name = sample["image_path"][0].rsplit("/", 1)[-1]
                if sample_name in self.excluded_samples:
                    continue
                prediction, _ = model(sample["image_std"].to(device, non_blocking=True))
                target = sample["gt"].to(device, non_blocking=True)
                metric_rows.append(calculate_batch_metrics(prediction, target))

        # ==================== 阶段 2：聚合并记录真实域逐 epoch 指标 ====================
        metrics = {
            key: float(np.mean([row[key] for row in metric_rows]))
            for key in ("psnr", "ssim", "mae", "rmse")
        }
        row = {"epoch": epoch, **metrics}
        self.rows.append(row)
        with (run_root / self.OUTPUT_FILENAME).open("w", newline="") as csv_file:
            writer_csv = csv.DictWriter(csv_file, fieldnames=list(row))
            writer_csv.writeheader()
            writer_csv.writerows(self.rows)
        for key, value in metrics.items():
            writer.add_scalar(f"{self.METRIC_PREFIX}/{key.upper()}", value, epoch)
        print(
            f"outdoor4 epoch {epoch}: PSNR={metrics['psnr']:.8f}, "
            f"SSIM={metrics['ssim']:.8f}, MAE={metrics['mae']:.8f}, "
            f"RMSE={metrics['rmse']:.8f}",
            flush=True,
        )

        # ==================== 阶段 3：分别保存 PSNR 与 SSIM 最佳 checkpoint ====================
        if metrics["psnr"] > self.best_psnr:
            self.best_psnr = metrics["psnr"]
            torch.save(
                model.state_dict(),
                run_root / f"{self.CHECKPOINT_PREFIX}_psnr_model.pth",
            )
        if metrics["ssim"] > self.best_ssim:
            self.best_ssim = metrics["ssim"]
            torch.save(
                model.state_dict(),
                run_root / f"{self.CHECKPOINT_PREFIX}_ssim_model.pth",
            )


class Paper96EpochValidator(Outdoor4EpochValidator):
    """Evaluate the fixed, source-disjoint 16-image/96-crop paper protocol."""

    DATASET_FACTORY = staticmethod(EStaticPaper96Dataset)
    OUTPUT_FILENAME = "paper96_by_epoch.csv"
    METRIC_PREFIX = "Paper96"
    CHECKPOINT_PREFIX = "best_paper96"

import math
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from pytorch_msssim import ssim
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from convnext_perceptual_loss import ConvNextPerceptualLoss, ConvNextType
from dataset.coco_dataloader import CocoGrayNoiseDataset
from experiments.e19_lowfreq.model import E19Model
from metrics_val import compute_metrics
from monodepth2_loss import get_smooth_loss
from utils.dist_helper import setup_distributed


EXPERIMENT_NAME = "e51_e19_original_count32_from_scratch_100ep"
TRAIN_LIST = Path("build_dataset/splits/coco/train.txt")
VALIDATION_LIST = Path("build_dataset/splits/coco/test.txt")
EPOCHS = 100
BATCH_SIZE = 32
ENCODER_LR = 1e-5
DECODER_LR = 1e-4
WARMUP_RATIO = 0.05
MINIMUM_LR_RATIO = 0.01
RECONSTRUCTION_LOSS = F.mse_loss
ZERO_COUNT_WEIGHT = 1.0
MODEL_CLASS = E19Model
PIXEL_WEIGHT_MASK_KEY = None
MASKED_PIXEL_WEIGHT = 1.0
EPOCH_END_CALLBACK = None
INITIAL_CHECKPOINT = None
SMOOTH_LOSS_WEIGHT = 0.5
SSIM_LOSS_WEIGHT = 1.0
PERCEPTUAL_LOSS_WEIGHT = 100.0
USE_CONSTANT_LR = False


def cosine_learning_rate_scale(iteration, total_iterations):
    warmup_iterations = max(1, int(total_iterations * WARMUP_RATIO))
    if iteration < warmup_iterations:
        return (iteration + 1) / warmup_iterations
    progress = (
        (iteration - warmup_iterations)
        / max(1, total_iterations - warmup_iterations - 1)
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MINIMUM_LR_RATIO + (1.0 - MINIMUM_LR_RATIO) * cosine


def build_loaders():
    train_dataset = CocoGrayNoiseDataset(TRAIN_LIST, size=(256, 256))
    validation_dataset = CocoGrayNoiseDataset(VALIDATION_LIST, size=(256, 256))
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    validation_sampler = DistributedSampler(validation_dataset, shuffle=False)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
        num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=1, sampler=validation_sampler,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    return train_loader, validation_loader, train_sampler


def save_checkpoint(model, optimizer, epoch, run_root, filename):
    torch.save(model.state_dict(), run_root / filename)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        run_root / "latest_training_state.pth",
    )


def load_initial_checkpoint(model, checkpoint_path):
    """Load either a plain or DDP model state before DDP wrapping."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def main():
    # ==================== 阶段 1：建立原始 E19 模型与 count/32 数据 ====================
    local_rank = int(os.environ["LOCAL_RANK"])
    rank, _ = setup_distributed(port=int(os.environ["MASTER_PORT"]))
    device = torch.device(f"cuda:{local_rank}")
    train_loader, validation_loader, train_sampler = build_loaders()
    model = MODEL_CLASS()
    if INITIAL_CHECKPOINT is not None:
        load_initial_checkpoint(model, INITIAL_CHECKPOINT)
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank,
        broadcast_buffers=False, find_unused_parameters=True,
    )

    # ==================== 阶段 2：恢复 E19 原始损失和优化策略 ====================
    perceptual = ConvNextPerceptualLoss(
        model_type=ConvNextType.BASE,
        device=device,
        feature_layers=[0, 2, 4, 6, 8, 10, 12, 14],
        use_gram=False,
        layer_weight_decay=0.99,
    )
    optimizer = AdamW(
        [
            {
                "params": [p for n, p in model.named_parameters() if "pretrained" in n],
                "lr": ENCODER_LR,
            },
            {
                "params": [p for n, p in model.named_parameters() if "pretrained" not in n],
                "lr": DECODER_LR,
            },
        ],
        weight_decay=0.01,
    )
    total_iterations = EPOCHS * len(train_loader)
    run_root = None
    writer = None
    if rank == 0:
        run_root = Path("runs") / (
            f"{EXPERIMENT_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        run_root.mkdir(parents=True)
        writer = SummaryWriter(run_root)
        print(f"model={MODEL_CLASS.__name__}: pretrained encoder + random decoder")
        print(f"initial_checkpoint={INITIAL_CHECKPOINT}")
        print(f"epochs={EPOCHS}, total_iterations={total_iterations}")

    # ==================== 阶段 3：从头执行 100 epoch 训练 ====================
    best_mae = float("inf")
    for epoch in range(EPOCHS):
        train_sampler.set_epoch(epoch)
        model.train()
        for batch_index, sample in enumerate(train_loader):
            iteration = epoch * len(train_loader) + batch_index
            scale = (
                1.0
                if USE_CONSTANT_LR
                else cosine_learning_rate_scale(iteration, total_iterations)
            )
            optimizer.param_groups[0]["lr"] = ENCODER_LR * scale
            optimizer.param_groups[1]["lr"] = DECODER_LR * scale
            target = sample["gt"].to(device, non_blocking=True)
            prediction, _ = model(sample["image_std"].to(device, non_blocking=True))
            # ==================== 阶段 3.1：按原始 count 零值位置加权重建项 ====================
            reconstruction_error = RECONSTRUCTION_LOSS(
                prediction, target, reduction="none"
            )
            count_image = sample["image"][:, :1].to(device, non_blocking=True)
            zero_count_mask = count_image == 0
            reconstruction_weight = torch.ones_like(reconstruction_error)
            reconstruction_weight[zero_count_mask] = ZERO_COUNT_WEIGHT
            if PIXEL_WEIGHT_MASK_KEY is not None:
                weighted_pixel_mask = sample[PIXEL_WEIGHT_MASK_KEY].to(
                    device, non_blocking=True
                )
                reconstruction_weight[weighted_pixel_mask] = MASKED_PIXEL_WEIGHT
            loss_reconstruction = (
                reconstruction_error * reconstruction_weight
            ).sum() / reconstruction_weight.sum()
            loss_smooth = (
                get_smooth_loss(prediction, target)
                if SMOOTH_LOSS_WEIGHT else prediction.new_zeros(())
            )
            loss_ssim = (
                1.0 - ssim(prediction, target, data_range=1, size_average=True)
                if SSIM_LOSS_WEIGHT else prediction.new_zeros(())
            )
            loss_perceptual = (
                perceptual(
                    prediction.repeat(1, 3, 1, 1), target.repeat(1, 3, 1, 1)
                )
                if PERCEPTUAL_LOSS_WEIGHT else prediction.new_zeros(())
            )
            loss = (
                loss_reconstruction
                + SMOOTH_LOSS_WEIGHT * loss_smooth
                + SSIM_LOSS_WEIGHT * loss_ssim
                + PERCEPTUAL_LOSS_WEIGHT * loss_perceptual
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if rank == 0 and (batch_index + 1) % 10 == 0:
                print(
                    f"epoch {epoch}, batch {batch_index + 1}/{len(train_loader)}, "
                    f"loss={loss.item():.6f}", flush=True,
                )
                step = iteration * BATCH_SIZE
                writer.add_scalar("Train/loss", loss.item(), step)
                writer.add_scalar(
                    "Train/loss_reconstruction", loss_reconstruction.item(), step
                )
                writer.add_scalar("Train/loss_smooth", loss_smooth.item(), step)
                writer.add_scalar("Train/loss_ssim", loss_ssim.item(), step)
                writer.add_scalar("Train/loss_perceptual", loss_perceptual.item(), step)

        # ==================== 阶段 4：固定验证集选优并周期保存 ====================
        model.eval()
        mae = 0.0
        rmse = 0.0
        with torch.inference_mode():
            for sample in validation_loader:
                prediction, _ = model(sample["image_std"].to(device, non_blocking=True))
                metrics = compute_metrics(prediction, sample["gt"].to(device, non_blocking=True))
                mae += metrics["MAE"] / len(validation_loader)
                rmse += metrics["RMSE"] / len(validation_loader)
        if rank == 0:
            print(f"validation epoch {epoch}: MAE={mae:.8f}, RMSE={rmse:.8f}", flush=True)
            writer.add_scalar("Val/MAE", mae, epoch)
            writer.add_scalar("Val/RMSE", rmse, epoch)
            torch.save(model.state_dict(), run_root / "latest_model.pth")
            if mae < best_mae:
                best_mae = mae
                torch.save(model.state_dict(), run_root / "best_model.pth")
            if (epoch + 1) % 10 == 0:
                save_checkpoint(
                    model, optimizer, epoch, run_root, f"epoch_{epoch}_model.pth"
                )
        # ==================== 阶段 5：执行可选的真实域逐 epoch 验证 ====================
        dist.barrier()
        if rank == 0 and EPOCH_END_CALLBACK is not None:
            EPOCH_END_CALLBACK(model, device, epoch, run_root, writer)
        dist.barrier()
    if rank == 0:
        writer.close()
        print(f"output={run_root.resolve()}")


if __name__ == "__main__":
    main()

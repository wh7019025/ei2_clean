from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Type

import torch.nn.functional as F

from evaluation.training_validation import Paper96EpochValidator
from experiments.e19_lowfreq.model import E19Model
from experiments.e19_original_100ep import train as pipeline
from project_config import PROJECT_ROOT


@dataclass(frozen=True)
class TrainingRecipe:
    """Small local configuration for the shared training pipeline."""

    experiment_name: str
    dataset_class: Type
    epochs: int
    encoder_lr: float
    decoder_lr: float
    initial_checkpoint: Optional[Path] = None
    batch_size: int = 32
    constant_lr: bool = True


def run_training(recipe: TrainingRecipe) -> None:
    """Configure the established pipeline and run Paper96 validation each epoch."""
    # ==================== 阶段 1：配置训练数据、模型与初始化 ====================
    if recipe.initial_checkpoint is not None and not recipe.initial_checkpoint.exists():
        raise FileNotFoundError(
            "Initial checkpoint does not exist: "
            f"{recipe.initial_checkpoint.resolve()}"
        )
    pipeline.EXPERIMENT_NAME = recipe.experiment_name
    pipeline.TRAIN_LIST = PROJECT_ROOT / "build_dataset/splits/coco/train.txt"
    pipeline.VALIDATION_LIST = PROJECT_ROOT / "build_dataset/splits/coco/test.txt"
    pipeline.MODEL_CLASS = E19Model
    pipeline.CocoGrayNoiseDataset = recipe.dataset_class
    pipeline.INITIAL_CHECKPOINT = recipe.initial_checkpoint

    # ==================== 阶段 2：统一损失、batch 与学习率协议 ====================
    pipeline.RECONSTRUCTION_LOSS = F.mse_loss
    pipeline.ZERO_COUNT_WEIGHT = 1.0
    pipeline.PIXEL_WEIGHT_MASK_KEY = None
    pipeline.BATCH_SIZE = recipe.batch_size
    pipeline.EPOCHS = recipe.epochs
    pipeline.ENCODER_LR = recipe.encoder_lr
    pipeline.DECODER_LR = recipe.decoder_lr
    pipeline.USE_CONSTANT_LR = recipe.constant_lr

    # ==================== 阶段 3：统一执行无泄漏 Paper96 逐 epoch 验证 ====================
    pipeline.EPOCH_END_CALLBACK = Paper96EpochValidator()
    pipeline.main()

from experiments.e101_coco_random_motion_probability.data import (
    RandomMotionProbabilityCocoDataset,
)
from training_recipes.common import TrainingRecipe, run_training


def main() -> None:
    # ==================== 阶段 1：仅用 COCO 合成数据训练 ====================
    recipe = TrainingRecipe(
        experiment_name="clean_coco_only_constant_lr_100ep",
        dataset_class=RandomMotionProbabilityCocoDataset,
        epochs=100,
        encoder_lr=3e-7,
        decoder_lr=3e-5,
        initial_checkpoint=None,
    )

    # ==================== 阶段 2：每个 epoch 在 E-Static Paper96 上验证 ====================
    run_training(recipe)


if __name__ == "__main__":
    main()

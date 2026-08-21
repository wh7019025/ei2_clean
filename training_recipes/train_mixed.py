from experiments.e105_e101_mixed_real75.data import E101MixedReal75Dataset
from training_recipes.common import TrainingRecipe, run_training
from project_config import COCO_INITIAL_CHECKPOINT


def main() -> None:
    # ==================== 阶段 1：按 COCO 25% + E-Static 75% 混合训练 ====================
    recipe = TrainingRecipe(
        experiment_name="clean_coco25_e_static75_constant_lr_100ep",
        dataset_class=E101MixedReal75Dataset,
        epochs=100,
        encoder_lr=3e-7,
        decoder_lr=3e-5,
        initial_checkpoint=COCO_INITIAL_CHECKPOINT,
    )

    # ==================== 阶段 2：每个 epoch 在 E-Static Paper96 上验证 ====================
    run_training(recipe)


if __name__ == "__main__":
    main()

from experiments.e106_e101_real100.data import E101Real100Dataset
from training_recipes.common import TrainingRecipe, run_training
from project_config import COCO_INITIAL_CHECKPOINT


def main() -> None:
    # ==================== 阶段 1：仅用无泄漏正向 E-Static 数据训练 ====================
    recipe = TrainingRecipe(
        experiment_name="clean_e_static_only_constant_lr_100ep",
        dataset_class=E101Real100Dataset,
        epochs=100,
        encoder_lr=3e-7,
        decoder_lr=3e-5,
        initial_checkpoint=COCO_INITIAL_CHECKPOINT,
    )

    # ==================== 阶段 2：每个 epoch 在 E-Static Paper96 上验证 ====================
    run_training(recipe)


if __name__ == "__main__":
    main()

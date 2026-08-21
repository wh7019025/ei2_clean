# 三条标准训练主线

本目录只保留论文主线需要的三种训练协议。三者使用相同模型、损失和
E-Static Paper96 验证器，区别只在训练数据组成与微调学习率。

## 1. 纯 COCO 合成训练

```bash
torchrun --nproc_per_node=1 --master_port=20801 \
  -m training_recipes.train_coco
```

- 训练：COCO + E101 随机微动合成器
- 初始化：DINOv3/ConvNeXt 编码器预训练，重建解码器随机初始化
- 验证：E-Static Paper96，每个 epoch 记录一次

## 2. 纯 E-Static 训练

```bash
torchrun --nproc_per_node=1 --master_port=20802 \
  -m training_recipes.train_e_static
```

- 训练：仅使用排除 Paper96、排除负向标签后的 E-Static 样本
- 初始化：默认从纯 COCO 的 E101 checkpoint 微调
- 验证：E-Static Paper96

这里的“纯 E-Static”指训练 batch 中没有 COCO，并不表示权重从零开始。

## 3. COCO + E-Static 混合训练

```bash
torchrun --nproc_per_node=1 --master_port=20803 \
  -m training_recipes.train_mixed
```

- 训练：25% COCO + 75% 无泄漏正向 E-Static
- 初始化：默认从纯 COCO 的 E101 checkpoint 微调
- 验证：E-Static Paper96

## 统一输出

每次运行均在 `runs/<experiment>_<timestamp>/` 中产生：

- `paper96_by_epoch.csv`：逐 epoch PSNR、SSIM、MAE、RMSE
- `best_paper96_psnr_model.pth`：E-Static PSNR 最佳权重
- `best_paper96_ssim_model.pth`：E-Static SSIM 最佳权重
- `latest_model.pth`：最后一个 epoch 权重
- TensorBoard 日志

Paper96 的 16 张源图完全从 E-Static 训练样本中排除。当前真实训练协议还会
排除已经标注为负向响应的样本，避免把极性相反的数据混入主实验。

## 在另一台机器上训练

代码仓库不包含 COCO、E-Static 缓存和 `.pth` 权重。COCO 的固定 train/test
划分 TXT 已提交，文件内容是相对于 COCO 根目录的路径。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export E2I_COCO_ROOT=/data/coco
export E2I_ESTATIC_CACHE_ROOT=/data/e_static_first3m_ursee_split
export E2I_COCO_CHECKPOINT=$PWD/checkpoints/e101_best.pth
```

期望的数据布局：

```text
/data/coco/train2017/*.jpg
/data/e_static_first3m_ursee_split/train/<source>/{counts.npy,target.npy}
/data/e_static_first3m_ursee_split/test/<source>/{counts.npy,target.npy}
```

先运行纯 COCO。其 `best_model.pth` 可复制为
`checkpoints/e101_best.pth`，再运行纯 E-Static和混合训练。环境变量只用于机器级
数据路径，不改变实验配置和固定数据划分。

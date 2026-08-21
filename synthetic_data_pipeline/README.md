# Synthetic event-count data pipeline

该目录包含最终版 E-Static 风格合成 count 数据程序。完整流程为：

1. 8-bit sRGB 转线性亮度；
2. 逐图随机选择 Paper `B_pr` 非线性曲线上的 lambda 工作区间；
3. 按解析 ON+OFF 概率进行 Binomial 多窗口采样；
4. 使用 inactive mask 构造真实零膨胀分布；
5. 从 E-Static P99.9 长尾抽样并注入 0.1% 热像素；
6. 使用极弱亚像素抖动生成边缘相关 ON+OFF 事件；
7. 叠加所有 count 分量；
8. 原始数据保存为 count 单位的 `uint16 .npy`，预览固定使用 `clip(count/32)`。

## 运行

在项目根目录执行：

```bash
conda run -n py12 python -m synthetic_data_pipeline.generate_synthetic_count
```

按照项目约定，实验参数集中定义在 `main()` 的阶段 1，不使用大量命令行参数。

## 最终参数

```text
train lambda min  = Uniform(10.0, 14.0)
train lambda max  = Uniform(75.0, 90.0)
validation range  = [12.0, 80.0]
B_pr              = 100.0
epsilon           = 0.09404604
photon windows    = 38
train inactive    = Uniform(0.30, 0.50), sampled once per image
validation inactive = 0.40
hot-pixel rate    = 0.001
motion windows    = 38
motion sigma      = 0.055 pixel
motion threshold  = 0.1 log-intensity
preview scale     = clip(count/32)
```

## 主要输出

```text
outputs/indoor_97/final_counts.npy
outputs/indoor_97/final_count_clip32_positive.png
outputs/indoor_97/photon_counts.npy
outputs/indoor_97/photon_hot_counts.npy
outputs/indoor_97/motion_counts.npy
outputs/indoor_97/inactive_mask.png
outputs/indoor_97/hot_pixel_mask.png
outputs/indoor_97/gt_photon_motion_final.png
outputs/indoor_97/count_diagnostics.png
```

`final_counts.npy` 是用于后续训练或分析的原始 count 数据。PNG 仅用于观察，不应用作原始 count。

亮度先线性映射到本图采样出的 lambda 区间，再直接代入原始 Paper
`B_pr` 概率公式。程序不再反求 lambda 来强制构造线性 count 响应；区间上限严格
小于 `B_pr`，所以全部样本都位于曲线的递增支路，同时保留其逐渐变缓的非线性。

## 输入说明

当前默认样本为 E-Static `indoor/97`，热像素幅值标定来自：

```text
compare_image/outputs/e_static_first_3m_counts.npy
```

切换数据时，只需在主程序阶段 1 修改源图像定位和 calibration count 路径。训练集批量接入时，应保留同一套传感器参数，并根据需要决定 inactive/hot mask 是固定传感器图还是逐样本重新采样。

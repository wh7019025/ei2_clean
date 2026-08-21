from pathlib import Path

import numpy as np

from synthetic_data_pipeline.utils import (
    calculate_paper_event_probability,
    rgb_to_srgb_luminance,
)


RESPONSE_PATH = Path(__file__).resolve().parents[1] / (
    "assets/fixed5_bpr_response_lut.npz"
)


def sample_fixed5_bpr_counts(rgb_image, rng, photon_windows=38, path=RESPONSE_PATH):
    """Sample B_pr counts with 5% explicit inactive and fitted over-dispersion."""
    response = np.load(path)
    lambda_lut = response["lambda_lut"]
    concentration_lut = response["concentration"]
    luminance = rgb_to_srgb_luminance(rgb_image)
    bin_index = np.minimum(
        (luminance * len(lambda_lut)).astype(np.int32), len(lambda_lut) - 1
    )

    # ==================== 阶段 1：通过 B_pr 非线性计算中心事件概率 ====================
    probability = calculate_paper_event_probability(
        lambda_lut[bin_index], float(response["b_pr"]), float(response["epsilon"])
    )
    concentration = concentration_lut[bin_index]

    # ==================== 阶段 2：用过离散曝光产生自然零和高 count 长尾 ====================
    beta_probability = rng.beta(
        probability * concentration,
        (1.0 - probability) * concentration,
    )
    counts = rng.binomial(photon_windows, beta_probability).astype(np.uint16)

    # ==================== 阶段 3：只保留 5% 显式 inactive ====================
    counts[rng.random(counts.shape) < float(response["inactive_rate"])] = 0
    return counts

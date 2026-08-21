import numpy as np

from dataset.coco_dataloader import (
    COUNT_SCALE,
    MOTION_EPSILON,
    MOTION_LOG_FLOOR,
    MOTION_SIGMA,
    MOTION_WINDOWS,
    CocoGrayNoiseDataset,
)
from synthetic_data_pipeline.fixed5_bpr_response import sample_fixed5_bpr_counts
from synthetic_data_pipeline.utils import (
    render_fixed_count_frame,
    rgb_to_linear_luminance,
    simulate_micro_motion_counts,
)


class RandomMotionProbabilityCocoDataset(CocoGrayNoiseDataset):
    def generate_photon_events(self, rgb_image):
        rng = self._get_rng()

        # ==================== 阶段 1：完全复用 E99 的 B_pr photon 分量 ====================
        counts = sample_fixed5_bpr_counts(rgb_image, rng)

        # ==================== 阶段 2：每张图独立采样微动发生概率 ====================
        motion_probability = rng.uniform(0.0, 1.0)
        motion = simulate_micro_motion_counts(
            rgb_to_linear_luminance(rgb_image),
            MOTION_WINDOWS,
            MOTION_SIGMA,
            MOTION_EPSILON,
            MOTION_LOG_FLOOR,
            rng,
            occurrence_probability=motion_probability,
        )
        counts = np.clip(
            counts.astype(np.uint32) + motion.astype(np.uint32),
            0,
            np.iinfo(np.uint16).max,
        ).astype(np.uint16)

        # ==================== 阶段 3：保持 count/32 三通道网络输入 ====================
        frame = render_fixed_count_frame(counts, COUNT_SCALE)
        return np.stack([frame] * 3, axis=2)

import cv2
import numpy as np
from scipy.special import erfc


def srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def rgb_to_linear_luminance(rgb_image):
    linear_rgb = srgb_to_linear(rgb_image.astype(np.float32) / 255.0)
    return (0.2126 * linear_rgb[..., 0] + 0.7152 * linear_rgb[..., 1]
            + 0.0722 * linear_rgb[..., 2])


def rgb_to_srgb_luminance(rgb_image):
    """Compute luminance directly in encoded sRGB space without Gamma decoding."""
    srgb = rgb_image.astype(np.float32) / 255.0
    return (0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1]
            + 0.0722 * srgb[..., 2])


def map_luminance(luminance, curve):
    """Map normalized luminance while preserving the black and white endpoints."""
    if curve == "linear":
        return luminance
    if curve == "smoothstep":
        return luminance * luminance * (3.0 - 2.0 * luminance)
    raise ValueError(f"Unsupported luminance curve: {curve}")


def build_inactive_rate(inactive_rate, luminance, inactive_dark, inactive_bright):
    """Return either a global inactive rate or a brightness-conditioned map."""
    if inactive_dark is None and inactive_bright is None:
        return inactive_rate
    if inactive_dark is None or inactive_bright is None:
        raise ValueError("inactive_dark and inactive_bright must be set together")
    return inactive_dark * (1.0 - luminance) + inactive_bright * luminance


def calculate_paper_event_probability(lambda_map, bpr, epsilon):
    lambda_map = np.asarray(lambda_map, dtype=np.float64)
    exponential = np.exp(epsilon)
    probability = np.zeros_like(lambda_map)
    positive = lambda_map > 0.0
    positive_lambda = lambda_map[positive]
    argument = ((positive_lambda + bpr) * (exponential - 1.0)
                / np.sqrt(2.0 * positive_lambda * (1.0 + exponential**2)))
    probability[positive] = erfc(argument)
    return probability


def calculate_linear_event_probability(lambda_map, bpr):
    """Map photon intensity linearly to event probability within [0, 1]."""
    return np.clip(lambda_map / float(bpr), 0.0, 1.0)


def sample_bpr_operating_interval(rng, lambda_min_range, lambda_max_range, bpr):
    """Sample one image-level interval on the increasing branch 0 <= lambda < B_pr."""
    lambda_min = rng.uniform(*lambda_min_range)
    lambda_max = rng.uniform(*lambda_max_range)
    if not 0.0 <= lambda_min < lambda_max < bpr:
        raise ValueError(
            "B_pr operating interval must satisfy 0 <= lambda_min < lambda_max < B_pr"
        )
    return lambda_min, lambda_max


def sample_photon_counts(event_probability, windows, inactive_rate, rng):
    inactive_mask = rng.random(event_probability.shape) < inactive_rate
    effective_probability = event_probability.copy()
    effective_probability[inactive_mask] = 0.0
    return rng.binomial(windows, effective_probability).astype(np.uint16)


def inject_empirical_hot_pixels(counts, hot_values, hot_pixel_rate, rng):
    hot_pixel_count = int(np.rint(counts.size * hot_pixel_rate))
    hot_indices = rng.choice(counts.size, size=hot_pixel_count, replace=False)
    sampled_values = rng.choice(hot_values, size=hot_pixel_count, replace=True)
    result = counts.copy()
    result.ravel()[hot_indices] = sampled_values.astype(np.uint16)
    return result


def simulate_micro_motion_counts(linear_luminance, windows, motion_sigma,
                                 motion_epsilon, log_floor, rng,
                                 occurrence_probability=1.0):
    log_intensity = np.log(linear_luminance + log_floor)
    image_height, image_width = log_intensity.shape
    previous = log_intensity
    counts = np.zeros(log_intensity.shape, dtype=np.uint16)
    for _ in range(windows):
        if rng.random() >= occurrence_probability:
            continue
        delta_x, delta_y = rng.normal(0.0, motion_sigma, size=2)
        affine = np.float32([[1.0, 0.0, delta_x], [0.0, 1.0, delta_y]])
        current = cv2.warpAffine(
            log_intensity, affine, (image_width, image_height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101,
        )
        change = current - previous
        counts += (change > motion_epsilon).astype(np.uint16)
        counts += (change < -motion_epsilon).astype(np.uint16)
        previous = current
    return counts


def build_synthetic_count(rgb_image, hot_values, rng, lambda_min, lambda_max,
                          bpr, epsilon, photon_windows, inactive_rate,
                          hot_pixel_rate, motion_windows, motion_sigma,
                          motion_epsilon, motion_log_floor, decode_srgb=True,
                          luminance_curve="linear", inactive_dark=None,
                          inactive_bright=None):
    luminance = (
        rgb_to_linear_luminance(rgb_image)
        if decode_srgb
        else rgb_to_srgb_luminance(rgb_image)
    )
    mapped_luminance = map_luminance(luminance, luminance_curve)
    lambda_map = lambda_min + mapped_luminance * (lambda_max - lambda_min)
    probability = calculate_paper_event_probability(lambda_map, bpr, epsilon)
    effective_inactive_rate = build_inactive_rate(
        inactive_rate, luminance, inactive_dark, inactive_bright
    )
    photon = sample_photon_counts(
        probability, photon_windows, effective_inactive_rate, rng
    )
    photon_hot = inject_empirical_hot_pixels(photon, hot_values, hot_pixel_rate, rng)
    motion = simulate_micro_motion_counts(
        luminance, motion_windows, motion_sigma, motion_epsilon,
        motion_log_floor, rng,
    )
    final = photon_hot.astype(np.uint32) + motion.astype(np.uint32)
    return np.clip(final, 0, np.iinfo(np.uint16).max).astype(np.uint16)


def render_fixed_count_frame(counts, count_scale):
    normalized = np.clip(counts.astype(np.float32) / count_scale, 0.0, 1.0)
    return np.rint(normalized * 255.0).astype(np.uint8)

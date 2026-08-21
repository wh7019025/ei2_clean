import torch


def charbonnier_loss(prediction, target, epsilon=1e-3):
    """Robust differentiable L1 loss for normalized image reconstruction."""
    difference = prediction - target
    return torch.sqrt(difference.square() + epsilon**2).mean()


def gradient_matching_loss(prediction, target):
    """Match first-order image gradients instead of encouraging smoothness."""
    prediction_dx = prediction[:, :, :, :-1] - prediction[:, :, :, 1:]
    prediction_dy = prediction[:, :, :-1, :] - prediction[:, :, 1:, :]
    target_dx = target[:, :, :, :-1] - target[:, :, :, 1:]
    target_dy = target[:, :, :-1, :] - target[:, :, 1:, :]
    return (prediction_dx - target_dx).abs().mean() + (
        prediction_dy - target_dy
    ).abs().mean()


def laplacian_loss(prediction, target):
    """Match 4-neighbor Laplacian responses of prediction and target."""
    kernel = prediction.new_tensor(
        [[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]]
    )
    channels = prediction.shape[1]
    if channels > 1:
        kernel = kernel.repeat(channels, 1, 1, 1)
    prediction_laplacian = torch.nn.functional.conv2d(
        prediction, kernel, padding=1, groups=channels
    )
    target_laplacian = torch.nn.functional.conv2d(
        target, kernel, padding=1, groups=channels
    )
    return (prediction_laplacian - target_laplacian).abs().mean()

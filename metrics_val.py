import torch


def compute_metrics(gt_disp, pred_disp, mask=None):
    """
    Compute MAE, 1PE, 2PE, and RMSE between ground truth and predicted disparity maps.

    Args:
        gt_disp (torch.Tensor): Ground truth disparity.
        pred_disp (torch.Tensor): Predicted disparity.
        mask (torch.Tensor, optional): Boolean mask for valid pixels. If None, all pixels are used.

    Returns:
        dict: Dictionary with keys 'MAE', '1PE', '2PE', 'RMSE'.
    """
    if mask is None:
        mask = torch.ones_like(gt_disp, dtype=torch.bool)
    abs_err = torch.abs(gt_disp - pred_disp)[mask]
    mae = abs_err.mean().item()
    pe1 = (abs_err > 1).float().mean().item() * 100
    pe2 = (abs_err > 2).float().mean().item() * 100
    p3 = (abs_err > 3.0).float().mean().item()
    rmse = torch.sqrt(((gt_disp[mask] - pred_disp[mask]) ** 2).mean()).item()

    absrel = abs_err / (gt_disp[mask] + 1e-6)
    absrel = absrel.mean().item()
    return {'MAE': mae, '1PE(%)': pe1, '2PE(%)': pe2, 'RMSE': rmse, 'AbsRel': absrel, '3PE(%)': p3*100}

# Example usage:
# gt = torch.tensor([...], dtype=torch.float32)
# pred = torch.tensor([...], dtype=torch.float32)
# mask = (gt > 0)
# metrics = compute_metrics(gt, pred, mask)
# print(metrics)
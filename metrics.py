import torch
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial import cKDTree

def calc_mae(pred, true):
    return torch.mean(torch.abs(pred - true)).item()

def calc_relL2(pred, true):
    num = torch.norm(pred - true, p=2, dim=1)
    den = torch.norm(true, p=2, dim=1)
    return torch.mean(num / den).item()

def calc_grad_rmse(pred, true, coords, k=12, max_points=2000, seed=0):
    """
    Spatial gradient RMSE on unstructured wafer points.

    A local plane is fitted in the x-y neighborhood of each sampled point:
        T_j - T_i ~= grad_x * (x_j - x_i) + grad_y * (y_j - y_i)
    The metric then reports RMSE between predicted and true gradient vectors.
    """
    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()
    coords_np = coords.detach().cpu().numpy()

    rng = np.random.default_rng(seed)
    sample_errors = []

    for pred_case, true_case, coord_case in zip(pred_np, true_np, coords_np):
        xy = coord_case[:, :2]
        valid = np.isfinite(xy).all(axis=1) & np.isfinite(pred_case) & np.isfinite(true_case)
        xy = xy[valid]
        pred_vals = pred_case[valid]
        true_vals = true_case[valid]

        n_points = len(xy)
        if n_points <= k:
            continue

        if max_points is not None and n_points > max_points:
            sample_idx = rng.choice(n_points, size=max_points, replace=False)
        else:
            sample_idx = np.arange(n_points)

        tree = cKDTree(xy)
        neighbor_count = min(k + 1, n_points)
        _, neighbor_idx = tree.query(xy[sample_idx], k=neighbor_count)

        for center_pos, neighbors in zip(sample_idx, neighbor_idx):
            neighbors = np.atleast_1d(neighbors)
            neighbors = neighbors[neighbors != center_pos]
            if len(neighbors) < 3:
                continue

            dxy = xy[neighbors] - xy[center_pos]
            pred_delta = pred_vals[neighbors] - pred_vals[center_pos]
            true_delta = true_vals[neighbors] - true_vals[center_pos]

            pred_grad, _, _, _ = np.linalg.lstsq(dxy, pred_delta, rcond=None)
            true_grad, _, _, _ = np.linalg.lstsq(dxy, true_delta, rcond=None)
            sample_errors.append(np.sum((pred_grad - true_grad) ** 2))

    if not sample_errors:
        return float("nan")
    return float(np.sqrt(np.mean(sample_errors)))

def calc_risk_mae(pred, true, coords, R=None, risk_ratio=0.8):
    """
    MAE in outer ring region r/R > risk_ratio.
    """
    r = torch.sqrt(coords[:, :, 0]**2 + coords[:, :, 1]**2)
    if R is None:
        R = torch.max(r).item()
    risk_mask = (r > (R * risk_ratio)).float()
    
    diff = torch.abs(pred - true) * risk_mask
    valid_points = risk_mask.sum(dim=1)
    # Avoid division by zero
    valid_points[valid_points == 0] = 1.0 
    
    return torch.mean(diff.sum(dim=1) / valid_points).item()

# --- Uniformity Metrics (Recipe Screening) ---
def calc_E_sigma(pred, true):
    pred_sigma = torch.std(pred, dim=1)
    true_sigma = torch.std(true, dim=1)
    return torch.mean(torch.abs(pred_sigma - true_sigma)).item()

def calc_E_range(pred, true):
    pred_range = torch.max(pred, dim=1)[0] - torch.min(pred, dim=1)[0]
    true_range = torch.max(true, dim=1)[0] - torch.min(true, dim=1)[0]
    return torch.mean(torch.abs(pred_range - true_range)).item()

def calc_E_ec(pred, true, coords, R=None, center_ratio=0.3, edge_ratio=0.8):
    """
    Delta T_ec: Edge-to-Center difference.
    """
    r = torch.sqrt(coords[:, :, 0]**2 + coords[:, :, 1]**2)
    if R is None:
        R = torch.max(r).item()
    
    center_mask = (r < (R * center_ratio)).float()
    edge_mask = (r > (R * edge_ratio)).float()
    
    # Calculate for true
    true_center = (true * center_mask).sum(dim=1) / center_mask.sum(dim=1).clamp(min=1)
    true_edge = (true * edge_mask).sum(dim=1) / edge_mask.sum(dim=1).clamp(min=1)
    true_delta = true_edge - true_center
    
    # Calculate for pred
    pred_center = (pred * center_mask).sum(dim=1) / center_mask.sum(dim=1).clamp(min=1)
    pred_edge = (pred * edge_mask).sum(dim=1) / edge_mask.sum(dim=1).clamp(min=1)
    pred_delta = pred_edge - pred_center
    
    return torch.mean(torch.abs(pred_delta - true_delta)).item()

def calc_spearman(pred_metric_list, true_metric_list):
    """
    Ranking correlation for J_hat vs J
    """
    corr, _ = spearmanr(pred_metric_list, true_metric_list)
    return corr

def calc_top_k_hit(pred_metric_list, true_metric_list, k=5, maximize=False):
    """
    Top-k hit rate
    """
    pred_arr = np.array(pred_metric_list)
    true_arr = np.array(true_metric_list)
    
    if maximize:
        pred_topk = np.argsort(pred_arr)[-k:]
        true_topk = np.argsort(true_arr)[-k:]
    else:
        pred_topk = np.argsort(pred_arr)[:k]
        true_topk = np.argsort(true_arr)[:k]
        
    hits = len(set(pred_topk).intersection(set(true_topk)))
    return hits / k

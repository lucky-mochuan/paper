import torch
import torch.nn.functional as F

def uniformity_loss(pred_T, true_T):
    """
    Uniformity-oriented loss L_uni
    Computes differences in standard deviation (sigma), 
    and Edge-to-Center difference (Delta T_ec).
    """
    # Pseudo-implementation using standard deviation over points (N)
    pred_sigma = torch.std(pred_T, dim=1)
    true_sigma = torch.std(true_T, dim=1)
    L_sigma = F.mse_loss(pred_sigma, true_sigma)
    
    # Range diff
    pred_range = torch.max(pred_T, dim=1)[0] - torch.min(pred_T, dim=1)[0]
    true_range = torch.max(true_T, dim=1)[0] - torch.min(true_T, dim=1)[0]
    L_range = F.mse_loss(pred_range, true_range)
    
    return L_sigma + L_range

def risk_area_loss(pred_T, true_T, r_mask):
    """
    High-risk area loss (r/R > 0.8)
    r_mask: boolean max or weights for the points in high risk area.
    """
    return F.l1_loss(pred_T * r_mask, true_T * r_mask)

def near_wall_heat_flux_loss(pred_qw, true_qw):
    """
    L_qw: Physics-guided auxiliary head loss
    """
    return F.mse_loss(pred_qw, true_qw)

def total_loss(pred_T, true_T, pred_qw, true_qw, r_mask=None, 
               w_uni=0.1, w_qw=0.1, w_risk=0.1):
    
    # 1. Base Field MSE
    L_T = F.mse_loss(pred_T, true_T)
    L_MAE = F.l1_loss(pred_T, true_T)
    
    # 2. Physics-guided (Near-Wall Heat Flux)
    L_phy = near_wall_heat_flux_loss(pred_qw, true_qw)
    
    # 3. Uniformity-oriented
    L_uni = uniformity_loss(pred_T, true_T)
    
    loss = L_T + w_qw * L_phy + w_uni * L_uni
    
    # 4. Risk Area
    if r_mask is not None:
        loss += w_risk * risk_area_loss(pred_T, true_T, r_mask)
        
    return loss, L_MAE

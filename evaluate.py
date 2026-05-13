import torch
from torch.utils.data import DataLoader
from dataset import WaferDataset
from model import NW_UOMFNO
from metrics import *
from visualize import *
import numpy as np
import os
import pickle

def evaluate_and_plot():
    # 1. Setup Data with Scalers
    inputs_path = 'data/inputs_all_merged.csv'
    surface_path = 'data/fine_grid_surface.csv'
    nearwall_path = 'data/fine_grid_nearwall.csv'
    
    with open('scalers.pkl', 'rb') as f:
        scalers = pickle.load(f)
        
    dataset = WaferDataset(inputs_path, surface_path, nearwall_path, grid_type='Fine', is_train=False, scalers=scalers)
    dataloader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    
    # 2. Setup mock model and load Multi-Fidelity weights
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = NW_UOMFNO().to(device)
    if os.path.exists('nw_uomfno_mf.pth'):
        model.load_state_dict(torch.load('nw_uomfno_mf.pth', map_location=device, weights_only=True))
        print("Loaded multi-fidelity model weights from 'nw_uomfno_mf.pth'")
    model.eval()
    
    os.makedirs('results_imgs', exist_ok=True)
    
    with torch.no_grad():
        for batch in dataloader:
            recipe, coords, true_T_norm, true_qw_norm = [b.to(device) for b in batch]
            
            # Predict in normalized space
            pred_T_norm, pred_qw_norm = model(recipe, coords, calib=False)
            
            # -> HERE IS THE KEY FIX: Inverse transform to ACTUAL physical scale for accurate metrics
            T_scaler = dataset.get_scalers()['T']
            coord_scaler = dataset.get_scalers()['coord']
            
            # Transform tensors back to original numpy space
            pred_T_np = T_scaler.inverse_transform(pred_T_norm.cpu().numpy().reshape(-1, 1)).reshape(pred_T_norm.shape)
            true_T_np = T_scaler.inverse_transform(true_T_norm.cpu().numpy().reshape(-1, 1)).reshape(true_T_norm.shape)
            coords_np = coord_scaler.inverse_transform(coords.cpu().numpy().reshape(-1, 3)).reshape(coords.shape)
            
            # Convert back to tensor for our metric functions
            pred_T = torch.tensor(pred_T_np, device=device)
            true_T = torch.tensor(true_T_np, device=device)
            coords_org = torch.tensor(coords_np, device=device)
            
            # Calculate physical metrics
            mae = calc_mae(pred_T, true_T)
            rel_l2 = calc_relL2(pred_T, true_T)
            grad_rmse = calc_grad_rmse(pred_T, true_T, coords_org)
            risk_mae = calc_risk_mae(pred_T, true_T, coords_org)
            
            e_sigma = calc_E_sigma(pred_T, true_T)
            e_ec = calc_E_ec(pred_T, true_T, coords_org)
            e_range = calc_E_range(pred_T, true_T)
            
            print("--- Table 5-1 & 5-2 Quantitative Results ---")
            print(f"MAE: {mae:.4f}")
            print(f"RelL2: {rel_l2:.4f}")
            print(f"Grad-RMSE: {grad_rmse:.4f}")
            print(f"Risk MAE (Outer Ring): {risk_mae:.4f}")
            print(f"E_sigma (Uniformity Std Error): {e_sigma:.4f}")
            print(f"E_ec (Edge-to-Center Error): {e_ec:.4f}")
            print(f"E_range: {e_range:.4f}")
            
            # --- Visualizations for the first recipe in batch ---
            c_np = coords_org[0].cpu().numpy()
            true_T_np = true_T[0].cpu().numpy()
            pred_T_np = pred_T[0].cpu().numpy()
            err_np = np.abs(pred_T_np - true_T_np)
            
            print("\nGenerating Figures...")
            
            # 1. 2D Contour Comparison
            plot_wafer_contour(c_np, true_T_np, "True CFD Temperature", save_path='results_imgs/true_T_contour.png')
            plot_wafer_contour(c_np, pred_T_np, "Predicted Temperature (NW-UOMFNO)", save_path='results_imgs/pred_T_contour.png')
            plot_wafer_contour(c_np, err_np, "Absolute Error Field", save_path='results_imgs/error_contour.png')
            
            # 2. Radial Average
            plot_radial_average(c_np, true_T_np, pred_T_np, save_path='results_imgs/radial_profile.png')
            
            # 3. Simulate Recipe Sorting Metrics (Top-K and Spearman)
            true_uni = torch.std(true_T, dim=1).cpu().numpy()
            pred_uni = torch.std(pred_T, dim=1).cpu().numpy()
            
            if len(true_uni) > 1:
                spearman_corr = calc_spearman(pred_uni, true_uni)
                top_k = calc_top_k_hit(pred_uni, true_uni, k=min(3, len(true_uni)//2), maximize=False)
                
                print("\n--- Recipe Screening Metrics ---")
                print(f"Spearman Correlation (J_hat vs J): {spearman_corr:.4f}")
                print(f"Top-K Hit Rate: {top_k * 100:.2f}%")
                
                labels = [f"Recipe {i}" for i in range(len(true_uni))]
                plot_recipe_comparison(true_uni, pred_uni, labels, save_path='results_imgs/recipe_screening.png')

            print("\nFigures saved in 'results_imgs' folder.")
            break # Just do one batch for evaluation metrics

if __name__ == '__main__':
    evaluate_and_plot()
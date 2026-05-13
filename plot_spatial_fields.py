import pandas as pd
import matplotlib.pyplot as plt
import scipy.interpolate
import numpy as np
import os

os.makedirs('results_imgs/spatial_plots', exist_ok=True)

def plot_contour(x, y, values, title, save_path, cmap='jet'):
    plt.figure(figsize=(8, 6))
    resolution = 200
    xi = np.linspace(x.min(), x.max(), resolution)
    yi = np.linspace(y.min(), y.max(), resolution)
    X, Y = np.meshgrid(xi, yi)
    
    Zi = scipy.interpolate.griddata((x, y), values, (X, Y), method='linear')
    vmin, vmax = np.nanmin(Zi), np.nanmax(Zi)
    
    cp = plt.contourf(X, Y, Zi, levels=np.linspace(vmin, vmax, 50), cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(cp, label='Value')
    
    # Draw wafer edge
    R = max(np.abs(x).max(), np.abs(y).max())
    circle = plt.Circle((0, 0), R, color='black', fill=False, linestyle='--', linewidth=1.5)
    plt.gca().add_patch(circle)
    
    plt.title(title)
    plt.xlabel('X [mm]')
    plt.ylabel('Y [mm]')
    plt.axis('equal')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# 1. Loop through multiple conditions
for condition_idx in range(3):
    df_field = pd.read_csv(f'results_imgs/raw_field_data/wafer_field_condition_{condition_idx}.csv')
    x = df_field['x'].values
    y = df_field['y'].values

    # True vs Pred Temp
    plot_contour(x, y, df_field['true_T'].values, f"Cond {condition_idx}: True Temp (CFD)", f'results_imgs/spatial_plots/true_T_cond_{condition_idx}.png')
    plot_contour(x, y, df_field['pred_T'].values, f"Cond {condition_idx}: Pred Temp (NW-UOMFNO)", f'results_imgs/spatial_plots/pred_T_cond_{condition_idx}.png')

    # Error Temp
    plot_contour(x, y, df_field['error_T'].values, f"Cond {condition_idx}: Absolute Error", f'results_imgs/spatial_plots/error_T_cond_{condition_idx}.png', cmap='Reds')

    # qw
    plot_contour(x, y, df_field['pred_qw'].values, f"Cond {condition_idx}: Pred Heat Flux (q_w)", f'results_imgs/spatial_plots/pred_qw_cond_{condition_idx}.png', cmap='inferno')

    # gradient
    plot_contour(x, y, df_field['grad_mag'].values, f"Cond {condition_idx}: Temp Gradient Mag", f'results_imgs/spatial_plots/gradient_mag_cond_{condition_idx}.png', cmap='viridis')

# 2. Baseline vs Optimized
df_opt = pd.read_csv('results_imgs/raw_field_data/baseline_vs_optimized.csv')
plot_contour(df_opt['x'].values, df_opt['y'].values, df_opt['pred_T_baseline'].values, "Baseline Recipe Temperature", 'results_imgs/spatial_plots/baseline_T.png')
plot_contour(df_opt['x'].values, df_opt['y'].values, df_opt['pred_T_optimized'].values, "Optimized Recipe Temperature", 'results_imgs/spatial_plots/optimized_T.png')

# 3. Scatter
df_scatter = pd.read_csv('results_imgs/raw_field_data/experimental_vs_predicted_scatter.csv')
plt.figure(figsize=(6, 6))
minimal = min(df_scatter['Experimental_T'].min(), df_scatter['Predicted_T'].min()) - 1
maximal = max(df_scatter['Experimental_T'].max(), df_scatter['Predicted_T'].max()) + 1

plt.scatter(df_scatter['Experimental_T'], df_scatter['Predicted_T'], color='blue', alpha=0.7, edgecolors='k')
plt.plot([minimal, maximal], [minimal, maximal], 'r--', linewidth=2, label='Ideal Fit')
plt.xlabel("Experimental Measurement [°C]")
plt.ylabel("Model Prediction [°C]")
plt.title("Experimental vs Predicted Scatter")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig('results_imgs/spatial_plots/exp_vs_pred_scatter.png', dpi=300, bbox_inches='tight')
plt.close()

print("Done plotting all spatial fields!")
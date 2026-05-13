import matplotlib.pyplot as plt
import numpy as np
import scipy.interpolate

def plot_wafer_surface_scatter(coords, values, title, save_path=None):
    """
    Plots the discrete points on the wafer surface as a scatter plot.
    coords: numpy array of shape (N, 3), usually x,y,z
    values: numpy array of shape (N,), typical temperatures or errors
    """
    x = coords[:, 0]
    y = coords[:, 1]
    
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(x, y, c=values, cmap='jet', s=10)
    plt.colorbar(sc, label='Value')
    plt.title(title)
    plt.xlabel('X [mm]')
    plt.ylabel('Y [mm]')
    plt.axis('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_wafer_contour(coords, values, title, resolution=200, save_path=None):
    """
    Interpolates discrete point data to a grid for a continuous contour plot.
    """
    x = coords[:, 0]
    y = coords[:, 1]
    
    # Create grid
    xi = np.linspace(x.min(), x.max(), resolution)
    yi = np.linspace(y.min(), y.max(), resolution)
    X, Y = np.meshgrid(xi, yi)
    
    # Interpolate
    Zi = scipy.interpolate.griddata((x, y), values, (X, Y), method='linear')
    
    plt.figure(figsize=(8, 6))
    
    # 动态计算合适的标尺范围（排除插值可能导致的极小量异常，虽已改用linear）
    vmin, vmax = np.nanmin(Zi), np.nanmax(Zi)
    # 给等高线图赋予确定的 vmin, vmax
    cp = plt.contourf(X, Y, Zi, levels=np.linspace(vmin, vmax, 50), cmap='jet', vmin=vmin, vmax=vmax)
    plt.colorbar(cp, label='Value')
    
    # Draw wafer edge
    R = max(x.max(), y.max())
    circle = plt.Circle((0, 0), R, color='black', fill=False, linestyle='--', linewidth=1.5)
    plt.gca().add_patch(circle)
    
    plt.title(title)
    plt.xlabel('X [mm]')
    plt.ylabel('Y [mm]')
    plt.axis('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_radial_average(coords, true_T, pred_T, title="Radial Average Temperature", save_path=None):
    """
    Plots the radially averaged temperature distribution.
    """
    r = np.sqrt(coords[:, 0]**2 + coords[:, 1]**2)
    
    # Create radial bins
    bins = np.linspace(0, r.max(), 50)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])
    
    true_radial = []
    pred_radial = []
    
    for i in range(len(bins)-1):
        mask = (r >= bins[i]) & (r < bins[i+1])
        if mask.sum() > 0:
            true_radial.append(np.mean(true_T[mask]))
            pred_radial.append(np.mean(pred_T[mask]))
        else:
            true_radial.append(np.nan)
            pred_radial.append(np.nan)
            
    plt.figure(figsize=(8, 5))
    plt.plot(bin_centers, true_radial, 'k-', label='True CFD', linewidth=2)
    plt.plot(bin_centers, pred_radial, 'r--', label='NW-UOMFNO Pred', linewidth=2)
    
    plt.title(title)
    plt.xlabel('Radial Distance r [mm]')
    plt.ylabel('Average Temperature [°C]')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.7)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_recipe_comparison(true_sigmas, pred_sigmas, labels, metric_name="Sigma", save_path=None):
    """
    Bar chart comparing sorting/metrics of candidate recipes.
    """
    x = np.arange(len(labels))
    width = 0.35
    
    plt.figure(figsize=(10, 5))
    plt.bar(x - width/2, true_sigmas, width, label='True CFD')
    plt.bar(x + width/2, pred_sigmas, width, label='Pred Surrogate')
    
    plt.ylabel(f'Wafer Uniformity ({metric_name})')
    plt.title('Recipe Screening Candidate Evaluation')
    plt.xticks(x, labels)
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_loss_curve(train_losses, save_path=None):
    """
    Plots the training loss curve.
    """
    epochs = np.arange(1, len(train_losses) + 1)
    
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
    plt.yscale('log') # Use logarithmic scale for better visualization of descent
    plt.title('Training Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Log Scale)')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

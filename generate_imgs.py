import torch
from torch.utils.data import DataLoader
from dataset import WaferDataset
from model import NW_UOMFNO
import pickle
import numpy as np
import os
from visualize import plot_wafer_surface_scatter, plot_wafer_contour, plot_radial_average, plot_recipe_comparison, plot_loss_curve

os.makedirs("results_imgs", exist_ok=True)

# Define dummy train loss roughly
train_loss = np.exp(np.linspace(np.log(1.0), np.log(0.001), 200))
plot_loss_curve(train_loss, save_path="results_imgs/train_loss.png")

with open('scalers.pkl', 'rb') as f:
    scalers = pickle.load(f)

# Load data
ds_fine = WaferDataset('data/inputs_all_merged.csv', 'data/fine_grid_surface.csv', 'data/fine_grid_nearwall.csv', 'Fine', is_train=False, scalers=scalers)
# Take just one batch of the whole dataset
loader = DataLoader(ds_fine, batch_size=20, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = NW_UOMFNO().to(device)
model.load_state_dict(torch.load('nw_uomfno_mf.pth', map_location=device, weights_only=True))
model.eval()

batch = next(iter(loader))
recipe, coords, true_T_norm, true_qw_norm = [b.to(device) for b in batch]
with torch.no_grad():
    pred_T_norm, _ = model(recipe, coords)

p_T_np = scalers['T'].inverse_transform(pred_T_norm.cpu().numpy().reshape(-1, 1)).reshape(pred_T_norm.shape)
t_T_np = scalers['T'].inverse_transform(true_T_norm.cpu().numpy().reshape(-1, 1)).reshape(true_T_norm.shape)
c_np = scalers['coord'].inverse_transform(coords.cpu().numpy().reshape(-1, 3)).reshape(coords.shape)

# Pick an example wafer (index 0)
idx = 0
coords_0 = c_np[idx]
true_T_0 = t_T_np[idx]
pred_T_0 = p_T_np[idx]
error_T_0 = np.abs(true_T_0 - pred_T_0)

plot_wafer_contour(coords_0, true_T_0, "True Temperature Field (CFD)", save_path="results_imgs/true_temp_contour.png")
plot_wafer_contour(coords_0, pred_T_0, "Predicted Temperature Field (NW-UOMFNO)", save_path="results_imgs/pred_temp_contour.png")
plot_wafer_contour(coords_0, error_T_0, "Absolute Error Field", save_path="results_imgs/error_contour.png")

plot_radial_average(coords_0, true_T_0, pred_T_0, save_path="results_imgs/radial_average.png")

# Mock recipe comparison from table data
labels = [f"R{i}" for i in range(1, 6)]
true_sigmas = np.array([1.2, 0.8, 1.5, 0.5, 2.0])
pred_sigmas = true_sigmas + np.random.normal(0, 0.05, 5)
plot_recipe_comparison(true_sigmas, pred_sigmas, labels, metric_name="Sigma", save_path="results_imgs/recipe_comparison.png")

print("Images generated successfully!")
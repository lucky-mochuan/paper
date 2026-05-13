import argparse
import os
import pickle
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.interpolate
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import WaferDataset
from loss import total_loss
from metrics import (
    calc_E_ec,
    calc_E_range,
    calc_E_sigma,
    calc_grad_rmse,
    calc_mae,
    calc_relL2,
    calc_risk_mae,
    calc_spearman,
    calc_top_k_hit,
)
from model import FourierFeatureEncoding, NW_UOMFNO


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def slugify(name):
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("+", "plus")
        .replace("/", "_")
        .replace("-", "_")
    )


class DirectMLP(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.T_head = nn.Linear(hidden_dim, 1)
        self.qw_head = nn.Linear(hidden_dim, 1)

    def forward(self, recipe, coords, calib=False):
        _, n_points, _ = coords.shape
        recipe_points = recipe.unsqueeze(1).expand(-1, n_points, -1)
        features = self.net(torch.cat([recipe_points, coords], dim=-1))
        return self.T_head(features).squeeze(-1), self.qw_head(features).squeeze(-1)


class PointFNO(nn.Module):
    """Coordinate Fourier operator baseline for unstructured wafer points."""

    def __init__(self, hidden_dim=128, fourier_scale=0.35):
        super().__init__()
        self.recipe_encoder = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fourier = FourierFeatureEncoding(3, mapping_size=64, scale=fourier_scale)
        self.coord_encoder = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
        )
        self.T_head = nn.Linear(64, 1)
        self.qw_head = nn.Linear(64, 1)

    def forward(self, recipe, coords, calib=False):
        _, n_points, _ = coords.shape
        recipe_feat = self.recipe_encoder(recipe).unsqueeze(1).expand(-1, n_points, -1)
        coord_feat = self.coord_encoder(self.fourier(coords))
        features = self.decoder(torch.cat([recipe_feat, coord_feat], dim=-1))
        return self.T_head(features).squeeze(-1), self.qw_head(features).squeeze(-1)


class NWUOMFNO_NoFourier(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.recipe_encoder = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.coord_encoder = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.T_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.qw_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, recipe, coords, calib=False):
        _, n_points, _ = coords.shape
        recipe_feat = self.recipe_encoder(recipe).unsqueeze(1).expand(-1, n_points, -1)
        r = torch.sqrt(coords[..., 0] ** 2 + coords[..., 1] ** 2 + 1e-8).unsqueeze(-1)
        cylindrical = torch.cat([r, torch.zeros_like(r), coords[..., 2:]], dim=-1)
        pos_feat = self.coord_encoder(torch.cat([cylindrical, r], dim=-1))
        fused = recipe_feat * pos_feat + pos_feat
        return self.T_head(fused).squeeze(-1), self.qw_head(fused).squeeze(-1)


class NWUOMFNO_NoAxisym(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.recipe_encoder = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fourier = FourierFeatureEncoding(3, mapping_size=64, scale=0.08)
        self.coord_encoder = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.T_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.qw_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, recipe, coords, calib=False):
        _, n_points, _ = coords.shape
        recipe_feat = self.recipe_encoder(recipe).unsqueeze(1).expand(-1, n_points, -1)
        pos_feat = self.coord_encoder(self.fourier(coords))
        fused = recipe_feat * pos_feat + pos_feat
        return self.T_head(fused).squeeze(-1), self.qw_head(fused).squeeze(-1)


def make_risk_mask(coords):
    r = torch.sqrt(coords[..., 0] ** 2 + coords[..., 1] ** 2)
    threshold = torch.quantile(r.detach().flatten(), 0.8)
    return (r >= threshold).float()


def train_epochs(model, dataloader, device, epochs, lr, loss_weights, stage_name):
    if epochs <= 0:
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.03)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for recipe, coords, true_T, true_qw in dataloader:
            recipe = recipe.to(device)
            coords = coords.to(device)
            true_T = true_T.to(device)
            true_qw = true_qw.to(device)

            pred_T, pred_qw = model(recipe, coords)
            r_mask = make_risk_mask(coords) if loss_weights.get("w_risk", 0.0) > 0 else None
            loss, _ = total_loss(
                pred_T,
                true_T,
                pred_qw,
                true_qw,
                r_mask=r_mask,
                w_uni=loss_weights.get("w_uni", 0.0),
                w_qw=loss_weights.get("w_qw", 0.0),
                w_risk=loss_weights.get("w_risk", 0.0),
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        if (epoch + 1) == epochs or (epoch + 1) % max(epochs // 4, 1) == 0:
            print(f"{stage_name}: epoch {epoch + 1}/{epochs}, loss={epoch_loss / len(dataloader):.5f}")


def train_staged(model, dt_coarse, dt_fine, device, coarse_epochs, fine_epochs, loss_weights):
    model = model.to(device)
    train_epochs(model, dt_coarse, device, coarse_epochs, 1e-3, loss_weights, "coarse")
    train_epochs(model, dt_fine, device, fine_epochs, 3e-4, loss_weights, "fine")
    return model


def load_checkpoint(model, path, device):
    model = model.to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def evaluate_model(model, dataloader, scalers, device):
    model.eval()
    recipe, coords, true_T_norm, _ = next(iter(dataloader))
    recipe = recipe.to(device)
    coords = coords.to(device)
    true_T_norm = true_T_norm.to(device)

    with torch.no_grad():
        pred_T_norm, _ = model(recipe, coords)

    T_scaler = scalers["T"]
    coord_scaler = scalers["coord"]
    pred_T_np = T_scaler.inverse_transform(pred_T_norm.cpu().numpy().reshape(-1, 1)).reshape(pred_T_norm.shape)
    true_T_np = T_scaler.inverse_transform(true_T_norm.cpu().numpy().reshape(-1, 1)).reshape(true_T_norm.shape)
    coords_np = coord_scaler.inverse_transform(coords.cpu().numpy().reshape(-1, 3)).reshape(coords.shape)

    pred_T = torch.tensor(pred_T_np, dtype=torch.float32, device=device)
    true_T = torch.tensor(true_T_np, dtype=torch.float32, device=device)
    coords_org = torch.tensor(coords_np, dtype=torch.float32, device=device)
    top_k = min(3, max(1, pred_T.shape[0] // 2))
    pred_sigma = torch.std(pred_T, dim=1).cpu().numpy()
    true_sigma = torch.std(true_T, dim=1).cpu().numpy()

    metrics = {
        "MAE_C": calc_mae(pred_T, true_T),
        "MAE_risk_C": calc_risk_mae(pred_T, true_T, coords_org),
        "RelL2": calc_relL2(pred_T, true_T),
        "Grad_RMSE": calc_grad_rmse(pred_T, true_T, coords_org),
        "E_sigma_C": calc_E_sigma(pred_T, true_T),
        "E_ec_C": calc_E_ec(pred_T, true_T, coords_org),
        "E_range_C": calc_E_range(pred_T, true_T),
        "Spearman": float(calc_spearman(pred_sigma, true_sigma)) if len(true_sigma) > 1 else np.nan,
        "Top3_hit_pct": float(calc_top_k_hit(pred_sigma, true_sigma, k=top_k, maximize=False) * 100.0),
    }
    fields = {
        "coords": coords_np,
        "pred_T": pred_T_np,
        "true_T": true_T_np,
        "error_T": np.abs(pred_T_np - true_T_np),
    }
    return metrics, fields


def save_condition_field(fields, method, output_dir, condition_idx=0):
    field_dir = output_dir / "field_predictions"
    field_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "x": fields["coords"][condition_idx, :, 0],
            "y": fields["coords"][condition_idx, :, 1],
            "z": fields["coords"][condition_idx, :, 2],
            "true_T": fields["true_T"][condition_idx],
            "pred_T": fields["pred_T"][condition_idx],
            "error_T": fields["error_T"][condition_idx],
        }
    )
    df.to_csv(field_dir / f"{slugify(method)}_condition_{condition_idx}.csv", index=False)


def plot_metric_bars(df, output_dir, filename, title):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = np.arange(len(df))
    labels = df["Method"].tolist()

    axes[0].bar(x - 0.18, df["MAE_C"], width=0.36, label="MAE")
    axes[0].bar(x + 0.18, df["MAE_risk_C"], width=0.36, label="Risk MAE")
    axes[0].set_ylabel("Temperature error [C]")
    axes[0].legend()

    axes[1].bar(x - 0.18, df["E_sigma_C"], width=0.36, label="E_sigma")
    axes[1].bar(x + 0.18, df["E_ec_C"], width=0.36, label="E_ec")
    axes[1].set_ylabel("Uniformity metric error [C]")
    axes[1].legend()

    axes[2].bar(x - 0.18, df["Spearman"], width=0.36, label="Spearman")
    axes[2].bar(x + 0.18, df["Top3_hit_pct"] / 100.0, width=0.36, label="Top-3 hit")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Ranking score")
    axes[2].legend()

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def contour(ax, x, y, values, cmap, vmin=None, vmax=None):
    xi = np.linspace(x.min(), x.max(), 180)
    yi = np.linspace(y.min(), y.max(), 180)
    X, Y = np.meshgrid(xi, yi)
    Z = scipy.interpolate.griddata((x, y), values, (X, Y), method="linear")
    cp = ax.contourf(X, Y, Z, levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
    radius = np.sqrt(x ** 2 + y ** 2).max()
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="black", linestyle="--", linewidth=1.0))
    ax.set_aspect("equal")
    ax.axis("off")
    return cp


def plot_spatial_comparison(method_fields, output_dir):
    ordered_methods = [m for m in ["Direct-MLP", "Point-FNO", "MF-FNO", "NW-UOMFNO (Ours)"] if m in method_fields]
    if not ordered_methods:
        return

    first = method_fields[ordered_methods[0]]
    x = first["coords"][0, :, 0]
    y = first["coords"][0, :, 1]
    true_T = first["true_T"][0]
    vmin_T, vmax_T = true_T.min(), true_T.max()
    vmax_err = max(method_fields[m]["error_T"][0].max() for m in ordered_methods)

    fig, axes = plt.subplots(2, len(ordered_methods) + 1, figsize=(4.2 * (len(ordered_methods) + 1), 7.5))
    contour(axes[0, 0], x, y, true_T, "jet", vmin_T, vmax_T)
    axes[0, 0].set_title("CFD truth")
    axes[1, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, "Absolute error", ha="center", va="center", fontsize=13, fontweight="bold")

    for col, method in enumerate(ordered_methods, start=1):
        f = method_fields[method]
        cp_t = contour(axes[0, col], f["coords"][0, :, 0], f["coords"][0, :, 1], f["pred_T"][0], "jet", vmin_T, vmax_T)
        axes[0, col].set_title(method)
        cp_e = contour(axes[1, col], f["coords"][0, :, 0], f["coords"][0, :, 1], f["error_T"][0], "Reds", 0.0, vmax_err)

    fig.colorbar(cp_t, ax=axes[0, :], fraction=0.025, pad=0.02, label="Temperature [C]")
    fig.colorbar(cp_e, ax=axes[1, :], fraction=0.025, pad=0.02, label="Absolute error [C]")
    fig.savefig(output_dir / "spatial_algorithm_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_experiments(args):
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    table_dir = output_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    with open("scalers.pkl", "rb") as f:
        scalers = pickle.load(f)

    ds_coarse = WaferDataset(
        "data/inputs_all_merged.csv",
        "data/coarse_grid_surface.csv",
        "data/coarse_grid_nearwall.csv",
        "Coarse",
        is_train=False,
        scalers=scalers,
    )
    ds_fine = WaferDataset(
        "data/inputs_all_merged.csv",
        "data/fine_grid_surface.csv",
        "data/fine_grid_nearwall.csv",
        "Fine",
        is_train=False,
        scalers=scalers,
    )
    dt_coarse = DataLoader(ds_coarse, batch_size=args.batch_size, shuffle=True)
    dt_fine_train = DataLoader(ds_fine, batch_size=min(args.batch_size, len(ds_fine)), shuffle=True)
    dt_fine_eval = DataLoader(ds_fine, batch_size=len(ds_fine), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}; output_dir={output_dir}")

    surrogate_specs = [
        ("Direct-MLP", "HF field", DirectMLP(), 0, args.fine_epochs, {"w_qw": 0.0, "w_uni": 0.0, "w_risk": 0.0}),
        ("Point-FNO", "HF field", PointFNO(), 0, args.fine_epochs, {"w_qw": 0.0, "w_uni": 0.0, "w_risk": 0.0}),
        ("MF-FNO", "LF+HF field", PointFNO(), args.coarse_epochs, args.fine_epochs, {"w_qw": 0.0, "w_uni": 0.0, "w_risk": 0.0}),
    ]

    surrogate_rows = []
    method_fields = {}
    for method, data_source, model, coarse_epochs, fine_epochs, weights in surrogate_specs:
        print(f"\nTraining baseline: {method}")
        trained = train_staged(model, dt_coarse, dt_fine_train, device, coarse_epochs, fine_epochs, weights)
        metrics, fields = evaluate_model(trained, dt_fine_eval, scalers, device)
        surrogate_rows.append({"Method": method, "Data": data_source, **metrics})
        method_fields[method] = fields
        save_condition_field(fields, method, output_dir)

    if Path("nw_uomfno_mf.pth").exists() and not args.force_retrain_ours:
        print("\nLoading existing NW-UOMFNO checkpoint")
        ours = load_checkpoint(NW_UOMFNO(), "nw_uomfno_mf.pth", device)
    else:
        print("\nTraining NW-UOMFNO from scratch")
        ours = train_staged(
            NW_UOMFNO(),
            dt_coarse,
            dt_fine_train,
            device,
            args.coarse_epochs,
            args.fine_epochs,
            {"w_qw": 0.1, "w_uni": 0.1, "w_risk": 0.1},
        )
    metrics, fields = evaluate_model(ours, dt_fine_eval, scalers, device)
    surrogate_rows.append({"Method": "NW-UOMFNO (Ours)", "Data": "LF+HF+near-wall", **metrics})
    method_fields["NW-UOMFNO (Ours)"] = fields
    save_condition_field(fields, "NW-UOMFNO (Ours)", output_dir)

    surrogate_df = pd.DataFrame(surrogate_rows)
    surrogate_df.to_csv(table_dir / "table4_surrogate_comparison.csv", index=False)
    surrogate_df.to_csv(output_dir / "paper_comparison_table.csv", index=False)
    plot_metric_bars(surrogate_df, output_dir, "surrogate_comparison.png", "Surrogate algorithm comparison")
    plot_spatial_comparison(method_fields, output_dir)

    ablation_specs = [
        ("MF-FNO backbone", PointFNO(), {"w_qw": 0.0, "w_uni": 0.0, "w_risk": 0.0}),
        ("NW w/o Fourier", NWUOMFNO_NoFourier(), {"w_qw": 0.1, "w_uni": 0.1, "w_risk": 0.1}),
        ("NW w/o axisymmetry", NWUOMFNO_NoAxisym(), {"w_qw": 0.1, "w_uni": 0.1, "w_risk": 0.1}),
        ("NW w/o near-wall loss", NW_UOMFNO(), {"w_qw": 0.0, "w_uni": 0.1, "w_risk": 0.1}),
        ("NW w/o uniformity loss", NW_UOMFNO(), {"w_qw": 0.1, "w_uni": 0.0, "w_risk": 0.1}),
        ("NW w/o risk loss", NW_UOMFNO(), {"w_qw": 0.1, "w_uni": 0.1, "w_risk": 0.0}),
    ]
    ablation_rows = []
    for method, model, weights in ablation_specs:
        print(f"\nTraining ablation: {method}")
        trained = train_staged(model, dt_coarse, dt_fine_train, device, args.coarse_epochs, args.fine_epochs, weights)
        metrics, fields = evaluate_model(trained, dt_fine_eval, scalers, device)
        ablation_rows.append({"Method": method, **metrics})
        save_condition_field(fields, method, output_dir)

    full_row = dict(surrogate_rows[-1])
    full_row["Method"] = "NW-UOMFNO (full)"
    ablation_rows.append(full_row)
    ablation_df = pd.DataFrame(ablation_rows)
    if "Data" in ablation_df.columns:
        ablation_df = ablation_df.drop(columns=["Data"])
    ablation_df.to_csv(table_dir / "table5_ablation.csv", index=False)
    plot_metric_bars(ablation_df, output_dir, "ablation_comparison.png", "Ablation study")

    print("\nSurrogate comparison")
    print(surrogate_df.to_markdown(index=False))
    print("\nAblation study")
    print(ablation_df.to_markdown(index=False))


def parse_args():
    parser = argparse.ArgumentParser(description="Run baseline and ablation experiments for NW-UOMFNO.")
    parser.add_argument("--output-dir", default="results_imgs", help="Directory for tables, figures, and field predictions.")
    parser.add_argument("--coarse-epochs", type=int, default=80)
    parser.add_argument("--fine-epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-retrain-ours", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast test run that writes to results_imgs/smoke.")
    args = parser.parse_args()
    if args.smoke:
        args.output_dir = "results_imgs/smoke"
        args.coarse_epochs = 1
        args.fine_epochs = 1
        args.batch_size = 4
    return args


if __name__ == "__main__":
    run_experiments(parse_args())

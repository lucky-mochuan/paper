import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.interpolate
from math import pi


def resolve_source_dir(source_dir):
    source = Path(source_dir)
    if (source / "field_predictions").exists():
        return source
    smoke = Path("results_imgs/smoke")
    if (smoke / "field_predictions").exists():
        print("No formal field_predictions found; using results_imgs/smoke for plotting sanity check.")
        return smoke
    raise FileNotFoundError(
        "No field_predictions directory found. Run `python run_experiments.py` first "
        "or pass --source-dir to a completed experiment directory."
    )


def method_slug(name):
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("+", "plus")
        .replace("/", "_")
        .replace("-", "_")
    )


def load_field(source_dir, method):
    path = source_dir / "field_predictions" / f"{method_slug(method)}_condition_0.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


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


def plot_real_spatial(source_dir, output_dir):
    methods = ["Direct-MLP", "Point-FNO", "MF-FNO", "NW-UOMFNO (Ours)"]
    fields = {m: load_field(source_dir, m) for m in methods}
    fields = {m: df for m, df in fields.items() if df is not None}
    if not fields:
        return

    first = next(iter(fields.values()))
    x = first["x"].to_numpy()
    y = first["y"].to_numpy()
    true_T = first["true_T"].to_numpy()
    vmin_T, vmax_T = true_T.min(), true_T.max()
    vmax_err = max(df["error_T"].max() for df in fields.values())

    fig, axes = plt.subplots(2, len(fields) + 1, figsize=(4.2 * (len(fields) + 1), 7.5))
    contour(axes[0, 0], x, y, true_T, "jet", vmin_T, vmax_T)
    axes[0, 0].set_title("CFD truth")
    axes[1, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, "Absolute error", ha="center", va="center", fontsize=13, fontweight="bold")

    cp_t = cp_e = None
    for col, (method, df) in enumerate(fields.items(), start=1):
        x_m = df["x"].to_numpy()
        y_m = df["y"].to_numpy()
        cp_t = contour(axes[0, col], x_m, y_m, df["pred_T"].to_numpy(), "jet", vmin_T, vmax_T)
        axes[0, col].set_title(method)
        cp_e = contour(axes[1, col], x_m, y_m, df["error_T"].to_numpy(), "Reds", 0.0, vmax_err)

    fig.colorbar(cp_t, ax=axes[0, :], fraction=0.025, pad=0.02, label="Temperature [C]")
    fig.colorbar(cp_e, ax=axes[1, :], fraction=0.025, pad=0.02, label="Absolute error [C]")
    fig.savefig(output_dir / "Fig_Multi_Algo_Spatial.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_bars(source_dir, output_dir):
    table = source_dir / "tables" / "table4_surrogate_comparison.csv"
    if not table.exists():
        return
    df = pd.read_csv(table)
    x = np.arange(len(df))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(10, 5.8))
    ax1.bar(x - width / 2, df["MAE_C"], width, color="#1f77b4", label="MAE")
    ax1.bar(x + width / 2, df["MAE_risk_C"], width, color="#ff7f0e", label="Risk MAE")
    ax1.set_ylabel("Temperature error [C]")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["Method"], rotation=20, ha="right")
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    ax1.legend()
    ax1.set_title("Measured surrogate errors from trained baselines", fontweight="bold")
    fig.savefig(output_dir / "Fig_Multi_Algo_ErrorBars.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_radar(source_dir, output_dir):
    table = source_dir / "tables" / "table4_surrogate_comparison.csv"
    if not table.exists():
        return
    df = pd.read_csv(table).copy()
    categories = ["Accuracy", "Risk fidelity", "Uniformity", "Edge-center", "Ranking"]
    raw = pd.DataFrame(
        {
            "Method": df["Method"],
            "Accuracy": 1.0 / df["MAE_C"].clip(lower=1e-9),
            "Risk fidelity": 1.0 / df["MAE_risk_C"].clip(lower=1e-9),
            "Uniformity": 1.0 / df["E_sigma_C"].clip(lower=1e-9),
            "Edge-center": 1.0 / df["E_ec_C"].clip(lower=1e-9),
            "Ranking": df["Spearman"].clip(lower=0.0),
        }
    )
    for col in categories:
        max_v = raw[col].max()
        raw[col] = raw[col] / max_v if max_v > 0 else 0.0

    angles = [n / float(len(categories)) * 2 * pi for n in range(len(categories))]
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    for _, row in raw.iterrows():
        values = [row[c] for c in categories] + [row[categories[0]]]
        ax.plot(angles, values, linewidth=2, label=row["Method"])
        ax.fill(angles, values, alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_yticklabels([])
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12))
    ax.set_title("Normalized model capability radar", fontweight="bold", y=1.08)
    fig.savefig(output_dir / "Fig_Radar_Scores.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pareto(source_dir, output_dir):
    table = Path("results_imgs/tables/table10_optimization.csv")
    fallback_table = source_dir / "tables" / "table4_surrogate_comparison.csv"
    if fallback_table.exists():
        table = fallback_table
    elif not table.exists():
        return
    df = pd.read_csv(table)

    if "MAE_C" in df.columns and "E_sigma_C" in df.columns:
        fig, ax = plt.subplots(figsize=(7.2, 5.5))
        ax.scatter(df["MAE_C"], df["E_sigma_C"], s=95, color="#1f77b4")
        for _, row in df.iterrows():
            ax.annotate(row["Method"], (row["MAE_C"], row["E_sigma_C"]), xytext=(6, 4), textcoords="offset points")
        ax.set_xlabel("MAE [C]")
        ax.set_ylabel("Uniformity error E_sigma [C]")
        ax.set_title("Accuracy-uniformity Pareto view from trained surrogates", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        fig.savefig(output_dir / "Fig_Pareto_Evolution.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    x = np.arange(len(df))
    sigma_col = "Mean Valid Sigma [掳C]" if "Mean Valid Sigma [掳C]" in df.columns else None
    if sigma_col is None:
        sigma_candidates = [c for c in df.columns if "Sigma" in c or "sigma" in c]
        sigma_col = sigma_candidates[0] if sigma_candidates else None
    if sigma_col is None:
        return

    def parse_mean(value):
        text = str(value).replace("±", " ").replace("卤", " ")
        try:
            return float(text.split()[0])
        except ValueError:
            return np.nan

    sigma = df[sigma_col].apply(parse_mean).to_numpy()
    hv_col = "Feasible Hypervolume" if "Feasible Hypervolume" in df.columns else "Hypervolume"
    if hv_col not in df.columns:
        hv_candidates = [c for c in df.columns if "Hypervolume" in c]
        hv_col = hv_candidates[0] if hv_candidates else None
    if hv_col is None:
        return
    hv = pd.to_numeric(df[hv_col], errors="coerce").to_numpy()

    fig, ax1 = plt.subplots(figsize=(8, 5.5))
    ax1.plot(x, sigma, marker="o", linewidth=2.5, color="#d62728", label="Validated sigma")
    ax1.set_ylabel("Mean validated sigma [C]", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df.iloc[:, 0], rotation=25, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, hv, marker="s", linewidth=2.5, color="#2ca02c", label=hv_col)
    ax2.set_ylabel(hv_col, color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.set_title("Optimization performance from table10", fontweight="bold")
    fig.savefig(output_dir / "Fig_Pareto_Evolution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate high-level figures from real experiment outputs.")
    parser.add_argument("--source-dir", default="results_imgs")
    parser.add_argument("--output-dir", default="results_imgs/high_level_figures")
    args = parser.parse_args()

    source_dir = resolve_source_dir(args.source_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_real_spatial(source_dir, output_dir)
    plot_error_bars(source_dir, output_dir)
    plot_radar(source_dir, output_dir)
    plot_pareto(source_dir, output_dir)
    print(f"High-level figures generated from {source_dir} into {output_dir}.")


if __name__ == "__main__":
    main()

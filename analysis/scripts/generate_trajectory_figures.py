#!/usr/bin/env python3
"""Generate trajectory and position-error figures from aligned metrics CSVs.

Accompanies Satav et al., "Koopman-Enhanced Kalman Filter for Real-Time
Differential-Drive Robot Localization," submitted manuscript, 2026.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


TRAJ_ORDER = ["circle", "lemniscate", "square"]
TRAJ_LABELS = {"circle": "Circle", "lemniscate": "Lemniscate", "square": "Square"}
PANEL_LABELS = ["(a)", "(b)", "(c)"]

COLORS = {
    "reference": "black",
    "mocap": "#1f77b4",
    "ekf": "#d62728",
    "koopman": "#2ca02c",
}

LINE_STYLES = {
    "reference": ":",
    "mocap": "--",
    "ekf": "-",
    "koopman": "-.",
}

METHOD_COLUMNS = {
    "ekf": ("x_ekf", "y_ekf"),
    "koopman": ("x_koopman", "y_koopman"),
}

AVERAGE_COLUMNS = [
    "x_est",
    "y_est",
    "x_mocap_aln",
    "y_mocap_aln",
    "x_ref",
    "y_ref",
    "err_pos",
]


def parse_metric_name(path):
    parts = path.stem.split("_")
    if len(parts) < 5 or parts[0] != "metrics":
        raise ValueError(f"Unexpected metric filename: {path.name}")
    return parts[1], parts[2]


def load_metric_file(path, method):
    df = pd.read_csv(path)
    if "gap_masked" in df.columns:
        df = df[df["gap_masked"] == 0].copy()
    if df.empty:
        raise ValueError(f"No unmasked samples in {path}")

    x_col, y_col = METHOD_COLUMNS[method]
    required = ["t_rel", x_col, y_col, "x_mocap_aln", "y_mocap_aln", "x_ref", "y_ref", "err_pos"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")

    out = pd.DataFrame({
        "t_rel": df["t_rel"].astype(float),
        "x_est": df[x_col].astype(float),
        "y_est": df[y_col].astype(float),
        "x_mocap_aln": df["x_mocap_aln"].astype(float),
        "y_mocap_aln": df["y_mocap_aln"].astype(float),
        "x_ref": df["x_ref"].astype(float),
        "y_ref": df["y_ref"].astype(float),
        "err_pos": df["err_pos"].astype(float),
    }).dropna()
    out = out.sort_values("t_rel")
    return out.drop_duplicates(subset=["t_rel"], keep="first")


def collect_runs(data_dir):
    runs = {method: {traj: [] for traj in TRAJ_ORDER} for method in METHOD_COLUMNS}
    for path in sorted(data_dir.glob("metrics_*_*.csv")):
        method, trajectory = parse_metric_name(path)
        if method not in runs or trajectory not in runs[method]:
            continue
        runs[method][trajectory].append(load_metric_file(path, method))

    for method in METHOD_COLUMNS:
        for trajectory in TRAJ_ORDER:
            if len(runs[method][trajectory]) == 0:
                raise ValueError(f"No metrics CSVs found for {method}/{trajectory}")
    return runs


def common_time_grid(run_list):
    start = max(float(run["t_rel"].iloc[0]) for run in run_list)
    stop = min(float(run["t_rel"].iloc[-1]) for run in run_list)
    if stop <= start:
        raise ValueError("Runs do not share an overlapping time window")

    spacings = []
    for run in run_list:
        diffs = np.diff(run["t_rel"].to_numpy())
        diffs = diffs[diffs > 0]
        if len(diffs):
            spacings.append(float(np.median(diffs)))
    dt = float(np.median(spacings)) if spacings else 0.05
    dt = max(dt, 1.0e-3)
    return np.arange(start, stop + 0.5 * dt, dt)


def average_runs(run_list):
    t = common_time_grid(run_list)
    averaged = {"t_rel": t}

    for col in AVERAGE_COLUMNS:
        stacked = []
        for run in run_list:
            stacked.append(np.interp(t, run["t_rel"].to_numpy(), run[col].to_numpy()))
        arr = np.vstack(stacked)
        averaged[f"{col}_mean"] = np.nanmean(arr, axis=0)
        averaged[f"{col}_std"] = np.nanstd(arr, axis=0, ddof=1) if len(stacked) > 1 else np.zeros_like(t)

    return pd.DataFrame(averaged)


def write_average_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Saved {path}")


def build_averages(data_dir, out_dir):
    runs = collect_runs(data_dir)
    averages = {method: {} for method in METHOD_COLUMNS}
    rmse_summary = {method: {} for method in METHOD_COLUMNS}
    for method in METHOD_COLUMNS:
        for trajectory in TRAJ_ORDER:
            per_run_rmse = [
                float(np.sqrt(np.nanmean(np.square(run["err_pos"].to_numpy()))))
                for run in runs[method][trajectory]
            ]
            rmse_summary[method][trajectory] = float(np.mean(per_run_rmse))
            avg = average_runs(runs[method][trajectory])
            averages[method][trajectory] = avg
            write_average_csv(out_dir / f"average_{method}_{trajectory}.csv", avg)
    return averages, rmse_summary


def style_axes(ax, index):
    ax.set_title(f"{PANEL_LABELS[index]} {TRAJ_LABELS[TRAJ_ORDER[index]]}")
    ax.set_xlabel("x (m)")
    if index == 0:
        ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)


def legend_above(fig, handles, ncol):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=True)
    fig.subplots_adjust(top=0.84)


def save_figure(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


def plot_xy_set(averages, method, out_dir, stem, method_label):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5))
    for i, trajectory in enumerate(TRAJ_ORDER):
        ax = axes[i]
        df = averages[method][trajectory]
        ax.plot(df["x_ref_mean"], df["y_ref_mean"],
                color=COLORS["reference"], linestyle=LINE_STYLES["reference"], linewidth=1.6, zorder=1)
        ax.plot(df["x_mocap_aln_mean"], df["y_mocap_aln_mean"],
                color=COLORS["mocap"], linestyle=LINE_STYLES["mocap"], linewidth=1.4, zorder=2)
        ax.plot(df["x_est_mean"], df["y_est_mean"],
                color=COLORS[method], linestyle=LINE_STYLES[method], linewidth=1.5, zorder=3)
        style_axes(ax, i)

    handles = [
        Line2D([0], [0], color=COLORS["reference"], linestyle=LINE_STYLES["reference"], linewidth=1.8,
               label="Reference trajectory"),
        Line2D([0], [0], color=COLORS["mocap"], linestyle=LINE_STYLES["mocap"], linewidth=1.8,
               label="MOCAP ground truth"),
        Line2D([0], [0], color=COLORS[method], linestyle=LINE_STYLES[method], linewidth=1.8,
               label=method_label),
    ]
    fig.tight_layout()
    legend_above(fig, handles, ncol=3)
    save_figure(fig, out_dir, stem)


def plot_ekf_vs_koopman(averages, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5))
    for i, trajectory in enumerate(TRAJ_ORDER):
        ax = axes[i]
        ekf = averages["ekf"][trajectory]
        koopman = averages["koopman"][trajectory]
        ax.plot(ekf["x_ref_mean"], ekf["y_ref_mean"],
                color=COLORS["reference"], linestyle=LINE_STYLES["reference"], linewidth=1.6, zorder=1)
        ax.plot(ekf["x_est_mean"], ekf["y_est_mean"],
                color=COLORS["ekf"], linestyle=LINE_STYLES["ekf"], linewidth=1.5, zorder=2)
        ax.plot(koopman["x_est_mean"], koopman["y_est_mean"],
                color=COLORS["koopman"], linestyle=LINE_STYLES["koopman"], linewidth=1.5, zorder=3)
        style_axes(ax, i)

    handles = [
        Line2D([0], [0], color=COLORS["reference"], linestyle=LINE_STYLES["reference"], linewidth=1.8,
               label="Reference trajectory"),
        Line2D([0], [0], color=COLORS["ekf"], linestyle=LINE_STYLES["ekf"], linewidth=1.8,
               label="EKF"),
        Line2D([0], [0], color=COLORS["koopman"], linestyle=LINE_STYLES["koopman"], linewidth=1.8,
               label="Koopman-KF"),
    ]
    fig.tight_layout()
    legend_above(fig, handles, ncol=3)
    save_figure(fig, out_dir, "figure3c_ekf_vs_koopman_average_runs")


def plot_position_error(averages, rmse_summary, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    for i, trajectory in enumerate(TRAJ_ORDER):
        ax = axes[i]
        ekf = averages["ekf"][trajectory]
        koopman = averages["koopman"][trajectory]

        for method, df in [("ekf", ekf), ("koopman", koopman)]:
            t = df["t_rel"].to_numpy()
            mean = df["err_pos_mean"].to_numpy()
            std = df["err_pos_std"].to_numpy()
            lower = np.maximum(0.0, mean - std)
            upper = mean + std
            ax.fill_between(t, lower, upper, color=COLORS[method], alpha=0.12, linewidth=0.0)
            ax.plot(t, mean, color=COLORS[method], linestyle=LINE_STYLES[method], linewidth=1.5)

        rmse_ekf = rmse_summary["ekf"][trajectory]
        rmse_koopman = rmse_summary["koopman"][trajectory]
        ax.axhline(rmse_ekf, color=COLORS["ekf"], linestyle="--", linewidth=1.0, alpha=0.8)
        ax.axhline(rmse_koopman, color=COLORS["koopman"], linestyle=":", linewidth=1.2, alpha=0.9)

        ax.set_title(
            f"{PANEL_LABELS[i]} {TRAJ_LABELS[trajectory]}\n"
            f"EKF {rmse_ekf * 100:.1f} cm  |  Koopman {rmse_koopman * 100:.1f} cm",
            fontsize=9,
        )
        ax.set_xlabel("Time (s)")
        if i == 0:
            ax.set_ylabel("Position error (m)")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.25)

    handles = [
        Line2D([0], [0], color=COLORS["ekf"], linestyle=LINE_STYLES["ekf"], linewidth=1.8,
               label="EKF mean error"),
        Line2D([0], [0], color=COLORS["koopman"], linestyle=LINE_STYLES["koopman"], linewidth=1.8,
               label="Koopman-KF mean error"),
        Line2D([0], [0], color=COLORS["ekf"], linestyle="--", linewidth=1.2,
               label="EKF RMSE level"),
        Line2D([0], [0], color=COLORS["koopman"], linestyle=":", linewidth=1.4,
               label="Koopman-KF RMSE level"),
    ]
    fig.tight_layout()
    legend_above(fig, handles, ncol=4)
    fig.subplots_adjust(top=0.80)
    save_figure(fig, out_dir, "figure4_ekf_vs_koopman_average_position_error")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory containing aligned metrics_*.csv files")
    parser.add_argument("--out", required=True, help="Output directory for figures and average CSVs")
    args = parser.parse_args()

    data_dir = Path(args.dir)
    out_dir = Path(args.out)
    if not data_dir.is_dir():
        raise SystemExit(f"Missing data directory: {data_dir}")

    averages, rmse_summary = build_averages(data_dir, out_dir)
    plot_xy_set(averages, "ekf", out_dir, "figure3a_ekf_average_vs_mocap", "EKF estimate")
    plot_xy_set(averages, "koopman", out_dir, "figure3b_koopman_average_vs_mocap", "Koopman-KF estimate")
    plot_ekf_vs_koopman(averages, out_dir)
    plot_position_error(averages, rmse_summary, out_dir)


if __name__ == "__main__":
    main()

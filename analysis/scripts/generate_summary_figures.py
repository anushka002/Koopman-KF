#!/usr/bin/env python3
"""Generate summary figures from aggregated EKF and Koopman-KF metrics.

Accompanies Satav et al., "Koopman-Enhanced Kalman Filter for Real-Time
Differential-Drive Robot Localization," submitted manuscript, 2026.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TRAJ_ORDER = ["circle", "lemniscate", "square"]
TRAJ_LABELS = ["Circle", "Lemniscate", "Square"]
COLORS = {"ekf": "#d62728", "koopman": "#2ca02c"}
HATCHES = {"ekf": "///", "koopman": "xxx"}
LABELS = {"ekf": "EKF", "koopman": "Koopman-KF"}


def values(summary, metric):
    out = {}
    for method in ["ekf", "koopman"]:
        out[method] = []
        for trajectory in TRAJ_ORDER:
            row = summary[
                (summary["method_key"] == method)
                & (summary["trajectory"] == trajectory)
            ]
            if row.empty:
                raise SystemExit(f"Missing {method}/{trajectory} in summary")
            out[method].append(float(row.iloc[0][metric]))
    return out


def std_metric_name(metric):
    if metric.endswith("_mean"):
        return f"{metric[:-5]}_std"
    return None


def bar_chart(summary, metric, ylabel, title, stem, out_dir, ideal=None, log=False):
    vals = values(summary, metric)
    std_name = std_metric_name(metric)
    errs = values(summary, std_name) if std_name and std_name in summary.columns else None
    x = np.arange(len(TRAJ_ORDER))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    error_kw = {"elinewidth": 0.8, "capthick": 0.8}
    bars_ekf = ax.bar(
        x - width / 2,
        vals["ekf"],
        width,
        yerr=errs["ekf"] if errs else None,
        capsize=3 if errs else 0,
        label=LABELS["ekf"],
        color=COLORS["ekf"],
        edgecolor="black",
        linewidth=0.6,
        hatch=HATCHES["ekf"],
        error_kw=error_kw,
    )
    bars_koopman = ax.bar(
        x + width / 2,
        vals["koopman"],
        width,
        yerr=errs["koopman"] if errs else None,
        capsize=3 if errs else 0,
        label=LABELS["koopman"],
        color=COLORS["koopman"],
        edgecolor="black",
        linewidth=0.6,
        hatch=HATCHES["koopman"],
        error_kw=error_kw,
    )
    if ideal is not None:
        ax.axhline(ideal, color="black", linestyle="--", linewidth=1.1, label=f"Ideal = {ideal:g}")
    if log:
        ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(TRAJ_LABELS)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(True, axis="y", which="both", alpha=0.25)

    bar_errors = []
    if errs:
        bar_errors = list(errs["ekf"]) + list(errs["koopman"])
    else:
        bar_errors = [0.0] * (len(bars_ekf) + len(bars_koopman))

    for bar, err in zip(list(bars_ekf) + list(bars_koopman), bar_errors):
        height = bar.get_height()
        y_top = height + float(err)
        y = y_top * 1.12 if log else y_top * 1.02
        text = f"{height:.2f}" if height >= 1 else f"{height:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2, y, text, ha="center", va="bottom", fontsize=8)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=True)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True, help="summary_metrics_aggregate.csv")
    parser.add_argument("--out", required=True, help="Output directory for figures")
    args = parser.parse_args()

    summary = pd.read_csv(args.summary)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bar_chart(
        summary,
        "pos_rmse_m_mean",
        "Position RMSE (m)",
        "Position RMSE per trajectory",
        "figure4_position_rmse",
        out_dir,
    )
    bar_chart(
        summary,
        "nees_mean_mean",
        "Mean NEES (log scale)",
        "NEES per trajectory",
        "figure5_nees",
        out_dir,
        ideal=3.0,
        log=True,
    )
    bar_chart(
        summary,
        "heading_rmse_deg_mean",
        "Heading RMSE (deg)",
        "Heading RMSE per trajectory",
        "figure7_heading_rmse",
        out_dir,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summarize aligned EKF and Koopman-KF metric time series.

Accompanies Satav et al., "Koopman-Enhanced Kalman Filter for Real-Time
Differential-Drive Robot Localization," submitted manuscript, 2026.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METHOD_LABELS = {
    "ekf": "EKF",
    "koopman": "Koopman-KF",
}

TRAJ_ORDER = ["circle", "lemniscate", "square"]


def parse_metric_name(path):
    parts = path.stem.split("_")
    if len(parts) < 5 or parts[0] != "metrics":
        raise ValueError(f"Unexpected metric filename: {path.name}")
    method = parts[1]
    trajectory = parts[2]
    run_id = "_".join(parts[3:])
    return method, trajectory, run_id


def summarize_file(path):
    method, trajectory, run_id = parse_metric_name(path)
    df = pd.read_csv(path)
    if "gap_masked" in df.columns:
        df = df[df["gap_masked"] == 0].copy()
    if df.empty:
        raise ValueError(f"No unmasked samples in {path}")

    pos_rmse_m = float(np.sqrt(np.mean(np.square(df["err_pos"]))))
    heading_rmse_deg = float(np.degrees(np.sqrt(np.mean(np.square(df["err_theta"])))))
    nees_mean = float(np.mean(df["nees"]))

    return {
        "method": METHOD_LABELS.get(method, method),
        "method_key": method,
        "trajectory": trajectory,
        "run": run_id,
        "samples": int(len(df)),
        "pos_rmse_m": pos_rmse_m,
        "heading_rmse_deg": heading_rmse_deg,
        "nees_mean": nees_mean,
    }


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_wilcoxon(per_run):
    rows = []
    for metric in ["pos_rmse_m", "heading_rmse_deg", "nees_mean"]:
        for trajectory in ["pooled"] + TRAJ_ORDER:
            subset = per_run if trajectory == "pooled" else [
                row for row in per_run if row["trajectory"] == trajectory
            ]
            ekf = sorted(
                [row for row in subset if row["method_key"] == "ekf"],
                key=lambda row: row["run"],
            )
            koopman = sorted(
                [row for row in subset if row["method_key"] == "koopman"],
                key=lambda row: row["run"],
            )
            if len(ekf) != len(koopman) or not ekf:
                continue
            stat = stats.wilcoxon(
                [row[metric] for row in ekf],
                [row[metric] for row in koopman],
                alternative="greater",
                zero_method="wilcox",
            )
            rows.append({
                "metric": metric,
                "trajectory": trajectory,
                "n_pairs": len(ekf),
                "alternative": "EKF greater than Koopman-KF",
                "statistic": float(stat.statistic),
                "p_value": float(stat.pvalue),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory containing metrics_*.csv files")
    parser.add_argument("--out", required=True, help="Output directory for summary CSVs")
    args = parser.parse_args()

    in_dir = Path(args.dir)
    out_dir = Path(args.out)
    metric_files = sorted(in_dir.glob("metrics_*_*.csv"))
    if not metric_files:
        raise SystemExit(f"No metrics_*.csv files found in {in_dir}")

    per_run = [summarize_file(path) for path in metric_files]
    per_run.sort(key=lambda row: (row["method_key"], row["trajectory"], row["run"]))

    aggregate = []
    for method_key in ["ekf", "koopman"]:
        for trajectory in TRAJ_ORDER + ["pooled"]:
            subset = [
                row for row in per_run
                if row["method_key"] == method_key
                and (trajectory == "pooled" or row["trajectory"] == trajectory)
            ]
            if not subset:
                continue
            aggregate.append({
                "method": METHOD_LABELS[method_key],
                "method_key": method_key,
                "trajectory": trajectory,
                "n_runs": len(subset),
                "pos_rmse_m_mean": float(np.mean([row["pos_rmse_m"] for row in subset])),
                "pos_rmse_m_std": float(np.std([row["pos_rmse_m"] for row in subset], ddof=1)),
                "heading_rmse_deg_mean": float(np.mean([row["heading_rmse_deg"] for row in subset])),
                "heading_rmse_deg_std": float(np.std([row["heading_rmse_deg"] for row in subset], ddof=1)),
                "nees_mean_mean": float(np.mean([row["nees_mean"] for row in subset])),
                "nees_mean_std": float(np.std([row["nees_mean"] for row in subset], ddof=1)),
            })

    per_run_fields = [
        "method", "method_key", "trajectory", "run", "samples",
        "pos_rmse_m", "heading_rmse_deg", "nees_mean",
    ]
    aggregate_fields = [
        "method", "method_key", "trajectory", "n_runs",
        "pos_rmse_m_mean", "pos_rmse_m_std",
        "heading_rmse_deg_mean", "heading_rmse_deg_std",
        "nees_mean_mean", "nees_mean_std",
    ]
    tests = paired_wilcoxon(per_run)
    test_fields = ["metric", "trajectory", "n_pairs", "alternative", "statistic", "p_value"]

    write_csv(out_dir / "summary_metrics_by_run.csv", per_run, per_run_fields)
    write_csv(out_dir / "summary_metrics_aggregate.csv", aggregate, aggregate_fields)
    write_csv(out_dir / "wilcoxon_tests.csv", tests, test_fields)

    pooled = [row for row in aggregate if row["trajectory"] == "pooled"]
    print("Wrote summary CSVs to", out_dir)
    for row in pooled:
        print(
            f"{row['method']}: position RMSE {row['pos_rmse_m_mean']:.4f} m, "
            f"NEES {row['nees_mean_mean']:.2f}"
        )


if __name__ == "__main__":
    main()

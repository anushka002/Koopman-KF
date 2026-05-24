# Reproduction

The scripts in this directory are written for ROS2 Humble on Ubuntu 22.04. They assume the repository root is the parent directory of `reproduce/` and that the external data folder contents have been placed under `data/` as described in `DATA.md`.

## 01 Train Model

Command:

```bash
DATA_DIR=./data/training/koopman_input_basis OUTPUT=./data/models/koopman_model.npz bash ./reproduce/01_train_model.sh
```

Inputs: MOCAP CSVs named `mocap_koopman_basis0_*.csv`, `mocap_koopman_basis1_*.csv`, and `mocap_koopman_basis2_*.csv`.

Outputs: `data/models/koopman_model.npz`.

Expected runtime: depends on the number of training CSVs and host CPU; the paper does not report a runtime.

Expected numerical output: training diagnostics printed by `analysis/scripts/train_koopman_model.py`; the resulting model is used by the Koopman-KF launch file.

## 02 Run Baseline EKF

Command:

```bash
MAP_YAML=./data/maps/validation_lab_map.yaml bash ./reproduce/02_run_baseline_ekf.sh
```

Inputs: built ROS2 workspace and a ROS occupancy-grid YAML/PGM map pair.
Set `RUN_TRAJECTORY=true` and `TRAJECTORY_TYPE=circle|lemniscate|square` to launch the shared trajectory generator and baseline PID controller.

Outputs: ROS topics `/ekf/odom`, `/ekf/pose`, and `/ekf/innovation`.

Expected runtime: long-running ROS process; stop with Ctrl+C after the hardware run.

Expected numerical output: hardware logs can be aligned with MOCAP offline; the submitted paper numbers are reproduced from the aligned metric CSVs in `data/metrics/aligned/`.

## 03 Run Koopman-KF

Command:

```bash
MAP_YAML=./data/maps/validation_lab_map.yaml MODEL_PATH=./data/models/koopman_model.npz bash ./reproduce/03_run_koopman_kf.sh
```

Inputs: built ROS2 workspace, a ROS occupancy-grid YAML/PGM map pair, and `koopman_model.npz`.

Outputs: ROS topics `/koopman_kf/odom`, `/koopman_kf/pose`, and `/koopman_kf/innovation`.

Expected runtime: long-running ROS process; stop with Ctrl+C after the hardware run.

Expected numerical output: hardware logs can be aligned with MOCAP offline; the submitted paper numbers are reproduced from the aligned metric CSVs in `data/metrics/aligned/`.

## 04 Compute Metrics

Command:

```bash
DATA_DIR=./data/metrics/aligned bash ./reproduce/04_compute_metrics.sh
```

Inputs: aligned `metrics_ekf_*.csv` and `metrics_koopman_*.csv` files.

Outputs: `reproduce/outputs/metrics/summary_metrics_by_run.csv`, `summary_metrics_aggregate.csv`, and `wilcoxon_tests.csv`.

Expected runtime: short offline CSV processing; the paper does not report a runtime.

Expected numerical output: pooled mean position RMSE of 11.13 cm for EKF and 6.17 cm for Koopman-KF, a 44.6% reduction; pooled heading RMSE of 2.80 deg for EKF and 2.99 deg for Koopman-KF; pooled mean NEES of 137.23 for EKF and 12.15 for Koopman-KF, a 91.1% reduction.

## 05 Generate Figures

Command:

```bash
bash ./reproduce/05_generate_figures.sh
```

Inputs: aligned `metrics_*.csv` files in `data/metrics/aligned/` and `reproduce/outputs/metrics/summary_metrics_aggregate.csv`.

Outputs: PNG and PDF figures in `reproduce/outputs/figures/`, including `figure3a_ekf_average_vs_mocap.pdf`, `figure3b_koopman_average_vs_mocap.pdf`, `figure3c_ekf_vs_koopman_average_runs.pdf`, `figure4_ekf_vs_koopman_average_position_error.pdf`, and `figure5_nees.pdf`.

Expected runtime: short offline plotting; the paper does not report a runtime.

Expected numerical output: trajectory, position-error, and NEES figures corresponding to the paper's result figures.

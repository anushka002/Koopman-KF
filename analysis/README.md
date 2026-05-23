# Analysis Scripts

This directory contains offline Python scripts used by the reproduction shell scripts.

| Script | Purpose |
| --- | --- |
| `train_koopman_model.py` | Trains the input-basis EDMD Koopman model from MOCAP CSVs named `mocap_koopman_basis*.csv`. |
| `summarize_metrics.py` | Summarizes aligned `metrics_*.csv` files into per-run, aggregate, and Wilcoxon-test CSVs. |
| `generate_trajectory_figures.py` | Generates run-averaged trajectory overlays and position-error figures from aligned `metrics_*.csv` files. |
| `generate_summary_figures.py` | Generates hatched RMSE, NEES, and heading-RMSE bar figures from `summary_metrics_aggregate.csv`. |

The paper result set uses already-aligned per-run metric time series. Raw host and MOCAP acquisition logs are not committed to GitHub; see `DATA.md`.

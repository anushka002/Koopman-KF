# Excluded From Public Repository

This repository is curated for source-code review and reproducibility. The following categories are intentionally excluded from GitHub and documented in `DATA.md` when they are needed for reproduction.

| Category | Public handling | Reason |
| --- | --- | --- |
| Raw ROS bag recordings | External data folder only | Large binary acquisition files are not needed for source-code review and exceed the intended GitHub scope. |
| Aligned evaluation CSVs | External data folder under `data/metrics/aligned/` | Required for paper-number reproduction, but not source code. |
| Koopman training CSVs | External data folder under `data/training/koopman_input_basis/` | Required to retrain the model, but not source code. |
| Static occupancy maps | External data folder under `data/maps/` | Environment-specific assets used by the scan-to-map ICP node. |
| Trained Koopman model | External data folder under `data/models/` | Generated artifact from the training script. |
| Generated paper figures | Regenerated under `reproduce/outputs/figures/` | Derived artifacts; the paper PDF already contains the figures and the scripts can regenerate them. |
| Demonstration videos | Hosted video links under `data/videos/youtube_links.md` | Video binaries are large; hosted links are easier for reviewers to access. |
| Legacy scripts and intermediate experiment folders | Not included | Superseded by the public `analysis/` and `reproduce/` scripts. |

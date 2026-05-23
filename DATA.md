# Data Availability

The public GitHub repository contains source code, launch/configuration files, and documentation. Experiment data, static maps, trained model files, generated figures, and demonstration videos are kept outside GitHub so the repository stays lightweight and reviewable.

The external data folder is hosted on Google Drive:

```text
https://drive.google.com/drive/folders/1MHAr0xuAPLXdkZCrj_Qq1fTgAK1oI3cq?usp=sharing
```

Until the Drive folder is downloaded, reproduction commands assume that its contents have been placed under `data/` in this repository.

Expected external data layout:

```text
data/
  training/
    koopman_input_basis/
      mocap_koopman_basis0_*.csv
      mocap_koopman_basis1_*.csv
      mocap_koopman_basis2_*.csv
  metrics/
    aligned/
      metrics_ekf_*.csv
      metrics_koopman_*.csv
  maps/
    validation_lab_map.yaml
    validation_lab_map.pgm
  models/
    koopman_model.npz
  videos/
    baseline_ekf_circle.mp4
    baseline_ekf_lemniscate.mp4
    baseline_ekf_square.mp4
    koopman_kf_circle.mp4
    koopman_kf_lemniscate.mp4
    koopman_kf_square.mp4
```

External data items:

| Item | Data path | Purpose |
| --- | --- | --- |
| Aligned per-run metric CSVs | `data/metrics/aligned/` | Recompute the paper tables, Wilcoxon tests, and summary figures. |
| Koopman input-basis training CSVs | `data/training/koopman_input_basis/` | Retrain the input-basis EDMD Koopman model. |
| Static occupancy map | `data/maps/` | Run the LiDAR scan-to-map ICP node and map server. |
| Trained Koopman model | `data/models/koopman_model.npz` | Run the Koopman-KF without retraining. |
| Demonstration videos | `data/videos/*.mp4` | Hardware demonstration videos for the baseline EKF and Koopman-KF runs. |

Raw ROS bag recordings are not part of the public GitHub repository. If raw bags are released later, list them in the external data folder metadata rather than committing them to this repository.

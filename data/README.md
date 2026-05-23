# External Data Directory

This directory is the local staging area for the Google Drive data folder described in `../DATA.md`. The files here are ignored by Git except for this README and `.gitkeep` placeholders.

Contents staged for external upload:

| Subdirectory | Contents |
| --- | --- |
| `training/koopman_input_basis/` | 30 MOCAP CSVs used to train the input-basis EDMD Koopman model. |
| `metrics/aligned/` | 30 aligned metric CSVs used to reproduce the paper tables and summary figures. |
| `maps/` | `validation_lab_map.yaml` and `validation_lab_map.pgm` for scan-to-map ICP. |
| `models/` | `koopman_model.npz`, the trained Koopman model used by the launch scripts. |
| `videos/` | Six hardware demonstration videos. |

Do not commit the external data files to GitHub. The external data are hosted through the Google Drive link in `../DATA.md`; keep only the `.gitkeep` placeholders in Git.

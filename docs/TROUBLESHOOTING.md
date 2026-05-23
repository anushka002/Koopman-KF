# Troubleshooting

## Map Does Not Appear

Confirm `nav2_map_server` is active. The launch files start `nav2_lifecycle_manager` with `autostart: true`; if `/map` is missing, inspect the map YAML path and lifecycle state.

## ICP Does Not Publish

Confirm `/scan` is publishing `sensor_msgs/msg/LaserScan`, the map YAML path exists, and the map PGM referenced by the YAML is in the same directory.

## Koopman-KF Exits at Startup

Confirm `model_path` points to an existing `.npz` file containing the trained Koopman matrices. The expected external archive path is `data/models/koopman_model.npz`.

## Metrics Script Cannot Find Files

`reproduce/04_compute_metrics.sh` expects the external data directory to contain files named `metrics_ekf_*.csv` and `metrics_koopman_*.csv`.

## ROS2 Workspace Is Not Found

Build from the repository workspace before running the filter scripts:

```bash
source /opt/ros/humble/setup.bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

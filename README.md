# Koopman-Enhanced Kalman Filter for Real-Time Differential-Drive Robot Localization

Anushka Gangadhar Satav, Chinmay Ravindra Amrutkar, Mehran Rehmani, and Sangram Redkar  
Submitted manuscript, 2026

This repository accompanies the paper "Koopman-Enhanced Kalman Filter for Real-Time Differential-Drive Robot Localization: A Multi-Sensor Fusion Approach with Hardware Validation." It contains ROS2 Humble implementations of a baseline Extended Kalman Filter and a Koopman-enhanced Kalman Filter for a TurtleBot4 Lite differential-drive robot. The filters fuse wheel encoders, an IMU gyroscope, and a LiDAR point-to-line ICP scan matcher; the Koopman-KF replaces the EKF prediction step with exact linear propagation in a five-dimensional lifted dictionary learned offline from hardware data using input-basis EDMD. Hardware experiments across circle, square, and lemniscate trajectories are evaluated against OptiTrack MOCAP ground truth.

Headline paper result: across the pooled 15-run hardware evaluation, mean position RMSE is 11.13 cm for the EKF and 6.17 cm for the Koopman-KF, a 44.6% reduction. Mean NEES is 137.23 for the EKF and 12.15 for the Koopman-KF, a 91.1% reduction. Heading RMSE is statistically indistinguishable: 2.80 deg for the EKF and 2.99 deg for the Koopman-KF.

```bibtex
@article{satav2026koopman,
  title   = {Koopman-Enhanced Kalman Filter for Real-Time Differential-Drive Robot Localization: A Multi-Sensor Fusion Approach with Hardware Validation},
  author  = {Satav, Anushka Gangadhar and Amrutkar, Chinmay Ravindra and Rehmani, Mehran and Redkar, Sangram},
  journal = {Submitted manuscript},
  year    = {2026},
  url     = {https://github.com/anushka002/Koopman-KF}
}
```

## Repository Structure

```text
.
|-- README.md
|-- LICENSE
|-- CITATION.cff
|-- DATA.md
|-- requirements.txt
|-- data/
|   |-- README.md
|   |-- training/koopman_input_basis/
|   |-- metrics/aligned/
|   |-- maps/
|   |-- models/
|   `-- videos/
|-- ros2_ws/src/
|   |-- baseline_ekf_pkg/
|   `-- koopman_ekf_pkg/
|-- analysis/
|   |-- README.md
|   `-- scripts/
|-- reproduce/
|   |-- README.md
|   |-- 01_train_model.sh
|   |-- 02_run_baseline_ekf.sh
|   |-- 03_run_koopman_kf.sh
|   |-- 04_compute_metrics.sh
|   `-- 05_generate_figures.sh
`-- docs/
    |-- HARDWARE_SETUP.md
    |-- ROS2_DEPENDENCIES.md
    `-- TROUBLESHOOTING.md
```

## Quick Start

```bash
source /opt/ros/humble/setup.bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
ros2 launch koopman_ekf_pkg koopman_kf.launch.py map_yaml:=../data/maps/validation_lab_map.yaml model_path:=../data/models/koopman_model.npz run_trajectory:=true trajectory_type:=lemniscate
```

## Full Reproduction

To reproduce every paper table and figure, download the external Google Drive data folder described in `DATA.md`, place it under `data/`, and follow `reproduce/README.md`.

## Hardware Setup

Hardware setup notes for the TurtleBot4 Lite, RPLIDAR A1, OptiTrack/Motive, networking, and MOCAP logging are in `docs/HARDWARE_SETUP.md`.

## License

This repository is released under the BSD-3-Clause license. See `LICENSE` for the full license text.

## References / Package Citations

Macenski, S., and Jambrecic, I. "SLAM Toolbox: SLAM for the dynamic world." Journal of Open Source Software, 6(61), 2783, 2021. https://doi.org/10.21105/joss.02783

Virtanen, P., Gommers, R., Oliphant, T. E., et al. "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python." Nature Methods, 17, 261-272, 2020. https://doi.org/10.1038/s41592-019-0686-2

SLAMTEC. "RPLIDAR A1." Product page and development kit manual. https://www.slamtec.com/en/Lidar/A1/ and https://www.slamtec.com/download/lidar/documents/en-us/LM108_SLAMTEC_rplidarkit_usermaunal_A1M8_v1.0_en.pdf

NaturalPoint / OptiTrack. "Motive Documentation." https://docs.optitrack.com/motive

iRobot Education. "Create 3 Docs." https://iroboteducation.github.io/create3_docs/

AI tools were used to assist with documentation and code review.

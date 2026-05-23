#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="$REPO_ROOT/ros2_ws"
MAP_YAML="${MAP_YAML:-$REPO_ROOT/data/maps/validation_lab_map.yaml}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/data/models/koopman_model.npz}"
RUN_TRAJECTORY="${RUN_TRAJECTORY:-false}"
TRAJECTORY_TYPE="${TRAJECTORY_TYPE:-lemniscate}"
RVIZ="${RVIZ:-true}"

echo "Launching Koopman-KF localization."
echo "Workspace: $WORKSPACE"
echo "Map: $MAP_YAML"
echo "Model: $MODEL_PATH"

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "ERROR: /opt/ros/humble/setup.bash not found. Install/source ROS2 Humble first." >&2
  exit 1
fi
if [[ ! -f "$WORKSPACE/install/setup.bash" ]]; then
  echo "ERROR: workspace is not built. Run colcon build in $WORKSPACE first." >&2
  exit 1
fi
if [[ ! -f "$MAP_YAML" ]]; then
  echo "ERROR: map YAML not found: $MAP_YAML" >&2
  exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
  echo "ERROR: Koopman model not found: $MODEL_PATH" >&2
  exit 1
fi

source /opt/ros/humble/setup.bash
source "$WORKSPACE/install/setup.bash"

echo "Running: ros2 launch koopman_ekf_pkg koopman_kf.launch.py ..."
echo "Outputs: ROS topics /koopman_kf/odom, /koopman_kf/pose, /koopman_kf/innovation."
ros2 launch koopman_ekf_pkg koopman_kf.launch.py \
  map_yaml:="$MAP_YAML" \
  model_path:="$MODEL_PATH" \
  run_trajectory:="$RUN_TRAJECTORY" \
  trajectory_type:="$TRAJECTORY_TYPE" \
  rviz:="$RVIZ"

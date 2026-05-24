#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="$REPO_ROOT/ros2_ws"
MAP_YAML="${MAP_YAML:-$REPO_ROOT/data/maps/validation_lab_map.yaml}"
RUN_TRAJECTORY="${RUN_TRAJECTORY:-false}"
TRAJECTORY_TYPE="${TRAJECTORY_TYPE:-lemniscate}"

echo "Launching baseline EKF localization."
echo "Workspace: $WORKSPACE"
echo "Map: $MAP_YAML"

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

source /opt/ros/humble/setup.bash
source "$WORKSPACE/install/setup.bash"

echo "Running: ros2 launch baseline_ekf_pkg baseline_ekf.launch.py map_yaml:=$MAP_YAML"
echo "Outputs: ROS topics /ekf/odom, /ekf/pose, /ekf/innovation."
ros2 launch baseline_ekf_pkg baseline_ekf.launch.py \
  map_yaml:="$MAP_YAML" \
  run_trajectory:="$RUN_TRAJECTORY" \
  trajectory_type:="$TRAJECTORY_TYPE"

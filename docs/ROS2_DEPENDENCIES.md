# ROS2 Dependencies

Generated from the two `package.xml` files and the imports in `analysis/scripts/`.

## APT

The reproduction scripts use the default Ubuntu `bash` shell.

```bash
sudo apt update
sudo apt install -y \
  python3-colcon-common-extensions \
  python3-pip \
  python3-rosdep \
  python3-numpy \
  python3-scipy \
  python3-pandas \
  python3-matplotlib \
  python3-yaml \
  python3-pil \
  ros-humble-ament-index-python \
  ros-humble-builtin-interfaces \
  ros-humble-geometry-msgs \
  ros-humble-irobot-create-msgs \
  ros-humble-launch \
  ros-humble-launch-ros \
  ros-humble-nav-msgs \
  ros-humble-nav2-lifecycle-manager \
  ros-humble-nav2-map-server \
  ros-humble-rclpy \
  ros-humble-ros2cli \
  ros-humble-ros2launch \
  ros-humble-rviz2 \
  ros-humble-sensor-msgs \
  ros-humble-std-msgs \
  ros-humble-tf-transformations \
  ros-humble-tf2-ros
```

## Python Imports

ROS2 package imports include `numpy`, `scipy`, `PIL`, `yaml`, `rclpy`, `tf2_ros`, and `tf_transformations`.

Analysis imports include `numpy`, `pandas`, `scipy`, and `matplotlib`.

The same Python-only dependencies are listed in the top-level `requirements.txt` for non-ROS analysis environments. No dependency versions are pinned in the documentation. The only explicit source-level setuptools constraint is in `koopman_ekf_pkg/setup.py`: `setuptools<=58.2.0`.

## Build

```bash
source /opt/ros/humble/setup.bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

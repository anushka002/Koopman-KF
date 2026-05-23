# Hardware Setup

Platform used in the paper: TurtleBot4 Lite with an iRobot Create 3 base, RPLIDAR A1, and OptiTrack Motive motion capture.

Official references:

- TurtleBot4 Lite user manual: https://turtlebot.github.io/turtlebot4-user-manual/mechanical/turtlebot4_lite.html
- iRobot Create 3 documentation: https://iroboteducation.github.io/create3_docs/
- SLAMTEC RPLIDAR A1 product page: https://www.slamtec.com/en/Lidar/A1/
- SLAMTEC RPLIDAR A1 development kit manual: https://www.slamtec.com/download/lidar/documents/en-us/LM108_SLAMTEC_rplidarkit_usermaunal_A1M8_v1.0_en.pdf
- OptiTrack Motive documentation: https://docs.optitrack.com/motive

## Robot

The ROS2 packages expect the Create 3 wheel tick and IMU topics used by the TurtleBot4 stack:

- `/wheel_ticks` with `irobot_create_msgs/msg/WheelTicks`
- `/imu` with `sensor_msgs/msg/Imu`
- `/cmd_vel` with `geometry_msgs/msg/Twist`

The filter parameters in `ros2_ws/src/baseline_ekf_pkg/config/params.yaml` list the wheel radius, wheel separation, and encoder tick assumptions used by the code.

## LiDAR

The ICP node subscribes to `/scan` and expects `sensor_msgs/msg/LaserScan`. Start the RPLIDAR A1 driver using the driver package used in your TurtleBot4 installation, then confirm that `/scan` is publishing before launching either filter.

## Map

The public GitHub repository does not commit map files. Place the external archive map at `data/maps/validation_lab_map.yaml` with its referenced `.pgm` in the same directory, or pass an absolute map path with `map_yaml:=/path/to/map.yaml`.

## OptiTrack / MOCAP

The paper uses OptiTrack Motive for ground truth. The public code assumes MOCAP data are recorded independently and aligned offline using wall-clock timestamps. The runtime filters do not require online MOCAP unless `enable_nees` is set to `true` in the baseline configuration.

## Networking

Run the ROS2 filter nodes on the same ROS2 network as the TurtleBot4 topics. Keep the MOCAP acquisition workflow separate from the runtime filter unless you are explicitly publishing `/mocap/pose` for online diagnostic NEES.

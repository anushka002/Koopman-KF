"""
Launch file for Baseline EKF Localization Pipeline
====================================================
Launches:
  1. baseline_ekf_node - EKF with encoder+IMU prediction, LiDAR correction
  2. scan_to_map_icp_node - Scan-to-map ICP providing /icp_pose
  3. map_server - Serves the pre-built occupancy grid map
  4. lifecycle_manager - Activates map_server so /map is actually published

Usage:
  ros2 launch baseline_ekf_pkg baseline_ekf.launch.py \
    map_yaml:=/path/to/validation_lab_map.yaml
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory('baseline_ekf_pkg')
    params_file = os.path.join(pkg_dir, 'config', 'params.yaml')

    map_yaml_arg = DeclareLaunchArgument(
        'map_yaml',
        default_value='data/maps/validation_lab_map.yaml',
        description='Path to the externally archived map YAML file',
    )

    baseline_ekf_node = Node(
        package='baseline_ekf_pkg',
        executable='baseline_ekf_node',
        name='baseline_ekf_node',
        output='screen',
        parameters=[params_file],
    )

    scan_to_map_icp_node = Node(
        package='baseline_ekf_pkg',
        executable='scan_to_map_icp_node',
        name='scan_to_map_icp_node',
        output='screen',
        parameters=[
            params_file,
            {'map_yaml': LaunchConfiguration('map_yaml')},
        ],
    )

    map_server = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[{
            'yaml_filename': LaunchConfiguration('map_yaml'),
            'use_sim_time': False,
        }],
    )

    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'autostart': True,
            'node_names': ['map_server'],
        }],
    )

    return LaunchDescription([
        map_yaml_arg,
        baseline_ekf_node,
        scan_to_map_icp_node,
        map_server,
        lifecycle_manager,
    ])

"""Launch Koopman-KF localization with shared ICP, map server, and optional tracking."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    koopman_pkg_dir = get_package_share_directory('koopman_ekf_pkg')

    koopman_params = os.path.join(koopman_pkg_dir, 'config', 'koopman_config.yaml')
    rviz_config = os.path.join(koopman_pkg_dir, 'config', 'koopman_config.rviz')

    map_yaml = LaunchConfiguration('map_yaml')
    model_path = LaunchConfiguration('model_path')
    run_trajectory = LaunchConfiguration('run_trajectory')
    trajectory_type = LaunchConfiguration('trajectory_type')
    rviz = LaunchConfiguration('rviz')

    return LaunchDescription([
        DeclareLaunchArgument(
            'map_yaml',
            default_value='data/maps/validation_lab_map.yaml',
            description='Path to the externally archived map YAML file',
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value='data/models/koopman_model.npz',
            description='Path to the externally archived trained Koopman model (.npz)',
        ),
        DeclareLaunchArgument(
            'run_trajectory',
            default_value='false',
            description='Launch trajectory generator and PID controller',
        ),
        DeclareLaunchArgument(
            'trajectory_type',
            default_value='lemniscate',
            description='Trajectory type: circle, lemniscate, or square',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz with the Koopman visualization config',
        ),
        Node(
            package='koopman_ekf_pkg',
            executable='koopman_kf_node',
            name='koopman_kf_node',
            output='screen',
            parameters=[
                koopman_params,
                {'model_path': model_path},
            ],
        ),
        Node(
            package='baseline_ekf_pkg',
            executable='scan_to_map_icp_node',
            name='scan_to_map_icp_node',
            output='screen',
            parameters=[
                koopman_params,
                {'map_yaml': map_yaml},
            ],
        ),
        Node(
            package='nav2_map_server',
            executable='map_server',
            name='map_server',
            output='screen',
            parameters=[{
                'yaml_filename': map_yaml,
                'use_sim_time': False,
            }],
        ),
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_localization',
            output='screen',
            parameters=[{
                'use_sim_time': False,
                'autostart': True,
                'node_names': ['map_server'],
            }],
        ),
        Node(
            package='baseline_ekf_pkg',
            executable='trajectory_node',
            name='trajectory_node',
            output='screen',
            parameters=[
                koopman_params,
                {'type': trajectory_type},
            ],
            condition=IfCondition(run_trajectory),
        ),
        Node(
            package='koopman_ekf_pkg',
            executable='pid_controller_node',
            name='pid_controller',
            output='screen',
            parameters=[
                koopman_params,
                {'odom_topic': '/koopman_kf/odom'},
            ],
            condition=IfCondition(run_trajectory),
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config],
            condition=IfCondition(rviz),
        ),
    ])

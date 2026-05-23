#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    map_yaml = LaunchConfiguration('map_yaml')
    x0 = LaunchConfiguration('x0')
    y0 = LaunchConfiguration('y0')
    theta0 = LaunchConfiguration('theta0')

    return LaunchDescription([
        DeclareLaunchArgument(
            'map_yaml',
            default_value='',
            description='Absolute path to slam_toolbox map YAML file'
        ),
        DeclareLaunchArgument(
            'x0',
            default_value='0.0',
            description='Initial x position in map frame'
        ),
        DeclareLaunchArgument(
            'y0',
            default_value='0.0',
            description='Initial y position in map frame'
        ),
        DeclareLaunchArgument(
            'theta0',
            default_value='0.0',
            description='Initial yaw in radians in map frame'
        ),

        Node(
            package='baseline_ekf_pkg',
            executable='scan_to_map_icp_node',
            name='scan_to_map_icp_node',
            output='screen',
            parameters=[{
                'map_yaml': map_yaml,
                'x0': x0,
                'y0': y0,
                'theta0': theta0,
                'max_iterations': 30,
                'tolerance': 1e-5,
                'max_corr_dist': 0.3,
                'min_inliers': 80,
                'min_fitness': 0.45,
                'downsample': 2,
                'range_min': 0.15,
                'range_max': 8.0,
            }]
        )
    ])
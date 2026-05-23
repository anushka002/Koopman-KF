#!/usr/bin/env python3
"""
koopman_host_logger.py  CSV Logger for Koopman-KF Experiments
================================================================
Subscribes to /koopman_kf/odom and writes timestamped CSV for
offline comparison against MOCAP ground truth.

Fixes vs previous version
--------------------------
1. Logs full 3x3 P matrix (P00..P22)  required for correct offline NEES.
   Previous logger versions wrote only diagonal (P00, P11, P22), which discards
   off-diagonal terms and inflates NEES.
2. Logs innovation vector from /koopman_kf/innovation.

Output: koopman_<trajectory>_run<N>_<datetime>.csv

Usage:
  ros2 run koopman_ekf_pkg koopman_host_logger \
    --ros-args -p trajectory_type:=circle -p run_number:=1 \
               -p output_dir:=./koopman_data_logs
"""

import time
import csv
import math
import os
from datetime import datetime

import numpy as np
if not hasattr(np, 'float'):
    np.float = float

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Vector3Stamped

try:
    import tf_transformations
    def _quat_to_yaw(qx, qy, qz, qw):
        _, _, yaw = tf_transformations.euler_from_quaternion([qx, qy, qz, qw])
        return yaw
except ImportError:
    def _quat_to_yaw(qx, qy, qz, qw):
        siny = 2.0 * (qw * qz + qx * qy)
        cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
        return math.atan2(siny, cosy)


class KoopmanHostLogger(Node):
    def __init__(self):
        super().__init__('koopman_host_logger')

        self.declare_parameter('output_dir',      '.')
        self.declare_parameter('trajectory_type', 'circle')
        self.declare_parameter('run_number',      1)

        out_dir = self.get_parameter('output_dir').value
        traj    = self.get_parameter('trajectory_type').value
        run_n   = self.get_parameter('run_number').value
        dt_str  = datetime.now().strftime('%Y%m%d_%H%M%S')

        os.makedirs(out_dir, exist_ok=True)
        filename = f'koopman_{traj}_run{run_n}_{dt_str}.csv'
        filepath = os.path.join(out_dir, filename)

        self._csv_file = open(filepath, 'w', newline='')
        self._writer   = csv.writer(self._csv_file)
        self._writer.writerow([
            # timing
            'wall_time',        # time.time()  for MOCAP cross-PC alignment
            'ros_time',         # ROS2 header stamp
            # pose
            'x_ekf',            # kept for compatibility with aligned metric tooling
            'y_ekf',
            'theta_ekf',
            # FULL 3x3 covariance  required for correct offline NEES
            'P00', 'P01', 'P02',
            'P10', 'P11', 'P12',
            'P20', 'P21', 'P22',
            # innovation vector
            'nu_x', 'nu_y', 'nu_th',
        ])

        # Latest innovation (from separate topic)
        self._latest_nu_x  = float('nan')
        self._latest_nu_y  = float('nan')
        self._latest_nu_th = float('nan')

        self.create_subscription(Odometry,       '/koopman_kf/odom',       self._on_odom,       10)
        self.create_subscription(Vector3Stamped, '/koopman_kf/innovation', self._on_innovation, 10)

        self.get_logger().info(f'[KoopmanLogger] Logging to: {filepath}')
        self.get_logger().info('[KoopmanLogger] Full 3x3 P matrix logged for offline NEES.')

    # 
    def _on_innovation(self, msg: Vector3Stamped):
        self._latest_nu_x  = float(msg.vector.x)
        self._latest_nu_y  = float(msg.vector.y)
        self._latest_nu_th = float(msg.vector.z)

    # 
    def _on_odom(self, msg: Odometry):
        wall_t = time.time()
        ros_t  = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        x     = msg.pose.pose.position.x
        y     = msg.pose.pose.position.y
        theta = _quat_to_yaw(
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        )

        # Extract full 3x3 P from 6x6 ROS covariance
        # ROS layout: indices 0,1 = x,y   index 5 = yaw
        cov6 = np.array(msg.pose.covariance, dtype=float).reshape(6, 6)
        idx  = [0, 1, 5]
        P3   = cov6[np.ix_(idx, idx)]   # [[Pxx Pxy Pxth],[Pyx Pyy Pyth],[Pthx Pthy Pthth]]

        self._writer.writerow([
            f'{wall_t:.6f}',
            f'{ros_t:.6f}',
            f'{x:.6f}',
            f'{y:.6f}',
            f'{theta:.6f}',
            # full 3x3 P row by row
            f'{P3[0,0]:.9f}', f'{P3[0,1]:.9f}', f'{P3[0,2]:.9f}',
            f'{P3[1,0]:.9f}', f'{P3[1,1]:.9f}', f'{P3[1,2]:.9f}',
            f'{P3[2,0]:.9f}', f'{P3[2,1]:.9f}', f'{P3[2,2]:.9f}',
            f'{self._latest_nu_x:.6f}'  if not math.isnan(self._latest_nu_x)  else '',
            f'{self._latest_nu_y:.6f}'  if not math.isnan(self._latest_nu_y)  else '',
            f'{self._latest_nu_th:.6f}' if not math.isnan(self._latest_nu_th) else '',
        ])

    # 
    def destroy_node(self):
        self._csv_file.flush()
        self._csv_file.close()
        self.get_logger().info('[KoopmanLogger] CSV closed.')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = KoopmanHostLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()


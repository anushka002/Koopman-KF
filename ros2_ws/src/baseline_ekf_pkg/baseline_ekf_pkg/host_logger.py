#!/usr/bin/env python3
"""
host_logger.py  EKF CSV Logger for TurtleBot4 Host PC
=======================================================
Platform : Host PC, ROS2 Humble

Subscribes:
  /ekf/odom           nav_msgs/Odometry        EKF pose + covariance
  /ekf/innovation     geometry_msgs/Vector3Stamped  innovation vector

Writes one CSV row per /ekf/odom message.

Columns written
---------------
  wall_time               Unix epoch from time.time()  used for MOCAP alignment
  ros_time                ROS header stamp in Unix seconds
  x_ekf, y_ekf, theta_ekf pose in map frame
  P00..P22                FULL 3x3 covariance (9 values)  required for offline NEES
  nu_x, nu_y, nu_th       innovation vector (NaN between ICP corrections)

WHY FULL P MATRIX:
  NEES = err^T * P^{-1} * err requires the full 3x3 matrix, not just the diagonal.
  Logging only P00/P11/P22 (diagonal) and reconstructing P = diag(...) offline
  discards the off-diagonal terms P01, P02, P12 which can be significant after
  turning manoeuvres. This causes NEES to be wrong (usually too high).

Usage:
  ros2 run baseline_ekf_pkg host_logger \\
      --ros-args \\
      -p output_dir:=./ekf_data_logs \\
      -p trajectory_type:=circle \\
      -p run_number:=1
"""

import time
import csv
import os
import math
from datetime import datetime
from collections import deque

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


class EKFLogger(Node):
    def __init__(self):
        super().__init__('host_logger')

        #  Parameters 
        self.declare_parameter('output_dir', '.')
        self.declare_parameter('trajectory_type', 'circle')
        self.declare_parameter('run_number', 1)

        out_dir = self.get_parameter('output_dir').value
        traj    = self.get_parameter('trajectory_type').value
        run_n   = self.get_parameter('run_number').value
        dt_str  = datetime.now().strftime('%Y%m%d_%H%M%S')

        os.makedirs(out_dir, exist_ok=True)
        filename = f'ekf_{traj}_run{run_n}_{dt_str}.csv'
        filepath = os.path.join(out_dir, filename)

        #  CSV 
        self._csv_file = open(filepath, 'w', newline='')
        self._writer   = csv.writer(self._csv_file)
        self._writer.writerow([
            # timing
            'wall_time',    # time.time()  for MOCAP cross-PC alignment
            'ros_time',     # ROS2 header stamp
            # pose
            'x_ekf',
            'y_ekf',
            'theta_ekf',    # radians, wrapped to (-pi, pi]
            # FULL 3x3 covariance (row-major)  required for correct offline NEES
            'P00', 'P01', 'P02',
            'P10', 'P11', 'P12',
            'P20', 'P21', 'P22',
            # innovation vector (for manual inspection)
            'nu_x',
            'nu_y',
            'nu_th',
        ])

        #  Latest innovation (updated from separate topic) 
        self._latest_nu_x  = float('nan')
        self._latest_nu_y  = float('nan')
        self._latest_nu_th = float('nan')

        #  Subscribers 
        self.create_subscription(Odometry,        '/ekf/odom',       self._on_ekf,        10)
        self.create_subscription(Vector3Stamped,  '/ekf/innovation', self._on_innovation, 10)

        self.get_logger().info(f'[EKFLogger] Writing to: {filepath}')
        self.get_logger().info('[EKFLogger] Logging full 3x3 P matrix for offline NEES.')

    # 
    def _on_innovation(self, msg: Vector3Stamped):
        self._latest_nu_x  = float(msg.vector.x)
        self._latest_nu_y  = float(msg.vector.y)
        self._latest_nu_th = float(msg.vector.z)

    # 
    def _on_ekf(self, msg: Odometry):
        wall_t = time.time()
        ros_t  = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        theta = _quat_to_yaw(
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        )

        # Extract the 3x3 position+heading sub-block from the 6x6 covariance.
        # ROS Odometry covariance layout (6x6, row-major):
        #   indices 0,1 = x,y     index 5 = yaw
        # Sub-block is at rows/cols [0,1,5].
        cov6 = np.array(msg.pose.covariance, dtype=float).reshape(6, 6)
        idx  = [0, 1, 5]
        P3   = cov6[np.ix_(idx, idx)]   # 3x3: [[Pxx Pxy Pxth],[Pyx Pyy Pyth],[Pthx Pthy Pthth]]

        self._writer.writerow([
            f'{wall_t:.6f}',
            f'{ros_t:.6f}',
            f'{x:.6f}',
            f'{y:.6f}',
            f'{theta:.6f}',
            # full 3x3 P  row by row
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
        self.get_logger().info('[EKFLogger] CSV closed.')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = EKFLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()


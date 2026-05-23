#!/usr/bin/env python3
"""
koopman_host_collector.py  Host PC Input-Basis Data Collector
================================================================
RUNS ON: Host PC (ROS2 Humble, connected to TurtleBot4)

Sends CONSTANT velocity commands for input-basis EDMD [Rosenfelder 2025].
Records wall-clock timestamps for segment identification.

Three modes (run one at a time):
  basis=0    v=0, omega=0       (stationary)
  basis=1    v=v1, omega=0      (pure forward)
  basis=2    v=0, omega=omega2  (pure rotation)

The TurtleBot4 / Create 3 firmware ramps up from rest over ~3-5 seconds.
The warmup phase sends the command but does NOT write to CSV.
Recording only begins once the robot has reached steady-state.

Usage:
  ros2 run koopman_ekf_pkg koopman_host_collector \
    --ros-args -p basis:=1 -p v1:=0.2 -p omega2:=0.5 \
               -p duration_sec:=30.0 -p warmup_sec:=5.0 \
               -p run_number:=1 -p output_dir:=./koopman_data_host
"""

import time
import csv
import os
from datetime import datetime

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class KoopmanHostCollector(Node):

    def __init__(self):
        super().__init__('koopman_host_collector')

        self.declare_parameter('basis', 0)
        self.declare_parameter('v1', 0.2)
        self.declare_parameter('omega2', 0.5)
        self.declare_parameter('duration_sec', 30.0)
        self.declare_parameter('warmup_sec', 4.0)
        self.declare_parameter('run_number', 1)
        self.declare_parameter('output_dir', '.')

        self.basis    = self.get_parameter('basis').value
        self.v1       = self.get_parameter('v1').value
        self.omega2   = self.get_parameter('omega2').value
        self.duration = self.get_parameter('duration_sec').value
        self.warmup   = self.get_parameter('warmup_sec').value
        self.run_num  = self.get_parameter('run_number').value
        output_dir    = self.get_parameter('output_dir').value

        if self.basis == 0:
            self.v_cmd = 0.0
            self.w_cmd = 0.0
        elif self.basis == 1:
            self.v_cmd = self.v1
            self.w_cmd = 0.0
        elif self.basis == 2:
            self.v_cmd = 0.0
            self.w_cmd = self.omega2
        else:
            self.get_logger().error(f'Invalid basis: {self.basis}. Use 0, 1, or 2.')
            raise ValueError(f'Invalid basis: {self.basis}')

        os.makedirs(output_dir, exist_ok=True)
        dt_str   = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'host_koopman_basis{self.basis}_run{self.run_num}_{dt_str}.csv'
        filepath = os.path.join(output_dir, filename)
        self.csv_file = open(filepath, 'w', newline='')
        self.writer   = csv.writer(self.csv_file)
        self.writer.writerow(['wall_clock', 'v_cmd', 'omega_cmd', 'basis'])

        self.pub_cmd    = self.create_publisher(Twist, '/cmd_vel', 10)
        self.timer      = self.create_timer(0.05, self.send_cmd)  # 20 Hz
        self.start_time = time.time()
        self.cmd_count  = 0
        self.recording  = False
        self._last_warmup_print = -1

        self.get_logger().info(
            f'Input-basis collector started.\n'
            f'  Basis:    {self.basis}  v={self.v_cmd} m/s, ={self.w_cmd} rad/s\n'
            f'  Warmup:   {self.warmup}s  (command sent but NOT recorded)\n'
            f'  Record:   {self.duration}s  (steady-state data, written to CSV)\n'
            f'  Total:    {self.warmup + self.duration}s\n'
            f'  Output:   {filepath}')

    def send_cmd(self):
        now     = time.time()
        elapsed = now - self.start_time

        # Phase 1: Warmup
        if elapsed < self.warmup:
            cmd           = Twist()
            cmd.linear.x  = self.v_cmd
            cmd.angular.z = self.w_cmd
            self.pub_cmd.publish(cmd)
            remaining = self.warmup - elapsed
            if int(remaining) != self._last_warmup_print:
                self._last_warmup_print = int(remaining)
                self.get_logger().info(
                    f'[WARMUP] {remaining:.0f}s until recording starts...')
            return

        # Transition to recording
        if not self.recording:
            self.recording    = True
            self.record_start = now
            self.get_logger().info(
                f'[RECORDING] Warmup done  now recording {self.duration}s of data.')

        # Phase 2: Recording
        record_elapsed = now - self.record_start
        if record_elapsed > self.duration:
            self.get_logger().info(
                f'[DONE] {self.cmd_count} samples recorded in {record_elapsed:.1f}s.')
            stop = Twist()
            self.pub_cmd.publish(stop)
            self.csv_file.close()
            raise SystemExit(0)

        cmd           = Twist()
        cmd.linear.x  = self.v_cmd
        cmd.angular.z = self.w_cmd
        self.pub_cmd.publish(cmd)

        self.writer.writerow([
            f'{now:.6f}',
            f'{self.v_cmd:.4f}',
            f'{self.w_cmd:.4f}',
            str(self.basis)
        ])
        self.cmd_count += 1


def main(args=None):
    rclpy.init(args=args)
    node = KoopmanHostCollector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        try:
            stop = Twist()
            node.pub_cmd.publish(stop)
            node.csv_file.close()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()


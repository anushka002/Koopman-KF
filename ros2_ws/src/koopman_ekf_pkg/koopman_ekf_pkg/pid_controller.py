#!/usr/bin/env python3
"""
pid_controller.py - Kanayama PID Trajectory Tracking for Koopman-KF
=====================================================================
IDENTICAL to baseline_ekf_pkg/pid_controller.py except subscribes to
/koopman_kf/odom instead of /ekf/odom.

Subscribes to: /trajectory/reference (PoseStamped) and /koopman_kf/odom (Odometry)
Publishes to:  /cmd_vel (Twist)

Error posture in body frame [Kanayama et al., IEEE ICRA, 1990]:
  e1 =  cos(theta)(xr-x) + sin(theta)(yr-y)    [longitudinal]
  e2 = -sin(theta)(xr-x) + cos(theta)(yr-y)    [lateral]
  e3 = thetar - theta                            [heading]

Control law:
  v = v_ff cos(e3) + Kpve1 + Kive1 + Kdv1
  omega = omega_ff + Kpw(e3+e2) + Kiw(e3+e2) + Kdw(3+2)
"""

import numpy as np
if not hasattr(np, 'float'):
    np.float = float

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
import tf_transformations


def angle_wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


class PIDController(Node):
    def __init__(self):
        super().__init__('pid_controller')

        self.declare_parameter('Kpv', 0.8)
        self.declare_parameter('Kiv', 0.05)
        self.declare_parameter('Kdv', 0.01)
        self.declare_parameter('Kpw', 1.5)
        self.declare_parameter('Kiw', 0.1)
        self.declare_parameter('Kdw', 0.02)
        self.declare_parameter('v_max', 0.306)
        self.declare_parameter('omega_max', 1.9)
        self.declare_parameter('integral_max_v', 0.5)
        self.declare_parameter('integral_max_w', 1.0)
        self.declare_parameter('control_rate', 30.0)
        self.declare_parameter('odom_topic', '/koopman_kf/odom')

        self.Kpv = self.get_parameter('Kpv').value
        self.Kiv = self.get_parameter('Kiv').value
        self.Kdv = self.get_parameter('Kdv').value
        self.Kpw = self.get_parameter('Kpw').value
        self.Kiw = self.get_parameter('Kiw').value
        self.Kdw = self.get_parameter('Kdw').value
        self.v_max = self.get_parameter('v_max').value
        self.w_max = self.get_parameter('omega_max').value
        self.int_max_v = self.get_parameter('integral_max_v').value
        self.int_max_w = self.get_parameter('integral_max_w').value
        rate = self.get_parameter('control_rate').value
        odom_topic = self.get_parameter('odom_topic').value

        # State
        self.ref_pose = None
        self.kf_pose = None
        self.int_e1 = 0.0
        self.int_ew = 0.0
        self.prev_e1 = 0.0
        self.prev_ew = 0.0
        self.prev_ref = None
        self.prev_ref_time = None

        # Subscribers
        self.sub_ref = self.create_subscription(
            PoseStamped, '/trajectory/reference', self.on_ref, 10)
        self.sub_kf = self.create_subscription(
            Odometry, odom_topic, self.on_kf, 10)

        # Publisher
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)

        # Timer
        self.dt = 1.0 / rate
        self.timer = self.create_timer(self.dt, self.control_loop)

        self.get_logger().info(
            f'PID controller started (Kanayama e1,e2,e3)\n'
            f'  Subscribing to: {odom_topic}')

    def on_ref(self, msg):
        xr = msg.pose.position.x
        yr = msg.pose.position.y
        _, _, tr = tf_transformations.euler_from_quaternion([
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w,
        ])

        t_now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        vr, wr = 0.0, 0.0
        if self.prev_ref is not None and self.prev_ref_time is not None:
            dt_ref = t_now - self.prev_ref_time
            if dt_ref > 0.001:
                dx = xr - self.prev_ref[0]
                dy = yr - self.prev_ref[1]
                vr = np.sqrt(dx**2 + dy**2) / dt_ref
                dtheta = angle_wrap(tr - self.prev_ref[2])
                wr = dtheta / dt_ref

        self.prev_ref = [xr, yr, tr]
        self.prev_ref_time = t_now
        self.ref_pose = [xr, yr, tr, vr, wr]

    def on_kf(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        _, _, theta = tf_transformations.euler_from_quaternion([
            msg.pose.pose.orientation.x, msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z, msg.pose.pose.orientation.w,
        ])
        self.kf_pose = [x, y, theta]

    def control_loop(self):
        if self.ref_pose is None or self.kf_pose is None:
            return

        xr, yr, tr, vr, wr = self.ref_pose
        x, y, theta = self.kf_pose

        # Kanayama error posture
        dx = xr - x
        dy = yr - y
        c, s = np.cos(theta), np.sin(theta)
        e1 = c * dx + s * dy
        e2 = -s * dx + c * dy
        e3 = angle_wrap(tr - theta)

        # PID on v channel
        self.int_e1 += e1 * self.dt
        self.int_e1 = np.clip(self.int_e1, -self.int_max_v, self.int_max_v)
        de1 = (e1 - self.prev_e1) / self.dt if self.dt > 0 else 0.0
        self.prev_e1 = e1
        v = vr * np.cos(e3) + self.Kpv * e1 + self.Kiv * self.int_e1 + self.Kdv * de1

        # PID on omega channel
        ew = e3 + e2
        self.int_ew += ew * self.dt
        self.int_ew = np.clip(self.int_ew, -self.int_max_w, self.int_max_w)
        dew = (ew - self.prev_ew) / self.dt if self.dt > 0 else 0.0
        self.prev_ew = ew
        omega = wr + self.Kpw * ew + self.Kiw * self.int_ew + self.Kdw * dew

        # Saturation with anti-windup
        if abs(v) > self.v_max:
            v = np.clip(v, -self.v_max, self.v_max)
            self.int_e1 -= e1 * self.dt
        if abs(omega) > self.w_max:
            omega = np.clip(omega, -self.w_max, self.w_max)
            self.int_ew -= ew * self.dt

        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(omega)
        self.pub_cmd.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = PIDController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cmd = Twist()
        node.pub_cmd.publish(cmd)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
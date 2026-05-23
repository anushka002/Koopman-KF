#!/usr/bin/env python3
"""
trajectory_node.py  Reference Trajectory Generator for TurtleBot4
===================================================================
Publishes reference pose on /trajectory/reference at 30 Hz.

Trajectories
------------
  circle       Circular arc, radius R, constant speed v0.
  lemniscate   Figure-8 (Bernoulli lemniscate), scale a, angular rate wl.
  square       Square with SHARP corners. The robot tracks straight-line
                segments between the four corners. Note: a PID controller
                will experience heading discontinuities at corners, which
                may cause integrator windup or overshoot. Tune accordingly.

Square trajectory design
------------------------
  side         side length (default 1.5 m)
  speed        constant forward speed along the path (default 0.15 m/s)

  The path is parameterised by arc-length s. Each period consists of:
    4 - straight segment  (length = side each)
  Total perimeter = 4 * side

  At each point the heading theta is the path tangent direction.
  omega = 0 during all segments (heading is piecewise-constant).

Parameters (ROS2)
-----------------
  type                  circle | lemniscate | square   (default: circle)
  circle_radius         [m]   (default 1.0)
  circle_speed          [m/s] (default 0.2)
  lemniscate_scale      [m]   (default 1.0)
  lemniscate_omega      [rad/s] (default 0.2)
  square_side           [m]   (default 1.5)
  square_speed          [m/s] (default 0.15)

  Note: square_corner_radius is accepted but ignored (sharp corners only).

Usage
-----
  ros2 run baseline_ekf_pkg trajectory_node --ros-args -p type:=square
  ros2 run baseline_ekf_pkg trajectory_node --ros-args -p type:=square \
      -p square_side:=1.5 -p square_speed:=0.15
"""

import math
import numpy as np

if not hasattr(np, 'float'):
    np.float = float

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
import tf_transformations


# ---------------------------------------------------------------------------
# Square path helper
# ---------------------------------------------------------------------------

def _build_square_segments(side: float):
    """
    Build the list of 4 straight-line path segments for one lap of the square.

    Returns a list of dicts, each describing one segment:
      type    : 'straight'
      length  : arc-length of this segment [m]
      x0, y0  : start point
      dx, dy  : unit tangent vector
      heading : path tangent angle [rad]

    The square starts at the bottom-left corner, heading right (+x).
    Corners: bottom-left  bottom-right  top-right  top-left  (back)
    """
    half = side / 2.0

    # Start at mid-bottom, heading right  consistent with former implementation
    # Corners in order: BR, TR, TL, BL
    starts = [
        (-half, -half),  # bottom-left   heading right
        ( half, -half),  # bottom-right  heading up
        ( half,  half),  # top-right     heading left
        (-half,  half),  # top-left      heading down
    ]
    headings = [0.0, math.pi / 2.0, math.pi, -math.pi / 2.0]

    segs = []
    for i in range(4):
        x0, y0 = starts[i]
        h = headings[i]
        segs.append({
            'type':    'straight',
            'length':  side,
            'x0':      x0,
            'y0':      y0,
            'dx':      math.cos(h),
            'dy':      math.sin(h),
            'heading': h,
        })
    return segs


def _square_pose_at_s(s_total: float, segs, perimeter: float):
    """
    Given arc-length s_total (wraps every perimeter), return (x, y, theta).
    theta is the path tangent direction (piecewise-constant for a square).
    """
    s = math.fmod(s_total, perimeter)
    if s < 0:
        s += perimeter

    for seg in segs:
        if s <= seg['length'] + 1e-9:
            frac = min(s / seg['length'], 1.0) if seg['length'] > 1e-9 else 0.0
            x = seg['x0'] + frac * seg['length'] * seg['dx']
            y = seg['y0'] + frac * seg['length'] * seg['dy']
            return x, y, seg['heading']
        s -= seg['length']

    # Fallback (numerical edge): return start of first segment
    seg = segs[0]
    return seg['x0'], seg['y0'], seg['heading']


# ---------------------------------------------------------------------------
# Trajectory node
# ---------------------------------------------------------------------------

class TrajectoryNode(Node):
    def __init__(self):
        super().__init__('trajectory_node')

        #  Parameters 
        self.declare_parameter('type',                  'circle')
        self.declare_parameter('circle_radius',         1.0)
        self.declare_parameter('circle_speed',          0.2)
        self.declare_parameter('lemniscate_scale',      1.0)
        self.declare_parameter('lemniscate_omega',      0.2)
        self.declare_parameter('square_side',           1.5)
        self.declare_parameter('square_corner_radius',  0.15)  # accepted, ignored
        self.declare_parameter('square_speed',          0.15)

        self.traj_type = self.get_parameter('type').value

        # Circle
        self.R  = self.get_parameter('circle_radius').value
        self.v0 = self.get_parameter('circle_speed').value

        # Lemniscate
        self.a  = self.get_parameter('lemniscate_scale').value
        self.wl = self.get_parameter('lemniscate_omega').value

        # Square
        sq_side       = self.get_parameter('square_side').value
        self.sq_speed = self.get_parameter('square_speed').value

        if self.traj_type == 'square':
            self._sq_segs      = _build_square_segments(sq_side)
            self._sq_perimeter = sum(seg['length'] for seg in self._sq_segs)
            self._sq_s         = 0.0   # current arc-length position

            self.get_logger().info(
                f'Square: side={sq_side:.2f} m, speed={self.sq_speed:.2f} m/s, '
                f'perimeter={self._sq_perimeter:.3f} m, '
                f'lap_time={self._sq_perimeter / self.sq_speed:.1f} s')

        #  Publisher + timer 
        self.pub   = self.create_publisher(PoseStamped, '/trajectory/reference', 10)
        self.timer = self.create_timer(1.0 / 30.0, self._publish_ref)
        self.t0    = self.get_clock().now().nanoseconds * 1e-9
        self._last_t = self.t0

        self.get_logger().info(f'Trajectory type: {self.traj_type}')

    # 
    def _publish_ref(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        t   = now - self.t0
        dt  = now - self._last_t
        self._last_t = now

        if self.traj_type == 'circle':
            xr, yr, tr = self._circle(t)

        elif self.traj_type == 'lemniscate':
            xr, yr, tr = self._lemniscate(t)

        elif self.traj_type == 'square':
            xr, yr, tr = self._square_step(dt)

        else:
            self.get_logger().warn(
                f'Unknown trajectory type "{self.traj_type}". '
                f'Valid: circle, lemniscate, square. Publishing zeros.')
            xr, yr, tr = 0.0, 0.0, 0.0

        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = float(xr)
        msg.pose.position.y = float(yr)
        q = tf_transformations.quaternion_from_euler(0.0, 0.0, float(tr))
        msg.pose.orientation.x = q[0]
        msg.pose.orientation.y = q[1]
        msg.pose.orientation.z = q[2]
        msg.pose.orientation.w = q[3]
        self.pub.publish(msg)

    #  Circle 
    def _circle(self, t: float):
        w   = self.v0 / self.R
        xr  = self.R * math.cos(w * t)
        yr  = self.R * math.sin(w * t)
        tr  = w * t + math.pi / 2.0
        return xr, yr, tr

    #  Lemniscate 
    def _lemniscate(self, t: float):
        xr  = self.a * math.sin(self.wl * t)
        yr  = (self.a / 2.0) * math.sin(2.0 * self.wl * t)
        dx  = self.a  * self.wl * math.cos(self.wl * t)
        dy  = self.a  * self.wl * math.cos(2.0 * self.wl * t)
        tr  = math.atan2(dy, dx)
        return xr, yr, tr

    #  Square (arc-length stepping) 
    def _square_step(self, dt: float):
        self._sq_s += self.sq_speed * max(dt, 0.0)
        xr, yr, tr = _square_pose_at_s(self._sq_s, self._sq_segs, self._sq_perimeter)
        return xr, yr, tr


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()


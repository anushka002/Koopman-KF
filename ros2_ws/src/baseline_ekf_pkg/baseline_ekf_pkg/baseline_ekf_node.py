#!/usr/bin/env python3
"""
baseline_ekf_node.py - Baseline EKF Localization Node for TurtleBot4
====================================================================
Platform : TurtleBot4 Lite (iRobot Create 3), ROS2 Humble
Sensors  : Wheel encoders (~31 Hz), IMU gyro (~34 Hz), LiDAR ICP (~7 Hz)
Paper    : Satav et al., "Koopman-Enhanced Kalman Filter for Real-Time
           Differential-Drive Robot Localization," submitted manuscript, 2026.

ROS2 topics:
  SUB  /wheel_ticks        irobot_create_msgs/WheelTicks
  SUB  /imu                sensor_msgs/Imu
  SUB  /icp_pose           geometry_msgs/PoseWithCovarianceStamped
  SUB  /mocap/pose         geometry_msgs/PoseStamped               (optional for NEES)

  PUB  /ekf/odom           nav_msgs/Odometry
  PUB  /ekf/pose           geometry_msgs/PoseWithCovarianceStamped
  PUB  /ekf/predicted_pose geometry_msgs/PoseWithCovarianceStamped
  PUB  /ekf/corrected_pose geometry_msgs/PoseWithCovarianceStamped
  PUB  /ekf/innovation     geometry_msgs/Vector3Stamped
  PUB  /ekf/nees           std_msgs/Float64

  TF   map -> odom

Notes:
  - This version adds debug instrumentation only.
  - EKF math is unchanged.
  - NEES is only published when a recent ground-truth pose is available.
"""

import math
import threading
import collections
from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from rclpy.duration import Duration
from rclpy.time import Time as RclpyTime

from builtin_interfaces.msg import Time
from geometry_msgs.msg import (
    PoseWithCovarianceStamped,
    PoseStamped,
    TransformStamped,
    Vector3Stamped,
)
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64
from tf2_ros import TransformBroadcaster, Buffer, TransformListener, TransformException

from irobot_create_msgs.msg import WheelTicks

if not hasattr(np, 'float'):
    np.float = float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def stamp_to_sec(stamp: Time) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def sec_to_stamp(t_sec: float) -> Time:
    msg = Time()
    msg.sec = int(t_sec)
    msg.nanosec = int((t_sec - msg.sec) * 1e9)
    return msg


def angle_wrap(a: float) -> float:
    """Wrap scalar angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def joseph_form(P: np.ndarray, K: np.ndarray,
                H: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Joseph form covariance update:
        P_new = (I - KH) P (I - KH)^T + K R K^T
    """
    n = P.shape[0]
    IKH = np.eye(n) - K @ H
    return IKH @ P @ IKH.T + K @ R @ K.T


def yaw_to_quat(theta: float) -> Tuple[float, float]:
    return math.sin(theta / 2.0), math.cos(theta / 2.0)


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def make_T(x: float, y: float, yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array([
        [c, -s, x],
        [s,  c, y],
        [0,  0, 1],
    ], dtype=float)


def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[0:2, 0:2]
    t = T[0:2, 2]
    T_inv = np.eye(3)
    T_inv[0:2, 0:2] = R.T
    T_inv[0:2, 2] = -R.T @ t
    return T_inv


def T_to_xyyaw(T: np.ndarray) -> Tuple[float, float, float]:
    x = float(T[0, 2])
    y = float(T[1, 2])
    yaw = math.atan2(T[1, 0], T[0, 0])
    return x, y, yaw


def pose_cov3_to_cov6(P3: np.ndarray) -> List[float]:
    cov6 = np.zeros(36, dtype=float)

    cov6[0] = P3[0, 0]
    cov6[1] = P3[0, 1]
    cov6[6] = P3[1, 0]
    cov6[7] = P3[1, 1]

    cov6[5] = P3[0, 2]
    cov6[30] = P3[2, 0]

    cov6[11] = P3[1, 2]
    cov6[31] = P3[2, 1]

    cov6[35] = P3[2, 2]

    return cov6.tolist()


# ---------------------------------------------------------------------------
# OOSM Buffer Entry
# ---------------------------------------------------------------------------

@dataclass
class BufferEntry:
    t: float
    x: np.ndarray
    P: np.ndarray
    u: np.ndarray
    dt: float


# ---------------------------------------------------------------------------
# EKF Node
# ---------------------------------------------------------------------------

class EKFNode(Node):
    """
    Extended Kalman Filter localization node for TurtleBot4.

    Prediction   : WheelTicks + IMU gyro complementary filter
    Correction   : LiDAR scan-to-map ICP pose with OOSM buffer
    TF output    : map -> odom
    State frame  : map
    Body frame   : base_link
    """

    WHEEL_RADIUS = 0.036
    WHEEL_SEP = 0.233
    TICKS_PER_REV = 508.8

    OOSM_BUF_SIZE = 20
    SYMMETRISE_EVERY = 50

    def __init__(self):
        super().__init__('baseline_ekf_node')

        self._declare_parameters()
        self._read_parameters()

        self._x = np.array([self.p_x0, self.p_y0, self.p_th0], dtype=float)
        self._P = np.diag([self.p_P0_pos, self.p_P0_pos, self.p_P0_th])

        self._lock = threading.Lock()
        self._buffer: collections.deque = collections.deque(maxlen=self.OOSM_BUF_SIZE)

        self._omega_gyro: float = 0.0
        self._last_enc_t: Optional[float] = None
        self._last_ticks_l: int = 0
        self._last_ticks_r: int = 0

        self._step_count: int = 0
        self._tf_warn_counter: int = 0

        # Optional GT for NEES
        self._gt_pose: Optional[np.ndarray] = None
        self._gt_stamp_sec: Optional[float] = None

        cg_enc = MutuallyExclusiveCallbackGroup()
        cg_imu = MutuallyExclusiveCallbackGroup()
        cg_icp = MutuallyExclusiveCallbackGroup()
        cg_gt = MutuallyExclusiveCallbackGroup()

        tb4_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(
            WheelTicks, '/wheel_ticks',
            self._encoder_cb, tb4_qos,
            callback_group=cg_enc,
        )

        self.create_subscription(
            Imu, '/imu',
            self._imu_cb, tb4_qos,
            callback_group=cg_imu,
        )

        self.create_subscription(
            PoseWithCovarianceStamped, '/icp_pose',
            self._icp_cb, 10,
            callback_group=cg_icp,
        )

        if self.p_enable_nees and self.p_ground_truth_topic:
            self.create_subscription(
                PoseStamped, self.p_ground_truth_topic,
                self._ground_truth_cb, 10,
                callback_group=cg_gt,
            )

        self._pub_odom = self.create_publisher(Odometry, '/ekf/odom', 10)
        self._pub_pose = self.create_publisher(PoseWithCovarianceStamped, '/ekf/pose', 10)

        self._pub_pred_pose = self.create_publisher(
            PoseWithCovarianceStamped, '/ekf/predicted_pose', 10)
        self._pub_corr_pose = self.create_publisher(
            PoseWithCovarianceStamped, '/ekf/corrected_pose', 10)
        self._pub_innovation = self.create_publisher(Vector3Stamped, '/ekf/innovation', 10)
        self._pub_nees = self.create_publisher(Float64, '/ekf/nees', 10)

        self._tf_broadcaster = TransformBroadcaster(self)
        self._tf_buffer = Buffer(cache_time=Duration(seconds=5.0))
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.get_logger().info(
            f'EKFNode started. '
            f'x0=({self.p_x0:.2f},{self.p_y0:.2f},{math.degrees(self.p_th0):.1f} deg) '
            f'alpha_cf={self.p_alpha:.2f}, '
            f'NEES={"on" if self.p_enable_nees else "off"}'
        )

    # -----------------------------------------------------------------------
    # Parameters
    # -----------------------------------------------------------------------

    def _declare_parameters(self):
        self.declare_parameter('x0', 0.0)
        self.declare_parameter('y0', 0.0)
        self.declare_parameter('theta0', 0.0)

        self.declare_parameter('P0_pos', 0.01)
        self.declare_parameter('P0_th', 0.01)

        self.declare_parameter('alpha1', 0.10)
        self.declare_parameter('alpha2', 0.005)
        self.declare_parameter('alpha3', 0.005)
        self.declare_parameter('alpha4', 0.10)

        self.declare_parameter('sigma_gyro_sq', 2.5e-5)
        self.declare_parameter('alpha_cf', 0.4)

        # Minimum process noise floor (prevents covariance collapse when v~=0)
        # q_min_pos: floor on x and y process noise variance per step (m^2)
        # q_min_th:  floor on heading process noise variance per step (rad^2)
        self.declare_parameter('q_min_pos', 1e-4)
        self.declare_parameter('q_min_th', 1e-5)

        self.declare_parameter('R_lidar_xy', 0.0025)
        self.declare_parameter('R_lidar_th', 9.0e-4)

        self.declare_parameter('enable_nees', False)
        self.declare_parameter('ground_truth_topic', '/mocap/pose')
        self.declare_parameter('ground_truth_max_age_sec', 0.10)

    def _read_parameters(self):
        self.p_x0 = self.get_parameter('x0').value
        self.p_y0 = self.get_parameter('y0').value
        self.p_th0 = self.get_parameter('theta0').value

        self.p_P0_pos = self.get_parameter('P0_pos').value
        self.p_P0_th = self.get_parameter('P0_th').value

        self.p_a1 = self.get_parameter('alpha1').value
        self.p_a2 = self.get_parameter('alpha2').value
        self.p_a3 = self.get_parameter('alpha3').value
        self.p_a4 = self.get_parameter('alpha4').value

        self.p_sg2 = self.get_parameter('sigma_gyro_sq').value
        self.p_alpha = self.get_parameter('alpha_cf').value

        # Q_min floor matrix - built once and reused every prediction step
        q_min_pos = self.get_parameter('q_min_pos').value
        q_min_th  = self.get_parameter('q_min_th').value
        self.p_Q_min = np.diag([q_min_pos, q_min_pos, q_min_th])

        rxy = self.get_parameter('R_lidar_xy').value
        rth = self.get_parameter('R_lidar_th').value
        self._R_default = np.diag([rxy, rxy, rth])

        self.p_enable_nees = bool(self.get_parameter('enable_nees').value)
        self.p_ground_truth_topic = str(self.get_parameter('ground_truth_topic').value)
        self.p_ground_truth_max_age_sec = float(
            self.get_parameter('ground_truth_max_age_sec').value)

    # -----------------------------------------------------------------------
    # Ground truth callback (optional, for NEES)
    # -----------------------------------------------------------------------

    def _ground_truth_cb(self, msg: PoseStamped):
        px = msg.pose.position.x
        py = msg.pose.position.y
        qx = msg.pose.orientation.x
        qy = msg.pose.orientation.y
        qz = msg.pose.orientation.z
        qw = msg.pose.orientation.w
        th = quat_to_yaw(qx, qy, qz, qw)

        with self._lock:
            self._gt_pose = np.array([px, py, th], dtype=float)
            self._gt_stamp_sec = stamp_to_sec(msg.header.stamp)

    # -----------------------------------------------------------------------
    # Debug publishers
    # -----------------------------------------------------------------------

    def _make_pose_msg(self, stamp_msg: Time, frame_id: str,
                       x: np.ndarray, P: np.ndarray) -> PoseWithCovarianceStamped:
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = stamp_msg
        msg.header.frame_id = frame_id
        msg.pose.pose.position.x = float(x[0])
        msg.pose.pose.position.y = float(x[1])
        msg.pose.pose.position.z = 0.0
        qz, qw = yaw_to_quat(float(x[2]))
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = float(qz)
        msg.pose.pose.orientation.w = float(qw)
        msg.pose.covariance = pose_cov3_to_cov6(P)
        return msg

    def _publish_predicted_pose(self, t_sec: float, x: np.ndarray, P: np.ndarray):
        stamp_msg = sec_to_stamp(t_sec)
        msg = self._make_pose_msg(stamp_msg, 'map', x, P)
        self._pub_pred_pose.publish(msg)

    def _publish_corrected_pose(self, t_sec: float, x: np.ndarray, P: np.ndarray):
        stamp_msg = sec_to_stamp(t_sec)
        msg = self._make_pose_msg(stamp_msg, 'map', x, P)
        self._pub_corr_pose.publish(msg)

    def _publish_innovation(self, t_sec: float, nu: np.ndarray):
        msg = Vector3Stamped()
        msg.header.stamp = sec_to_stamp(t_sec)
        msg.header.frame_id = 'map'
        msg.vector.x = float(nu[0])
        msg.vector.y = float(nu[1])
        msg.vector.z = float(nu[2])
        self._pub_innovation.publish(msg)

    def _publish_scalar(self, pub, value: float):
        msg = Float64()
        msg.data = float(value)
        pub.publish(msg)

    def _publish_nees_if_available(self, t_sec: float, x: np.ndarray, P: np.ndarray):
        if not self.p_enable_nees:
            return

        with self._lock:
            gt = None if self._gt_pose is None else self._gt_pose.copy()
            gt_stamp_sec = self._gt_stamp_sec

        if gt is None or gt_stamp_sec is None:
            return

        if abs(t_sec - gt_stamp_sec) > self.p_ground_truth_max_age_sec:
            return

        err = gt - x
        err[2] = angle_wrap(err[2])

        try:
            nees = float(err.T @ np.linalg.inv(P) @ err)
        except np.linalg.LinAlgError:
            return

        self._publish_scalar(self._pub_nees, nees)

    # -----------------------------------------------------------------------
    # IMU callback
    # -----------------------------------------------------------------------

    def _imu_cb(self, msg: Imu):
        with self._lock:
            self._omega_gyro = msg.angular_velocity.z

    # -----------------------------------------------------------------------
    # Encoder callback - prediction
    # -----------------------------------------------------------------------

    def _encoder_cb(self, msg: WheelTicks):
        t_now = stamp_to_sec(msg.header.stamp)

        with self._lock:
            if self._last_enc_t is None:
                self._last_enc_t = t_now
                self._last_ticks_l = msg.ticks_left
                self._last_ticks_r = msg.ticks_right
                return

            dt = t_now - self._last_enc_t
            if dt <= 1e-6:
                return

            metres_per_tick = (2.0 * math.pi * self.WHEEL_RADIUS / self.TICKS_PER_REV)
            d_l = (msg.ticks_left - self._last_ticks_l) * metres_per_tick
            d_r = (msg.ticks_right - self._last_ticks_r) * metres_per_tick

            self._last_enc_t = t_now
            self._last_ticks_l = msg.ticks_left
            self._last_ticks_r = msg.ticks_right

            v_enc = (d_r + d_l) / (2.0 * dt)
            omega_enc = (d_r - d_l) / (self.WHEEL_SEP * dt)

            alpha = self.p_alpha
            omega_f = (1.0 - alpha) * omega_enc + alpha * self._omega_gyro

            pre_snap = BufferEntry(
                t=t_now,
                x=self._x.copy(),
                P=self._P.copy(),
                u=np.array([v_enc, omega_f], dtype=float),
                dt=dt,
            )

            x_k, y_k, th_k = self._x
            alpha_k = th_k + 0.5 * omega_f * dt

            x_new = x_k + v_enc * dt * math.cos(alpha_k)
            y_new = y_k + v_enc * dt * math.sin(alpha_k)
            th_new = angle_wrap(th_k + omega_f * dt)

            self._x = np.array([x_new, y_new, th_new], dtype=float)

            F = np.array([
                [1.0, 0.0, -v_enc * dt * math.sin(alpha_k)],
                [0.0, 1.0,  v_enc * dt * math.cos(alpha_k)],
                [0.0, 0.0,  1.0],
            ], dtype=float)

            W = np.array([
                [dt * math.cos(alpha_k), -0.5 * v_enc * dt**2 * math.sin(alpha_k)],
                [dt * math.sin(alpha_k),  0.5 * v_enc * dt**2 * math.cos(alpha_k)],
                [0.0,                     dt],
            ], dtype=float)

            sv2 = self.p_a1 * v_enc**2 + self.p_a2 * omega_f**2
            sow2 = (
                (1.0 - alpha)**2
                * (self.p_a3 * v_enc**2 + self.p_a4 * omega_enc**2)
                + alpha**2 * self.p_sg2
            )
            Q_u = np.diag([sv2, sow2])
            Q = W @ Q_u @ W.T

            # FIX: Add minimum process noise floor to prevent covariance collapse.
            # When v~=0, the velocity-scaled Q->0 and P shrinks irreversibly.
            # Q_min keeps P alive so ICP corrections are not over-trusted
            # and NEES stays bounded.  Values tuned to ~10x below R_lidar.
            Q = Q + self.p_Q_min

            self._P = F @ self._P @ F.T + Q

            self._step_count += 1
            if self._step_count % self.SYMMETRISE_EVERY == 0:
                self._P = 0.5 * (self._P + self._P.T)

            self._buffer.append(pre_snap)

            x_pred = self._x.copy()
            P_pred = self._P.copy()

        self._publish_predicted_pose(t_now, x_pred, P_pred)
        self._publish(t_now)

    # -----------------------------------------------------------------------
    # ICP callback - correction with OOSM
    # -----------------------------------------------------------------------

    def _icp_cb(self, msg: PoseWithCovarianceStamped):
        t_scan = stamp_to_sec(msg.header.stamp)

        px = msg.pose.pose.position.x
        py = msg.pose.pose.position.y

        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w
        th = quat_to_yaw(qx, qy, qz, qw)

        z = np.array([px, py, th], dtype=float)

        cov6 = np.array(msg.pose.covariance, dtype=float).reshape(6, 6)
        sub = cov6[np.ix_([0, 1, 5], [0, 1, 5])]

        if np.any(sub != 0.0):
            R_icp = 0.5 * (sub + sub.T)
            R_icp[0, 0] = max(R_icp[0, 0], 1e-6)
            R_icp[1, 1] = max(R_icp[1, 1], 1e-6)
            R_icp[2, 2] = max(R_icp[2, 2], 1e-6)
        else:
            R_icp = self._R_default.copy()

        H = np.eye(3, dtype=float)

        with self._lock:
            if not self._buffer:
                x_past = self._x.copy()
                P_past = self._P.copy()
                future_steps: List[BufferEntry] = []
            else:
                best = min(self._buffer, key=lambda e: abs(e.t - t_scan))

                if abs(best.t - t_scan) > 0.65:
                    self.get_logger().warn(
                        f'ICP scan too old (|dt|={abs(best.t - t_scan):.3f}s > 0.65s). '
                        f'Increase OOSM_BUF_SIZE if this is frequent.'
                    )
                    return

                x_past = best.x.copy()
                P_past = best.P.copy()
                future_steps = [e for e in self._buffer if e.t > best.t]

            nu = z - x_past
            nu[2] = angle_wrap(nu[2])

            S = H @ P_past @ H.T + R_icp
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                self.get_logger().warn('Innovation covariance S is singular; skipping ICP update.')
                return

            K = P_past @ H.T @ S_inv

            x_corr = x_past + K @ nu
            x_corr[2] = angle_wrap(x_corr[2])

            P_corr = joseph_form(P_past, K, H, R_icp)

            x_now, P_now = self._forward_propagate(x_corr, P_corr, future_steps)

            self._x = x_now
            self._P = P_now

            x_corr_pub = self._x.copy()
            P_corr_pub = self._P.copy()

        self._publish_innovation(t_scan, nu)
        self._publish_corrected_pose(t_scan, x_corr_pub, P_corr_pub)
        self._publish_nees_if_available(t_scan, x_corr_pub, P_corr_pub)
        self._publish(t_scan)

    # -----------------------------------------------------------------------
    # OOSM forward re-propagation
    # -----------------------------------------------------------------------

    def _forward_propagate(
        self,
        x: np.ndarray,
        P: np.ndarray,
        steps: List[BufferEntry],
    ) -> Tuple[np.ndarray, np.ndarray]:
        alpha = self.p_alpha

        for entry in steps:
            v_e = float(entry.u[0])
            omf = float(entry.u[1])
            dt = entry.dt

            alpha_k = x[2] + 0.5 * omf * dt

            x = np.array([
                x[0] + v_e * dt * math.cos(alpha_k),
                x[1] + v_e * dt * math.sin(alpha_k),
                angle_wrap(x[2] + omf * dt),
            ], dtype=float)

            F = np.array([
                [1.0, 0.0, -v_e * dt * math.sin(alpha_k)],
                [0.0, 1.0,  v_e * dt * math.cos(alpha_k)],
                [0.0, 0.0,  1.0],
            ], dtype=float)

            W = np.array([
                [dt * math.cos(alpha_k), -0.5 * v_e * dt**2 * math.sin(alpha_k)],
                [dt * math.sin(alpha_k),  0.5 * v_e * dt**2 * math.cos(alpha_k)],
                [0.0,                     dt],
            ], dtype=float)

            omega_enc_approx = omf
            sv2 = self.p_a1 * v_e**2 + self.p_a2 * omf**2
            sow2 = (
                (1.0 - alpha)**2
                * (self.p_a3 * v_e**2 + self.p_a4 * omega_enc_approx**2)
                + alpha**2 * self.p_sg2
            )
            Q = W @ np.diag([sv2, sow2]) @ W.T
            Q = Q + self.p_Q_min  # FIX: same Q_min floor as in _encoder_cb
            P = F @ P @ F.T + Q

        return x, P

    # -----------------------------------------------------------------------
    # TF helper: publish map -> odom
    # -----------------------------------------------------------------------

    def _publish_map_to_odom_tf(self, stamp_msg: Time, x_map_base: float,
                                y_map_base: float, th_map_base: float):
        try:
            tf_odom_base = self._tf_buffer.lookup_transform(
                'odom',
                'base_link',
                RclpyTime.from_msg(stamp_msg),
                timeout=Duration(seconds=0.05),
            )
        except TransformException:
            try:
                tf_odom_base = self._tf_buffer.lookup_transform(
                    'odom',
                    'base_link',
                    RclpyTime(),
                    timeout=Duration(seconds=0.05),
                )
            except TransformException as ex:
                self._tf_warn_counter += 1
                if self._tf_warn_counter % 30 == 1:
                    self.get_logger().warn(
                        f'Cannot compute map->odom because odom->base_link is unavailable: {ex}'
                    )
                return

        tx = tf_odom_base.transform.translation.x
        ty = tf_odom_base.transform.translation.y
        qx = tf_odom_base.transform.rotation.x
        qy = tf_odom_base.transform.rotation.y
        qz = tf_odom_base.transform.rotation.z
        qw = tf_odom_base.transform.rotation.w
        th_odom_base = quat_to_yaw(qx, qy, qz, qw)

        T_map_base = make_T(x_map_base, y_map_base, th_map_base)
        T_odom_base = make_T(tx, ty, th_odom_base)
        T_map_odom = T_map_base @ inv_T(T_odom_base)

        x_map_odom, y_map_odom, th_map_odom = T_to_xyyaw(T_map_odom)
        qz_mo, qw_mo = yaw_to_quat(th_map_odom)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp_msg
        tf_msg.header.frame_id = 'map'
        tf_msg.child_frame_id = 'odom'
        tf_msg.transform.translation.x = float(x_map_odom)
        tf_msg.transform.translation.y = float(y_map_odom)
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation.x = 0.0
        tf_msg.transform.rotation.y = 0.0
        tf_msg.transform.rotation.z = float(qz_mo)
        tf_msg.transform.rotation.w = float(qw_mo)

        self._tf_broadcaster.sendTransform(tf_msg)

    # -----------------------------------------------------------------------
    # Main pose publishers
    # -----------------------------------------------------------------------

    def _publish(self, t_sec: float):
        with self._lock:
            x_pub = self._x.copy()
            P_pub = self._P.copy()

        stamp_msg = sec_to_stamp(t_sec)

        th = x_pub[2]
        qz, qw = yaw_to_quat(th)

        odom = Odometry()
        odom.header.stamp = stamp_msg
        odom.header.frame_id = 'map'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = float(x_pub[0])
        odom.pose.pose.position.y = float(x_pub[1])
        odom.pose.pose.position.z = 0.0
        odom.pose.pose.orientation.x = 0.0
        odom.pose.pose.orientation.y = 0.0
        odom.pose.pose.orientation.z = float(qz)
        odom.pose.pose.orientation.w = float(qw)
        odom.pose.covariance = pose_cov3_to_cov6(P_pub)
        self._pub_odom.publish(odom)

        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header = odom.header
        pose_msg.pose = odom.pose
        self._pub_pose.publish(pose_msg)

        self._publish_map_to_odom_tf(
            stamp_msg=stamp_msg,
            x_map_base=float(x_pub[0]),
            y_map_base=float(x_pub[1]),
            th_map_base=float(x_pub[2]),
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = EKFNode()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

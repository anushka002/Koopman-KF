#!/usr/bin/env python3
"""
koopman_kf_node.py - Koopman-KF with Input-Basis EDMD (5-element dictionary)
==============================================================================
Replaces the EKF prediction step with a learned bilinear Koopman model.
Everything else is IDENTICAL to baseline_ekf_node.py.
Paper: Satav et al., "Koopman-Enhanced Kalman Filter for Real-Time
Differential-Drive Robot Localization," submitted manuscript, 2026.

Dictionary: D_{5,t} = {1, x, y, cos(theta), sin(theta)}  [Rosenfelder 2025]
EDMD:       Input-basis method with K0, K1, K2             [Surana 2016]
            K_u = K0 + (v/v1)(K1-K0) + (w/w2)(K2-K0)

Loads: koopman_model.npz containing K0, K1, K2, Q_z, v1, omega2

Change vs previous version
---------------------------
Added Q_min floor to _koopman_predict (same as baseline EKF 2.6).
Without it, P collapses when v~=0 (stationary phases) because
K_u ~= K0 ~= I gives P_z_new = K0 P_z K0^T + Q_z, and if Q_z is
small the projection C P_z C^T shrinks without bound.
This made the Koopman filter more overconfident than the EKF,
contaminating any NEES comparison.
With the floor both filters have identical covariance behaviour
during stationary phases - any remaining difference is attributable
to the prediction model only.

ROS2 Topics:
  SUB  /wheel_ticks              (encoder ticks, ~31 Hz)
  SUB  /imu                      (IMU angular velocity, ~34 Hz)
  SUB  /icp_pose                 (LiDAR ICP correction, ~7 Hz)
  PUB  /koopman_kf/odom          (filtered odometry)
  PUB  /koopman_kf/pose          (filtered pose with covariance)
  PUB  /koopman_kf/predicted_pose
  PUB  /koopman_kf/corrected_pose
  PUB  /koopman_kf/innovation
  TF   map -> odom
"""

import math
import threading
import collections
from dataclasses import dataclass

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from rclpy.duration import Duration
from rclpy.time import Time as RclpyTime

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster, Buffer, TransformListener, TransformException
from irobot_create_msgs.msg import WheelTicks

if not hasattr(np, 'float'):
    np.float = float


# =====================================================================
# Utility functions (same as baseline EKF)
# =====================================================================

def stamp_to_sec(s):
    return s.sec + s.nanosec * 1e-9


def sec_to_stamp(t):
    m = Time()
    m.sec = int(t)
    m.nanosec = int((t - m.sec) * 1e9)
    return m


def angle_wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_T(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1]], dtype=float)


def inv_T(T):
    R = T[0:2, 0:2]
    t = T[0:2, 2]
    Ti = np.eye(3)
    Ti[0:2, 0:2] = R.T
    Ti[0:2, 2] = -R.T @ t
    return Ti


def T_to_xyyaw(T):
    return float(T[0, 2]), float(T[1, 2]), math.atan2(T[1, 0], T[0, 0])


def joseph_form(P, K, H, R):
    IKH = np.eye(P.shape[0]) - K @ H
    return IKH @ P @ IKH.T + K @ R @ K.T


def yaw_to_quat(th):
    return math.sin(th / 2), math.cos(th / 2)


def quat_to_yaw(qx, qy, qz, qw):
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))


def pose_cov3_to_cov6(P3):
    c = np.zeros(36)
    c[0]  = P3[0, 0]
    c[1]  = P3[0, 1]
    c[5]  = P3[0, 2]
    c[6]  = P3[1, 0]
    c[7]  = P3[1, 1]
    c[11] = P3[1, 2]
    c[30] = P3[2, 0]
    c[31] = P3[2, 1]
    c[35] = P3[2, 2]
    return c.tolist()


# =====================================================================
# Koopman lifting: D_{5,t} = {1, x, y, cos(theta), sin(theta)}
# =====================================================================

N_LIFTED = 5


def lift(x, y, theta):
    """Lift state to dictionary space."""
    return np.array([1.0, x, y, math.cos(theta), math.sin(theta)])


def lift_jacobian(theta):
    """L = dpsi/d(x,y,theta)  ^{5x3}"""
    return np.array([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, -math.sin(theta)],
        [0, 0,  math.cos(theta)],
    ])


def project(z):
    """Extract (x, y, theta) from lifted state z via atan2 reprojection."""
    return z[1], z[2], math.atan2(z[4], z[3])


def projection_jacobian(theta):
    """C = d(x,y,theta)/dz  ^{3x5}"""
    s, c = math.sin(theta), math.cos(theta)
    C = np.zeros((3, N_LIFTED))
    C[0, 1] = 1.0
    C[1, 2] = 1.0
    C[2, 3] = -s    # datan2(z4,z3)/dz3 = -sin(theta)
    C[2, 4] = c     # datan2(z4,z3)/dz4 =  cos(theta)
    return C


# =====================================================================
# OOSM Buffer Entry
# =====================================================================

@dataclass
class BufferEntry:
    t: float
    x: np.ndarray
    P: np.ndarray
    v: float
    omega: float
    dt: float


# =====================================================================
# Koopman-KF Node
# =====================================================================

class KoopmanKFNode(Node):

    WHEEL_RADIUS     = 0.036
    WHEEL_SEP        = 0.233
    TICKS_PER_REV    = 508.8
    OOSM_BUF_SIZE    = 20
    SYMMETRISE_EVERY = 50

    def __init__(self):
        super().__init__('koopman_kf_node')

        # -- Parameters ------------------------------------------------
        self.declare_parameter('model_path',   '')
        self.declare_parameter('alpha_cf',     0.4)
        self.declare_parameter('x0',           0.0)
        self.declare_parameter('y0',           0.0)
        self.declare_parameter('theta0',       0.0)
        self.declare_parameter('P0_pos',       0.01)
        self.declare_parameter('P0_th',        0.01)
        self.declare_parameter('R_lidar_xy',   0.0025)
        self.declare_parameter('R_lidar_th',   9.0e-4)
        # Q_min floor - SAME values as baseline EKF so covariance behaviour
        # is symmetric. Any NEES difference is then from the prediction
        # model, not from an asymmetric noise floor.
        self.declare_parameter('q_min_pos',    1e-4)
        self.declare_parameter('q_min_th',     1e-5)
        # Q_z inflation factor - accounts for Koopman generalisation error.
        # EDMD fits training data well (1-step theta RMSE < 0.5 deg) but the trained
        # model is evaluated on new trajectories (circle, lemniscate, square)
        # that are combinations of the training inputs. The interpolated K_u
        # has higher prediction error than the training residuals suggest,
        # so Q_z from training is too small. Inflating it by q_inflate makes
        # P grow appropriately, ICP corrections are trusted more, and the
        # jitter/oscillation is suppressed.
        # Start at 10.0 and adjust only after inspecting offline NEES.
        self.declare_parameter('q_inflate',    10.0)

        model_path    = self.get_parameter('model_path').value
        self.alpha_cf = self.get_parameter('alpha_cf').value

        rxy = self.get_parameter('R_lidar_xy').value
        rth = self.get_parameter('R_lidar_th').value
        self._R_default = np.diag([rxy, rxy, rth])

        q_min_pos = self.get_parameter('q_min_pos').value
        q_min_th  = self.get_parameter('q_min_th').value
        # Floor in the ORIGINAL 3D state space (applied after projection back)
        self._Q_min_x = np.diag([q_min_pos, q_min_pos, q_min_th])

        # Q_z inflation scalar
        self._q_inflate = float(self.get_parameter('q_inflate').value)

        # -- Load Koopman model ----------------------------------------
        if not model_path:
            self.get_logger().fatal('model_path parameter is required!')
            raise RuntimeError('No model_path provided')

        m = np.load(model_path)
        self.K0     = m['K0']
        self.K1     = m['K1']
        self.K2     = m['K2']
        self.Q_z    = m['Q_z']
        self.v1     = float(m['v1'])
        self.omega2 = float(m['omega2'])

        self.get_logger().info(
            f'Koopman model loaded from {model_path}\n'
            f'  K shape={self.K0.shape}, v1={self.v1}, omega2={self.omega2}\n'
            f'  Q_min_pos={q_min_pos:.2e}, Q_min_th={q_min_th:.2e}\n'
            f'  q_inflate={self._q_inflate:.1f}  (Q_z multiplier for generalisation error)')

        # -- State initialization --------------------------------------
        x0  = self.get_parameter('x0').value
        y0  = self.get_parameter('y0').value
        th0 = self.get_parameter('theta0').value
        self._x = np.array([x0, y0, th0], dtype=float)
        self._P = np.diag([
            self.get_parameter('P0_pos').value,
            self.get_parameter('P0_pos').value,
            self.get_parameter('P0_th').value,
        ])

        self._lock           = threading.Lock()
        self._buffer         = collections.deque(maxlen=self.OOSM_BUF_SIZE)
        self._omega_gyro     = 0.0
        self._last_enc_t     = None
        self._last_ticks_l   = 0
        self._last_ticks_r   = 0
        self._step_count     = 0
        self._tf_warn_counter = 0

        # -- Callback groups (thread-safe) -----------------------------
        cg_enc = MutuallyExclusiveCallbackGroup()
        cg_imu = MutuallyExclusiveCallbackGroup()
        cg_icp = MutuallyExclusiveCallbackGroup()

        tb4_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST, depth=10)

        # -- Subscribers -----------------------------------------------
        self.create_subscription(
            WheelTicks, '/wheel_ticks',
            self._encoder_cb, tb4_qos, callback_group=cg_enc)
        self.create_subscription(
            Imu, '/imu',
            self._imu_cb, tb4_qos, callback_group=cg_imu)
        self.create_subscription(
            PoseWithCovarianceStamped, '/icp_pose',
            self._icp_cb, 10, callback_group=cg_icp)

        # -- Publishers ------------------------------------------------
        self._pub_odom = self.create_publisher(
            Odometry, '/koopman_kf/odom', 10)
        self._pub_pose = self.create_publisher(
            PoseWithCovarianceStamped, '/koopman_kf/pose', 10)
        self._pub_pred_pose = self.create_publisher(
            PoseWithCovarianceStamped, '/koopman_kf/predicted_pose', 10)
        self._pub_corr_pose = self.create_publisher(
            PoseWithCovarianceStamped, '/koopman_kf/corrected_pose', 10)
        self._pub_innovation = self.create_publisher(
            Vector3Stamped, '/koopman_kf/innovation', 10)

        # -- TF --------------------------------------------------------
        self._tf_broadcaster = TransformBroadcaster(self)
        self._tf_buffer = Buffer(cache_time=Duration(seconds=5.0))
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.get_logger().info('Koopman-KF node started (D_5t, input-basis EDMD).')

    # =================================================================
    # IMU callback: prediction input only
    # =================================================================
    def _imu_cb(self, msg):
        with self._lock:
            self._omega_gyro = msg.angular_velocity.z

    # =================================================================
    # Koopman prediction step
    # =================================================================
    def _koopman_predict(self, x, P, v, omega):
        """
        One Koopman prediction step.
        Replaces the EKF's RK2 + Jacobian with exact linear Koopman.
        Returns (x_new, P_new) in original 3D state space.

        Covariance path:
          P (3x3) -> lift -> P_z (5x5, rank 3)
                  -> predict in lifted space: P_z_pred = K_u P_z K_u^T + Q_z
                  -> project back: P_new = C P_z_pred C^T  (3x3)
                  -> add Q_min floor (prevents collapse when v~0)
        """
        theta = x[2]

        # Step 1 - Lift state and covariance
        z   = lift(x[0], x[1], theta)
        L   = lift_jacobian(theta)
        P_z = L @ P @ L.T

        # Step 2 - Input-dependent Koopman matrix
        K_u = (self.K0
               + (v / self.v1)         * (self.K1 - self.K0)
               + (omega / self.omega2) * (self.K2 - self.K0))

        # Step 3 - Predict in lifted space (exact linear - no Jacobian)
        z_pred   = K_u @ z
        P_z_pred = K_u @ P_z @ K_u.T + self._q_inflate * self.Q_z

        # Step 4 - Project back to original state space via atan2
        x_new = np.array([
            z_pred[1],
            z_pred[2],
            math.atan2(z_pred[4], z_pred[3]),
        ])
        x_new[2] = angle_wrap(x_new[2])

        # Step 5 - Project covariance back to 3D
        C     = projection_jacobian(x_new[2])
        P_new = C @ P_z_pred @ C.T

        # Step 6 - Q_min floor (same as baseline EKF q_min_pos / q_min_th).
        # Prevents P from collapsing during stationary phases (v~=0, K_u~=K0~=I).
        # Without this the Koopman filter becomes MORE overconfident than EKF,
        # making any NEES comparison unfair.
        P_new = P_new + self._Q_min_x

        return x_new, P_new

    # =================================================================
    # Encoder callback (prediction at ~31 Hz)
    # =================================================================
    def _encoder_cb(self, msg):
        t_now = stamp_to_sec(msg.header.stamp)

        with self._lock:
            if self._last_enc_t is None:
                self._last_enc_t   = t_now
                self._last_ticks_l = msg.ticks_left
                self._last_ticks_r = msg.ticks_right
                return

            dt = t_now - self._last_enc_t
            if dt <= 1e-6:
                return

            mpt = 2.0 * math.pi * self.WHEEL_RADIUS / self.TICKS_PER_REV
            d_l = (msg.ticks_left  - self._last_ticks_l) * mpt
            d_r = (msg.ticks_right - self._last_ticks_r) * mpt
            self._last_enc_t   = t_now
            self._last_ticks_l = msg.ticks_left
            self._last_ticks_r = msg.ticks_right

            v_enc     = (d_r + d_l) / (2.0 * dt)
            omega_enc = (d_r - d_l) / (self.WHEEL_SEP * dt)
            omega_f   = ((1.0 - self.alpha_cf) * omega_enc
                         + self.alpha_cf * self._omega_gyro)

            # Save pre-prediction state for OOSM
            self._buffer.append(BufferEntry(
                t=t_now, x=self._x.copy(), P=self._P.copy(),
                v=v_enc, omega=omega_f, dt=dt))

            # Koopman predict
            self._x, self._P = self._koopman_predict(
                self._x, self._P, v_enc, omega_f)

            self._step_count += 1
            if self._step_count % self.SYMMETRISE_EVERY == 0:
                self._P = 0.5 * (self._P + self._P.T)

            x_pred = self._x.copy()
            P_pred = self._P.copy()

        self._pub_pred_pose.publish(
            self._make_pose_msg(sec_to_stamp(t_now), x_pred, P_pred))
        self._publish(t_now)

    # =================================================================
    # ICP correction (identical to baseline EKF)
    # =================================================================
    def _icp_cb(self, msg):
        t_scan = stamp_to_sec(msg.header.stamp)
        qx   = msg.pose.pose.orientation.x
        qy   = msg.pose.pose.orientation.y
        qz_q = msg.pose.pose.orientation.z
        qw   = msg.pose.pose.orientation.w
        z_obs = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            quat_to_yaw(qx, qy, qz_q, qw),
        ])

        cov6 = np.array(msg.pose.covariance).reshape(6, 6)
        sub  = cov6[np.ix_([0, 1, 5], [0, 1, 5])]
        if np.any(sub != 0.0):
            R_icp = 0.5 * (sub + sub.T)
            for i in range(3):
                R_icp[i, i] = max(R_icp[i, i], 1e-6)
        else:
            R_icp = self._R_default.copy()

        H     = np.eye(3)
        nu    = None
        S_inv = None

        with self._lock:
            if not self._buffer:
                x_past = self._x.copy()
                P_past = self._P.copy()
                future = []
            else:
                best = min(self._buffer, key=lambda e: abs(e.t - t_scan))
                if abs(best.t - t_scan) > 0.65:
                    return
                x_past = best.x.copy()
                P_past = best.P.copy()
                future = [e for e in self._buffer if e.t > best.t]

            nu    = z_obs - x_past
            nu[2] = angle_wrap(nu[2])

            S = H @ P_past @ H.T + R_icp
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                return

            K_gain    = P_past @ H.T @ S_inv
            x_corr    = x_past + K_gain @ nu
            x_corr[2] = angle_wrap(x_corr[2])
            P_corr    = joseph_form(P_past, K_gain, H, R_icp)

            # Re-propagate forward using Koopman (includes Q_min floor)
            for entry in future:
                x_corr, P_corr = self._koopman_predict(
                    x_corr, P_corr, entry.v, entry.omega)

            self._x = x_corr
            self._P = P_corr
            x_corr_pub = self._x.copy()
            P_corr_pub = self._P.copy()

        stamp = sec_to_stamp(t_scan)
        self._pub_corr_pose.publish(
            self._make_pose_msg(stamp, x_corr_pub, P_corr_pub))

        inn_msg = Vector3Stamped()
        inn_msg.header.stamp    = stamp
        inn_msg.header.frame_id = 'map'
        inn_msg.vector.x = float(nu[0])
        inn_msg.vector.y = float(nu[1])
        inn_msg.vector.z = float(nu[2])
        self._pub_innovation.publish(inn_msg)

        self._publish(t_scan)

    # =================================================================
    # Publishing helpers
    # =================================================================
    def _make_pose_msg(self, stamp, x, P):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp    = stamp
        msg.header.frame_id = 'map'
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

    def _publish_map_to_odom_tf(self, stamp_msg, x_map, y_map, th_map):
        try:
            tf_odom_base = self._tf_buffer.lookup_transform(
                'odom', 'base_link',
                RclpyTime.from_msg(stamp_msg),
                timeout=Duration(seconds=0.05))
        except TransformException:
            try:
                tf_odom_base = self._tf_buffer.lookup_transform(
                    'odom', 'base_link',
                    RclpyTime(),
                    timeout=Duration(seconds=0.05))
            except TransformException as ex:
                self._tf_warn_counter += 1
                if self._tf_warn_counter % 30 == 1:
                    self.get_logger().warn(f'Cannot compute map->odom: {ex}')
                return

        tx    = tf_odom_base.transform.translation.x
        ty    = tf_odom_base.transform.translation.y
        th_ob = quat_to_yaw(
            tf_odom_base.transform.rotation.x,
            tf_odom_base.transform.rotation.y,
            tf_odom_base.transform.rotation.z,
            tf_odom_base.transform.rotation.w)

        T_map_base  = make_T(x_map, y_map, th_map)
        T_odom_base = make_T(tx, ty, th_ob)
        T_map_odom  = T_map_base @ inv_T(T_odom_base)
        x_mo, y_mo, th_mo = T_to_xyyaw(T_map_odom)
        qz_mo, qw_mo = yaw_to_quat(th_mo)

        tf_msg = TransformStamped()
        tf_msg.header.stamp    = stamp_msg
        tf_msg.header.frame_id = 'map'
        tf_msg.child_frame_id  = 'odom'
        tf_msg.transform.translation.x = float(x_mo)
        tf_msg.transform.translation.y = float(y_mo)
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation.x = 0.0
        tf_msg.transform.rotation.y = 0.0
        tf_msg.transform.rotation.z = float(qz_mo)
        tf_msg.transform.rotation.w = float(qw_mo)
        self._tf_broadcaster.sendTransform(tf_msg)

    def _publish(self, t_sec):
        with self._lock:
            x_pub = self._x.copy()
            P_pub = self._P.copy()

        stamp    = sec_to_stamp(t_sec)
        qz_v, qw_v = yaw_to_quat(x_pub[2])

        odom = Odometry()
        odom.header.stamp    = stamp
        odom.header.frame_id = 'map'
        odom.child_frame_id  = 'base_link'
        odom.pose.pose.position.x    = float(x_pub[0])
        odom.pose.pose.position.y    = float(x_pub[1])
        odom.pose.pose.position.z    = 0.0
        odom.pose.pose.orientation.x = 0.0
        odom.pose.pose.orientation.y = 0.0
        odom.pose.pose.orientation.z = float(qz_v)
        odom.pose.pose.orientation.w = float(qw_v)
        odom.pose.covariance = pose_cov3_to_cov6(P_pub)
        self._pub_odom.publish(odom)

        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header = odom.header
        pose_msg.pose   = odom.pose
        self._pub_pose.publish(pose_msg)

        self._publish_map_to_odom_tf(
            stamp_msg=stamp,
            x_map=float(x_pub[0]),
            y_map=float(x_pub[1]),
            th_map=float(x_pub[2]))


# =====================================================================
# Entry point
# =====================================================================

def main(args=None):
    rclpy.init(args=args)
    node = KoopmanKFNode()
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

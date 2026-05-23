#!/usr/bin/env python3
"""
scan_to_map_icp_node.py  Scan-to-Map PL-ICP Localization for TurtleBot4
=========================================================================
Platform : TurtleBot4 Lite, ROS2 Humble, RPLIDAR A1
Publishes: /icp_pose  (geometry_msgs/PoseWithCovarianceStamped)
            header.stamp = SCAN ACQUISITION TIME (not ICP result time)
             This is critical for the EKF OOSM buffer to roll back correctly.
Paper    : Satav et al., "Koopman-Enhanced Kalman Filter for Real-Time
           Differential-Drive Robot Localization," submitted manuscript, 2026.

Frame convention:
  map -> odom -> base_link -> laser_frame
  RPLIDAR A1 on TurtleBot4 Lite is mounted 90 deg CCW (left-facing).
  The URDF laser_frame already encodes this offset, so when we read
  /scan the ranges are already in laser_frame coordinates.
  The node applies the +90 deg rotation manually because it works directly
  in Cartesian (x,y) scan coordinates.

ICP Algorithm: Point-to-Line ICP (PL-ICP)
  [Censi, IEEE ICRA 2008]  closed-form covariance, fast convergence
  in 2D line-rich indoor environments.

Map Source: Pre-built occupancy grid (.pgm + .yaml) from slam_toolbox.
  Loaded once at startup. Never updated during localization.
  [Thrun et al., Probabilistic Robotics, Ch. 7]

Literature:
  [1]  Thrun, Burgard, Fox  Probabilistic Robotics, MIT Press, 2005, Ch.7
  [2]  Barczyk et al.  IEEE TCST vol.23 no.6, 2015  (EKF+ICP+OptiTrack)
  [10] Censi  IEEE ICRA 2008  (PL-ICP + analytical covariance)
  [11] Hess et al.  IEEE ICRA 2016 (scan-to-submap matching)
  [9]  Marn et al.  IEEE/ASME Trans. Mechatronics vol.19 no.4, 2014
       (OOSM: header.stamp must carry SCAN acquisition time)
"""

import math
import yaml
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from PIL import Image

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, QoSReliabilityPolicy,
                        QoSHistoryPolicy, QoSDurabilityPolicy)

from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

# NumPy compatibility shim
if not hasattr(np, 'float'):
    np.float = float


# ---------------------------------------------------------------------------
# Map loader
# ---------------------------------------------------------------------------

def load_pgm_map(yaml_path: str):
    """
    Load a ROS-format occupancy grid map (PGM + YAML) produced by slam_toolbox.

    Returns
    -------
    map_points : np.ndarray, shape (N, 2)
        World-frame (x, y) coordinates of all occupied cells (obstacles).
    origin     : tuple (x0, y0, yaw)
        Map origin in world frame.
    resolution : float
        Metres per pixel.

    Map YAML keys used:
        image       path to .pgm relative to yaml_path directory
        resolution  metres/pixel
        origin      [x, y, yaw]  (lower-left corner of map image)
        occupied_thresh  cells with value < occupied_thresh * 255 are obstacles
        negate      whether pixel meaning is inverted
    """
    yaml_path = Path(yaml_path)
    with open(yaml_path, 'r') as f:
        meta = yaml.safe_load(f)

    pgm_path = yaml_path.parent / meta['image']
    img = np.array(Image.open(pgm_path))

    resolution = float(meta['resolution'])
    origin_xy  = meta['origin'][:2]          # [x0, y0]
    origin_yaw = float(meta['origin'][2]) if len(meta['origin']) > 2 else 0.0
    occ_thresh = float(meta.get('occupied_thresh', 0.65))
    negate     = int(meta.get('negate', 0))

    # ROS PGM convention: 0 = occupied (black), 255 = free (white)
    # After negate=0: pixel < (1-occ_thresh)*255   occupied
    if negate:
        occupied_mask = img > int(occ_thresh * 255)
    else:
        occupied_mask = img < int((1.0 - occ_thresh) * 255)

    # Convert pixel (row, col)  world (x, y)
    # ROS map: origin is BOTTOM-LEFT; image row 0 is TOP-LEFT  flip rows
    rows, cols = np.where(occupied_mask)
    h = img.shape[0]
    x_world = origin_xy[0] + (cols + 0.5) * resolution
    y_world = origin_xy[1] + (h - rows - 0.5) * resolution   # row flip

    map_points = np.stack([x_world, y_world], axis=1)
    return map_points, (origin_xy[0], origin_xy[1], origin_yaw), resolution


# ---------------------------------------------------------------------------
# PL-ICP core
# ---------------------------------------------------------------------------

def plicp_step(src: np.ndarray, map_pts: np.ndarray,
               map_tree: cKDTree, max_corr_dist: float):
    """
    One iteration of Point-to-Line ICP [Censi, ICRA 2008].

    Instead of point-to-point SVD, we compute the per-correspondence
    normal from local map geometry (two nearest neighbours) and minimise
    the point-to-line residual. This gives faster convergence on wall/
    corner-rich indoor maps.

    Parameters
    ----------
    src          : (N,2) scan points already in world frame (current estimate)
    map_pts      : (M,2) static map obstacle points
    map_tree     : pre-built cKDTree on map_pts
    max_corr_dist: discard correspondences farther than this (metres)

    Returns
    -------
    dtheta, dt   : incremental rotation (rad) and translation (2,) to apply
    inliers      : number of valid correspondences
    """
    # Find two nearest map neighbours for each scan point
    dists, idxs = map_tree.query(src, k=2, workers=1)

    # Keep only close-enough matches (both neighbours must be close)
    mask = dists[:, 0] < max_corr_dist
    if np.sum(mask) < 10:
        return 0.0, np.zeros(2), 0

    src_m  = src[mask]
    p1     = map_pts[idxs[mask, 0]]   # closest map point
    p2     = map_pts[idxs[mask, 1]]   # second closest  defines local line

    # Line normal (unit vector perpendicular to p1p2)
    seg  = p2 - p1
    seg_len = np.linalg.norm(seg, axis=1, keepdims=True) + 1e-9
    tang = seg / seg_len
    # normal = perpendicular to tangent (rotate 90 deg)
    nrm  = np.stack([-tang[:, 1], tang[:, 0]], axis=1)   # (N,2)

    # Point-to-line residual:  r_i = n_i  (src_i - p1_i)
    resid = np.sum(nrm * (src_m - p1), axis=1)   # (N,)

    # Linear approximation: for small d and dt
    # src_world  R(d) src_local + dt  where src_local = current world pos
    # Jacobian of residual w.r.t. [d, dt_x, dt_y]:
    #   J_i = [ n_i  (-y_i, x_i),  n_x_i,  n_y_i ]
    xi, yi = src_m[:, 0], src_m[:, 1]
    J = np.stack([
        nrm[:, 0] * (-yi) + nrm[:, 1] * xi,   # r/d
        nrm[:, 0],                               # r/dt_x
        nrm[:, 1]                                # r/dt_y
    ], axis=1)   # (N, 3)

    # Weighted least squares: (JJ)  = -Jr
    JtJ = J.T @ J
    Jtr = J.T @ resid
    try:
        delta = -np.linalg.solve(JtJ, Jtr)
    except np.linalg.LinAlgError:
        return 0.0, np.zeros(2), 0

    dtheta = delta[0]
    dt     = delta[1:3]
    return dtheta, dt, int(np.sum(mask))


def plicp_covariance(src: np.ndarray, map_pts: np.ndarray,
                     map_tree: cKDTree, max_corr_dist: float) -> np.ndarray:
    """
    Closed-form ICP covariance from [Censi, ICRA 2008], Eq. (10):

        _sm = (JJ) J diag(^2_scan) J (JJ)

    where ^2_scan  (0.02 m)^2  per-point range uncertainty of RPLIDAR A1.

    Returns 3-3 covariance in [x, y, ] order.
    """
    sigma_scan_sq = (0.02) ** 2   # RPLIDAR A1 range noise ~ 2 cm

    dists, idxs = map_tree.query(src, k=2, workers=1)
    mask = dists[:, 0] < max_corr_dist
    if np.sum(mask) < 10:
        # Return large default covariance on failure
        return np.diag([0.25, 0.25, 0.1])

    src_m = src[mask]
    p1    = map_pts[idxs[mask, 0]]
    p2    = map_pts[idxs[mask, 1]]
    seg   = p2 - p1
    tang  = seg / (np.linalg.norm(seg, axis=1, keepdims=True) + 1e-9)
    nrm   = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    xi, yi = src_m[:, 0], src_m[:, 1]
    J = np.stack([
        nrm[:, 0] * (-yi) + nrm[:, 1] * xi,
        nrm[:, 0],
        nrm[:, 1]
    ], axis=1)   # (N,3)   columns: [d, dx, dy]

    JtJ = J.T @ J
    try:
        JtJ_inv = np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        return np.diag([0.25, 0.25, 0.1])

    #  = (JJ)  (^2JJ)  (JJ)  = ^2  (JJ)
    Sigma_thdxdy = sigma_scan_sq * JtJ_inv   # 3-3  in [d, dx, dy] order

    # Reorder to [dx, dy, d] to match our EKF state convention [x, y, ]
    perm = [1, 2, 0]
    Sigma = Sigma_thdxdy[np.ix_(perm, perm)]
    return Sigma


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class ScanToMapICPNode(Node):
    """
    Scan-to-Map PL-ICP localization node.

    Inputs
    ------
    /scan               sensor_msgs/LaserScan  (RPLIDAR A1, ~7 Hz on TB4 Lite)

    Outputs
    -------
    /icp_pose           geometry_msgs/PoseWithCovarianceStamped
                        header.stamp = SCAN ACQUISITION TIME   critical for OOSM
                        covariance = Censi analytical covariance [Censi 2008]
    TF: map  icp_base_link   (for RViz visualisation)

    Frame transforms applied here
    ------------------------------
    Step 1  laser_frame  base_link:
        The RPLIDAR A1 on TurtleBot4 Lite sits 90 deg CCW from base_link x-axis.
        We rotate every scan point by +90 deg (R_lidar_to_base) before any
        pose transform. This matches the TurtleBot4 URDF laser-frame convention.
        R_offset = [[0, -1], [1, 0]]   (rotate CCW 90 deg)

    Step 2  base_link  map:
        Apply the current robot pose estimate (x, y, ) as SE(2) transform.
        p_map = R()  p_base + [x, y]

    NOTE  STANDALONE ICP MODE
    --------------------------
    This node is intentionally standalone and does NOT subscribe to EKF or
    Koopman odometry for initialisation. It starts from (x0, y0, theta0),
    defaulting to (0, 0, 0), and thereafter uses its own previous ICP pose
    as the warm-start for the next scan.
    """

    # RPLIDAR A1 mounting offset from the TurtleBot4 URDF laser-frame convention.
    LIDAR_OFFSET_RAD = math.pi / 2.0   # +90 deg CCW

    def __init__(self):
        super().__init__('scan_to_map_icp_node')

        # -------------------------------------------------------------------
        # Parameters
        # -------------------------------------------------------------------
        self.declare_parameter('map_yaml',       '')
        self.declare_parameter('max_iterations', 30)
        self.declare_parameter('tolerance',      1e-5)
        self.declare_parameter('max_corr_dist',  0.3)
        self.declare_parameter('min_inliers',    80)
        self.declare_parameter('min_fitness',    0.45)
        self.declare_parameter('downsample',     2)
        self.declare_parameter('range_min',      0.15)
        self.declare_parameter('range_max',      8.0)

        self.declare_parameter('x0', 0.0)
        self.declare_parameter('y0', 0.0)
        self.declare_parameter('theta0', 0.0)

        map_yaml       = self.get_parameter('map_yaml').value
        self.max_iter  = self.get_parameter('max_iterations').value
        self.tol       = self.get_parameter('tolerance').value
        self.max_cd    = self.get_parameter('max_corr_dist').value
        self.min_inl   = self.get_parameter('min_inliers').value
        self.min_fit   = self.get_parameter('min_fitness').value
        self.ds        = self.get_parameter('downsample').value
        self.rmin      = self.get_parameter('range_min').value
        self.rmax      = self.get_parameter('range_max').value

        self.init_x     = float(self.get_parameter('x0').value)
        self.init_y     = float(self.get_parameter('y0').value)
        self.init_theta = float(self.get_parameter('theta0').value)

        # -------------------------------------------------------------------
        # Load pre-built static map [Thrun et al., Ch.7]
        # -------------------------------------------------------------------
        if not map_yaml:
            self.get_logger().fatal('map_yaml parameter is required!')
            raise RuntimeError('No map_yaml provided.')

        self.get_logger().info(f'Loading map from: {map_yaml}')
        self._map_pts, self._map_origin, self._map_res = load_pgm_map(map_yaml)
        self._map_tree = cKDTree(self._map_pts)
        self.get_logger().info(
            f'Map loaded: {len(self._map_pts)} occupied cells, '
            f'res={self._map_res:.3f} m/px')

        # -------------------------------------------------------------------
        # CHANGE 3:
        # State: robot pose in map frame is now initialised directly from
        # parameters, so the node is standalone from startup.
        # -------------------------------------------------------------------
        self._x:     float = self.init_x
        self._y:     float = self.init_y
        self._theta: float = self.init_theta
        self._pose_initialised = True

        # -------------------------------------------------------------------
        # QoS matching RPLIDAR A1 publisher (BEST_EFFORT)
        # Keep the same laser-frame convention used when loading scans.
        # -------------------------------------------------------------------
        lidar_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5)

        # -------------------------------------------------------------------
        # Subscriptions
        # -------------------------------------------------------------------
        self.create_subscription(
            LaserScan, '/scan',
            self._scan_cb, lidar_qos)

        # -------------------------------------------------------------------
        # CHANGE 4:
        # Removed /ekf/odom subscription completely.
        # The node is now standalone and uses its own internal pose estimate
        # from startup onward.
        # -------------------------------------------------------------------

        # -------------------------------------------------------------------
        # Publishers
        # -------------------------------------------------------------------
        self._pub_pose = self.create_publisher(
            PoseWithCovarianceStamped, '/icp_pose', 10)

        self._pub_odom = self.create_publisher(
            Odometry, '/icp/odom', 10)

        self._tf_broadcaster = TransformBroadcaster(self)

        self.get_logger().info(
            'ScanToMapICPNode ready. '
            f'ICP: max_iter={self.max_iter} tol={self.tol} '
            f'max_corr_dist={self.max_cd}m')

        # -------------------------------------------------------------------
        # CHANGE 5:
        # Added explicit log message showing standalone startup pose.
        # -------------------------------------------------------------------
        self.get_logger().info(
            'Standalone ICP mode enabled: '
            f'starting from x0={self._x:.3f}, y0={self._y:.3f}, '
            f'theta0={math.degrees(self._theta):.1f} deg')

    # -----------------------------------------------------------------------
    # Main scan callback
    # -----------------------------------------------------------------------

    def _scan_cb(self, msg: LaserScan):
        """
        Process one LaserScan message through PL-ICP [Censi, ICRA 2008].

        IMPORTANT: We record t_scan = msg.header.stamp (scan ACQUISITION time)
        and embed it in the output PoseWithCovarianceStamped header. The EKF
        node uses this timestamp to look up the correct historical state in its
        OOSM buffer for rollback-correct-repropagate [Marn et al., 2014].
        """
        # Scan acquisition timestamp  do NOT change to now()
        t_scan = msg.header.stamp

        if not self._pose_initialised:
            # Can't do ICP without an initial pose seed
            return

        # 1. Convert scan ranges  2D Cartesian in LASER frame
        pts_laser = self._scan_to_laser_frame(msg)
        if pts_laser is None or len(pts_laser) < self.min_inl:
            return

        # 2. Downsample (every self.ds-th point)
        pts_laser = pts_laser[::self.ds]
        if len(pts_laser) < self.min_inl // self.ds:
            return

        # 3. Transform to world frame using current pose estimate
        #    Step A: laser_frame  base_link (+90 deg CCW offset)
        #    Step B: base_link    map       (robot pose SE(2))
        pts_world = self._to_world(pts_laser, self._x, self._y, self._theta)

        # 4. Run PL-ICP
        x_icp, y_icp, th_icp, inliers, fitness = self._run_plicp(
            pts_laser, self._x, self._y, self._theta)

        if inliers < self.min_inl:
            self.get_logger().warn(
                f'ICP: too few inliers ({inliers}), skipping correction.')
            return

        if fitness < self.min_fit:
            self.get_logger().warn(
                f'ICP: low fitness ({fitness:.3f}), skipping correction.')
            return

        # 5. Update pose estimate
        self._x     = x_icp
        self._y     = y_icp
        self._theta = th_icp

        # 6. Compute analytical covariance [Censi, ICRA 2008]
        pts_world_final = self._to_world(pts_laser, x_icp, y_icp, th_icp)
        Sigma = plicp_covariance(
            pts_world_final, self._map_pts, self._map_tree, self.max_cd)

        # 7. Publish PoseWithCovarianceStamped
        #    header.stamp = SCAN ACQUISITION TIME  [Marn 2014 OOSM requirement]
        self._publish_pose(t_scan, x_icp, y_icp, th_icp, Sigma)
        self._publish_odom(t_scan, x_icp, y_icp, th_icp, Sigma)
        self._publish_tf(t_scan, x_icp, y_icp, th_icp)

        # Logging
        if not hasattr(self, '_log_count'):
            self._log_count = 0
        self._log_count += 1
        if self._log_count % 10 == 0:
            self.get_logger().info(
                f'ICP pose: ({x_icp:.3f}, {y_icp:.3f}, '
                f'{math.degrees(th_icp):.1f} deg) '
                f'fit={fitness:.3f} inliers={inliers}')

    # -----------------------------------------------------------------------
    # PL-ICP solver
    # -----------------------------------------------------------------------

    def _run_plicp(self, pts_laser: np.ndarray,
                   x0: float, y0: float, th0: float):
        """
        Iterative PL-ICP [Censi, ICRA 2008].

        The pose (x, y, ) is updated incrementally each iteration.
        The CRITICAL FIX (from reference node) is maintained: we apply the
        incremental correction to the POSE ESTIMATE, not back-project it
        into scan space. This keeps the optimisation in the global (map)
        frame throughout.

        Returns: (x, y, theta, inliers, fitness)
        """
        x, y, theta = x0, y0, th0

        for i in range(self.max_iter):
            # Transform scan to world using current pose estimate
            pts_world = self._to_world(pts_laser, x, y, theta)

            # One PL-ICP step
            dtheta, dt, inliers = plicp_step(
                pts_world, self._map_pts, self._map_tree, self.max_cd)

            # Apply correction in the global map frame.
            theta = math.atan2(math.sin(theta + dtheta),
                               math.cos(theta + dtheta))
            x += dt[0]
            y += dt[1]

            # Convergence check
            change = math.sqrt(dt[0]**2 + dt[1]**2 + (0.5 * dtheta)**2)
            if change < self.tol:
                break

        # Fitness = fraction of scan points matched within max_corr_dist
        pts_world_final = self._to_world(pts_laser, x, y, theta)
        dists, _ = self._map_tree.query(pts_world_final)
        fitness  = float(np.sum(dists < self.max_cd)) / len(pts_world_final)

        return x, y, theta, inliers, fitness

    # -----------------------------------------------------------------------
    # Frame transform helpers
    # -----------------------------------------------------------------------

    def _scan_to_laser_frame(self, msg: LaserScan):
        """
        Convert LaserScan ranges  2D Cartesian points in laser_frame.
        Filters: range_min < r < range_max, non-finite values removed.
        """
        n = len(msg.ranges)
        angles = (msg.angle_min
                  + np.arange(n, dtype=float) * msg.angle_increment)
        ranges = np.asarray(msg.ranges, dtype=float)

        mask = (np.isfinite(ranges)
                & (ranges > self.rmin)
                & (ranges < self.rmax))

        if np.sum(mask) < self.min_inl:
            return None

        x = ranges[mask] * np.cos(angles[mask])
        y = ranges[mask] * np.sin(angles[mask])
        return np.stack([x, y], axis=1)   # (N, 2) in laser_frame

    def _to_world(self, pts_laser: np.ndarray,
                  x: float, y: float, theta: float) -> np.ndarray:
        """
        Transform (N,2) points from laser_frame to world/map frame.

        Two-step transform (confirmed by reference node + TurtleBot4 URDF):

        Step 1  laser_frame  base_link
            The RPLIDAR A1 is mounted +90 deg CCW from base_link x-axis.
            R_offset = [[cos90, -sin90], [sin90, cos90]] = [[0,-1],[1,0]]
            p_base = R_offset  p_laser

        Step 2  base_link  map
            Standard SE(2) transform using robot pose:
            p_map = R()  p_base + [x, y]
        """
        # Step 1: laser_frame  base_link  (+90 deg CCW)
        c_off = math.cos(self.LIDAR_OFFSET_RAD)   #  0
        s_off = math.sin(self.LIDAR_OFFSET_RAD)   # +1
        R_off = np.array([[c_off, -s_off],
                          [s_off,  c_off]])
        pts_base = pts_laser @ R_off.T             # (N,2)

        # Step 2: base_link  map  (robot pose SE(2))
        c, s = math.cos(theta), math.sin(theta)
        R    = np.array([[c, -s],
                         [s,  c]])
        pts_map = pts_base @ R.T + np.array([x, y])
        return pts_map   # (N,2)

    # -----------------------------------------------------------------------
    # Publishers
    # -----------------------------------------------------------------------

    def _publish_pose(self, stamp, x, y, theta, Sigma):
        """
        Publish PoseWithCovarianceStamped on /icp_pose.

        header.stamp = SCAN ACQUISITION TIME (not now()).
        This is the OOSM contract with the EKF node [Marn et al., 2014]:
        the EKF must use this timestamp  not the arrival time of this
        message  when looking up which historical buffer entry to correct.

        frame_id = 'map'  (ICP result is always in the pre-built map frame)
        """
        msg = PoseWithCovarianceStamped()
        msg.header.stamp    = stamp          #  scan acquisition time, NOT now()
        msg.header.frame_id = 'map'

        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.position.z = 0.0

        # Yaw  quaternion
        msg.pose.pose.orientation.z = math.sin(theta / 2.0)
        msg.pose.pose.orientation.w = math.cos(theta / 2.0)
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0

        # Pack 3-3 [x,y,] covariance into 6-6 ROS covariance array
        # Layout: (x,y,z,roll,pitch,yaw)  indices 0,1,5 for (x,y,yaw)
        cov = [0.0] * 36
        cov[0]  = float(Sigma[0, 0])   # ^2_xx
        cov[1]  = float(Sigma[0, 1])   # ^2_xy
        cov[5]  = float(Sigma[0, 2])   # ^2_x_yaw
        cov[6]  = float(Sigma[1, 0])   # ^2_yx
        cov[7]  = float(Sigma[1, 1])   # ^2_yy
        cov[11] = float(Sigma[1, 2])   # ^2_y_yaw
        cov[30] = float(Sigma[2, 0])   # ^2_yaw_x
        cov[31] = float(Sigma[2, 1])   # ^2_yaw_y
        cov[35] = float(Sigma[2, 2])   # ^2_yaw_yaw
        msg.pose.covariance = cov

        self._pub_pose.publish(msg)

    def _publish_odom(self, stamp, x, y, theta, Sigma):
        """Publish nav_msgs/Odometry on /icp/odom (for RViz visualisation)."""
        msg = Odometry()
        msg.header.stamp    = stamp
        msg.header.frame_id = 'map'
        msg.child_frame_id  = 'base_link'

        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(theta / 2.0)
        msg.pose.pose.orientation.w = math.cos(theta / 2.0)

        cov = [0.0] * 36
        cov[0]  = float(Sigma[0, 0])
        cov[7]  = float(Sigma[1, 1])
        cov[35] = float(Sigma[2, 2])
        msg.pose.covariance = cov

        self._pub_odom.publish(msg)

    def _publish_tf(self, stamp, x, y, theta):
        """
        Broadcast TF: map  icp_base_link
        Uses a separate child_frame_id to avoid conflicting with the EKF TF.
        In RViz, add a RobotModel with tf_prefix or use the /icp/odom topic
        directly.
        """
        t = TransformStamped()
        t.header.stamp    = stamp
        t.header.frame_id = 'map'
        t.child_frame_id  = 'icp_base_link'

        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = 0.0
        t.transform.rotation.z    = math.sin(theta / 2.0)
        t.transform.rotation.w    = math.cos(theta / 2.0)

        self._tf_broadcaster.sendTransform(t)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = ScanToMapICPNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()


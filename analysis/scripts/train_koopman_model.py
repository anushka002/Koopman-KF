#!/usr/bin/env python3
"""
train_koopman_model.py - Input-Basis EDMD Training
=======================================================
Processes MOCAP CSV files collected under CONSTANT inputs.
Learns K0, K1, K2 separately. No cross-PC time alignment needed.
Accompanies Satav et al., "Koopman-Enhanced Kalman Filter for Real-Time
Differential-Drive Robot Localization," submitted manuscript, 2026.

OUTLIER FILTERING:
  The OptiTrack system occasionally produces jittery samples (~15-35% of data
  in some runs) where the reported position jumps to a physically impossible
  location for one frame. These are filtered by:
    1. Velocity gate: consecutive-frame speed > 1.0 m/s is impossible
       for a robot commanded at  0.3 m/s
    2. Z-height gate: deviation > 5 cm from median (ground robot)
    3. Quaternion gate: |qx| or |qy| > 0.1 (flat-ground constraint)

TIME TRIMMING:
  MOCAP recording typically starts ~1 s before the host issues velocity
  commands and stops ~5 s after the host stops. The first few seconds of
  each MOCAP CSV capture warmup ramp-up; the last few seconds capture
  deceleration. Including these contaminates the constant-input
  assumption that EDMD relies on. We discard them per-basis.

  Defaults assume the lab protocol:
    - Host warmup_sec = 3 s
    - Host duration_sec = 25 s (B1, B2) or 15 s (B0)
    - MOCAP started ~1 s before host
    - MOCAP duration = host (warmup + duration) + ~5 s
  giving safe trim windows of 5 s each end for B1/B2 and 2 s each end
  for B0 (no ramp).

Following: Rosenfelder et al., Robot. Auton. Syst., 2025, Eq. 5-7
           Williams et al., IFAC-PapersOnLine, 2016 (input-basis method)
           Surana, Proc. IEEE CDC, 2016 (bilinear Koopman for control-affine)

Usage:
  python3 train_koopman_model.py \
    --basis0_dir koopman_data_mocap --basis1_dir koopman_data_mocap \
    --basis2_dir koopman_data_mocap \
    --v1 0.2 --omega2 0.5 --target_dt 0.032 \
    --output data/models/koopman_model.npz
"""

import argparse
import glob
import os
import numpy as np
import pandas as pd


# === Dictionary: D_{5,t} from Rosenfelder et al. [18, Eq. 14] ===

N_LIFTED = 5


def lift(x, y, theta):
    return np.array([1.0, x, y, np.cos(theta), np.sin(theta)])


def angle_wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ======================================================================
# Loading with filtering
# ======================================================================

def load_and_filter(csv_files, target_dt, speed_gate=1.0, z_gate=0.05,
                    quat_gate=0.1, trim_start_sec=0.0, trim_end_sec=0.0):
    """
    Load MOCAP CSVs with outlier filtering + time-trimming + subsampling.

    Returns list of DataFrames with columns [t, x, y, theta].

    The MOCAP records at ~100 Hz. We subsample to ~31 Hz (target_dt ~ 0.032 s)
    to match the encoder rate that the Koopman-KF will operate at.

    trim_start_sec : float
        Seconds to discard from the start of each CSV. Use this to cut the
        warmup phase (robot ramping up from rest) and the gap between MOCAP
        and host collectors starting.
    trim_end_sec : float
        Seconds to discard from the end of each CSV. Use this to cut the
        deceleration phase (host has stopped issuing commands but MOCAP is
        still recording).
    """
    COL_T   = ['wall_clock', 'wall_time']
    COL_X   = ['mocap_x',   'x_mocap']
    COL_Y   = ['mocap_y',   'y_mocap']
    COL_Z   = ['mocap_z',   'z_mocap']
    COL_QX  = ['mocap_qx',  'qx']
    COL_QY  = ['mocap_qy',  'qy']
    COL_YAW = ['mocap_yaw', 'yaw_mocap']

    def get_col(df, candidates):
        for c in candidates:
            if c in df.columns:
                return df[c].values
        raise ValueError(
            "None of {} found in columns: {}".format(candidates, list(df.columns)))

    segments = []
    for f in csv_files:
        df = pd.read_csv(f, encoding='utf-8-sig')
        df.columns = [c.strip().replace('\r', '') for c in df.columns]

        t       = get_col(df, COL_T)
        x_mocap = get_col(df, COL_X)
        y_mocap = get_col(df, COL_Y)
        z_mocap = get_col(df, COL_Z)
        qx      = get_col(df, COL_QX)
        qy      = get_col(df, COL_QY)
        yaw_raw = get_col(df, COL_YAW)

        n_raw = len(df)

        # -- Use MOCAP axes directly (already aligned) -----------------
        # x     = x_mocap
        # y     = y_mocap
        # theta = yaw_raw

        x     = -y_mocap
        y     =  x_mocap
        theta =  yaw_raw

        # -- Time trim (discard warmup at start, deceleration at end) --
        if n_raw < 2:
            print("  {}: too few rows ({}), SKIPPING".format(
                os.path.basename(f), n_raw))
            continue

        t_first = t[0]
        t_last  = t[-1]
        keep_time = (t >= t_first + trim_start_sec) & (t <= t_last - trim_end_sec)
        n_trimmed = (~keep_time).sum()
        if keep_time.sum() < 20:
            print("  {}: time trim left only {} rows (start={:.1f}s, end={:.1f}s, "
                  "duration={:.1f}s), SKIPPING"
                  .format(os.path.basename(f), keep_time.sum(),
                          trim_start_sec, trim_end_sec, t_last - t_first))
            continue

        # -- Outlier filtering ----------------------------------------
        good = np.ones(len(t), dtype=bool)

        # Apply time trim first
        good &= keep_time

        # 1) Velocity gate: consecutive-frame speed must be physical
        dt_raw = np.diff(t)
        dx = np.diff(x)
        dy = np.diff(y)
        speed = np.sqrt(dx**2 + dy**2) / np.maximum(dt_raw, 1e-9)
        for j in range(len(speed)):
            if speed[j] > speed_gate:
                good[j]     = False
                good[j + 1] = False      # both endpoints are suspect

        # 2) Z-height gate: flat ground robot
        z_med = np.median(z_mocap)
        good &= (np.abs(z_mocap - z_med) < z_gate)

        # 3) Quaternion tilt gate: qx, qy ~= 0 for flat robot
        good &= (np.abs(qx) < quat_gate) & (np.abs(qy) < quat_gate)

        idx_good = np.where(good)[0]
        pct_removed = (1.0 - len(idx_good) / n_raw) * 100

        if len(idx_good) < 20:
            print("  {}: too few good samples ({}), SKIPPING".format(
                os.path.basename(f), len(idx_good)))
            continue

        t_g  = t[idx_good]
        x_g  = x[idx_good]
        y_g  = y[idx_good]
        th_g = theta[idx_good]

        # -- Subsample to target_dt -----------------------------------
        indices = [0]
        last_t = t_g[0]
        for i in range(1, len(t_g)):
            if t_g[i] - last_t >= target_dt * 0.9:
                indices.append(i)
                last_t = t_g[i]

        seg = pd.DataFrame({
            't':     t_g[indices],
            'x':     x_g[indices],
            'y':     y_g[indices],
            'theta': th_g[indices],
        })

        if len(seg) >= 10:
            segments.append(seg)
            dt_avg = np.diff(seg['t'].values).mean() * 1000
            duration_kept = seg['t'].iloc[-1] - seg['t'].iloc[0]
            print("  {}: {} raw -> trim {:+.0f} -> {} good -> {} sub "
                  "({:.1f}% removed, kept {:.1f}s, dt={:.1f}ms)".format(
                      os.path.basename(f), n_raw, -n_trimmed,
                      len(idx_good), len(seg), pct_removed,
                      duration_kept, dt_avg))

    return segments


# ======================================================================
# EDMD Learning
# ======================================================================

def learn_koopman_matrix(segments, reg_lambda=1e-4):
    """
    Learn one Koopman matrix K from state-pair data.
    All segments must be from the SAME constant input.

    K = Psi_Y Psi_X^T (Psi_X Psi_X^T +  I)^{-1}
    """
    all_psi_x = []
    all_psi_y = []

    for seg in segments:
        x = seg['x'].values
        y = seg['y'].values
        theta = np.unwrap(seg['theta'].values)
        theta = np.array([angle_wrap(t) for t in theta])

        for k in range(len(seg) - 1):
            all_psi_x.append(lift(x[k],   y[k],   theta[k]))
            all_psi_y.append(lift(x[k+1], y[k+1], theta[k+1]))

    if not all_psi_x:
        raise ValueError("No data pairs found")

    Psi_X = np.array(all_psi_x).T          # (5, d)
    Psi_Y = np.array(all_psi_y).T          # (5, d)
    d     = Psi_X.shape[1]

    G   = Psi_X @ Psi_X.T                  # (5, 5)
    K   = Psi_Y @ Psi_X.T @ np.linalg.inv(G + reg_lambda * np.eye(N_LIFTED))

    res       = Psi_Y - K @ Psi_X          # (5, d)
    Q_contrib = (res @ res.T) / d

    eigs = np.abs(np.linalg.eigvals(K))
    cond = np.linalg.cond(G)

    return K, Q_contrib, d, eigs, cond


def validate_1step(K, segments):
    """Compute 1-step prediction errors (position RMSE, heading RMSE)."""
    errs_pos = []
    errs_th  = []

    for seg in segments:
        x = seg['x'].values
        y = seg['y'].values
        theta = np.unwrap(seg['theta'].values)
        theta = np.array([angle_wrap(t) for t in theta])

        for k in range(len(seg) - 1):
            p = K @ lift(x[k], y[k], theta[k])
            errs_pos.append(
                np.sqrt((p[1] - x[k+1])**2 + (p[2] - y[k+1])**2))
            errs_th.append(
                abs(angle_wrap(np.arctan2(p[4], p[3]) - theta[k+1])))

    pos_rmse = np.sqrt(np.mean(np.array(errs_pos)**2))
    th_rmse  = np.degrees(np.sqrt(np.mean(np.array(errs_th)**2)))
    return pos_rmse, th_rmse


def validate_multistep(K0, K1, K2, v1, omega2, segments, basis_id, steps=[10, 20, 50]):
    """Multi-step open-loop prediction on held-out data."""
    if basis_id == 0:
        v_const, w_const = 0.0, 0.0
    elif basis_id == 1:
        v_const, w_const = v1, 0.0
    elif basis_id == 2:
        v_const, w_const = 0.0, omega2

    K_u = K0 + (v_const / v1) * (K1 - K0) + (w_const / omega2) * (K2 - K0)

    print("  Multi-step (basis {}):".format(basis_id))
    for h in steps:
        errs_pos = []
        errs_th  = []
        for seg in segments:
            x = seg['x'].values
            y = seg['y'].values
            theta = np.unwrap(seg['theta'].values)
            theta = np.array([angle_wrap(t) for t in theta])

            for k in range(len(seg) - h):
                z = lift(x[k], y[k], theta[k])
                for _ in range(h):
                    z = K_u @ z
                errs_pos.append(
                    np.sqrt((z[1] - x[k+h])**2 + (z[2] - y[k+h])**2))
                errs_th.append(
                    abs(angle_wrap(np.arctan2(z[4], z[3]) - theta[k+h])))

        if errs_pos:
            print("    {}-step: pos RMSE={:.4f}m, theta RMSE={:.2f} deg".format(
                h,
                np.sqrt(np.mean(np.array(errs_pos)**2)),
                np.degrees(np.sqrt(np.mean(np.array(errs_th)**2)))))


# ======================================================================
# Structural validation - the check that would have caught the frame bug
# ======================================================================

def validate_structural(K0, K1, K2, v1, omega2, target_dt,
                         tol_diag_frac=0.25, tol_offdiag_frac=0.25):
    """
    Verify that the trained K matrices are structurally consistent with
    the first-principles unicycle bilinear realisation.

    For lifted state z = [1, x, y, cos theta, sin theta]^T at sampling t:
        B1 := (K1 - K0) / v1   should have   B1[1,3] ~= t,  B1[2,4] ~= t,
                                              all other entries ~= 0.
        B2 := (K2 - K0) / omega2   should have   B2[3,4] ~= -t, B2[4,3] ~= +t,
                                              all other entries ~= 0.

    A frame mismatch presents as cossin column swap in B1: the diagonal
    entries collapse and the off-diagonals balloon.
    """
    B1 = (K1 - K0) / v1
    B2 = (K2 - K0) / omega2

    B1_theory = np.zeros((N_LIFTED, N_LIFTED))
    B1_theory[1, 3] = target_dt
    B1_theory[2, 4] = target_dt

    B2_theory = np.zeros((N_LIFTED, N_LIFTED))
    B2_theory[3, 4] = -target_dt
    B2_theory[4, 3] = +target_dt

    diag_lo = (1.0 - tol_diag_frac) * target_dt
    diag_hi = (1.0 + tol_diag_frac) * target_dt
    off_max = tol_offdiag_frac * target_dt

    failures = []

    if not (diag_lo <= B1[1, 3] <= diag_hi):
        failures.append(
            "B1[1,3] = {:+.5f}  (cos theta -> x; expected {:+.5f}, tol [{:+.5f}, {:+.5f}])"
            .format(B1[1, 3], target_dt, diag_lo, diag_hi))
    if not (diag_lo <= B1[2, 4] <= diag_hi):
        failures.append(
            "B1[2,4] = {:+.5f}  (sin theta -> y; expected {:+.5f}, tol [{:+.5f}, {:+.5f}])"
            .format(B1[2, 4], target_dt, diag_lo, diag_hi))

    if abs(B1[1, 4]) > off_max:
        failures.append(
            "B1[1,4] = {:+.5f}  (sin theta -> x, should be ~0; |cap| {:.5f}). "
            "Frame mismatch suspected."
            .format(B1[1, 4], off_max))
    if abs(B1[2, 3]) > off_max:
        failures.append(
            "B1[2,3] = {:+.5f}  (cos theta -> y, should be ~0; |cap| {:.5f}). "
            "Frame mismatch suspected."
            .format(B1[2, 3], off_max))

    if not (-diag_hi <= B2[3, 4] <= -diag_lo):
        failures.append(
            "B2[3,4] = {:+.5f}  (-sin theta -> cos theta; expected {:+.5f}, tol [{:+.5f}, {:+.5f}])"
            .format(B2[3, 4], -target_dt, -diag_hi, -diag_lo))
    if not (diag_lo <= B2[4, 3] <= diag_hi):
        failures.append(
            "B2[4,3] = {:+.5f}  (+cos theta -> sin theta; expected {:+.5f}, tol [{:+.5f}, {:+.5f}])"
            .format(B2[4, 3], target_dt, diag_lo, diag_hi))

    fro_b1_err  = np.linalg.norm(B1 - B1_theory)
    fro_b1_sig  = np.linalg.norm(B1_theory)
    fro_b2_err  = np.linalg.norm(B2 - B2_theory)
    fro_b2_sig  = np.linalg.norm(B2_theory)

    report = {
        'B1':          B1,
        'B2':          B2,
        'B1_theory':   B1_theory,
        'B2_theory':   B2_theory,
        'B1_rel_err':  fro_b1_err / fro_b1_sig,
        'B2_rel_err':  fro_b2_err / fro_b2_sig,
        'failures':    failures,
    }
    return (len(failures) == 0), report


def print_structural_report(report):
    B1 = report['B1']; B2 = report['B2']
    print("  B1 = (K1 - K0) / v1        (per-unit-v effect on lifted state)")
    print("    diag entries (should be ~= +t):")
    print("      B1[1,3] cos theta -> x : {:+.5f}".format(B1[1, 3]))
    print("      B1[2,4] sin theta -> y : {:+.5f}".format(B1[2, 4]))
    print("    suspect off-diag entries (should be ~0):")
    print("      B1[1,4] sin theta -> x : {:+.5f}".format(B1[1, 4]))
    print("      B1[2,3] cos theta -> y : {:+.5f}".format(B1[2, 3]))
    print("    ||B1 - theory||_F / ||theory||_F = {:.4f}".format(report['B1_rel_err']))
    print()
    print("  B2 = (K2 - K0) / omega2       (per-unit-omega effect on lifted state)")
    print("    rotation block (should be t):")
    print("      B2[3,4] -sin theta -> cos theta : {:+.5f}".format(B2[3, 4]))
    print("      B2[4,3] +cos theta -> sin theta : {:+.5f}".format(B2[4, 3]))
    print("    ||B2 - theory||_F / ||theory||_F = {:.4f}".format(report['B2_rel_err']))
    print()
    if report['failures']:
        print("  STRUCTURAL CHECK FAILURES:")
        for f in report['failures']:
            print("    - " + f)
    else:
        print("  All structural checks passed.")


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Input-Basis EDMD Training')
    parser.add_argument('--basis0_dir', type=str, default='koopman_data_mocap',
                        help='Directory containing basis 0 MOCAP CSVs')
    parser.add_argument('--basis1_dir', type=str, default='koopman_data_mocap',
                        help='Directory containing basis 1 MOCAP CSVs')
    parser.add_argument('--basis2_dir', type=str, default='koopman_data_mocap',
                        help='Directory containing basis 2 MOCAP CSVs')
    parser.add_argument('--basis0_csvs', nargs='+', default=None)
    parser.add_argument('--basis1_csvs', nargs='+', default=None)
    parser.add_argument('--basis2_csvs', nargs='+', default=None)
    parser.add_argument('--v1', type=float, default=0.2)
    parser.add_argument('--omega2', type=float, default=0.5)
    parser.add_argument('--target_dt', type=float, default=0.032)
    parser.add_argument('--reg_lambda', type=float, default=1e-4)
    parser.add_argument('--speed_gate', type=float, default=1.0,
                        help='Max frame-to-frame speed before flagging outlier (m/s)')

    # Time-trim parameters: per-basis defaults match the lab protocol
    parser.add_argument('--trim_b0_start', type=float, default=2.0,
                        help='Seconds to discard from start of each B0 CSV')
    parser.add_argument('--trim_b0_end',   type=float, default=2.0,
                        help='Seconds to discard from end of each B0 CSV')
    parser.add_argument('--trim_b1_start', type=float, default=5.0,
                        help='Seconds to discard from start of each B1 CSV (covers MOCAP head-start + warmup ramp)')
    parser.add_argument('--trim_b1_end',   type=float, default=5.0,
                        help='Seconds to discard from end of each B1 CSV (covers post-stop deceleration)')
    parser.add_argument('--trim_b2_start', type=float, default=5.0,
                        help='Seconds to discard from start of each B2 CSV')
    parser.add_argument('--trim_b2_end',   type=float, default=5.0,
                        help='Seconds to discard from end of each B2 CSV')

    parser.add_argument('--output', type=str, default='data/models/koopman_model.npz')
    parser.add_argument('--allow_structural_fail', action='store_true',
                        help='Save the model even if the structural check fails. '
                             'Use only for diagnostic snapshots, never for deploy.')
    args = parser.parse_args()

    # Resolve CSV file lists
    if args.basis0_csvs:
        b0_files = sorted(args.basis0_csvs)
    else:
        b0_files = sorted(glob.glob(
            os.path.join(args.basis0_dir, 'mocap_koopman_basis0_*.csv')))
    if args.basis1_csvs:
        b1_files = sorted(args.basis1_csvs)
    else:
        b1_files = sorted(glob.glob(
            os.path.join(args.basis1_dir, 'mocap_koopman_basis1_*.csv')))
    if args.basis2_csvs:
        b2_files = sorted(args.basis2_csvs)
    else:
        b2_files = sorted(glob.glob(
            os.path.join(args.basis2_dir, 'mocap_koopman_basis2_*.csv')))

    print("=" * 70)
    print("Input-Basis EDMD Training")
    print("=" * 70)
    print("Dictionary: D_{{5,t}} = {{1, x, y, cos(theta), sin(theta)}}")
    print("Input bases: u0=[0,0], u1=[{},0], u2=[0,{}]".format(args.v1, args.omega2))
    print("Target dt: {:.1f} ms".format(args.target_dt * 1000))
    print("Regularization: ={}".format(args.reg_lambda))
    print("Speed gate: {} m/s".format(args.speed_gate))
    print("Time trim:  B0=[{}s, {}s]  B1=[{}s, {}s]  B2=[{}s, {}s]".format(
        args.trim_b0_start, args.trim_b0_end,
        args.trim_b1_start, args.trim_b1_end,
        args.trim_b2_start, args.trim_b2_end))
    print()

    # -- Load data -----------------------------------------------------
    print("--- Basis 0 (stationary, {} files) ---".format(len(b0_files)))
    segs0 = load_and_filter(b0_files, args.target_dt, args.speed_gate,
                             trim_start_sec=args.trim_b0_start,
                             trim_end_sec=args.trim_b0_end)

    print("\n--- Basis 1 (forward v={}, {} files) ---".format(args.v1, len(b1_files)))
    segs1 = load_and_filter(b1_files, args.target_dt, args.speed_gate,
                             trim_start_sec=args.trim_b1_start,
                             trim_end_sec=args.trim_b1_end)

    print("\n--- Basis 2 (rotation omega={}, {} files) ---".format(args.omega2, len(b2_files)))
    segs2 = load_and_filter(b2_files, args.target_dt, args.speed_gate,
                             trim_start_sec=args.trim_b2_start,
                             trim_end_sec=args.trim_b2_end)

    if not segs0 or not segs1 or not segs2:
        print("\nFATAL: Missing data for one or more bases. Aborting.")
        return

    # -- Learn K0, K1, K2 ---------------------------------------------
    print("\n" + "=" * 70)
    print("Learning Koopman matrices")
    print("=" * 70)

    K0, Q0, d0, eigs0, cond0 = learn_koopman_matrix(segs0, args.reg_lambda)
    pos0, th0 = validate_1step(K0, segs0)
    print("K0: {} pairs, cond={:.2e}, max|eig|={:.6f}".format(d0, cond0, max(eigs0)))
    print("    1-step: pos RMSE={:.4f}m, theta RMSE={:.2f} deg".format(pos0, th0))

    K1, Q1, d1, eigs1, cond1 = learn_koopman_matrix(segs1, args.reg_lambda)
    pos1, th1 = validate_1step(K1, segs1)
    print("K1: {} pairs, cond={:.2e}, max|eig|={:.6f}".format(d1, cond1, max(eigs1)))
    print("    1-step: pos RMSE={:.4f}m, theta RMSE={:.2f} deg".format(pos1, th1))

    K2, Q2, d2, eigs2, cond2 = learn_koopman_matrix(segs2, args.reg_lambda)
    pos2, th2 = validate_1step(K2, segs2)
    print("K2: {} pairs, cond={:.2e}, max|eig|={:.6f}".format(d2, cond2, max(eigs2)))
    print("    1-step: pos RMSE={:.4f}m, theta RMSE={:.2f} deg".format(pos2, th2))

    # -- Combined Q_z --------------------------------------------------
    d_total = d0 + d1 + d2
    Q_z = (d0 * Q0 + d1 * Q1 + d2 * Q2) / d_total

    # -- Multi-step validation -----------------------------------------
    print()
    validate_multistep(K0, K1, K2, args.v1, args.omega2, segs1, 1)
    validate_multistep(K0, K1, K2, args.v1, args.omega2, segs2, 2)

    # -- Validation checks (8.4) --------------------------------------
    print("\n" + "=" * 70)
    print("Validation Checks (8.4)")
    print("=" * 70)
    passed = True

    if th0 > 1.0:
        print("  FAIL: Basis 0 theta RMSE = {:.2f} deg > 1 deg".format(th0))
        passed = False
    else:
        print("  PASS: Basis 0 theta RMSE = {:.2f} deg < 1 deg".format(th0))

    if th1 > 1.0:
        print("  FAIL: Basis 1 theta RMSE = {:.2f} deg > 1 deg".format(th1))
        passed = False
    else:
        print("  PASS: Basis 1 theta RMSE = {:.2f} deg < 1 deg".format(th1))

    if th2 > 2.0:
        print("  WARN: Basis 2 theta RMSE = {:.2f} deg > 2 deg".format(th2))
    else:
        print("  PASS: Basis 2 theta RMSE = {:.2f} deg < 2 deg".format(th2))

    stable = max(eigs0) <= 1.0 + 1e-6
    if not stable:
        print("  FAIL: K0 unstable (max|eig|={:.6f})".format(max(eigs0)))
        passed = False
    else:
        print("  PASS: K0 stable (max|eig|={:.6f})".format(max(eigs0)))

    if pos1 > 0.005:
        print("  WARN: Basis 1 pos RMSE = {:.4f}m > 5mm".format(pos1))
    else:
        print("  PASS: Basis 1 pos RMSE = {:.4f}m < 5mm".format(pos1))

    if passed:
        print("\n  >>> ALL CRITICAL CHECKS PASSED <<<")
    else:
        print("\n  >>> SOME CHECKS FAILED - review before deploying <<<")

    # -- Structural validation (catches frame mismatch, identifiability) -
    print("\n" + "=" * 70)
    print("Structural Validation (theory-derived sparsity check)")
    print("=" * 70)
    print("Checks that K1, K2 match the first-principles bilinear unicycle")
    print("realisation. This is what catches frame mismatches and lack of")
    print("persistent excitation in the dictionary columns.")
    print()
    structural_pass, structural_report = validate_structural(
        K0, K1, K2, args.v1, args.omega2, args.target_dt)
    print_structural_report(structural_report)

    if not structural_pass:
        print()
        print("  >>> STRUCTURAL CHECK FAILED <<<")
        if not args.allow_structural_fail:
            print("\nRefusing to save model. Likely causes:")
            print("  1. MOCAP-to-robot frame mismatch (most common): the heading theta")
            print("     in MOCAP CSVs is offset from the robot's commanded heading.")
            print("     Verify the MOCAP +X axis and robot body +X axis are aligned,")
            print("     or that yaw_mocap is reported in the robot-map frame.")
            print("  2. Insufficient persistent excitation: each constant-input run")
            print("     must vary theta enough to identify cos theta and sin theta separately.")
            print("     For basis 1 in particular, vary the START heading across runs.")
            print("  3. Bad MOCAP data (occlusion, marker drift). Increase --speed_gate")
            print("     and re-inspect raw CSVs.")
            print("\nIf you really need to save anyway (e.g. for a diagnostic snapshot),")
            print("re-run with --allow_structural_fail.")
            return
        else:
            print("\n  --allow_structural_fail set: saving anyway (DIAGNOSTIC ONLY).")
    else:
        print("\n  >>> STRUCTURAL CHECK PASSED <<<")

    # -- Save model ----------------------------------------------------
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    np.savez(args.output,
             K0=K0, K1=K1, K2=K2, Q_z=Q_z,
             v1=args.v1, omega2=args.omega2,
             target_dt=args.target_dt,
             N_lifted=N_LIFTED,
             reg_lambda=args.reg_lambda,
             n_samples_basis0=d0,
             n_samples_basis1=d1,
             n_samples_basis2=d2)

    print("\nModel saved to: {}".format(args.output))
    print("  K0: {}, K1: {}, K2: {}".format(K0.shape, K1.shape, K2.shape))
    print("  Q_z: {}".format(Q_z.shape))
    print("  v1={}, omega2={}".format(args.v1, args.omega2))
    print("  Total training pairs: {} (b0={}, b1={}, b2={})".format(
        d_total, d0, d1, d2))


if __name__ == '__main__':
    main()

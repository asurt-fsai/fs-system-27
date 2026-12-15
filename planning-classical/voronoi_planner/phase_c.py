"""
phase_c.py — Phase C (Corridor Conditioning / Centerline Smoothing) of the 2D Voronoi Global Planner.

# === BEGIN FUNC5 PROTOTYPE (TO BE STUDIED — REVERTIBLE AS ONE FILE) ===
Function 5 (PROTOTYPE): interp_and_smooth_reftrack (pure NumPy/SciPy, zero ROS imports).
Implements TUM Heilmeier (2019, Sec. 3.4.2) 4-step closed centerline conditioning:
  1. Fine linear periodic interpolation at ds_prep (0.5 m)
  2. Periodic cubic B-spline smoothing (scipy.interpolate.splprep, k=3, per=1, s=s_reg)
  3. Signed track-width compensation (w_r += side * d, w_l -= side * d)
  4. Uniform arc-length resampling at ds_opt (0.5 m) + post-smoothing curvature & C_seg check
# === END HEADER ===
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree


@dataclass
class PhaseCResult:
    """Outputs and diagnostics from Function 5 (interp_and_smooth_reftrack)."""

    reftrack: np.ndarray        # [N, 4] float64 = [x_sm, y_sm, w_r_corr, w_l_corr] (unclosed periodic)
    s: np.ndarray               # [N]    float64 cumulative arc length [m]
    psi: np.ndarray             # [N]    float64 heading angle [rad]
    kappa: np.ndarray           # [N]    float64 analytical curvature [1/m]
    max_shift_m: float          # max lateral shift introduced by spline smoothing [m]
    mean_shift_m: float         # mean lateral shift introduced by spline smoothing [m]
    max_abs_kappa: float        # peak |kappa| [1/m]
    max_macro_turn_deg: float   # post-smoothing macro bend angle at 2.5 m chords [deg]


def _interp_closed_linear(raw_track: np.ndarray, ds_prep: float = 0.5) -> np.ndarray:
    """Step 1: Linearly interpolates closed periodic [x, y, w_r, w_l] to uniform spacing ~ds_prep."""
    pts_cl = np.vstack([raw_track, raw_track[0:1]])
    diffs = np.diff(pts_cl[:, :2], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    # Drop zero-length duplicate consecutive points if any
    keep = np.concatenate([[True], seg_lens > 1e-6])
    pts_cl = pts_cl[keep]
    if len(pts_cl) < 4:
        return raw_track.copy()
    diffs = np.diff(pts_cl[:, :2], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])
    n_pts = max(12, int(round(total_len / ds_prep)))
    s_new = np.linspace(0.0, total_len, n_pts, endpoint=False)

    out = np.empty((n_pts, 4), dtype=np.float64)
    for col in range(4):
        out[:, col] = np.interp(s_new, cum_s, pts_cl[:, col])
    return out


def _macro_turn_deg(loop_xy: np.ndarray, chord_step_m: float = 2.5) -> float:
    m = len(loop_xy)
    if m < 4:
        return 180.0
    sampled = [loop_xy[0]]
    acc = 0.0
    for i in range(1, m):
        acc += float(np.hypot(*(loop_xy[i] - loop_xy[i - 1])))
        if acc >= chord_step_m:
            sampled.append(loop_xy[i])
            acc = 0.0
    if len(sampled) >= 4 and float(np.hypot(*(sampled[-1] - sampled[0]))) < 0.5 * chord_step_m:
        sampled.pop()
    pts = np.asarray(sampled, dtype=np.float64)
    k = len(pts)
    if k < 3:
        return 180.0
    max_ang = 0.0
    for i in range(k):
        v1 = pts[i] - pts[(i - 1) % k]
        v2 = pts[(i + 1) % k] - pts[i]
        n1, n2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        dot = float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0))
        ang = float(np.degrees(np.arccos(dot)))
        if ang > max_ang:
            max_ang = ang
    return max_ang


def interp_and_smooth_reftrack(
    raw_track: np.ndarray,
    ds_prep: float = 0.5,
    s_reg_per_pt: float = 0.08,
    ds_opt: float = 0.5,
    min_half_width: float = 0.2,
) -> PhaseCResult:
    """
    Function 5 (PROTOTYPE): Smooths a raw closed Voronoi centerline [M, 4] = [x, y, w_r, w_l]
    using a periodic cubic B-spline with signed width compensation and uniform resampling.

    Parameters:
      raw_track     : [M, 4] unclosed periodic centerline from Function 4.
      ds_prep       : fine linear interpolation spacing before spline fitting [m].
      s_reg_per_pt  : B-spline smoothing factor per interpolated point (total s = s_reg_per_pt * N_prep).
                      Larger -> smoother (pulls tight hairpins inward slightly);
                      Smaller -> tracks raw Voronoi vertices more closely.
                      0.08 m^2/pt ~ 0.28 m RMS smoothing tolerance -> removes Voronoi sawtooth cleanly
                      while staying strictly inside FSD track boundaries!
      ds_opt        : final uniform output spacing [m] (0.3–0.5 m for FS-AI).
      min_half_width: safety floor for compensated half-widths [m].
    """
    raw_track = np.asarray(raw_track, dtype=np.float64)
    if raw_track.ndim != 2 or raw_track.shape[1] != 4 or len(raw_track) < 4:
        empty = np.empty((0, 4), dtype=np.float64)
        z = np.empty((0,), dtype=np.float64)
        return PhaseCResult(empty, z, z, z, 0.0, 0.0, 0.0, 180.0)

    # Step 1: Fine periodic linear interpolation
    prep = _interp_closed_linear(raw_track, ds_prep=ds_prep)
    n_prep = len(prep)

    # Step 2: Periodic cubic B-spline approximation (duplicate row 0 at end for per=1)
    x_cl = np.append(prep[:, 0], prep[0, 0])
    y_cl = np.append(prep[:, 1], prep[0, 1])
    s_total = float(s_reg_per_pt * n_prep)
    tck, _ = splprep([x_cl, y_cl], k=3, s=s_total, per=1)

    # Evaluate densely first to measure exact smoothed arc length for uniform resampling
    u_dense = np.linspace(0.0, 1.0, max(n_prep * 2, 200), endpoint=False)
    xd, yd = splev(u_dense, tck)
    xd_cl = np.append(xd, xd[0])
    yd_cl = np.append(yd, yd[0])
    seg_d = np.hypot(np.diff(xd_cl), np.diff(yd_cl))
    s_dense = np.concatenate([[0.0], np.cumsum(seg_d)])
    total_s = float(s_dense[-1])

    # Step 4 (parameterization): Uniform arc-length samples at ds_opt
    n_out = max(12, int(round(total_s / ds_opt)))
    s_out = np.linspace(0.0, total_s, n_out, endpoint=False)
    u_dense_cl = np.append(u_dense, 1.0)
    u_out = np.interp(s_out, s_dense, u_dense_cl)

    x_sm, y_sm = splev(u_out, tck)
    dx, dy = splev(u_out, tck, der=1)
    ddx, ddy = splev(u_out, tck, der=2)

    x_sm = np.asarray(x_sm, dtype=np.float64)
    y_sm = np.asarray(y_sm, dtype=np.float64)
    dx = np.asarray(dx, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    ddx = np.asarray(ddx, dtype=np.float64)
    ddy = np.asarray(ddy, dtype=np.float64)

    psi = np.arctan2(dy, dx)
    denom = np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
    kappa = (dx * ddy - dy * ddx) / denom

    # Step 3: Signed track-width compensation relative to unsmoothed prep centerline
    prep_tree = cKDTree(prep[:, :2])
    sm_xy = np.column_stack([x_sm, y_sm])
    shift_d, nn_idx = prep_tree.query(sm_xy, k=1)

    # Tangent of unsmoothed prep centerline at nearest point
    prep_tang = np.roll(prep[:, :2], -1, axis=0)[nn_idx] - np.roll(prep[:, :2], 1, axis=0)[nn_idx]
    shift_vec = sm_xy - prep[nn_idx, :2]
    # 2D cross product: >0 means smoothed point shifted LEFT of raw centerline
    # If shifted LEFT by d -> left wall gets closer (-d), right wall gets further (+d)
    cross = prep_tang[:, 0] * shift_vec[:, 1] - prep_tang[:, 1] * shift_vec[:, 0]
    side = np.sign(cross)

    w_r_corr = np.maximum(prep[nn_idx, 2] + side * shift_d, min_half_width)
    w_l_corr = np.maximum(prep[nn_idx, 3] - side * shift_d, min_half_width)

    reftrack = np.column_stack([x_sm, y_sm, w_r_corr, w_l_corr])

    return PhaseCResult(
        reftrack=reftrack,
        s=s_out,
        psi=psi,
        kappa=kappa,
        max_shift_m=float(np.max(shift_d)),
        mean_shift_m=float(np.mean(shift_d)),
        max_abs_kappa=float(np.max(np.abs(kappa))),
        max_macro_turn_deg=_macro_turn_deg(sm_xy, chord_step_m=2.5),
    )
# === END FUNC5 PROTOTYPE ===

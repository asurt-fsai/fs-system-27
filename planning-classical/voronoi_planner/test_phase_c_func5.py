"""
test_phase_c_func5.py — Visual before-vs-after verification of Function 5 (PROTOTYPE)
periodic cubic B-spline centerline smoothing (phase_c.py).
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from io_utils import COLOR_MAP, load_track_json
from phase_a import filter_cone_map_and_anchors
from phase_b import build_2d_voronoi_graph, extract_closed_center_and_widths
from phase_c import interp_and_smooth_reftrack

INPUTS_ROOT = Path(
    os.environ.get(
        "VORONOI_INPUTS_ROOT",
        Path(__file__).resolve().parent.parent / "inputs" / "inputs" / "inputs",
    )
)

TRACKS = [
    ("clean_track1",            INPUTS_ROOT / "JSON" / "train" / "track (1).json"),
    ("ipg_track",               INPUTS_ROOT / "JSON" / "train" / "ipg_track.json"),
    ("swapped_track88",         INPUTS_ROOT / "noisy_inputs" / "swapped_colors" / "track (88).json"),
    ("missing_colors_track108", INPUTS_ROOT / "noisy_inputs" / "missing_colors" / "track (108).json"),
    ("ghost_cones_track108",    INPUTS_ROOT / "noisy_inputs" / "ghost_cones" / "track (108).json"),
    ("missing_cones_track1",    INPUTS_ROOT / "noisy_inputs" / "missing_cones" / "track (1).json"),
]


def plot_before_after_smooth(
    clean_xy: np.ndarray,
    clean_color: np.ndarray,
    raw_track: np.ndarray,
    reftrack: np.ndarray,
    start_anchor: np.ndarray | None,
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))

    for cname, hex_c in COLOR_MAP.items():
        mask = clean_color == cname
        if np.any(mask):
            ax.scatter(
                clean_xy[mask, 0], clean_xy[mask, 1],
                c=hex_c, s=20, label=f"{cname} ({mask.sum()})",
                edgecolors="k", linewidths=0.3, zorder=3,
            )

    raw_cl = np.vstack([raw_track[:, :2], raw_track[0:1, :2]])
    sm_cl = np.vstack([reftrack[:, :2], reftrack[0:1, :2]])

    ax.plot(raw_cl[:, 0], raw_cl[:, 1], color="#64748b", linestyle="--", linewidth=1.2, alpha=0.85, zorder=4,
            label=f"Func 4 raw Voronoi ({len(raw_track)} pts)")
    ax.plot(sm_cl[:, 0], sm_cl[:, 1], color="#16a34a", linewidth=2.6, zorder=6,
            label=f"Func 5 smoothed B-spline ({len(reftrack)} pts @ 0.5m)")

    if start_anchor is not None:
        ax.scatter([start_anchor[0]], [start_anchor[1]], c="lime", marker="*", s=180,
                   edgecolors="k", zorder=10, label="start_anchor")

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def run() -> None:
    out_dir = Path(__file__).parent / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    for tag, path in TRACKS:
        xy, col = load_track_json(path)
        ra = filter_cone_map_and_anchors(xy, col)
        g = build_2d_voronoi_graph(ra.clean_xy, ra.clean_color)
        rb = extract_closed_center_and_widths(g, ra.clean_xy, ra.clean_color, start_anchor=ra.start_anchor)
        rc = interp_and_smooth_reftrack(rb.raw_track, ds_prep=0.5, s_reg_per_pt=0.08, ds_opt=0.5)

        print(
            f"[{tag:24s}] rawTurn={rb.max_macro_turn_deg:5.1f}d -> smTurn={rc.max_macro_turn_deg:5.1f}d | "
            f"pts={len(rb.raw_track):3d}->{len(rc.reftrack):4d} | "
            f"shift(mean={rc.mean_shift_m:.2f}m, max={rc.max_shift_m:.2f}m) | "
            f"max|kappa|={rc.max_abs_kappa:.3f} 1/m"
        )
        out_img = out_dir / f"func5_smooth_{tag}.png"
        plot_before_after_smooth(
            ra.clean_xy, ra.clean_color, rb.raw_track, rc.reftrack, ra.start_anchor,
            title=(
                f"Func 5 SMOOTH PROTOTYPE ({tag}): "
                f"turn {rb.max_macro_turn_deg:.0f}d -> {rc.max_macro_turn_deg:.0f}d | "
                f"meanShift={rc.mean_shift_m:.2f}m, max|k|={rc.max_abs_kappa:.2f}"
            ),
            save_path=out_img,
        )
        print(f"   saved -> {out_img}")


if __name__ == "__main__":
    run()

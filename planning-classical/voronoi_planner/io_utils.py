"""
io_utils.py — JSON map loader and debug plotter for the 2D Voronoi Global Planner prototype.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

COLOR_MAP = {
    "blue": "#1f77b4",
    "yellow": "#e6b800",
    "orange_big": "#ff6600",
    "orange": "#ff8800",
    "unknown": "#7f7f7f",
}


def load_track_json(json_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads a track JSON with schema {"x": [...], "y": [...], "color": [...]}.

    Returns:
        cones_xy:    float64 array of shape [N, 2] -> [x, y] in meters.
        cones_color: str array of shape [N]        -> cone color labels.
    """
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    xs = np.asarray(data["x"], dtype=np.float64)
    ys = np.asarray(data["y"], dtype=np.float64)
    colors = np.asarray(data.get("color", ["unknown"] * len(xs)), dtype=str)

    if not (len(xs) == len(ys) == len(colors)):
        raise ValueError(
            f"Mismatched array lengths in {path.name}: "
            f"x={len(xs)}, y={len(ys)}, color={len(colors)}"
        )

    cones_xy = np.column_stack([xs, ys])
    return cones_xy, colors


def plot_phase_a_result(
    raw_xy: np.ndarray,
    raw_color: np.ndarray,
    clean_xy: np.ndarray,
    clean_color: np.ndarray,
    removed_outliers_xy: np.ndarray,
    start_anchor: Optional[np.ndarray],
    title: str = "Phase A: filter_cone_map_and_anchors",
    save_path: Optional[str | Path] = None,
    show: bool = True,
) -> None:
    """Side-by-side plot of raw SLAM cones vs. Phase-A cleaned cones + start anchor."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    # Left: Raw cones
    ax0 = axes[0]
    for cname, hex_c in COLOR_MAP.items():
        mask = raw_color == cname
        if np.any(mask):
            ax0.scatter(
                raw_xy[mask, 0],
                raw_xy[mask, 1],
                c=hex_c,
                s=22,
                label=f"{cname} ({mask.sum()})",
                edgecolors="k",
                linewidths=0.3,
            )
    ax0.set_title(f"RAW Input ({len(raw_xy)} cones)")
    ax0.set_aspect("equal", adjustable="box")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best", fontsize=8)

    # Right: Cleaned cones + removed outliers + start_anchor
    ax1 = axes[1]
    for cname, hex_c in COLOR_MAP.items():
        mask = clean_color == cname
        if np.any(mask):
            ax1.scatter(
                clean_xy[mask, 0],
                clean_xy[mask, 1],
                c=hex_c,
                s=24,
                label=f"{cname} ({mask.sum()})",
                edgecolors="k",
                linewidths=0.3,
            )
    if len(removed_outliers_xy) > 0:
        ax1.scatter(
            removed_outliers_xy[:, 0],
            removed_outliers_xy[:, 1],
            c="red",
            marker="x",
            s=40,
            linewidths=1.2,
            label=f"dropped ghosts ({len(removed_outliers_xy)})",
        )
    if start_anchor is not None:
        ax1.scatter(
            [start_anchor[0]],
            [start_anchor[1]],
            c="lime",
            marker="*",
            s=180,
            edgecolors="k",
            zorder=10,
            label="start_anchor",
        )

    ax1.set_title(f"AFTER Phase A ({len(clean_xy)} cones kept)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_phase_b_result(
    clean_xy: np.ndarray,
    clean_color: np.ndarray,
    vor_vertices: np.ndarray,
    vor_edges: np.ndarray,
    raw_track: np.ndarray,
    is_closed: bool,
    bridge_edges: Optional[np.ndarray] = None,
    start_anchor: Optional[np.ndarray] = None,
    title: str = "Phase B (Func 4): extract_closed_center_and_widths",
    save_path: Optional[str | Path] = None,
    show: bool = True,
) -> None:
    """
    Plots cleaned cones, faint underlying Function-3 Voronoi skeleton, synthetic bridges (if any),
    and the extracted Function-4 ordered centerline loop + driving-direction arrow at index 0.
    """
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(10, 8))

    # Faint background Voronoi skeleton
    if len(vor_edges) > 0:
        lc_bg = LineCollection(
            vor_vertices[vor_edges],
            colors="#cbd5e1",
            linewidths=0.8,
            alpha=0.65,
            zorder=1,
        )
        ax.add_collection(lc_bg)
        ax.plot([], [], color="#cbd5e1", linewidth=1.2, label=f"Func 3 skeleton ({len(vor_edges)})")

    # Synthetic missing-cone bridges
    if bridge_edges is not None and len(bridge_edges) > 0:
        lc_br = LineCollection(
            vor_vertices[bridge_edges],
            colors="#f97316",
            linestyles="dashed",
            linewidths=2.4,
            zorder=5,
        )
        ax.add_collection(lc_br)
        ax.plot([], [], color="#f97316", linestyle="dashed", linewidth=2.4, label=f"gap bridges ({len(bridge_edges)})")

    # Cones
    for cname, hex_c in COLOR_MAP.items():
        mask = clean_color == cname
        if np.any(mask):
            ax.scatter(
                clean_xy[mask, 0],
                clean_xy[mask, 1],
                c=hex_c,
                s=22,
                label=f"{cname} ({mask.sum()})",
                edgecolors="k",
                linewidths=0.3,
                zorder=4,
            )

    # Extracted centerline loop
    if len(raw_track) >= 2:
        pts = raw_track[:, :2]
        if is_closed:
            plot_pts = np.vstack([pts, pts[0:1]])
            lbl = f"extracted closed loop ({len(pts)} pts)"
            col = "#16a34a"
        else:
            plot_pts = pts
            lbl = f"OPEN fallback chain ({len(pts)} pts)"
            col = "#dc2626"
        ax.plot(plot_pts[:, 0], plot_pts[:, 1], color=col, linewidth=2.4, zorder=6, label=lbl)

        # Driving direction arrow near start (point 0 -> ~6 m ahead)
        acc = 0.0
        target_i = 1
        for i in range(1, min(len(pts), 15)):
            acc += float(np.hypot(*(pts[i] - pts[i - 1])))
            target_i = i
            if acc >= 6.0:
                break
        dx = pts[target_i, 0] - pts[0, 0]
        dy = pts[target_i, 1] - pts[0, 1]
        norm = float(np.hypot(dx, dy))
        if norm > 1e-6:
            ax.annotate(
                "",
                xy=(pts[0, 0] + 6.0 * dx / norm, pts[0, 1] + 6.0 * dy / norm),
                xytext=(pts[0, 0], pts[0, 1]),
                arrowprops=dict(arrowstyle="-|>", color="#111827", lw=2.2, mutation_scale=16),
                zorder=11,
            )

    if start_anchor is not None:
        ax.scatter(
            [start_anchor[0]],
            [start_anchor[1]],
            c="lime",
            marker="*",
            s=180,
            edgecolors="k",
            zorder=10,
            label="start_anchor",
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_voronoi_graph(
    clean_xy: np.ndarray,
    clean_color: np.ndarray,
    vertices: np.ndarray,
    edges: np.ndarray,
    edge_costs: np.ndarray,
    start_anchor: Optional[np.ndarray] = None,
    title: str = "Phase B (Func 3): build_2d_voronoi_graph",
    save_path: Optional[str | Path] = None,
    show: bool = True,
) -> None:
    """
    Plots Phase-A cleaned cones + Function-3 kept Voronoi edges color-coded by soft cost:
      - Green solid  : cost <= 1.1 (opposite colors blue-yellow, high confidence)
      - Gray solid   : 1.1 < cost <= 2.0 (unknown / orange_big, neutral)
      - Red dashed   : cost > 2.0 (same color blue-blue / yellow-yellow, low confidence)
    """
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot cones
    for cname, hex_c in COLOR_MAP.items():
        mask = clean_color == cname
        if np.any(mask):
            ax.scatter(
                clean_xy[mask, 0],
                clean_xy[mask, 1],
                c=hex_c,
                s=22,
                label=f"{cname} ({mask.sum()})",
                edgecolors="k",
                linewidths=0.3,
                zorder=4,
            )

    # Plot Voronoi edges grouped by soft cost tier
    if len(edges) > 0:
        segs = vertices[edges]  # [N_e, 2, 2]
        tiers = [
            (edge_costs <= 1.1, "#16a34a", "solid", 1.8, "opp-color nominal (cost 1.0)"),
            ((edge_costs > 1.7) & (edge_costs <= 2.1), "#06b6d4", "solid", 1.8, "opp-color recovery (cost 2.0)"),
            (((edge_costs > 1.1) & (edge_costs <= 1.7)) | ((edge_costs > 2.1) & (edge_costs <= 2.7)), "#6b7280", "solid", 1.4, "neutral edge (cost 1.5/2.5)"),
            (edge_costs > 2.7, "#dc2626", "dashed", 1.1, "same-color edge (cost 3.0/4.0)"),
        ]
        for mask, color, ls, lw, lbl in tiers:
            cnt = int(mask.sum())
            if cnt > 0:
                lc = LineCollection(
                    segs[mask],
                    colors=color,
                    linestyles=ls,
                    linewidths=lw,
                    alpha=0.92 if lw >= 1.5 else 0.75,
                    zorder=3 if lw >= 1.5 else 2,
                )
                ax.add_collection(lc)
                ax.plot([], [], color=color, linestyle=ls, linewidth=lw, label=f"{lbl} ({cnt})")

    if start_anchor is not None:
        ax.scatter(
            [start_anchor[0]],
            [start_anchor[1]],
            c="lime",
            marker="*",
            s=180,
            edgecolors="k",
            zorder=10,
            label="start_anchor",
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_phase_b_result(
    clean_xy: np.ndarray,
    clean_color: np.ndarray,
    vor_vertices: np.ndarray,
    vor_edges: np.ndarray,
    raw_track: np.ndarray,
    is_closed: bool,
    bridge_edges: Optional[np.ndarray] = None,
    start_anchor: Optional[np.ndarray] = None,
    title: str = "Phase B (Func 4): extract_closed_center_and_widths",
    save_path: Optional[str | Path] = None,
    show: bool = True,
) -> None:
    """
    Plots cleaned cones, faint underlying Function-3 Voronoi skeleton, synthetic bridges (if any),
    and the extracted Function-4 ordered centerline loop + driving-direction arrow at index 0.
    """
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(10, 8))

    # Faint background Voronoi skeleton
    if len(vor_edges) > 0:
        lc_bg = LineCollection(
            vor_vertices[vor_edges],
            colors="#cbd5e1",
            linewidths=0.8,
            alpha=0.65,
            zorder=1,
        )
        ax.add_collection(lc_bg)
        ax.plot([], [], color="#cbd5e1", linewidth=1.2, label=f"Func 3 skeleton ({len(vor_edges)})")

    # Synthetic missing-cone bridges
    if bridge_edges is not None and len(bridge_edges) > 0:
        lc_br = LineCollection(
            vor_vertices[bridge_edges],
            colors="#f97316",
            linestyles="dashed",
            linewidths=2.4,
            zorder=5,
        )
        ax.add_collection(lc_br)
        ax.plot([], [], color="#f97316", linestyle="dashed", linewidth=2.4, label=f"gap bridges ({len(bridge_edges)})")

    # Cones
    for cname, hex_c in COLOR_MAP.items():
        mask = clean_color == cname
        if np.any(mask):
            ax.scatter(
                clean_xy[mask, 0],
                clean_xy[mask, 1],
                c=hex_c,
                s=22,
                label=f"{cname} ({mask.sum()})",
                edgecolors="k",
                linewidths=0.3,
                zorder=4,
            )

    # Extracted centerline loop
    if len(raw_track) >= 2:
        pts = raw_track[:, :2]
        if is_closed:
            plot_pts = np.vstack([pts, pts[0:1]])
            lbl = f"extracted closed loop ({len(pts)} pts)"
            col = "#16a34a"
        else:
            plot_pts = pts
            lbl = f"OPEN fallback chain ({len(pts)} pts)"
            col = "#dc2626"
        ax.plot(plot_pts[:, 0], plot_pts[:, 1], color=col, linewidth=2.4, zorder=6, label=lbl)

        # Driving direction arrow near start (point 0 -> ~6 m ahead)
        acc = 0.0
        target_i = 1
        for i in range(1, min(len(pts), 15)):
            acc += float(np.hypot(*(pts[i] - pts[i - 1])))
            target_i = i
            if acc >= 6.0:
                break
        dx = pts[target_i, 0] - pts[0, 0]
        dy = pts[target_i, 1] - pts[0, 1]
        norm = float(np.hypot(dx, dy))
        if norm > 1e-6:
            ax.annotate(
                "",
                xy=(pts[0, 0] + 6.0 * dx / norm, pts[0, 1] + 6.0 * dy / norm),
                xytext=(pts[0, 0], pts[0, 1]),
                arrowprops=dict(arrowstyle="-|>", color="#111827", lw=2.2, mutation_scale=16),
                zorder=11,
            )

    if start_anchor is not None:
        ax.scatter(
            [start_anchor[0]],
            [start_anchor[1]],
            c="lime",
            marker="*",
            s=180,
            edgecolors="k",
            zorder=10,
            label="start_anchor",
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(fig)

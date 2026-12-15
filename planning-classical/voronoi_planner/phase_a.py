"""
phase_a.py — Phase A (Pre-Processing) of the 2D Voronoi Global Path Planner.
Function 1: filter_cone_map_and_anchors (written directly to match your spec).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class PhaseAResult:
    """Outputs and diagnostics from Function 1 (filter_cone_map_and_anchors)."""

    clean_xy: np.ndarray                # [N_c, 2] deduplicated, outlier-free cones
    clean_color: np.ndarray             # [N_c]    resolved color labels
    start_anchor: Optional[np.ndarray]  # [3] = [x, y, yaw] (yaw=NaN if inferred from orange cones only)
    anchor_source: str                  # 'ego_pose' | 'orange_big' | 'none'
    removed_outliers_xy: np.ndarray     # [N_out, 2] cones dropped by d_max / island filter
    n_duplicates_merged: int            # number of duplicate detections collapsed


def _resolve_cluster_color(colors: np.ndarray) -> str:
    """
    Picks one color for a merged duplicate cluster:
    - Prefer 'orange_big' if any detection in the cluster is 'orange_big'.
    - Ignore 'unknown' if any known color exists; take majority vote among known colors.
    - Return 'unknown' only if every cone in the cluster is 'unknown'.
    """
    if "orange_big" in colors:
        return "orange_big"
    known = colors[colors != "unknown"]
    if len(known) == 0:
        return "unknown"
    vals, counts = np.unique(known, return_counts=True)
    return str(vals[int(np.argmax(counts))])


def _infer_start_anchor_from_orange_cones(
    cones_xy: np.ndarray, cones_color: np.ndarray
) -> Optional[np.ndarray]:
    """Computes start position from the centroid of 'orange_big' start/finish cones (yaw = NaN)."""
    orange_mask = cones_color == "orange_big"
    if not np.any(orange_mask):
        return None
    center = cones_xy[orange_mask].mean(axis=0)
    return np.array([center[0], center[1], np.nan], dtype=np.float64)


def filter_cone_map_and_anchors(
    cones_xy: np.ndarray,
    cones_color: np.ndarray,
    ego_pose: Optional[np.ndarray] = None,
    d_merge: float = 0.5,
    d_max: float = 5.5,
    min_island_size: int = 1,
) -> PhaseAResult:
    """
    Function 1: Deduplicates cones via KD-Tree + stack DFS, drops isolated ghosts (> d_max)
    and small disconnected ghost islands (< min_island_size), and locks start_anchor.

    Steps:
      0. Sanitize NaN / Inf coordinates.
      1. Build KD-Tree on (x, y) and deduplicate clusters within d_merge = 0.5 m using stack DFS.
      2. Build a second KD-Tree on deduplicated (x, y) and query k=2 to drop isolated ghosts (> d_max = 5.5 m)
         + drop small disconnected ghost islands with fewer than min_island_size cones.
      3. Lock start_anchor: ego_pose [x, y, yaw] first -> orange_big centroid fallback -> None.
    """
    cones_xy = np.asarray(cones_xy, dtype=np.float64)
    cones_color = np.asarray(cones_color, dtype=str)

    # 0. Sanitize non-finite coordinates & empty input
    if len(cones_xy) > 0:
        finite_mask = np.isfinite(cones_xy).all(axis=1)
        cones_xy = cones_xy[finite_mask]
        cones_color = cones_color[finite_mask]

    if len(cones_xy) == 0:
        anchor = None if ego_pose is None else np.asarray(ego_pose, dtype=np.float64)
        return PhaseAResult(
            clean_xy=np.empty((0, 2), dtype=np.float64),
            clean_color=np.empty((0,), dtype=str),
            start_anchor=anchor,
            anchor_source="ego_pose" if anchor is not None else "none",
            removed_outliers_xy=np.empty((0, 2), dtype=np.float64),
            n_duplicates_merged=0,
        )

    # 1. Deduplicate with KD-Tree + explicit stack DFS (r = d_merge = 0.5 m)
    tree_dup = cKDTree(cones_xy)
    visited = np.zeros(len(cones_xy), dtype=bool)
    merged_xy_list = []
    merged_color_list = []

    for start_idx in range(len(cones_xy)):
        if visited[start_idx]:
            continue

        cluster = []
        stack = [start_idx]
        visited[start_idx] = True

        while stack:
            curr = stack.pop()
            cluster.append(curr)
            neighbors = tree_dup.query_ball_point(cones_xy[curr], r=d_merge)
            for nb in neighbors:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)

        cluster_arr = np.asarray(cluster, dtype=int)
        merged_xy_list.append(cones_xy[cluster_arr].mean(axis=0))
        merged_color_list.append(_resolve_cluster_color(cones_color[cluster_arr]))

    dedup_xy = np.asarray(merged_xy_list, dtype=np.float64)
    dedup_color = np.asarray(merged_color_list, dtype=str)
    n_duplicates_merged = len(cones_xy) - len(dedup_xy)

    # 2. Drop isolated ghosts (k=2 nearest neighbor > d_max = 5.5 m)
    #    + optionally keep only the largest connected island within d_max
    if len(dedup_xy) <= 1:
        keep_mask = np.ones(len(dedup_xy), dtype=bool)
    else:
        tree_clean = cKDTree(dedup_xy)
        dists, _ = tree_clean.query(dedup_xy, k=2)
        nearest_dist = dists[:, 1]  # index 0 is self (dist = 0)
        keep_mask = nearest_dist <= d_max

        if min_island_size > 1 and np.any(keep_mask):
            adj = tree_clean.sparse_distance_matrix(
                tree_clean, max_distance=d_max, output_type="coo_matrix"
            )
            n_comp, comp_labels = connected_components(adj, directed=False)
            if n_comp > 1:
                comp_sizes = np.bincount(comp_labels)
                keep_mask &= comp_sizes[comp_labels] >= min_island_size

    clean_xy = dedup_xy[keep_mask]
    clean_color = dedup_color[keep_mask]
    removed_outliers_xy = dedup_xy[~keep_mask]

    # 3. Lock start_anchor: ego_pose (has x, y, yaw) -> orange_big fallback -> None
    if ego_pose is not None:
        start_anchor = np.asarray(ego_pose, dtype=np.float64)
        anchor_source = "ego_pose"
    else:
        start_anchor = _infer_start_anchor_from_orange_cones(clean_xy, clean_color)
        anchor_source = "orange_big" if start_anchor is not None else "none"

    return PhaseAResult(
        clean_xy=clean_xy,
        clean_color=clean_color,
        start_anchor=start_anchor,
        anchor_source=anchor_source,
        removed_outliers_xy=removed_outliers_xy,
        n_duplicates_merged=n_duplicates_merged,
    )


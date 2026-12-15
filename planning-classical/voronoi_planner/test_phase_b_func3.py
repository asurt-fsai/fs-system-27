"""
test_phase_b_func3.py — Visual verification & edge-case tests for Function 3
(build_2d_voronoi_graph) across clean and noisy JSON benchmark tracks.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from io_utils import load_track_json, plot_voronoi_graph
from phase_a import filter_cone_map_and_anchors
from phase_b import build_2d_voronoi_graph

INPUTS_ROOT = Path(
    os.environ.get(
        "VORONOI_INPUTS_ROOT",
        Path(__file__).resolve().parent.parent / "inputs" / "inputs" / "inputs",
    )
)

SHOWCASE_TRACKS = [
    ("clean_track1", INPUTS_ROOT / "JSON" / "train" / "track (1).json"),
    ("ghost_cones_track108", INPUTS_ROOT / "noisy_inputs" / "ghost_cones" / "track (108).json"),
    ("missing_cones_track1", INPUTS_ROOT / "noisy_inputs" / "missing_cones" / "track (1).json"),
    ("missing_colors_track108", INPUTS_ROOT / "noisy_inputs" / "missing_colors" / "track (108).json"),
    ("swapped_colors_track1", INPUTS_ROOT / "noisy_inputs" / "swapped_colors" / "track (1).json"),
    ("combinations_track121", INPUTS_ROOT / "noisy_inputs" / "combinations" / "track (121).json"),
]


def _graph_components(n_v: int, edges: np.ndarray) -> tuple[int, list[int]]:
    if n_v == 0 or len(edges) == 0:
        return 0, []
    u, v = edges[:, 0], edges[:, 1]
    adj = csr_matrix((np.ones(len(edges) * 2), (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n_v, n_v))
    n_comp, labels = connected_components(adj, directed=False)
    sizes = sorted(np.bincount(labels).tolist(), reverse=True)
    return int(n_comp), sizes


def run_edge_case_checks() -> None:
    """Verify <4 cones, collinear points, NaNs, and clean_color=None never crash."""
    for name, pts in [
        ("empty", np.empty((0, 2))),
        ("three_cones", np.array([[0, 0], [3, 0], [0, 3]], dtype=float)),
        ("collinear", np.array([[0, 0], [3, 0], [6, 0], [9, 0], [12, 0]], dtype=float)),
        ("with_nan", np.array([[0, 0], [3, 0], [np.nan, 1], [0, 3]], dtype=float)),
    ]:
        g = build_2d_voronoi_graph(pts)
        assert len(g.vertices) == 0 and len(g.edges) == 0, f"Expected empty graph for {name}"

    # Simple square with clean_color=None -> should build valid graph with neutral cost 1.5
    sq = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    g_sq = build_2d_voronoi_graph(sq, clean_color=None)
    assert len(g_sq.edges) == 0  # only 1 finite Voronoi vertex for 4 cocircular points -> 0 finite ridges
    print("[EDGE CASES] All crash guards passed!")


def run_showcase() -> None:
    out_dir = Path(__file__).parent / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    for tag, path in SHOWCASE_TRACKS:
        raw_xy, raw_color = load_track_json(path)
        res_a = filter_cone_map_and_anchors(raw_xy, raw_color)
        g = build_2d_voronoi_graph(res_a.clean_xy, res_a.clean_color)

        n_comp, top_sizes = _graph_components(len(g.vertices), g.edges)
        n_opp_nom = int((g.edge_costs <= 1.1).sum())
        n_opp_rec = int(((g.edge_costs > 1.7) & (g.edge_costs <= 2.1)).sum())
        n_neu = int((((g.edge_costs > 1.1) & (g.edge_costs <= 1.7)) | ((g.edge_costs > 2.1) & (g.edge_costs <= 2.7))).sum())
        n_same = int((g.edge_costs > 2.7).sum())

        print(
            f"[{tag:24s}] cones={len(res_a.clean_xy):3d} | "
            f"ridges={g.n_total_ridges:4d} -> kept={len(g.edges):4d} "
            f"(opp={n_opp_nom}, rec={n_opp_rec}, neu={n_neu}, same={n_same}) | "
            f"drop[inf={g.n_dropped_infinite}, narrow={g.n_dropped_narrow}, "
            f"wide={g.n_dropped_wide}, far_v={g.n_dropped_far_vertex}] | "
            f"V={len(g.vertices):3d}, comps={n_comp} top5={top_sizes[:5]}"
        )

        out_img = out_dir / f"func3_{tag}.png"
        plot_voronoi_graph(
            res_a.clean_xy,
            res_a.clean_color,
            g.vertices,
            g.edges,
            g.edge_costs,
            start_anchor=res_a.start_anchor,
            title=(
                f"Func 3 LOCKED ({tag}): kept={len(g.edges)} edges "
                f"[opp={n_opp_nom}, rec={n_opp_rec}, neu={n_neu}, same={n_same}] | comps={n_comp}"
            ),
            save_path=out_img,
            show=False,
        )
        print(f"   saved -> {out_img}")


if __name__ == "__main__":
    run_edge_case_checks()
    run_showcase()

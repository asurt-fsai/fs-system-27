"""
test_phase_b_func4.py — Visual verification of Function 4 (extract_closed_center_and_widths)
+ Gate 4b across the 6 showcase JSON tracks.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from io_utils import load_track_json, plot_phase_b_result
from phase_a import filter_cone_map_and_anchors
from phase_b import build_2d_voronoi_graph, extract_closed_center_and_widths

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


def run_showcase() -> None:
    out_dir = Path(__file__).parent / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    for tag, path in SHOWCASE_TRACKS:
        raw_xy, raw_color = load_track_json(path)
        ra = filter_cone_map_and_anchors(raw_xy, raw_color)
        g = build_2d_voronoi_graph(ra.clean_xy, ra.clean_color)
        res = extract_closed_center_and_widths(
            g, ra.clean_xy, ra.clean_color, start_anchor=ra.start_anchor
        )

        status = "PASS" if res.gate_4b_passed else f"FAIL({','.join(res.failure_reasons)})"
        print(
            f"[{tag:24s}] closed={str(res.is_closed):5s} | pts={len(res.raw_track):3d} | "
            f"len={res.loop_length_m:6.1f}m | bridges={res.n_bridges_added} | "
            f"dir={res.direction_source:11s} | maxTurn={res.max_macro_turn_deg:5.1f}deg | "
            f"medW={res.median_width_m:4.2f}m | Gate4b={status}"
        )

        out_img = out_dir / f"func4_{tag}.png"
        plot_phase_b_result(
            ra.clean_xy,
            ra.clean_color,
            g.vertices,
            g.edges,
            res.raw_track,
            res.is_closed,
            bridge_edges=res.bridge_edges,
            start_anchor=ra.start_anchor,
            title=(
                f"Func 4 PROTOTYPE ({tag}): len={res.loop_length_m:.0f}m, "
                f"pts={len(res.raw_track)}, bridges={res.n_bridges_added}, Gate4b={status}"
            ),
            save_path=out_img,
            show=False,
        )
        print(f"   saved -> {out_img}")


if __name__ == "__main__":
    run_showcase()

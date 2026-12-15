"""
test_phase_a.py — Quick visual verification of Function 1 (filter_cone_map_and_anchors)
on your senior's clean and ghost-cone JSON tracks.
"""

import os
from pathlib import Path

from io_utils import load_track_json, plot_phase_a_result
from phase_a import filter_cone_map_and_anchors

INPUTS_ROOT = Path(
    os.environ.get(
        "VORONOI_INPUTS_ROOT",
        Path(__file__).resolve().parent.parent / "inputs" / "inputs" / "inputs",
    )
)


def run_demo() -> None:
    clean_file = INPUTS_ROOT / "JSON" / "train" / "track (1).json"
    ghost_files = sorted((INPUTS_ROOT / "noisy_inputs" / "ghost_cones").glob("*.json"))
    ghost_file = ghost_files[0]

    for label, path in [("CLEAN", clean_file), ("GHOST_CONES", ghost_file)]:
        raw_xy, raw_color = load_track_json(path)
        res = filter_cone_map_and_anchors(
            raw_xy,
            raw_color,
            ego_pose=None,
            d_merge=0.5,
            d_max=5.5,
            min_island_size=1,
        )
        print(
            f"[{label}] {path.name}: raw={len(raw_xy)} | "
            f"merged_dups={res.n_duplicates_merged} | "
            f"dropped_ghosts={len(res.removed_outliers_xy)} | "
            f"kept={len(res.clean_xy)} | anchor({res.anchor_source})={res.start_anchor}"
        )
        out_img = Path(__file__).parent / f"preview_phase_a_{label.lower()}.png"
        plot_phase_a_result(
            raw_xy,
            raw_color,
            res.clean_xy,
            res.clean_color,
            res.removed_outliers_xy,
            res.start_anchor,
            title=f"Phase A ({label}): {path.name}",
            save_path=out_img,
            show=False,
        )
        print(f"   saved plot -> {out_img}")


if __name__ == "__main__":
    run_demo()

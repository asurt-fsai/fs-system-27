# 2D Voronoi Global Path Planner (ASURT FS-AI)

Pure Python/NumPy/SciPy global path planner (zero ROS imports in core math) for Trackdrive centerline extraction and smoothing from a closed-loop SLAM cone map.

## Module Overview

| File | Scope | Status |
| --- | --- | --- |
| `phase_a.py` | Function 1 — `filter_cone_map_and_anchors` (deduplication, outlier guard, start anchor lock) | Locked |
| `phase_b.py` | Function 3 — `build_2d_voronoi_graph` (color-blind soft-cost Voronoi graph) | Locked (v2) |
| `phase_b.py` | Function 4 + Gate `4b` — `extract_closed_center_and_widths` (closed loop extraction & validation) | Prototype (revertible block) |
| `phase_c.py` | Function 5 — `interp_and_smooth_reftrack` (periodic cubic B-spline smoothing + width compensation) | Prototype (revertible) |
| `io_utils.py` | JSON track loader and headless Matplotlib plotting helpers | Active |

## Running Tests

Dependencies: `numpy`, `scipy`, `matplotlib`.

Point `VORONOI_INPUTS_ROOT` to your local track JSON dataset folder:

```bash
export VORONOI_INPUTS_ROOT=/path/to/inputs
MPLBACKEND=Agg python3 test_phase_a.py
MPLBACKEND=Agg python3 test_phase_b_func3.py
MPLBACKEND=Agg python3 test_phase_b_func4.py
MPLBACKEND=Agg python3 test_phase_c_func5.py
```

## Documentation

* `docs/PHASE_A_FUNC1_DOCS.md`
* `docs/PHASE_B_FUNC3_DOCS.md`
* `docs/PHASE_B_FUNC4_DOCS.md`

# Phase B — Function 3 Documentation: `build_2d_voronoi_graph`

**Source File:** `../phase_b.py`  
**Test Script:** `../test_phase_b_func3.py`  
**Pipeline Stage:** Phase B (2D Voronoi Core) — builds and filters the candidate centerline skeleton graph from Phase-A cleaned cones.

---

## 1. Purpose & Scope
`build_2d_voronoi_graph` computes a 2D Voronoi diagram over the cleaned cone coordinates (`clean_xy`) and filters raw Voronoi ridges down to a clean, connected road-skeleton graph (`VoronoiGraph`) with per-vertex clearance radii and soft edge costs.

**Explicit Scope Boundary:**
* Function 3 **never deletes cones** and **never hard-deletes edges by color** (so `swapped_colors` and `missing_colors` tracks stay intact).
* Dead-end spur pruning, loop extraction, smooth turn-angle disambiguation (`C_seg <= 90°`), and missing-cone endpoint gap bridging are handled downstream in **Function 4 (`extract_closed_center_and_widths`)**.
* Optional `LEFT / RIGHT` `side_tags` from `clear_driven_corridor` will be discussed and integrated when connecting live Lap-1 `/odom` in `Simulation-27`.

---

## 2. Function Signature, Inputs, Outputs & Locked Parameters

```python
build_2d_voronoi_graph(
    clean_xy: np.ndarray,                 # [N, 2] float64 -> [x, y] in meters
    clean_color: Optional[np.ndarray] = None,  # [N] str -> 'blue', 'yellow', 'orange_big', 'unknown'
    w_min: float = 1.0,                   # hard min generating-cone distance [m]
    w_max: float = 8.0,                   # hard max generating-cone distance [m]
    r_max: float = 4.5,                   # max Voronoi vertex clearance radius [m] (flying-vertex guard)
    w_nominal_min: float = 2.5,           # nominal StarkStrom lower width bound [m] (no penalty)
    w_nominal_max: float = 6.5,           # nominal StarkStrom upper width bound [m] (no penalty)
    cost_opposite: float = 1.0,           # blue <-> yellow soft cost
    cost_neutral: float = 1.5,            # unknown / orange_big soft cost
    cost_same_side: float = 3.0,          # blue-blue / yellow-yellow soft cost
    width_penalty: float = 1.0,           # added when d < 2.5 m or d > 6.5 m
) -> VoronoiGraph
```

### Output (`VoronoiGraph` dataclass)
| Field | Type / Shape | Meaning |
| --- | --- | --- |
| `vertices` | `float64 [N_v, 2]` | Compacted kept Voronoi vertex `(x, y)` coordinates |
| `edges` | `int64 [N_e, 2]` | Kept Voronoi edge vertex index pairs `(u, v)` into `vertices` |
| `clearance_r` | `float64 [N_v]` | Distance from each kept Voronoi vertex to its nearest cone (`[m]`) |
| `edge_widths` | `float64 [N_e]` | Distance `d` between the 2 generating cones `(c_i, c_j)` (`[m]`) |
| `edge_costs` | `float64 [N_e]` | Combined soft cost (`color_cost + width_penalty`) |
| `edge_cone_pairs` | `int64 [N_e, 2]` | Generating cone index pairs `(c_i, c_j)` into `clean_xy` |
| `n_*` counters | `int` | Diagnostic drop/penalty counters (`total`, `infinite`, `narrow`, `wide`, `far_vertex`, `width_penalized`) |

### Locked Soft Cost Table
| Edge Type | Generating Cone Width `d` | Combined `edge_cost` | Role in Function 4 |
| --- | :---: | :---: | --- |
| Opposite (`blue–yellow`) | `[2.5, 6.5] m` (nominal) | **`1.0`** | Primary centerline (solid green in plots) |
| Neutral (`unknown`/`orange_big`) | `[2.5, 6.5] m` (nominal) | **`1.5`** | Color-missing / start-gate centerline (solid gray) |
| Opposite (`blue–yellow`) | `[1.0, 2.5)` or `(6.5, 8.0] m` | **`2.0`** | Hairpin-diagonal / inside-ghost recovery (solid cyan) |
| Neutral (`unknown`/`orange_big`) | `[1.0, 2.5)` or `(6.5, 8.0] m` | **`2.5`** | Neutral recovery (solid gray) |
| Same-side (`blue–blue`/`yellow–yellow`) | `[2.5, 6.5] m` | **`3.0`** | Swapped-color fallback / pruned if spur (dashed red) |
| Same-side (`blue–blue`/`yellow–yellow`) | `[1.0, 2.5)` or `(6.5, 8.0] m` | **`4.0`** | Lowest priority fallback (dashed red) |

---

## 3. Data-Driven Parameter Justification (Why v1 `[2.5, 6.5] / r=4.0` Was Upgraded to Locked v2 `[1.0, 8.0] / r=4.5`)
Visual inspection of the 6 showcase plots + benchmarking all 958 tracks caught 3 real failure modes in v1:
1. **Tight hairpin apex cutoffs on 100% clean tracks:** At sharp hairpins (e.g., `clean_track1` at `(-94.6, 23)` and `(20, 5)`), Voronoi pairs the inner apex cone with outer boundary cones **diagonally** across the turn (`d = 6.67–7.58 m`, `clearance_r = 3.80–4.13 m`). Hard `w_max = 6.5 m` and `r_max = 4.0 m` cut off the real green curve, leaving only the red same-side shortcut behind the inner cone! Widening to `w_max = 8.0 m, r_max = 4.5 m` restored **100%** of those hairpin tips.
2. **Position noise shattering (`noise_in_position`):** Jittered cone positions pushed real opposite-color pairs down to `~1.8–2.4 m` (`< 2.5 m`), breaking `noise_in_position` into a median of **14.5 pieces** (`5.9%` 1-comp). Widening `w_min` to `1.0 m` with a `+1.0` soft width penalty jumped `noise_in_position` to **`86.0%`** 1-component (`median = 1.0` piece).
3. **Inside-track ghost splits (`ghost_cones`):** Inside ghosts split `3.5 m` lanes into `~1.5 m` sub-gaps (`0.0%` 1-comp in v1). Keeping `[1.0, 2.5) m` recovery edges jumped `ghost_cones` from **`0.0%` → `96.3%`** 1-component (`98.5%` dominant loop), routing cleanly around inside ghosts until `clear_driven_corridor` removes them live in CARLA.
4. **Missing-cone gaps (`missing_cones`):** Intentionally **not** solved by inflating `w_max` past `8.0 m` (which would connect unrelated straights across the infield). Handled cleanly by endpoint gap-bridging in Function 4.

---

## 4. Full 958-Track Benchmark (v1 Baseline vs. Locked v2)

| Suite | Tracks | Crashes | v1 1-Comp % | **Locked v2 1-Comp %** | **Locked v2 Dom (`≥ 90%` V)** | Med Pieces | Med Width-Penalized | Med Far-V Drops | ms/track |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `JSON/train` | 142 | 0 | 92.3% | **97.2%** | **98.6%** | 1.0 | 1.0 | 254.0 | 25.3 |
| `noise_in_position` | 136 | 0 | 5.9% | **86.0%** | **87.5%** | 1.0 | 27.5 | 282.0 | 25.9 |
| `missing_colors` | 136 | 0 | 93.4% | **97.8%** | **98.5%** | 1.0 | 1.0 | 246.0 | 24.5 |
| `missing_cones` | 136 | 0 | 11.0% | **24.3%** | **29.4%** | 4.0 | 4.0 | 217.0 | 23.0 |
| `ghost_cones` | 136 | 0 | 0.0% | **96.3%** | **98.5%** | 1.0 | 62.0 | 291.5 | 31.9 |
| `swapped_colors` | 136 | 0 | 93.4% | **97.8%** | **98.5%** | 1.0 | 1.0 | 246.0 | 25.6 |
| `combinations` | 136 | 0 | 6.6% | **58.1%** | **61.0%** | 1.0 | 36.5 | 267.5 | 28.6 |

---

## 5. Locked Visual Showcase Runs

| Track | Cones | Total Ridges | Kept Edges (`opp / rec / neu / same`) | Vertices | Connected Components |
| --- | :---: | :---: | :---: | :---: | :---: |
| `JSON/train/track (1).json` | 470 | 1379 | `572` (`443 / 13 / 3 / 113`) | 521 | **1** |
| `ghost_cones/track (108).json` | 293 | 841 | `404` (`246 / 25 / 4 / 129`) | 351 | **1** |
| `missing_cones/track (1).json` | 412 | 1208 | `482` (`370 / 16 / 3 / 93`) | 446 | **4** *(true missing-cone gaps)* |
| `missing_colors/track (108).json` | 236 | 663 | `248` (`125 / 0 / 116 / 7`) | 242 | **1** |
| `swapped_colors/track (1).json` | 470 | 1379 | `572` (`153 / 4 / 3 / 412`) | 521 | **1** |
| `combinations/track (121).json` | 259 | 754 | `310` (`79 / 8 / 3 / 220`) | 288 | **6** *(true missing-cone gaps)* |

* ![Clean Track 1](images/func3_clean_track1.png)
* ![Ghost Cones Track 108](images/func3_ghost_cones_track108.png)
* ![Missing Cones Track 1](images/func3_missing_cones_track1.png)
* ![Missing Colors Track 108](images/func3_missing_colors_track108.png)
* ![Swapped Colors Track 1](images/func3_swapped_colors_track1.png)
* ![Combinations Track 121](images/func3_combinations_track121.png)

# Phase B — Function 4 Documentation (PROTOTYPE): `extract_closed_center_and_widths` + Gate `4b`

> [!NOTE]
> **Status: PROTOTYPE (to be studied & revised by user).** All design trade-offs and open revision items are recorded both below and in the `TO BE STUDIED` section of `PAPERS TRAIIL2/EXTRACT_DIGRAMS/EL BTA3 EL HOWA HELW ISA YA RAB YA3NY.txt`.

**Source File:** `../phase_b.py`  
**Test Script:** `../test_phase_b_func4.py`  
**Pipeline Stage:** Phase B (Closed Centerline Extraction + Gate `4b`) — turns Function 3's `VoronoiGraph` into one ordered, closed centerline `[x, y, w_tr_right, w_tr_left]` ready for Phase C smoothing.

---

## 1. Function Signature & Output

```python
extract_closed_center_and_widths(
    vor_graph: VoronoiGraph,                 # from Function 3 (build_2d_voronoi_graph)
    clean_xy: np.ndarray,                    # [N_c, 2] from Phase A (used for cone-color direction fallback)
    clean_color: Optional[np.ndarray] = None,# [N_c] optional cone colors
    start_anchor: Optional[np.ndarray] = None,# [3] = [x, y, yaw] from Phase A
    lap1_poses: Optional[np.ndarray] = None, # [P, 2..3] optional live Lap-1 poses (CARLA)
    d_bridge_max: float = 22.0,              # max missing-cone endpoint bridge distance [m]
    max_align_deg: float = 65.0,             # max heading misalignment for 10–22 m bridges
    min_loop_len_m: float = 30.0,            # reject tiny ghost/hairpin pocket loops
    phi_max_deg: float = 90.0,               # Gate 4b macro turn-angle threshold
) -> PhaseBResult
```

### Output (`PhaseBResult` dataclass)
* `raw_track [M, 4]` — unclosed periodic array `[x, y, w_tr_right, w_tr_left]` (exact format expected by TUM `tph` Phase C; row `0` is **not** duplicated at the end).
* `loop_vertex_indices [M]`, `is_closed`, `loop_length_m`, `n_bridges_added`, `bridge_edges`, `direction_source` (`'lap1_poses' | 'ego_pose' | 'cone_colors' | 'default'`).
* **Gate `4b` diagnostics:** `gate_4b_passed`, `c_poly_ok`, `c_seg_ok`, `max_macro_turn_deg`, `c_width_ok`, `median_width_m`, `failure_reasons`.

---

## 2. Algorithm Walkthrough (6 Steps)
1. **Tiny-stub trim (`_prune_tiny_stubs`):** Removes ONLY tiny dead-end side-whiskers (`≤ 2` hops and `≤ 4.5 m` into a `degree ≥ 3` junction) so real open missing-cone chain ends stay untouched.
2. **2-Pass Missing-Cone Gap Bridging (`_bridge_missing_cone_gaps`, skipped if main 2-core is already closed):**
   * First checks a 2-core preview: if a dominant closed component (`≥ 30` vertices and `≥ 75%` of active vertices) already exists, skips gap-bridging completely (e.g., `ipg_track` gets `0` unused infield bridges).
   * **Pass 1 (`endpoint ↔ endpoint`):** Matches open `degree = 1` chain endpoints pointing toward each other (`≤ 85°` for tight `≤ 10 m` corner gaps; `≤ 65°` for `10–22 m` straight gaps).
   * **Pass 2 (`endpoint → far chain/pocket`):** Connects any still-unmatched open endpoint straight ahead (`≤ 60°`, `≤ 15 m`) to the closest vertex in another component (or `> 15` hops away along a single open horseshoe), closing gaps where the opposite side ends in a closed hairpin pocket.
3. **Full 2-Core Spur Pruning (`_prune_all_spurs_2core`):** Now that gaps are bridged, iteratively deletes all remaining `degree = 1` spurs in `O(V + E)`.
4. **Geometry-First Smooth Closed-Cycle Extraction (`_walk_smooth_cycle`):**
   * Seeds from clean low-cost `degree = 2` edges in the top components.
   * Uses a **`3.5 m` lookback heading** + **`3.0 m` branch lookahead heading** so Voronoi micro-sawtooth doesn't distort junction angles.
   * Primary rule: **smallest turn angle first**, with Function 3's `edge_cost` only as a weak tie-breaker (`w_color = 8°` per cost unit — never strong enough to force a `90°` grass shortcut on `swapped_colors`!).
   * Bounded backtracking (`max_backtracks = 120`) escapes dead ends; selects the best `C_poly`-simple, longest loop (or closest to `lap1_poses` when live).
   * **Post-walk local detour shortcut pass (`_prune_local_detours` + `_shortest_chord_bfs`):** Scans short segments (`2–12` vertices, `≤ 24 m`) containing sharp spikes (`≥ 80°`) and replaces them with a `≤ 4`-hop BFS Voronoi graph chord across the base ONLY if the shortcut is shorter (`< 88%`), strictly smoother (`max_turn` drops `≥ 15°`, `sum_turn` drops `≥ 45°`), bends `≤ 78°` itself (protecting real hairpins!), and preserves `C_poly`.
5. **Start Anchor & CW/CCW Direction:** Rolls loop so the vertex closest to `start_anchor` is index `0`. Enforces forward direction via priority `lap1_poses → ego_pose yaw → blue-left / yellow-right cross-product vote`.
6. **Widths + Gate `4b`:** Sets `w_tr_right = w_tr_left = clearance_r`, checks `is_closed`, `C_poly` (exact 2D segment intersection), `C_seg` (`2.5 m` macro chord turn angle), and `C_width` (`median ∈ [2.5, 6.5] m`, all points `∈ [0.8, 9.5] m`).

---

## 3. Full 958-Track Prototype Benchmark (Cones-Only Mode — No `lap1_poses`, No `ego_pose`)

| Suite | Tracks | Crashes | **Closed %** | **`C_poly` (Simple) %** | **`C_width` %** | `C_seg ≤ 90°` (raw) | Median Length | Median Max Turn |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `JSON/train` | 142 | 0 | **98.6%** | **98.6%** | **98.6%** | 73.9% | 542 m | 68.8° |
| `missing_colors` | 136 | 0 | **98.5%** | **98.5%** | **98.5%** | 74.3% | 526 m | 68.6° |
| `swapped_colors` | 136 | 0 | **98.5%** | **98.5%** | **98.5%** | 73.5% | 526 m | 68.6° |
| `noise_in_position` | 136 | 0 | **95.6%** | **94.1%** | **98.5%** | 14.0% | 560 m | 119.9° |
| `ghost_cones` | 136 | 0 | **95.6%** | **95.6%** | **98.5%** | 19.9% | 536 m | 116.2° |
| `missing_cones` | 136 | 0 | **88.2%** | **87.5%** | **98.5%** | 9.6% | 509 m | 102.0° |
| `combinations` | 136 | 0 | **86.8%** | **86.8%** | **98.5%** | 8.1% | 522 m | 116.2° |

### Honest Open Items for Future Revision
1. **Raw `C_seg ≤ 90°` threshold:** Visually flawless sharp 180° hairpins (e.g., `clean_track1`, `swapped_colors_track1`) hit **`~103°`** over a raw 2.5 m Voronoi chord, and single inside-track ghost wiggles hit **`~120–130°`** before Function 5 smoothing. When revising Gate `4b`, consider evaluating `C_seg` on a lightly smoothed chord or checking strict `≤ 90°` *after* Function 5 spline smoothing.
2. **Remaining ~12% unclosed `missing_cones` / `combinations` tracks:** Usually tracks with `> 22 m` consecutive missing-cone gaps (5+ missing cones in a row) or double-sided missing hairpins.
3. **Runtime optimization:** Currently `~61–142 ms` (including JSON disk I/O); caching lookback/lookahead vectors in `_walk_smooth_cycle` can cut pure algorithm time well under `10 ms`.

---

## 4. Visual Showcase Plots (All 6/6 Closed & `C_poly`-Simple!)
* ![Clean Track 1](images/func4_clean_track1.png)
* ![Swapped Colors Track 1](images/func4_swapped_colors_track1.png)
* ![Missing Colors Track 108](images/func4_missing_colors_track108.png)
* ![Ghost Cones Track 108](images/func4_ghost_cones_track108.png)
* ![Missing Cones Track 1](images/func4_missing_cones_track1.png)
* ![Combinations Track 121](images/func4_combinations_track121.png)

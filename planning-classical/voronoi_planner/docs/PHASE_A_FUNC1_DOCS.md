# Phase A — Function 1 Documentation: `filter_cone_map_and_anchors`

**Source File:** `../phase_a.py`  
**Test Script:** `../test_phase_a.py`  
**Pipeline Stage:** Phase A (Cone Map Pre-Processing & Anchor Locking) — Post-SLAM entry point of the 2D Voronoi Global Path Planner.

---

## 1. Purpose & Scope
`filter_cone_map_and_anchors` cleans raw SLAM cone coordinates before 2D Voronoi runs. Specifically, it:
1. Removes non-finite (`NaN` / `Inf`) coordinates.
2. Merges double-detected (duplicate) cones within `d_merge = 0.5 m` into a single cone.
3. Removes far isolated ghost cones (`> d_max = 5.5 m` from any neighbor) and small disconnected floating ghost clusters (`< min_island_size = 10` cones).
4. Locks a fixed `start_anchor` (`[x, y, yaw]`) for downstream loop ordering.

**Explicit Scope Boundary:** Close-in ghost cones sitting `1–4 m` from the track boundaries (or inside the lane) are **not** deleted by `d_max = 5.5 m` — they are handled downstream in Phase B (Voronoi ridge width filtering, spur pruning, and smooth main-cycle extraction) and, once live in `Simulation-27`, by `clear_driven_corridor` using Lap-1 `/odom` poses.

---

## 2. Function Signature, Inputs, Outputs & Parameters

```python
filter_cone_map_and_anchors(
    cones_xy: np.ndarray,               # [N, 2] float64 -> [x, y] in meters
    cones_color: np.ndarray,            # [N] str -> 'blue', 'yellow', 'orange_big', 'unknown'
    ego_pose: Optional[np.ndarray] = None,  # [3] -> [x, y, yaw] at loop closure (None for static JSONs)
    d_merge: float = 0.5,               # duplicate merge radius [m]
    d_max: float = 5.5,                 # max valid cone-to-cone neighbor distance [m]
    min_island_size: int = 10,          # minimum connected component size to keep
) -> PhaseAResult
```

### Output (`PhaseAResult` dataclass)
| Field | Type / Shape | Meaning |
| --- | --- | --- |
| `clean_xy` | `float64 [N_c, 2]` | Deduplicated, outlier-free cone coordinates `[x, y]` |
| `clean_color` | `str [N_c]` | Resolved cone color labels |
| `start_anchor` | `Optional[float64 [3]]` | `[x, y, yaw]` (`yaw = NaN` if inferred from `orange_big` cones only) |
| `anchor_source` | `str` | `'ego_pose'`, `'orange_big'`, or `'none'` |
| `removed_outliers_xy` | `float64 [N_out, 2]` | Coordinates of dropped stray ghosts / small islands |
| `n_duplicates_merged` | `int` | Count of duplicate detections collapsed |

### Parameter Justification
* **`d_merge = 0.5 m`:** Formula Student cone bases are `~0.23 m` wide and SLAM position noise is `~0.2–0.3 m`, while real neighboring cones on tight hairpins remain `> 1.2–1.5 m` apart. `0.5 m` safely merges double detections without merging separate real cones.
* **`d_max = 5.5 m`:** Taken from **StarkStrom Augsburg CLC (2024, Sec. IV-A & VIII-C)** — FSD rulebook max same-boundary cone spacing (`5.0 m`) plus a `+0.5 m` SLAM noise buffer, verified on 9 official FSD tracks.
* **`min_island_size = 10`:** Removes small disconnected ghost clusters (`1–9` cones outside the track) without deleting real track segments split by missing cones (see Section 5).

---

## 3. Algorithm Walkthrough
1. **Sanitize (`NaN` / `Inf` & Empty Guard):** Strips any non-finite rows and handles `N == 0` or `N == 1` cleanly before building KD-Trees.
2. **KD-Tree + Explicit Stack DFS Deduplication (`r = d_merge = 0.5 m`):**
   * Builds a `scipy.spatial.cKDTree` on `(x, y)` (order- and color-independent).
   * For each unvisited cone, runs an explicit stack DFS pulling in all unvisited neighbors within `0.5 m` (`query_ball_point`), catching chained duplicates (`A → B → C`).
   * Merges each cluster into 1 cone using the mean `(x, y)` and `_resolve_cluster_color`: preserves `'orange_big'` if present, ignores `'unknown'` if any known color exists (majority vote), and outputs `'unknown'` only if every cone in the cluster is `'unknown'`.
3. **Second KD-Tree (`k = 2`) + Island Filter (`d_max = 5.5 m`):**
   * Queries `k = 2` on the deduplicated cones (index `0` is self, index `1` is nearest other cone) and drops cones with `nearest_dist > 5.5 m`.
   * Builds a `5.5 m` proximity graph (`sparse_distance_matrix`) and runs `connected_components`, keeping every connected component with `size >= min_island_size (10)`.
4. **`start_anchor` Priority Chain:**
   1. **`ego_pose`** (first choice when live in `Simulation-27` / car — provides both position `[x, y]` AND heading `yaw`).
   2. **`orange_big` centroid** (fallback on static JSON maps where `ego_pose is None`; sets `yaw = NaN` to be resolved in Phase B).
   3. **`None`** (fallback when neither `ego_pose` nor `orange_big` cones exist, e.g., some `combinations/` maps).

---

## 4. Handled Edge Cases
* **Undefined / `'unknown'` cone colors:** Never crashes; ignored during duplicate color voting unless the entire cluster is `'unknown'`.
* **Color conflict on duplicate cones:** Resolved deterministically (`orange_big` priority → majority vote among known colors).
* **Chaining during deduplication:** Safe at `d_merge = 0.5 m` because real track cones are spaced `3–5 m` apart (`> 1.2 m` even in tight hairpins); avoid raising `d_merge` above `1.0 m`.
* **Disconnected floating ghost clusters (2–9 ghosts outside the track):** Caught by `min_island_size = 10` even when ghosts sit close to each other.
* **Empty / 1-cone / `NaN` inputs:** Handled gracefully with zero exceptions.

---

## 5. Bug Caught via 958-Track Benchmark & Fix

### What Went Wrong (Old Rule: `keep_largest_island = True`)
Think of the racetrack like a **beaded necklace** where cones within `5.5 m` are tied together into one loop:
* When 2–3 cones went missing on a straight (e.g., `missing_cones/track (1).json`), the gap exceeded `5.5 m` and snapped the necklace into **5 big real pieces** (`92, 88, 72, 64, 46` cones).
* The old rule kept **only the single biggest island** (`92` cones) and **deleted the other 320 real cones (78% of the entire racetrack!)**.
* Across the full benchmark, **94 / 136** `missing_cones` tracks, **20 / 136** `noise_in_position` tracks, and **51 / 136** `combinations` tracks lost `> 20` real cones.

### The 1-Line Fix (`min_island_size = 10`)
Replaced `comp_labels == main_comp` with `comp_sizes[comp_labels] >= min_island_size`:
* Floating ghost clusters (`1–9` cones) are **still deleted**.
* Real track sections split by missing cones (`>= 10` cones) are **all preserved** (`409 / 412` cones saved on `missing_cones/track (1).json`).

![Before vs After Fix on missing_cones/track (1).json](images/bug_before_after_missing_cones_track1.png)

### Full 958-Track Benchmark (Before vs. After Fix)
| Dataset | Tracks | Crashes | Kept % (Before) | Kept % (**After**) | Tracks Losing >20 Cones (Before → **After**) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `JSON/train` | 142 | 0 | 99.0% | **99.57%** | 2 → **1** |
| `noise_in_position` | 136 | 0 | 94.0% | **99.85%** | 20 → **1** |
| `missing_colors` | 136 | 0 | 99.6% | **100.00%** | 1 → **0** |
| `missing_cones` | 136 | 0 | 61.7% | **98.37%** | 94 → **6** |
| `ghost_cones` | 136 | 0 | 99.2% | **99.24%** | 0 → **0** |
| `swapped_colors` | 136 | 0 | 99.6% | **100.00%** | 1 → **0** |
| `combinations` | 136 | 0 | 80.2% | **98.75%** | 51 → **4** |

---

## 6. Four Additional JSON Track Runs (After Fix)

| Run | Suite & File | Raw Cones | Duplicates Merged | Outliers Dropped | Kept Cones | Start Anchor (`orange_big`) |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| 1 | `JSON/train/track (102).json` | 728 | 0 | 0 | **728** | `[-75.64, 11.34]` |
| 2 | `noisy_inputs/ghost_cones/track (108).json` | 295 | 2 | 0 | **293** | `[-7.53, 41.17]` |
| 3 | `noisy_inputs/missing_colors/track (108).json` | 236 | 0 | 0 | **236** | `[-7.82, 39.63]` |
| 4 | `noisy_inputs/combinations/track (108).json` | 295 | 4 | 0 | **291** | `[-7.53, 41.17]` |

### Run 1 — Clean (`JSON/train/track (102).json`)
![Run 1 Clean](images/run1_clean.png)

### Run 2 — Ghost Cones (`noisy_inputs/ghost_cones/track (108).json`)
![Run 2 Ghost Cones](images/run2_ghost_cones.png)

### Run 3 — Missing Colors (`noisy_inputs/missing_colors/track (108).json`)
![Run 3 Missing Colors](images/run3_missing_colors.png)

### Run 4 — Combinations (`noisy_inputs/combinations/track (108).json`)
![Run 4 Combinations](images/run4_combinations.png)

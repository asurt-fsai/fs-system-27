"""
phase_b.py — Phase B (2D Voronoi Core) of the 2D Voronoi Global Path Planner.
Function 3: build_2d_voronoi_graph (LOCKED v2 — pure Python/NumPy/SciPy, zero ROS imports).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import QhullError, Voronoi, cKDTree


@dataclass
class VoronoiGraph:
    """Filtered 2D Voronoi skeleton graph returned by Function 3 (build_2d_voronoi_graph)."""

    vertices: np.ndarray          # [N_v, 2] float64 — compacted Voronoi vertex (x, y) coords
    edges: np.ndarray             # [N_e, 2] int64   — index pairs (u, v) into `vertices`
    clearance_r: np.ndarray       # [N_v]    float64 — distance from each vertex to nearest cone [m]
    edge_widths: np.ndarray       # [N_e]    float64 — generating-cone pair distance d [m]
    edge_costs: np.ndarray        # [N_e]    float64 — combined soft cost (color + out-of-nominal width)
    edge_cone_pairs: np.ndarray   # [N_e, 2] int64   — generating cone indices (c_i, c_j) into clean_xy
    # Drop counters for diagnostics & benchmarking
    n_total_ridges: int = 0
    n_dropped_infinite: int = 0
    n_dropped_narrow: int = 0
    n_dropped_wide: int = 0
    n_dropped_far_vertex: int = 0
    n_width_penalized: int = 0


def _empty_voronoi_graph() -> VoronoiGraph:
    """Returns an empty VoronoiGraph when Voronoi cannot be constructed or all ridges are filtered."""
    return VoronoiGraph(
        vertices=np.empty((0, 2), dtype=np.float64),
        edges=np.empty((0, 2), dtype=np.int64),
        clearance_r=np.empty((0,), dtype=np.float64),
        edge_widths=np.empty((0,), dtype=np.float64),
        edge_costs=np.empty((0,), dtype=np.float64),
        edge_cone_pairs=np.empty((0, 2), dtype=np.int64),
    )


def _edge_color_cost(
    c1: str,
    c2: str,
    cost_opposite: float,
    cost_neutral: float,
    cost_same_side: float,
) -> float:
    """
    Soft color confidence cost for a Voronoi ridge between two generating cones:
      - blue <-> yellow (opposite sides): low cost (1.0, high confidence centerline ridge)
      - unknown / orange_big / anything else: neutral cost (1.5)
      - same known boundary color (blue-blue / yellow-yellow): high penalty (3.0, likely sideways spur)
    """
    pair = {c1, c2}
    if pair == {"blue", "yellow"}:
        return cost_opposite
    if c1 == c2 and c1 in ("blue", "yellow"):
        return cost_same_side
    return cost_neutral


def build_2d_voronoi_graph(
    clean_xy: np.ndarray,
    clean_color: Optional[np.ndarray] = None,
    w_min: float = 1.0,
    w_max: float = 8.0,
    r_max: float = 4.5,
    w_nominal_min: float = 2.5,
    w_nominal_max: float = 6.5,
    cost_opposite: float = 1.0,
    cost_neutral: float = 1.5,
    cost_same_side: float = 3.0,
    width_penalty: float = 1.0,
) -> VoronoiGraph:
    """
    Function 3 (LOCKED v2): Builds the filtered 2D Voronoi skeleton graph from Phase-A cleaned cones.

    Steps:
      0. Guard < 4 valid cones or degenerate collinear points (QhullError -> empty graph).
      1. Compute 2D Voronoi diagram via scipy.spatial.Voronoi(clean_xy).
      2. Compute clearance_r[v] = distance from each Voronoi vertex to its nearest cone via cKDTree.
      3. Filter every Voronoi ridge (v1, v2) with generating cones (c_i, c_j):
           - Drop infinite rays (v1 == -1 or v2 == -1).
           - Hard bounds: drop d < w_min (1.0 m) or d > w_max (8.0 m).
           - Flying-vertex guard: drop if clearance_r[v1] > r_max or clearance_r[v2] > r_max (4.5 m).
           - Soft cost: color cost (1.0 opp / 1.5 neutral / 3.0 same)
                        + width_penalty (1.0) if d is outside nominal StarkStrom [2.5, 6.5] m.
      4. Compact vertices to only those referenced by kept edges and return VoronoiGraph.
    """
    clean_xy = np.asarray(clean_xy, dtype=np.float64)
    if clean_xy.ndim != 2 or clean_xy.shape[1] != 2 or len(clean_xy) < 4:
        return _empty_voronoi_graph()

    if clean_color is None:
        colors = np.full(len(clean_xy), "unknown", dtype=str)
    else:
        colors = np.asarray(clean_color, dtype=str)
        if len(colors) != len(clean_xy):
            raise ValueError(
                f"clean_xy ({len(clean_xy)}) and clean_color ({len(colors)}) length mismatch"
            )

    finite_mask = np.isfinite(clean_xy).all(axis=1)
    if not np.all(finite_mask):
        clean_xy = clean_xy[finite_mask]
        colors = colors[finite_mask]
        if len(clean_xy) < 4:
            return _empty_voronoi_graph()

    # 1. Compute 2D Voronoi diagram
    try:
        vor = Voronoi(clean_xy)
    except QhullError:
        return _empty_voronoi_graph()

    if len(vor.vertices) == 0 or len(vor.ridge_vertices) == 0:
        return _empty_voronoi_graph()

    # 2. Clearance radius at every raw Voronoi vertex (distance to nearest cone)
    cone_tree = cKDTree(clean_xy)
    all_clearance_r, _ = cone_tree.query(vor.vertices, k=1)

    # 3. Filter ridges
    kept_raw_edges = []
    kept_widths = []
    kept_costs = []
    kept_cone_pairs = []

    n_total = len(vor.ridge_vertices)
    n_inf = 0
    n_narrow = 0
    n_wide = 0
    n_far_v = 0
    n_w_pen = 0

    for (v1, v2), (c_i, c_j) in zip(vor.ridge_vertices, vor.ridge_points):
        # Drop infinite outer rays
        if v1 == -1 or v2 == -1:
            n_inf += 1
            continue

        # Hard generating-cone distance bounds [w_min, w_max]
        dx = clean_xy[c_i, 0] - clean_xy[c_j, 0]
        dy = clean_xy[c_i, 1] - clean_xy[c_j, 1]
        d = float(np.hypot(dx, dy))

        if d < w_min:
            n_narrow += 1
            continue
        if d > w_max:
            n_wide += 1
            continue

        # Flying-vertex clearance check
        if all_clearance_r[v1] > r_max or all_clearance_r[v2] > r_max:
            n_far_v += 1
            continue

        # Soft cost = color confidence + out-of-nominal width penalty
        cost = _edge_color_cost(
            str(colors[c_i]),
            str(colors[c_j]),
            cost_opposite=cost_opposite,
            cost_neutral=cost_neutral,
            cost_same_side=cost_same_side,
        )
        if d < w_nominal_min or d > w_nominal_max:
            cost += width_penalty
            n_w_pen += 1

        kept_raw_edges.append((v1, v2))
        kept_widths.append(d)
        kept_costs.append(cost)
        kept_cone_pairs.append((c_i, c_j))

    if not kept_raw_edges:
        g = _empty_voronoi_graph()
        g.n_total_ridges = n_total
        g.n_dropped_infinite = n_inf
        g.n_dropped_narrow = n_narrow
        g.n_dropped_wide = n_wide
        g.n_dropped_far_vertex = n_far_v
        g.n_width_penalized = n_w_pen
        return g

    # 4. Compact vertices to only those referenced by kept edges
    raw_edges_arr = np.asarray(kept_raw_edges, dtype=np.int64)
    used_vertex_ids = np.unique(raw_edges_arr)

    remap = np.full(len(vor.vertices), -1, dtype=np.int64)
    remap[used_vertex_ids] = np.arange(len(used_vertex_ids), dtype=np.int64)

    vertices = vor.vertices[used_vertex_ids].astype(np.float64, copy=True)
    clearance_r = all_clearance_r[used_vertex_ids].astype(np.float64, copy=True)
    edges = remap[raw_edges_arr]

    return VoronoiGraph(
        vertices=vertices,
        edges=edges,
        clearance_r=clearance_r,
        edge_widths=np.asarray(kept_widths, dtype=np.float64),
        edge_costs=np.asarray(kept_costs, dtype=np.float64),
        edge_cone_pairs=np.asarray(kept_cone_pairs, dtype=np.int64),
        n_total_ridges=n_total,
        n_dropped_infinite=n_inf,
        n_dropped_narrow=n_narrow,
        n_dropped_wide=n_wide,
        n_dropped_far_vertex=n_far_v,
        n_width_penalized=n_w_pen,
    )


# =============================================================================
# === BEGIN FUNC4 PROTOTYPE (TO BE STUDIED — REVERTIBLE AS ONE BLOCK) ===
# Everything below this marker implements prototype Function 4 + Gate 4b
# (notes 1–7 in EL BTA3 EL HOWA HELW ISA YA RAB YA3NY.txt "TO BE STUDIED").
# Locked Function 3 above is completely independent and untouched.
# =============================================================================


@dataclass
class PhaseBResult:
    """Outputs and Gate 4b diagnostics from Function 4 (extract_closed_center_and_widths)."""

    raw_track: np.ndarray            # [M, 4] float64 = [x, y, w_tr_right, w_tr_left] (unclosed periodic)
    loop_vertex_indices: np.ndarray  # [M]    int64   indices into vor_graph.vertices
    is_closed: bool
    loop_length_m: float
    n_bridges_added: int
    bridge_edges: np.ndarray         # [K, 2] int64   synthetic bridge edges (u, v) into vor_graph.vertices
    direction_source: str            # 'lap1_poses' | 'ego_pose' | 'cone_colors' | 'default'
    # Gate 4b diagnostics
    gate_4b_passed: bool
    c_poly_ok: bool
    c_seg_ok: bool
    max_macro_turn_deg: float
    c_width_ok: bool
    median_width_m: float
    failure_reasons: List[str] = field(default_factory=list)


def _empty_phase_b_result(reason: str) -> PhaseBResult:
    return PhaseBResult(
        raw_track=np.empty((0, 4), dtype=np.float64),
        loop_vertex_indices=np.empty((0,), dtype=np.int64),
        is_closed=False,
        loop_length_m=0.0,
        n_bridges_added=0,
        bridge_edges=np.empty((0, 2), dtype=np.int64),
        direction_source="default",
        gate_4b_passed=False,
        c_poly_ok=False,
        c_seg_ok=False,
        max_macro_turn_deg=180.0,
        c_width_ok=False,
        median_width_m=0.0,
        failure_reasons=[reason],
    )


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    if n < 1e-9:
        return np.zeros(2, dtype=np.float64)
    return v / n


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    dot = float(np.clip(u[0] * v[0] + u[1] * v[1], -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def _build_adj(n_v: int, edges: np.ndarray, edge_costs: np.ndarray) -> List[Dict[int, float]]:
    adj: List[Dict[int, float]] = [{} for _ in range(n_v)]
    for (u, v), c in zip(edges, edge_costs):
        ui, vi = int(u), int(v)
        if ui == vi:
            continue
        cf = float(c)
        if vi not in adj[ui] or cf < adj[ui][vi]:
            adj[ui][vi] = cf
            adj[vi][ui] = cf
    return adj


def _prune_tiny_stubs(
    vertices: np.ndarray,
    adj: List[Dict[int, float]],
    max_hops: int = 2,
    max_len: float = 4.5,
) -> None:
    """
    Removes ONLY tiny dead-end side-whiskers (<= max_hops edges and <= max_len meters
    leading into a degree >= 3 junction) so real open missing-cone chain ends stay intact.
    """
    changed = True
    while changed:
        changed = False
        leaves = [i for i, nbs in enumerate(adj) if len(nbs) == 1]
        for leaf in leaves:
            if len(adj[leaf]) != 1:
                continue
            chain = [leaf]
            curr = leaf
            prev = -1
            total_len = 0.0
            hit_junction = False
            for _ in range(max_hops):
                nbs = [nb for nb in adj[curr] if nb != prev]
                if len(nbs) != 1:
                    break
                nxt = nbs[0]
                total_len += float(np.hypot(*(vertices[nxt] - vertices[curr])))
                if total_len > max_len:
                    break
                if len(adj[nxt]) >= 3:
                    hit_junction = True
                    break
                if len(adj[nxt]) == 2:
                    chain.append(nxt)
                    prev, curr = curr, nxt
                else:
                    break
            if hit_junction:
                for node in chain:
                    for nb in list(adj[node].keys()):
                        adj[nb].pop(node, None)
                    adj[node].clear()
                changed = True


def _connected_comps(adj: List[Dict[int, float]]) -> Tuple[np.ndarray, np.ndarray]:
    n_v = len(adj)
    comp = np.full(n_v, -1, dtype=np.int64)
    sizes: List[int] = []
    cid = 0
    for i in range(n_v):
        if comp[i] != -1 or len(adj[i]) == 0:
            continue
        q = deque([i])
        comp[i] = cid
        cnt = 0
        while q:
            u = q.popleft()
            cnt += 1
            for nb in adj[u]:
                if comp[nb] == -1:
                    comp[nb] = cid
                    q.append(nb)
        sizes.append(cnt)
        cid += 1
    return comp, np.asarray(sizes, dtype=np.int64)


def _endpoint_outward_tangent(
    vertices: np.ndarray,
    adj: List[Dict[int, float]],
    leaf: int,
    lookback_m: float = 4.5,
    max_hops: int = 5,
) -> np.ndarray:
    """Computes outward unit tangent pointing INTO the gap from a degree-1 chain endpoint."""
    curr = leaf
    prev = -1
    dist = 0.0
    for _ in range(max_hops):
        nbs = [nb for nb in adj[curr] if nb != prev]
        if len(nbs) != 1:
            break
        nxt = nbs[0]
        dist += float(np.hypot(*(vertices[nxt] - vertices[curr])))
        prev, curr = curr, nxt
        if dist >= lookback_m:
            break
    return _unit_vec(vertices[leaf] - vertices[curr])


def _bfs_hop_distance(adj: List[Dict[int, float]], start: int, goal: int, max_hops: int = 10) -> int:
    q = deque([(start, 0)])
    seen = {start}
    while q:
        u, d = q.popleft()
        if u == goal:
            return d
        if d >= max_hops:
            continue
        for nb in adj[u]:
            if nb not in seen:
                seen.add(nb)
                q.append((nb, d + 1))
    return max_hops + 1


def _bridge_missing_cone_gaps(
    vertices: np.ndarray,
    adj: List[Dict[int, float]],
    d_bridge_max: float = 22.0,
    max_align_deg: float = 65.0,
    short_gap_m: float = 10.0,
    short_align_deg: float = 85.0,
    cross_comp_bridge_max: float = 15.0,
    min_comp_size: int = 4,
    bridge_cost: float = 2.5,
) -> List[Tuple[int, int]]:
    """
    Reconstructs missing-cone gaps before full 2-core spur pruning in two passes:
      Pass 1 (endpoint <-> endpoint): matches open degree-1 chain ends pointing toward each other
        (<= 85 deg for tight <= 10 m corner gaps; <= 65 deg for longer 10–22 m straight gaps).
      Pass 2 (endpoint -> different component): handles gaps where the far side ends in a closed
        hairpin triangle (no degree-1 leaf) by connecting remaining open endpoints straight ahead
        (<= 60 deg, <= 15 m) to the closest vertex in a different component.
    """
    comp, comp_sizes = _connected_comps(adj)
    endpoints = [
        i for i, nbs in enumerate(adj)
        if len(nbs) == 1 and comp[i] >= 0 and comp_sizes[comp[i]] >= min_comp_size
    ]
    if not endpoints:
        return []

    tangents = {u: _endpoint_outward_tangent(vertices, adj, u) for u in endpoints}
    candidates: List[Tuple[float, int, int]] = []

    for idx_a in range(len(endpoints)):
        u = endpoints[idx_a]
        tu = tangents[u]
        if np.hypot(tu[0], tu[1]) < 1e-6:
            continue
        for idx_b in range(idx_a + 1, len(endpoints)):
            v = endpoints[idx_b]
            if v in adj[u]:
                continue
            vec = vertices[v] - vertices[u]
            d_uv = float(np.hypot(vec[0], vec[1]))
            if d_uv < 0.5 or d_uv > d_bridge_max:
                continue
            tv = tangents[v]
            if np.hypot(tv[0], tv[1]) < 1e-6:
                continue
            dir_uv = vec / d_uv
            ang_u = _angle_deg(tu, dir_uv)
            ang_v = _angle_deg(tv, -dir_uv)
            lim = short_align_deg if d_uv <= short_gap_m else max_align_deg
            if ang_u > lim or ang_v > lim:
                continue
            # Never fold a tiny chain immediately onto itself
            if comp[u] == comp[v] and _bfs_hop_distance(adj, u, v, max_hops=8) < 8:
                continue
            score = d_uv * (1.0 + 0.015 * (ang_u + ang_v))
            candidates.append((score, u, v))

    candidates.sort(key=lambda item: item[0])
    used = set()
    added: List[Tuple[int, int]] = []
    for _, u, v in candidates:
        if u in used or v in used:
            continue
        used.add(u)
        used.add(v)
        adj[u][v] = bridge_cost
        adj[v][u] = bridge_cost
        added.append((u, v))

    # Pass 2: Unmatched degree-1 endpoints facing a different component (e.g., closed hairpin pocket)
    remaining_eps = [u for u in endpoints if u not in used]
    if remaining_eps:
        # Refresh components after Pass 1 bridges
        comp2, sizes2 = _connected_comps(adj)
        active_nodes = np.array(
            [i for i, nbs in enumerate(adj) if len(nbs) > 0 and comp2[i] >= 0 and sizes2[comp2[i]] >= min_comp_size],
            dtype=np.int64,
        )
        if len(active_nodes) > 0:
            tree = cKDTree(vertices[active_nodes])
            p2_cands: List[Tuple[float, int, int]] = []
            for u in remaining_eps:
                tu = tangents[u]
                if np.hypot(tu[0], tu[1]) < 1e-6:
                    continue
                idxs = tree.query_ball_point(vertices[u], r=cross_comp_bridge_max)
                best_v = -1
                best_sc = float("inf")
                for loc_i in idxs:
                    v = int(active_nodes[loc_i])
                    if v == u or v in adj[u]:
                        continue
                    if comp2[v] == comp2[u] and _bfs_hop_distance(adj, u, v, max_hops=15) <= 15:
                        continue
                    vec = vertices[v] - vertices[u]
                    d_uv = float(np.hypot(vec[0], vec[1]))
                    if d_uv < 0.5:
                        continue
                    ang_u = _angle_deg(tu, vec / d_uv)
                    if ang_u > 60.0:
                        continue
                    sc = d_uv * (1.0 + 0.02 * ang_u)
                    if sc < best_sc:
                        best_sc = sc
                        best_v = v
                if best_v != -1:
                    p2_cands.append((best_sc, u, best_v))

            p2_cands.sort(key=lambda item: item[0])
            for _, u, v in p2_cands:
                if u in used:
                    continue
                used.add(u)
                adj[u][v] = bridge_cost
                adj[v][u] = bridge_cost
                added.append((u, v))

    return added


def _prune_all_spurs_2core(adj: List[Dict[int, float]]) -> None:
    """Iteratively strips all degree-1 vertices (O(V + E)) leaving the 2-core (closed cycles only)."""
    q = deque([i for i, nbs in enumerate(adj) if len(nbs) == 1])
    while q:
        u = q.popleft()
        if len(adj[u]) != 1:
            continue
        nb = next(iter(adj[u].keys()))
        adj[u].clear()
        adj[nb].pop(u, None)
        if len(adj[nb]) == 1:
            q.append(nb)


def _lookback_heading(vertices: np.ndarray, path: List[int], lookback_m: float = 3.5) -> np.ndarray:
    curr = path[-1]
    acc = 0.0
    anchor = path[0]
    for i in range(len(path) - 1, 0, -1):
        acc += float(np.hypot(*(vertices[path[i]] - vertices[path[i - 1]])))
        anchor = path[i - 1]
        if acc >= lookback_m:
            break
    return _unit_vec(vertices[curr] - vertices[anchor])


def _branch_lookahead_heading(
    vertices: np.ndarray,
    adj: List[Dict[int, float]],
    curr: int,
    first_nb: int,
    lookahead_m: float = 3.0,
) -> np.ndarray:
    """
    Traces up to lookahead_m meters along candidate branch `curr -> first_nb`
    so Voronoi micro-sawtooth doesn't distort the branch heading at junctions.
    """
    prev = curr
    node = first_nb
    acc = float(np.hypot(*(vertices[node] - vertices[prev])))
    seen = {curr, node}
    for _ in range(5):
        if acc >= lookahead_m:
            break
        nbs = [nb for nb in adj[node] if nb not in seen]
        if len(nbs) != 1:
            break
        nxt = nbs[0]
        acc += float(np.hypot(*(vertices[nxt] - vertices[node])))
        seen.add(nxt)
        prev, node = node, nxt
    return _unit_vec(vertices[node] - vertices[curr])


def _walk_smooth_cycle(
    vertices: np.ndarray,
    adj: List[Dict[int, float]],
    start_u: int,
    start_v: int,
    min_loop_len_m: float = 30.0,
    min_loop_verts: int = 10,
    w_color: float = 8.0,
    max_backtracks: int = 350,
) -> Optional[List[int]]:
    """
    Geometry-first smooth closed-cycle walker with bounded backtracking.
    Starts along directed edge (start_u -> start_v) and returns an ordered vertex cycle
    returning to start_u, preferring straightest turn angle first and Function-3 color cost
    only as a weak tie-breaker.
    """
    n_v = len(vertices)
    visited = np.zeros(n_v, dtype=bool)
    visited[start_u] = True
    visited[start_v] = True

    path = [start_u, start_v]
    cum_len = [0.0, float(np.hypot(*(vertices[start_v] - vertices[start_u])))]
    start_dir = _unit_vec(vertices[start_v] - vertices[start_u])

    def ranked_candidates(curr_node: int) -> List[int]:
        h_in = _lookback_heading(vertices, path, lookback_m=3.5)
        scored: List[Tuple[float, int]] = []
        can_close = cum_len[-1] >= min_loop_len_m and len(path) >= min_loop_verts
        for nb, edge_c in adj[curr_node].items():
            if nb == start_u:
                if not can_close:
                    continue
                close_vec = _unit_vec(vertices[start_u] - vertices[curr_node])
                ang_in = _angle_deg(h_in, close_vec)
                ang_seam = _angle_deg(close_vec, start_dir)
                if ang_in > 125.0 or ang_seam > 125.0:
                    continue
                scored.append((0.5 * (ang_in + ang_seam) - 10.0, nb))
                continue
            if visited[nb]:
                continue
            h_out = _branch_lookahead_heading(vertices, adj, curr_node, nb, lookahead_m=3.0)
            ang = _angle_deg(h_in, h_out)
            if ang > 135.0:
                ang += 120.0
            score = ang + w_color * (edge_c - 1.0)
            scored.append((score, nb))
        scored.sort(key=lambda item: item[0])
        return [nb for _, nb in scored]

    stack: List[Tuple[List[int], int]] = [(ranked_candidates(start_v), 0)]
    backtracks = 0

    while stack:
        cands, idx = stack[-1]
        if idx >= len(cands):
            stack.pop()
            if len(path) <= 2:
                break
            popped = path.pop()
            cum_len.pop()
            visited[popped] = False
            backtracks += 1
            if backtracks > max_backtracks:
                break
            continue

        nxt = cands[idx]
        stack[-1] = (cands, idx + 1)

        if nxt == start_u:
            return list(path)

        curr = path[-1]
        step = float(np.hypot(*(vertices[nxt] - vertices[curr])))
        visited[nxt] = True
        path.append(nxt)
        cum_len.append(cum_len[-1] + step)
        stack.append((ranked_candidates(nxt), 0))

    return None


def _loop_perimeter(pts: np.ndarray, closed: bool = True) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    total = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
    if closed:
        total += float(np.hypot(*(pts[0] - pts[-1])))
    return total


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _check_c_poly_simple(loop_xy: np.ndarray) -> bool:
    """Gate 4b C_poly: returns True iff closed loop has zero non-adjacent self-intersections."""
    m = len(loop_xy)
    if m < 4:
        return False
    p1 = loop_xy
    p2 = np.roll(loop_xy, -1, axis=0)
    min_x = np.minimum(p1[:, 0], p2[:, 0])
    max_x = np.maximum(p1[:, 0], p2[:, 0])
    min_y = np.minimum(p1[:, 1], p2[:, 1])
    max_y = np.maximum(p1[:, 1], p2[:, 1])

    for i in range(m - 2):
        j_start = i + 2
        j_end = m - 1 if i == 0 else m
        overlap = (
            (max_x[i] >= min_x[j_start:j_end])
            & (min_x[i] <= max_x[j_start:j_end])
            & (max_y[i] >= min_y[j_start:j_end])
            & (min_y[i] <= max_y[j_start:j_end])
        )
        for rel_j in np.flatnonzero(overlap):
            j = j_start + int(rel_j)
            if _segments_intersect(p1[i], p2[i], p1[j], p2[j]):
                return False
    return True


def _max_macro_turn_angle_deg(loop_xy: np.ndarray, chord_step_m: float = 2.5) -> float:
    """
    Gate 4b C_seg: evaluates consecutive bend angles at ~2.5 m macro chord spacing
    around the closed loop (including closing seam) so raw Voronoi micro-sawtooth doesn't false-fail.
    """
    m = len(loop_xy)
    if m < 3:
        return 180.0
    sampled = [loop_xy[0]]
    acc = 0.0
    for i in range(1, m):
        acc += float(np.hypot(*(loop_xy[i] - loop_xy[i - 1])))
        if acc >= chord_step_m:
            sampled.append(loop_xy[i])
            acc = 0.0
    # Drop final sample if too close to start point
    if len(sampled) >= 4 and float(np.hypot(*(sampled[-1] - sampled[0]))) < 0.5 * chord_step_m:
        sampled.pop()
    pts = np.asarray(sampled, dtype=np.float64)
    k = len(pts)
    if k < 3:
        return 180.0

    max_ang = 0.0
    for i in range(k):
        v_prev = _unit_vec(pts[i] - pts[(i - 1) % k])
        v_next = _unit_vec(pts[(i + 1) % k] - pts[i])
        if np.hypot(v_prev[0], v_prev[1]) < 1e-6 or np.hypot(v_next[0], v_next[1]) < 1e-6:
            continue
        ang = _angle_deg(v_prev, v_next)
        if ang > max_ang:
            max_ang = ang
    return max_ang


def _align_loop_direction(
    loop_xy: np.ndarray,
    clean_xy: np.ndarray,
    clean_color: Optional[np.ndarray],
    start_anchor: Optional[np.ndarray],
    lap1_poses: Optional[np.ndarray],
) -> Tuple[bool, str]:
    """
    Returns (should_flip, direction_source) using priority:
      1. lap1_poses (live CARLA Lap-1 driven trail)
      2. start_anchor yaw (live CARLA ego_pose)
      3. blue-on-left / yellow-on-right cross-product vote (Cones-Only offline fallback)
    """
    m = len(loop_xy)
    if m < 3:
        return False, "default"

    # 1. Lap-1 poses (color-blind)
    if lap1_poses is not None and len(lap1_poses) >= 2:
        poses = np.asarray(lap1_poses, dtype=np.float64)[:, :2]
        pose_tangents = np.diff(poses, axis=0)
        pose_tree = cKDTree(poses[:-1])
        _, nn = pose_tree.query(loop_xy, k=1)
        loop_t = np.roll(loop_xy, -1, axis=0) - loop_xy
        dots = (loop_t[:, 0] * pose_tangents[nn, 0]) + (loop_t[:, 1] * pose_tangents[nn, 1])
        return bool(np.sum(dots) < 0.0), "lap1_poses"

    # 2. Ego pose yaw (color-blind)
    if start_anchor is not None and len(start_anchor) >= 3 and np.isfinite(start_anchor[2]):
        yaw = float(start_anchor[2])
        ego_dir = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
        # Forward vector over first ~5 m along loop from index 0
        acc = 0.0
        target_i = 1
        for i in range(1, min(m, 12)):
            acc += float(np.hypot(*(loop_xy[i] - loop_xy[i - 1])))
            target_i = i
            if acc >= 5.0:
                break
        loop_dir = _unit_vec(loop_xy[target_i] - loop_xy[0])
        return bool(float(np.dot(loop_dir, ego_dir)) < 0.0), "ego_pose"

    # 3. Cones-Only fallback: FSD convention (blue = LEFT [+cross], yellow = RIGHT [-cross])
    if clean_color is not None and len(clean_xy) > 0:
        colors = np.asarray(clean_color, dtype=str)
        by_mask = (colors == "blue") | (colors == "yellow")
        if np.any(by_mask):
            by_xy = clean_xy[by_mask]
            by_col = colors[by_mask]
            loop_tree = cKDTree(loop_xy)
            dists, idx = loop_tree.query(by_xy, k=1)
            near = dists <= 4.5
            if np.any(near):
                idx_n = idx[near]
                tang = np.roll(loop_xy, -1, axis=0)[idx_n] - np.roll(loop_xy, 1, axis=0)[idx_n]
                vec = by_xy[near] - loop_xy[idx_n]
                cross = tang[:, 0] * vec[:, 1] - tang[:, 1] * vec[:, 0]
                is_blue = by_col[near] == "blue"
                # Blue on left (+cross) & yellow on right (-cross) -> positive vote
                vote = float(np.sum(np.where(is_blue, np.sign(cross), -np.sign(cross))))
                if abs(vote) > 0.0:
                    return bool(vote < 0.0), "cone_colors"

    return False, "default"


def _longest_open_chain_fallback(vertices: np.ndarray, adj: List[Dict[int, float]]) -> List[int]:
    """If no closed loop exists at all, returns the longest simple greedy path for diagnostics."""
    best: List[int] = []
    best_len = 0.0
    starts = [i for i, nbs in enumerate(adj) if len(nbs) == 1]
    if not starts:
        starts = [i for i, nbs in enumerate(adj) if len(nbs) > 0][:10]
    for s in starts[:20]:
        visited = {s}
        path = [s]
        acc = 0.0
        while True:
            curr = path[-1]
            nbs = [nb for nb in adj[curr] if nb not in visited]
            if not nbs:
                break
            if len(path) >= 2:
                h_in = _lookback_heading(vertices, path, lookback_m=3.5)
                nxt = min(
                    nbs,
                    key=lambda nb: _angle_deg(h_in, _branch_lookahead_heading(vertices, adj, curr, nb))
                    + 8.0 * (adj[curr][nb] - 1.0),
                )
            else:
                nxt = nbs[0]
            acc += float(np.hypot(*(vertices[nxt] - vertices[curr])))
            visited.add(nxt)
            path.append(nxt)
        if acc > best_len:
            best_len = acc
            best = path
    return best


def _polyline_turn_stats(pts: np.ndarray) -> Tuple[float, float]:
    """Returns (max_turn_deg, sum_turn_deg) along a short open polyline [K, 2] (K >= 3)."""
    if len(pts) < 3:
        return 0.0, 0.0
    max_ang = 0.0
    sum_ang = 0.0
    for k in range(1, len(pts) - 1):
        v1 = _unit_vec(pts[k] - pts[k - 1])
        v2 = _unit_vec(pts[k + 1] - pts[k])
        if np.hypot(v1[0], v1[1]) < 1e-6 or np.hypot(v2[0], v2[1]) < 1e-6:
            continue
        ang = _angle_deg(v1, v2)
        sum_ang += ang
        if ang > max_ang:
            max_ang = ang
    return max_ang, sum_ang


def _shortest_chord_bfs(
    u: int,
    v: int,
    adj: List[Dict[int, float]],
    forbidden: set,
    max_hops: int = 4,
) -> Optional[List[int]]:
    """Returns internal nodes [m1, ...] of a shortest-hop (<= max_hops) path from u to v avoiding forbidden."""
    q = deque([(u, [])])
    visited_depth = {u: 0}
    while q:
        curr, path = q.popleft()
        d = len(path)
        if d >= max_hops:
            continue
        for nb in adj[curr]:
            if nb == v:
                return path
            if nb in forbidden:
                continue
            nd = d + 1
            if nd < max_hops and (nb not in visited_depth or nd < visited_depth[nb]):
                visited_depth[nb] = nd
                q.append((nb, path + [nb]))
    return None


def _prune_local_detours(
    loop: List[int],
    vertices: np.ndarray,
    adj: List[Dict[int, float]],
    max_span: int = 12,
    max_hops: int = 4,
    max_detour_len_m: float = 24.0,
    max_shortcut_turn_deg: float = 78.0,
) -> List[int]:
    """
    Post-walk local shortcut pass: removes sharp ghost-cone detours/spikes (> 90 deg)
    when a direct <= 4-hop Voronoi graph chord bridges the base of the detour smoothly.

    Hairpin safety: ONLY replaces a detour if the shortcut is shorter, strictly smoother
    (max_turn reduced by >= 15 deg AND total deflection reduced by >= 45 deg), and the
    shortcut itself bends <= 78 deg — so real tight hairpins are never cut across.
    """
    pts_loop = list(loop)
    improved = True
    max_passes = 25
    passes = 0

    while improved and passes < max_passes and len(pts_loop) >= 12:
        improved = False
        passes += 1
        m = len(pts_loop)
        best_replace = None  # (gain, i, span, mid_nodes)
        loop_set = set(pts_loop)

        for i in range(m):
            u = pts_loop[i]
            u_prev = pts_loop[(i - 1) % m]
            for span in range(2, min(max_span + 1, m - 4)):
                j = (i + span) % m
                v = pts_loop[j]
                v_next = pts_loop[(j + 1) % m]

                detour_nodes = [pts_loop[(i + k) % m] for k in range(span + 1)]
                detour_xy = vertices[np.asarray(detour_nodes, dtype=np.int64)]
                d_detour = _loop_perimeter(detour_xy, closed=False)
                if d_detour > max_detour_len_m:
                    continue

                ctx_detour = vertices[np.asarray([u_prev] + detour_nodes + [v_next], dtype=np.int64)]
                max_det, sum_det = _polyline_turn_stats(ctx_detour)
                if max_det < 80.0:
                    continue  # Already smooth — don't touch normal curves/hairpins

                forbidden = loop_set - {u, v}
                mids = _shortest_chord_bfs(u, v, adj, forbidden, max_hops=max_hops)
                if mids is None:
                    continue

                short_nodes = [u] + mids + [v]
                short_xy = vertices[np.asarray(short_nodes, dtype=np.int64)]
                d_short = _loop_perimeter(short_xy, closed=False)
                if d_short >= 0.88 * d_detour:
                    continue
                ctx_short = vertices[np.asarray([u_prev] + short_nodes + [v_next], dtype=np.int64)]
                max_sh, sum_sh = _polyline_turn_stats(ctx_short)
                if max_sh > max_shortcut_turn_deg:
                    continue
                if (max_det - max_sh) < 15.0 or (sum_det - sum_sh) < 45.0:
                    continue

                gain = (sum_det - sum_sh) + 2.0 * (max_det - max_sh)
                if best_replace is None or gain > best_replace[0]:
                    best_replace = (gain, i, span, mids)

        if best_replace is not None:
            _, i, span, mids = best_replace
            keep_count = m - (span - 1)
            new_loop = [pts_loop[i]] + mids + [pts_loop[(i + span + k) % m] for k in range(keep_count - 1)]
            if len(new_loop) >= 10 and len(set(new_loop)) == len(new_loop):
                if _check_c_poly_simple(vertices[np.asarray(new_loop, dtype=np.int64)]):
                    pts_loop = new_loop
                    improved = True

    return pts_loop


def extract_closed_center_and_widths(
    vor_graph: VoronoiGraph,
    clean_xy: np.ndarray,
    clean_color: Optional[np.ndarray] = None,
    start_anchor: Optional[np.ndarray] = None,
    lap1_poses: Optional[np.ndarray] = None,
    d_bridge_max: float = 22.0,
    max_align_deg: float = 65.0,
    min_loop_len_m: float = 30.0,
    phi_max_deg: float = 90.0,
) -> PhaseBResult:
    """
    Function 4 (PROTOTYPE): Extracts one ordered closed centerline loop with track half-widths
    [x, y, w_tr_right, w_tr_left] from Function 3's VoronoiGraph and validates it via Gate 4b.

    Steps:
      1. Prune tiny dead-end side-stubs (<= 2 hops / <= 4.5 m) without harming real open chain ends.
      2. Bridge missing-cone open endpoints pointing toward each other (<= d_bridge_max, <= max_align_deg).
      3. Run full iterative degree-1 spur pruning (2-core extraction).
      4. Run geometry-first smooth closed-cycle walker from multiple clean degree-2 seeds and pick
         the best closed loop (C_poly simple, longest perimeter, or closest to lap1_poses when live).
      5. Roll loop so vertex closest to start_anchor is index 0, and enforce CW/CCW forward direction.
      6. Attach half-widths w_tr_right = w_tr_left = clearance_r and evaluate Gate 4b.
    """
    vertices = vor_graph.vertices
    edges = vor_graph.edges
    clearance_r = vor_graph.clearance_r

    if len(vertices) < 4 or len(edges) < 4:
        return _empty_phase_b_result("empty_voronoi_graph")

    # 1. Build adjacency & prune tiny whiskers only
    adj = _build_adj(len(vertices), edges, vor_graph.edge_costs)
    _prune_tiny_stubs(vertices, adj, max_hops=2, max_len=4.5)

    # 2. Skip gap-bridging if the graph already has a dominant closed 2-core loop
    #    (avoids adding unused bridges between infield grass stubs on intact circuits like IPG)
    adj_test_2core = [dict(nbs) for nbs in adj]
    _prune_all_spurs_2core(adj_test_2core)
    _, pre_sizes = _connected_comps(adj_test_2core)
    n_active_pre = sum(1 for nbs in adj if len(nbs) > 0)
    already_closed_main = (
        len(pre_sizes) > 0
        and int(pre_sizes.max()) >= max(30, int(0.75 * n_active_pre))
    )

    if already_closed_main:
        added_bridges: List[Tuple[int, int]] = []
    else:
        added_bridges = _bridge_missing_cone_gaps(
            vertices,
            adj,
            d_bridge_max=d_bridge_max,
            max_align_deg=max_align_deg,
        )
    bridge_arr = (
        np.asarray(added_bridges, dtype=np.int64)
        if added_bridges
        else np.empty((0, 2), dtype=np.int64)
    )

    # Save snapshot before 2-core pruning in case track is uncloseable and needs open fallback
    adj_pre_2core = [dict(nbs) for nbs in adj]

    # 3. Full iterative degree-1 spur pruning (2-core)
    _prune_all_spurs_2core(adj)

    # 4. Multi-seed geometry-first smooth closed-cycle search on top components
    comp, comp_sizes = _connected_comps(adj)
    candidate_loops: List[List[int]] = []

    if len(comp_sizes) > 0:
        top_cids = np.argsort(-comp_sizes)[:2]
        for cid in top_cids:
            if comp_sizes[cid] < 10:
                continue
            comp_nodes = np.flatnonzero(comp == cid)
            deg2_nodes = [int(u) for u in comp_nodes if len(adj[u]) == 2]
            if not deg2_nodes:
                deg2_nodes = [int(u) for u in comp_nodes]
            # Prefer low-cost degree-2 nodes spaced along the component
            deg2_nodes.sort(key=lambda u: min(adj[u].values()))
            n_pick = min(3, len(deg2_nodes))
            pick_indices = np.linspace(0, len(deg2_nodes) - 1, n_pick, dtype=int)
            tried_seeds = set()
            found_dominant = False
            for pi in pick_indices:
                u = deg2_nodes[int(pi)]
                for nb in list(adj[u].keys()):
                    if (u, nb) in tried_seeds:
                        continue
                    tried_seeds.add((u, nb))
                    loop = _walk_smooth_cycle(
                        vertices,
                        adj,
                        u,
                        nb,
                        min_loop_len_m=min_loop_len_m,
                        max_backtracks=120,
                    )
                    if loop is not None:
                        candidate_loops.append(loop)
                        if len(loop) >= 0.78 * comp_sizes[cid] and _check_c_poly_simple(
                            vertices[np.asarray(loop, dtype=np.int64)]
                        ):
                            found_dominant = True
                            break
                if found_dominant:
                    break

    if not candidate_loops:
        # Honest fallback: return longest open chain and fail Gate 4b clearly
        open_chain = _longest_open_chain_fallback(vertices, adj_pre_2core)
        if len(open_chain) < 2:
            return _empty_phase_b_result("no_closed_cycle_found")
        idx_arr = np.asarray(open_chain, dtype=np.int64)
        pts = vertices[idx_arr]
        w_r = clearance_r[idx_arr]
        raw_track = np.column_stack([pts[:, 0], pts[:, 1], w_r, w_r])
        med_w = float(np.median(2.0 * w_r))
        return PhaseBResult(
            raw_track=raw_track,
            loop_vertex_indices=idx_arr,
            is_closed=False,
            loop_length_m=_loop_perimeter(pts, closed=False),
            n_bridges_added=len(added_bridges),
            bridge_edges=bridge_arr,
            direction_source="default",
            gate_4b_passed=False,
            c_poly_ok=False,
            c_seg_ok=False,
            max_macro_turn_deg=180.0,
            c_width_ok=(2.5 <= med_w <= 6.5),
            median_width_m=med_w,
            failure_reasons=["not_closed_open_chain_only"],
        )

    # Select winning closed loop:
    # Prioritize: C_poly simple -> matches lap1_poses (if live) -> longest smooth perimeter
    lap1_tree = (
        cKDTree(np.asarray(lap1_poses, dtype=np.float64)[:, :2])
        if (lap1_poses is not None and len(lap1_poses) >= 2)
        else None
    )

    def score_loop(loop: List[int]) -> Tuple[int, float, float]:
        pts = vertices[np.asarray(loop, dtype=np.int64)]
        simple = 1 if _check_c_poly_simple(pts) else 0
        perim = _loop_perimeter(pts, closed=True)
        if lap1_tree is not None:
            dists, _ = lap1_tree.query(pts, k=1)
            fit = -float(np.mean(dists))
            return (simple, fit, perim)
        max_ang = _max_macro_turn_angle_deg(pts, chord_step_m=2.5)
        ang_ok = 1 if max_ang <= phi_max_deg else 0
        return (simple * 2 + ang_ok, perim, -max_ang)

    best_loop = max(candidate_loops, key=score_loop)
    # 4b. Post-walk local detour shortcut pass (prunes sharp > 90 deg ghost spikes along Voronoi chords)
    best_loop = _prune_local_detours(best_loop, vertices, adj)
    loop_idx = np.asarray(best_loop, dtype=np.int64)
    loop_xy = vertices[loop_idx]

    # 5. Roll loop so vertex closest to start_anchor becomes index 0
    if start_anchor is not None and len(start_anchor) >= 2 and np.all(np.isfinite(start_anchor[:2])):
        dists_to_anchor = np.hypot(
            loop_xy[:, 0] - float(start_anchor[0]),
            loop_xy[:, 1] - float(start_anchor[1]),
        )
        idx0 = int(np.argmin(dists_to_anchor))
        loop_idx = np.roll(loop_idx, -idx0)
        loop_xy = vertices[loop_idx]

    # Enforce CW/CCW driving direction (keeping index 0 anchored at start_anchor)
    should_flip, dir_source = _align_loop_direction(
        loop_xy, clean_xy, clean_color, start_anchor, lap1_poses
    )
    if should_flip:
        loop_idx = np.concatenate([loop_idx[:1], loop_idx[1:][::-1]])
        loop_xy = vertices[loop_idx]

    # 6. Attach widths [x, y, w_tr_right, w_tr_left] & run Gate 4b
    w_half = clearance_r[loop_idx]
    raw_track = np.column_stack([loop_xy[:, 0], loop_xy[:, 1], w_half, w_half])
    loop_len = _loop_perimeter(loop_xy, closed=True)

    c_poly_ok = _check_c_poly_simple(loop_xy)
    max_turn = _max_macro_turn_angle_deg(loop_xy, chord_step_m=2.5)
    c_seg_ok = max_turn <= phi_max_deg
    total_widths = 2.0 * w_half
    med_width = float(np.median(total_widths))
    c_width_ok = bool(
        (2.5 <= med_width <= 6.5)
        and np.all(np.isfinite(total_widths))
        and np.all(total_widths >= 0.8)
        and np.all(total_widths <= 9.5)
    )

    reasons: List[str] = []
    if loop_len < min_loop_len_m:
        reasons.append(f"loop_too_short({loop_len:.1f}m)")
    if not c_poly_ok:
        reasons.append("C_poly_self_intersection")
    if not c_seg_ok:
        reasons.append(f"C_seg_turn_gt_{phi_max_deg:.0f}deg({max_turn:.1f}deg)")
    if not c_width_ok:
        reasons.append(
            f"C_width_out_of_bounds(med={med_width:.2f},min={total_widths.min():.2f},max={total_widths.max():.2f})"
        )

    return PhaseBResult(
        raw_track=raw_track,
        loop_vertex_indices=loop_idx,
        is_closed=True,
        loop_length_m=loop_len,
        n_bridges_added=len(added_bridges),
        bridge_edges=bridge_arr,
        direction_source=dir_source,
        gate_4b_passed=(len(reasons) == 0),
        c_poly_ok=c_poly_ok,
        c_seg_ok=c_seg_ok,
        max_macro_turn_deg=max_turn,
        c_width_ok=c_width_ok,
        median_width_m=med_width,
        failure_reasons=reasons,
    )

# === END FUNC4 PROTOTYPE (TO BE STUDIED — REVERTIBLE AS ONE BLOCK) ===

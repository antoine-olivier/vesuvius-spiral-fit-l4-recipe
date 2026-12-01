#!/usr/bin/env python3
"""Benchmark & exact drop-in improvement for villa's `solve_min_edge_fix`.

Implements:
  (a) Exact `villa` formulation (`find_inconsistent_windings.py::solve_min_edge_fix`)
      using `scipy.optimize.milp` with global `big = sum|D| + 1` and `M = 2*big + max|D| + 1`.
  (b) Improved exact drop-in solver (`solve_min_edge_fix_improved`):
      - Non-editable contraction + self-loop resolution
      - Iterative Tarjan biconnected components (eliminates all bridges)
      - Consistent-component pruning + spanning-tree gauge shift
      - Degree-2 series reduction within biconnected components
      - Fast TU L1 LP + ICM primal warm-start & re-centering (`d'_e = 0` on satisfied edges)
      - Tight per-BCC big-M (`S_B = sum|d'_e|`)
      - Edge-disjoint inconsistent cycle packing LB + 2-label Dijkstra LP cutting planes
      - Exact pure-binary cycle-cover MILP with lazy BFS separation (and tight per-BCC
        big-M MILP fallback)
  (c) Independent `fractions.Fraction` exactness verifier.
  (d) Minimal 7-node / 14-edge counterexample against unweighted minimum-cut.
  (e) Benchmark suite:
      - Synthetic cylindrical scroll graphs (1k & 5k edges; 0.5%, 2%, 5% jumps; 3 seeds; 10s cap)
      - Real PHercParis4 human winding-constraint graph (26,943 raw edges / 20,170 simplified)

Writes `results_winding.json` in the script's directory.
"""
from __future__ import annotations

import heapq
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict, deque
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix


# ---------------------------------------------------------------------------
# (a) Exact `villa` formulation (`find_inconsistent_windings.py:750-890`)
# ---------------------------------------------------------------------------

def solve_min_edge_fix_villa(n_nodes, edges, time_limit=10.0):
    """Exact replica of `find_inconsistent_windings.py::solve_min_edge_fix` MILP.

    `edges` is a list of tuples `(u, v, D, editable)` where consistency requires
    `u_v - u_u == D` (with `0 <= u, v < n_nodes`).
    Note: `villa` fixes `lb[0] = hi[0] = 0.0` (single connected component rooted at 0).
    If the input graph has multiple connected components, we fix one root per
    connected component to 0 so the LP is not unbounded (on 1-CC graphs this is
    identical to `lb[0] = hi[0] = 0.0`).
    """
    t0 = time.perf_counter()
    m = len(edges)
    if m == 0:
        return {
            "status": "optimal",
            "solver_status": "no edges",
            "objective": 0,
            "cut_indices": [],
            "time_s": time.perf_counter() - t0,
            "potentials": [0] * n_nodes,
            "big_M": 0.0,
        }

    active = sorted({e[0] for e in edges} | {e[1] for e in edges})
    node_idx = {p: i for i, p in enumerate(active)}
    n = len(active)

    max_abs_d = max(abs(int(e[2])) for e in edges)
    big = float(sum(abs(int(e[2])) for e in edges) + 1)
    M = 2.0 * big + max_abs_d + 1.0

    rows, cols, vals, ub = [], [], [], []
    for i, (pu, pv, D, _ed) in enumerate(edges):
        ip, ir, iz = node_idx[pu], node_idx[pv], n + i
        rows += [2 * i, 2 * i, 2 * i]
        cols += [ir, ip, iz]
        vals += [1.0, -1.0, -M]
        ub.append(float(D))

        rows += [2 * i + 1, 2 * i + 1, 2 * i + 1]
        cols += [ir, ip, iz]
        vals += [-1.0, 1.0, -M]
        ub.append(float(-D))

    A = coo_matrix((vals, (rows, cols)), shape=(2 * m, n + m)).tocsr()
    constraints = LinearConstraint(A, -np.inf, np.array(ub, dtype=float))

    lb = np.concatenate([np.full(n, -big), np.zeros(m)])
    hi = np.concatenate([
        np.full(n, big),
        np.array([1.0 if e[3] else 0.0 for e in edges], dtype=float),
    ])

    adj = [[] for _ in range(n)]
    for pu, pv, _D, _ed in edges:
        iu, iv = node_idx[pu], node_idx[pv]
        adj[iu].append(iv)
        adj[iv].append(iu)
    vis = [False] * n
    for s in range(n):
        if vis[s]:
            continue
        lb[s] = hi[s] = 0.0
        dq = deque([s])
        vis[s] = True
        while dq:
            x = dq.popleft()
            for y in adj[x]:
                if not vis[y]:
                    vis[y] = True
                    dq.append(y)

    c = np.concatenate([np.zeros(n), np.ones(m)])
    res = milp(
        c,
        constraints=constraints,
        integrality=np.ones(n + m),
        bounds=Bounds(lb, hi),
        options={"time_limit": float(time_limit), "mip_rel_gap": 0.0},
    )
    elapsed = time.perf_counter() - t0

    cut_indices = []
    potentials = None
    obj = None
    if res.x is not None:
        u = np.round(res.x[:n]).astype(np.int64)
        potentials = [0] * n_nodes
        for p, idx in node_idx.items():
            potentials[p] = int(u[idx])
        for i, (pu, pv, D, _ed) in enumerate(edges):
            if int(u[node_idx[pv]] - u[node_idx[pu]] - int(D)) != 0:
                cut_indices.append(i)
        obj = len(cut_indices)

    if res.status == 0:
        status = "optimal"
    elif res.status == 1:
        status = "timeout"
    elif res.status == 2:
        status = "infeasible"
    else:
        status = f"status_{res.status}"

    return {
        "status": status,
        "solver_status": res.message,
        "objective": obj,
        "cut_indices": cut_indices,
        "time_s": elapsed,
        "potentials": potentials,
        "big_M": M,
    }


def _villa_worker(q, n_nodes, edges, time_limit):
    q.put(solve_min_edge_fix_villa(n_nodes, edges, time_limit=time_limit))


def solve_min_edge_fix_villa_guarded(n_nodes, edges, time_limit=10.0, hard_cap=15.0):
    """Run `solve_min_edge_fix_villa` in a subprocess with a hard wall-clock cap
    in case HiGHS presolve on very large graphs exceeds `time_limit`."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    t0 = time.perf_counter()
    p = ctx.Process(target=_villa_worker, args=(q, n_nodes, edges, time_limit))
    p.start()
    p.join(timeout=hard_cap)
    if p.is_alive():
        p.terminate()
        p.join(timeout=2.0)
        max_abs_d = max(abs(int(e[2])) for e in edges) if edges else 0
        big = float(sum(abs(int(e[2])) for e in edges) + 1)
        M = 2.0 * big + max_abs_d + 1.0
        return {
            "status": "timeout",
            "solver_status": f"hard_timeout_presolve>{hard_cap}s",
            "objective": None,
            "cut_indices": None,
            "time_s": time.perf_counter() - t0,
            "potentials": None,
            "big_M": M,
        }
    return q.get()


# ---------------------------------------------------------------------------
# (b) Improved exact solver (Tarjan BCC + series red + L1/ICM + tight M + cuts)
# ---------------------------------------------------------------------------

def _tarjan_bcc(n_nodes, edges_list):
    """Iterative Tarjan biconnected components on undirected multigraph."""
    adj = [[] for _ in range(n_nodes)]
    for ei, e in enumerate(edges_list):
        u, v = e[0], e[1]
        adj[u].append((v, ei))
        adj[v].append((u, ei))

    disc = [-1] * n_nodes
    low = [0] * n_nodes
    timer = 0
    edge_stack = []
    bccs = []

    for root in range(n_nodes):
        if disc[root] != -1 or not adj[root]:
            continue
        disc[root] = low[root] = timer
        timer += 1
        dfs_stack = [(root, -1, iter(adj[root]))]
        while dfs_stack:
            u, pe, it = dfs_stack[-1]
            nxt = next(it, None)
            if nxt is None:
                dfs_stack.pop()
                if dfs_stack:
                    p = dfs_stack[-1][0]
                    low[p] = min(low[p], low[u])
                    if low[u] >= disc[p]:
                        comp = []
                        while True:
                            e_pop = edge_stack.pop()
                            comp.append(e_pop)
                            if e_pop == pe:
                                break
                        bccs.append(comp)
                continue

            v, ei = nxt
            if ei == pe:
                continue
            if disc[v] == -1:
                edge_stack.append(ei)
                disc[v] = low[v] = timer
                timer += 1
                dfs_stack.append((v, ei, iter(adj[v])))
            elif disc[v] < disc[u]:
                edge_stack.append(ei)
                low[u] = min(low[u], disc[v])

    return bccs


def _bfs_potentials(n, edges_uvd):
    """Spanning forest integer potentials `p` such that `p[v] - p[u] == d` on tree."""
    adj = [[] for _ in range(n)]
    for u, v, d in edges_uvd:
        adj[u].append((v, d))
        adj[v].append((u, -d))
    p = [None] * n
    for s in range(n):
        if p[s] is not None:
            continue
        p[s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            pu = p[u]
            for v, d in adj[u]:
                if p[v] is None:
                    p[v] = pu + d
                    dq.append(v)
    return [0 if val is None else val for val in p]


def _series_reduce_bcc(n_loc, edges_loc):
    """Exact degree-2 series reduction within a BCC."""
    ea = [e[0] for e in edges_loc]
    eb = [e[1] for e in edges_loc]
    ed = [e[2] for e in edges_loc]
    ee = [e[3] for e in edges_loc]
    er = [e[4] for e in edges_loc]
    alive = [True] * len(edges_loc)
    inc = [set() for _ in range(n_loc)]
    for k in range(len(edges_loc)):
        inc[ea[k]].add(k)
        inc[eb[k]].add(k)

    forced_cuts = []
    dq = deque(v for v in range(n_loc) if len(inc[v]) <= 2)
    while dq:
        v = dq.popleft()
        if not inc[v]:
            continue
        ks = list(inc[v])
        if len(ks) == 1:
            k = ks[0]
            alive[k] = False
            u_other = eb[k] if ea[k] == v else ea[k]
            inc[v].discard(k)
            inc[u_other].discard(k)
            if len(inc[u_other]) <= 2:
                dq.append(u_other)
        elif len(ks) == 2:
            k1, k2 = ks
            if ea[k1] == eb[k1] or ea[k2] == eb[k2]:
                continue
            if not (ee[k1] and ee[k2]):
                continue
            if eb[k1] == v:
                a_node, d1, rep1 = ea[k1], ed[k1], er[k1]
            else:
                a_node, d1, rep1 = eb[k1], -ed[k1], er[k1]
            if ea[k2] == v:
                b_node, d2 = eb[k2], ed[k2]
            else:
                b_node, d2 = ea[k2], -ed[k2]

            for k in (k1, k2):
                alive[k] = False
                inc[ea[k]].discard(k)
                inc[eb[k]].discard(k)

            d_sum = d1 + d2
            if a_node == b_node:
                if d_sum != 0:
                    forced_cuts.append(rep1)
                if len(inc[a_node]) <= 2:
                    dq.append(a_node)
            else:
                k_new = len(ea)
                ea.append(a_node)
                eb.append(b_node)
                ed.append(d_sum)
                ee.append(True)
                er.append(rep1)
                alive.append(True)
                inc[a_node].add(k_new)
                inc[b_node].add(k_new)
                if len(inc[a_node]) <= 2:
                    dq.append(a_node)
                if len(inc[b_node]) <= 2:
                    dq.append(b_node)

    kept_edges = []
    used_nodes = set()
    for k in range(len(ea)):
        if alive[k]:
            kept_edges.append((ea[k], eb[k], ed[k], ee[k], er[k]))
            used_nodes.add(ea[k])
            used_nodes.add(eb[k])

    sorted_nodes = sorted(used_nodes)
    remap = {v: i for i, v in enumerate(sorted_nodes)}
    remapped = [(remap[u], remap[v], d, ed_flag, rep) for (u, v, d, ed_flag, rep) in kept_edges]
    return len(sorted_nodes), remapped, forced_cuts


def _tu_l1_warmstart(n, edges_uvde):
    """Exact integer potentials via Totally Unimodular L1 LP + ICM 1-opt refinement."""
    m = len(edges_uvde)
    if m == 0 or n == 0:
        return [0] * n

    nv = n + 2 * m
    rows = np.repeat(np.arange(m), 4)
    ua = np.array([e[0] for e in edges_uvde], dtype=np.int64)
    vb = np.array([e[1] for e in edges_uvde], dtype=np.int64)
    dd = np.array([e[2] for e in edges_uvde], dtype=float)
    ei = np.arange(m, dtype=np.int64)
    cols = np.stack([vb, ua, n + ei, n + m + ei], axis=1).ravel()
    vals = np.tile([1.0, -1.0, -1.0, 1.0], m)
    A_eq = coo_matrix((vals, (rows, cols)), shape=(m, nv)).tocsr()

    lb = np.full(nv, -np.inf)
    ub = np.full(nv, np.inf)
    lb[0] = ub[0] = 0.0
    lb[n:] = 0.0
    w = np.array([1.0 if e[3] else float(m + 1) for e in edges_uvde], dtype=float)
    c = np.concatenate([np.zeros(n), w, w])

    res = linprog(c, A_eq=A_eq, b_eq=dd, bounds=np.stack([lb, ub], axis=1), method="highs-ds")
    x = np.rint(res.x[:n]).astype(np.int64).tolist() if res.x is not None else [0] * n

    adj = [[] for _ in range(n)]
    for u, v, d, ed_flag, _rep in edges_uvde:
        wt = 1 if ed_flag else (m + 1)
        adj[u].append((v, -d, wt))
        adj[v].append((u, d, wt))

    def l0_cost(pot):
        cost = 0
        for u, v, d, ed_flag, _rep in edges_uvde:
            if pot[v] - pot[u] != d:
                cost += 1 if ed_flag else (m + 1)
        return cost

    best_x = list(x)
    best_cost = l0_cost(best_x)
    for init_x in (list(x), [0] * n):
        cur = list(init_x)
        for _sweep in range(15):
            changed = False
            for u in range(n):
                if not adj[u]:
                    continue
                votes = defaultdict(int)
                cur_agree = 0
                for v, shift, wt in adj[u]:
                    cand = cur[v] + shift
                    votes[cand] += wt
                    if cand == cur[u]:
                        cur_agree += wt
                best_val, best_agree = max(votes.items(), key=lambda kv: kv[1])
                if best_agree > cur_agree:
                    cur[u] = best_val
                    changed = True
            if not changed:
                break
        c_new = l0_cost(cur)
        if c_new < best_cost:
            best_cost = c_new
            best_x = cur

    return best_x


def _pack_disjoint_inconsistent_cycles(n, edges_uvde):
    """Greedy packing of edge-disjoint inconsistent simple cycles."""
    adj = [[] for _ in range(n)]
    for ei, (u, v, d, _ed, _rep) in enumerate(edges_uvde):
        adj[u].append((v, d, ei))
        adj[v].append((u, -d, ei))

    used = [False] * len(edges_uvde)
    nz_edges = [ei for ei, e in enumerate(edges_uvde) if e[2] != 0]
    cycles = []

    for e0 in nz_edges:
        if used[e0]:
            continue
        s, t, d0, _, _ = edges_uvde[e0]
        parent = [-1] * n
        parent_edge = [-1] * n
        dist_sum = [0] * n
        vis = [False] * n
        vis[s] = True
        dq = deque([s])
        found = False
        while dq and not found:
            u = dq.popleft()
            for v, dv, ei in adj[u]:
                if ei == e0 or used[ei]:
                    continue
                if not vis[v]:
                    vis[v] = True
                    parent[v] = u
                    parent_edge[v] = ei
                    dist_sum[v] = dist_sum[u] + dv
                    if v == t and dist_sum[v] != d0:
                        found = True
                        break
                    dq.append(v)
        if found:
            cyc = [e0]
            cur = t
            while cur != s:
                cyc.append(parent_edge[cur])
                cur = parent[cur]
            for ei in cyc:
                used[ei] = True
            cycles.append(cyc)

    return cycles


def _extract_inconsistent_simple_cycle(walk_edges, edges_uvde):
    """Peel simple cycles from a nonzero-holonomy closed walk; return first nonzero one."""
    v_stack = []
    e_stack = []
    cur_v = edges_uvde[walk_edges[0][0]][0] if walk_edges[0][1] == 1 else edges_uvde[walk_edges[0][0]][1]
    pos_of = {cur_v: 0}
    v_stack.append(cur_v)

    for ei, sgn in walk_edges:
        u, v, d, _, _ = edges_uvde[ei]
        nxt = v if sgn == 1 else u
        step_d = d if sgn == 1 else -d
        if nxt in pos_of:
            idx = pos_of[nxt]
            cyc_steps = e_stack[idx:] + [(ei, step_d)]
            if sum(sd for _, sd in cyc_steps) != 0:
                return [cei for cei, _ in cyc_steps]
            for pv in v_stack[idx + 1:]:
                pos_of.pop(pv, None)
            del v_stack[idx + 1:]
            del e_stack[idx:]
        else:
            pos_of[nxt] = len(v_stack)
            v_stack.append(nxt)
            e_stack.append((ei, step_d))
    return None


def _separate_violated_cycles(n, edges_uvde, z_vals, adj, target_edges=None, max_cuts=256):
    """2-label Dijkstra separation: find simple inconsistent cycles with sum z_e < 1 - 1e-5."""
    cuts = []
    seen_cuts = set()
    if target_edges is None:
        target_edges = [ei for ei, e in enumerate(edges_uvde) if e[2] != 0]

    for e0 in target_edges:
        z0 = float(z_vals[e0])
        budget = 1.0 - z0 - 1e-5
        if budget <= 0.0:
            continue
        s, t, d0, _, _ = edges_uvde[e0]
        states = [[] for _ in range(n)]
        states[s].append((0.0, 0, -1, -1, -1, 0))
        pq = [(0.0, s, 0)]
        target_slot = -1

        while pq:
            cost, u, slot = heapq.heappop(pq)
            if cost >= budget:
                break
            if cost > states[u][slot][0] + 1e-12:
                continue
            d_sum = states[u][slot][1]
            if u == t and d_sum != d0:
                target_slot = slot
                break

            for v, dv, ei, sgn in adj[u]:
                if ei == e0:
                    continue
                nc = cost + max(0.0, float(z_vals[ei]))
                if nc >= budget:
                    continue
                nd = d_sum + dv
                v_st = states[v]
                if len(v_st) == 0:
                    v_st.append((nc, nd, u, slot, ei, sgn))
                    heapq.heappush(pq, (nc, v, 0))
                elif len(v_st) == 1:
                    if v_st[0][1] == nd:
                        if nc + 1e-12 < v_st[0][0]:
                            v_st[0] = (nc, nd, u, slot, ei, sgn)
                            heapq.heappush(pq, (nc, v, 0))
                    else:
                        v_st.append((nc, nd, u, slot, ei, sgn))
                        heapq.heappush(pq, (nc, v, 1))
                else:
                    if v_st[0][1] == nd:
                        if nc + 1e-12 < v_st[0][0]:
                            v_st[0] = (nc, nd, u, slot, ei, sgn)
                            heapq.heappush(pq, (nc, v, 0))
                    elif v_st[1][1] == nd:
                        if nc + 1e-12 < v_st[1][0]:
                            v_st[1] = (nc, nd, u, slot, ei, sgn)
                            heapq.heappush(pq, (nc, v, 1))

        if target_slot != -1:
            path = []
            cur_u, cur_slot = t, target_slot
            while cur_u != s or cur_slot != 0:
                _c, _ds, pu, pslot, ei, sgn = states[cur_u][cur_slot]
                path.append((ei, sgn))
                cur_u, cur_slot = pu, pslot
            path.reverse()
            path.append((e0, -1))
            cyc = _extract_inconsistent_simple_cycle(path, edges_uvde)
            if cyc is not None:
                key = frozenset(cyc)
                if key not in seen_cuts:
                    seen_cuts.add(key)
                    cuts.append(cyc)
                    if len(cuts) >= max_cuts:
                        break
    return cuts


def _bfs_inconsistent_cycles(n, edges_p, cut_mask):
    """Check if `edges_p \\ cut_mask` is cycle-consistent; if not, return violated chord
    indices and their LCA fundamental cycles."""
    adj = [[] for _ in range(n)]
    for ei, (u, v, dp, _ed, _rep) in enumerate(edges_p):
        if cut_mask[ei]:
            continue
        adj[u].append((v, dp, ei))
        adj[v].append((u, -dp, ei))

    p = [None] * n
    parent = [-1] * n
    pedge = [-1] * n
    depth = [0] * n
    tree = [False] * len(edges_p)
    for s in range(n):
        if p[s] is not None:
            continue
        p[s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v, dp, ei in adj[u]:
                if p[v] is None:
                    p[v] = p[u] + dp
                    parent[v] = u
                    pedge[v] = ei
                    depth[v] = depth[u] + 1
                    tree[ei] = True
                    dq.append(v)

    violated_ei = []
    cycles = []
    for ei, (u, v, dp, _ed, _rep) in enumerate(edges_p):
        if cut_mask[ei] or tree[ei]:
            continue
        if p[v] - p[u] != dp:
            violated_ei.append(ei)
            cyc = [ei]
            a, b_nd = u, v
            while depth[a] > depth[b_nd]:
                cyc.append(pedge[a]); a = parent[a]
            while depth[b_nd] > depth[a]:
                cyc.append(pedge[b_nd]); b_nd = parent[b_nd]
            while a != b_nd:
                cyc.append(pedge[a]); a = parent[a]
                cyc.append(pedge[b_nd]); b_nd = parent[b_nd]
            cycles.append(cyc)
    return violated_ei, cycles


def _solve_bcc_exact(n, edges_uvde, time_limit):
    """Exact repair on a reduced biconnected component."""
    t_start = time.perf_counter()
    m = len(edges_uvde)
    if m == 0:
        return "optimal", [], 0, {"method": "empty"}

    # Step 1: TU L1 LP + ICM warm-start -> x_init, UB
    x_init = _tu_l1_warmstart(n, edges_uvde)
    d_prime = [e[2] - (x_init[e[1]] - x_init[e[0]]) for e in edges_uvde]
    edges_p = [(e[0], e[1], d_prime[i], e[3], e[4]) for i, e in enumerate(edges_uvde)]
    S_B = max(1, sum(abs(x) for x in d_prime))

    init_cuts = [i for i, dp in enumerate(d_prime) if dp != 0]
    if any(not edges_p[i][3] for i in init_cuts):
        UB = sum(1 for e in edges_p if e[3]) + 1
        best_cuts = None
    else:
        UB = len(init_cuts)
        best_cuts = init_cuts

    if UB == 0:
        return "optimal", [], 0, {"method": "warmstart_0", "ub": 0, "lb": 0, "M_B": float(S_B)}

    # Step 2: Edge-disjoint inconsistent cycle packing -> LB_pack & initial cuts
    packed = _pack_disjoint_inconsistent_cycles(n, edges_p)
    LB = len(packed)
    if best_cuts is not None and LB == UB:
        return "optimal", best_cuts, UB, {
            "method": "cycle_packing_exact",
            "ub": UB,
            "lb": LB,
            "M_B": float(S_B),
        }

    # Step 3: LP cutting-plane loop on cycle cuts sum_{e in C} z_e >= 1
    adj = [[] for _ in range(n)]
    for ei, (u, v, dp, _ed, _rep) in enumerate(edges_p):
        adj[u].append((v, dp, ei, 1))
        adj[v].append((u, -dp, ei, -1))

    cycle_cuts = list(packed)
    seen_cut_keys = {frozenset(c) for c in cycle_cuts}
    lp_lb = float(LB)
    c_lp = np.ones(m, dtype=float)
    z_ub = np.array([1.0 if e[3] else 0.0 for e in edges_p], dtype=float)
    bounds_lp = np.stack([np.zeros(m), z_ub], axis=1)

    for _rnd in range(6):
        if time.perf_counter() - t_start > 0.25 * time_limit:
            break
        if not cycle_cuts:
            break
        r_idx, c_idx = [], []
        for ci, cyc in enumerate(cycle_cuts):
            for ei in cyc:
                r_idx.append(ci)
                c_idx.append(ei)
        A_ub = coo_matrix(
            (-np.ones(len(r_idx)), (r_idx, c_idx)),
            shape=(len(cycle_cuts), m),
        ).tocsr()
        res_lp = linprog(c_lp, A_ub=A_ub, b_ub=-np.ones(len(cycle_cuts)), bounds=bounds_lp, method="highs-ds")
        if res_lp.status == 2:
            return "infeasible", None, None, {"method": "lp_infeasible"}
        if res_lp.x is None:
            break
        lp_lb = max(lp_lb, float(res_lp.fun))
        LB = max(LB, int(math.ceil(lp_lb - 1e-7)))
        if best_cuts is not None and LB >= UB:
            return "optimal", best_cuts, UB, {
                "method": "lp_cutting_planes_exact",
                "ub": UB,
                "lb": LB,
                "n_cuts": len(cycle_cuts),
                "M_B": float(S_B),
            }
        new_cuts = _separate_violated_cycles(n, edges_p, res_lp.x, adj, max_cuts=256)
        added = 0
        for cyc in new_cuts:
            k = frozenset(cyc)
            if k not in seen_cut_keys:
                seen_cut_keys.add(k)
                cycle_cuts.append(cyc)
                added += 1
        if added == 0:
            break

    # Step 4: Pure-binary Cycle-Cover MILP + lazy BFS cycle separation
    # Zero big-M rows, solves only over edges participating in discovered cycles.
    lazy_iters = 0
    while cycle_cuts and (time.perf_counter() - t_start < 0.85 * time_limit) and lazy_iters < 20:
        lazy_iters += 1
        active_vars = sorted({ei for cyc in cycle_cuts for ei in cyc})
        vmap = {ei: idx for idx, ei in enumerate(active_vars)}
        k_v = len(active_vars)
        r_idx, c_idx = [], []
        for ci, cyc in enumerate(cycle_cuts):
            for ei in cyc:
                r_idx.append(ci)
                c_idx.append(vmap[ei])
        A_sc = coo_matrix((-np.ones(len(r_idx)), (r_idx, c_idx)), shape=(len(cycle_cuts), k_v)).tocsr()
        ub_v = np.array([1.0 if edges_p[ei][3] else 0.0 for ei in active_vars], dtype=float)
        rem = max(0.05, time_limit - (time.perf_counter() - t_start))
        res_sc = milp(
            np.ones(k_v, dtype=float),
            integrality=np.ones(k_v),
            bounds=Bounds(np.zeros(k_v), ub_v),
            constraints=LinearConstraint(A_sc, -np.inf, -np.ones(len(cycle_cuts), dtype=float)),
            options={"time_limit": rem, "mip_rel_gap": 0.0},
        )
        if res_sc.status == 2:
            return "infeasible", None, None, {"method": "sc_infeasible", "M_B": float(S_B)}
        if res_sc.x is None:
            break

        z_mask = [False] * m
        sol_cuts = []
        for idx, ei in enumerate(active_vars):
            if res_sc.x[idx] > 0.5:
                z_mask[ei] = True
                sol_cuts.append(ei)

        if res_sc.status == 0:
            LB = max(LB, len(sol_cuts))
        if best_cuts is not None and LB >= UB:
            return "optimal", best_cuts, UB, {
                "method": "lazy_sc_lb_matched_ub",
                "ub": UB,
                "lb": LB,
                "lazy_iters": lazy_iters,
                "n_cycle_cuts": len(cycle_cuts),
                "M_B": float(S_B),
            }

        viol_ei, viol_cycles = _bfs_inconsistent_cycles(n, edges_p, z_mask)
        if not viol_cycles:
            if res_sc.status == 0:
                return "optimal", sol_cuts, len(sol_cuts), {
                    "method": "lazy_sc_exact",
                    "ub_init": UB,
                    "lb": LB,
                    "lazy_iters": lazy_iters,
                    "n_cycle_cuts": len(cycle_cuts),
                    "M_B": float(S_B),
                }
            if best_cuts is None or len(sol_cuts) < len(best_cuts):
                best_cuts = sol_cuts
                UB = len(sol_cuts)
            break

        z_float = [1.0 if z_mask[i] else 0.0 for i in range(m)]
        sep = _separate_violated_cycles(n, edges_p, z_float, adj, target_edges=viol_ei, max_cuts=256)
        added = 0
        for cyc in (sep + viol_cycles):
            k = frozenset(cyc)
            if k not in seen_cut_keys:
                seen_cut_keys.add(k)
                cycle_cuts.append(cyc)
                added += 1
        if added == 0:
            break

    # Step 5: Tight per-BCC Big-M MILP fallback (with all discovered cycle cuts)
    M_B = float(S_B)
    rem_t = time_limit - (time.perf_counter() - t_start)
    if rem_t > 0.05:
        rows, cols, vals, lb_c, ub_c = [], [], [], [], []
        row_cnt = 0
        for i, (pu, pv, dp, _ed, _rep) in enumerate(edges_p):
            iz = n + i
            rows += [row_cnt, row_cnt, row_cnt]; cols += [pv, pu, iz]; vals += [1.0, -1.0, -M_B]
            lb_c.append(-np.inf); ub_c.append(float(dp)); row_cnt += 1
            rows += [row_cnt, row_cnt, row_cnt]; cols += [pv, pu, iz]; vals += [-1.0, 1.0, -M_B]
            lb_c.append(-np.inf); ub_c.append(float(-dp)); row_cnt += 1
        for cyc in cycle_cuts:
            for ei in cyc:
                rows.append(row_cnt); cols.append(n + ei); vals.append(1.0)
            lb_c.append(1.0); ub_c.append(np.inf); row_cnt += 1
        if best_cuts is not None:
            for ei in range(m):
                rows.append(row_cnt); cols.append(n + ei); vals.append(1.0)
            lb_c.append(float(LB)); ub_c.append(float(UB)); row_cnt += 1
        A_milp = coo_matrix((vals, (rows, cols)), shape=(row_cnt, n + m)).tocsr()
        lb_v = np.concatenate([np.full(n, -M_B), np.zeros(m)])
        ub_v = np.concatenate([np.full(n, M_B), z_ub])
        lb_v[0] = ub_v[0] = 0.0
        res = milp(
            np.concatenate([np.zeros(n), np.ones(m)]),
            constraints=LinearConstraint(A_milp, np.array(lb_c, dtype=float), np.array(ub_c, dtype=float)),
            integrality=np.ones(n + m),
            bounds=Bounds(lb_v, ub_v),
            options={"time_limit": rem_t, "mip_rel_gap": 0.0},
        )
        if res.status == 2 and best_cuts is not None:
            return "optimal", best_cuts, UB, {"method": "milp_cutoff_proved", "ub": UB, "lb": LB, "M_B": M_B}
        if res.x is not None:
            y = np.rint(res.x[:n]).astype(np.int64)
            cuts = [i for i, (pu, pv, dp, _ed, _rep) in enumerate(edges_p) if int(y[pv] - y[pu] - dp) != 0]
            if best_cuts is not None and len(best_cuts) < len(cuts):
                cuts = best_cuts
            st = "optimal" if res.status == 0 else "timeout"
            return st, cuts, len(cuts), {"method": "bigM_fallback", "M_B": M_B, "lb": LB, "ub_init": UB}

    if best_cuts is not None:
        return "timeout", best_cuts, UB, {"method": "timeout_fallback_warmstart", "ub": UB, "lb": LB, "M_B": M_B}
    return "timeout", None, None, {"method": "timeout", "M_B": M_B}


def solve_min_edge_fix_improved(n_nodes, edges, time_limit=10.0):
    """Improved exact drop-in replacement for `solve_min_edge_fix`."""
    t0 = time.perf_counter()
    m = len(edges)
    if m == 0:
        return {
            "status": "optimal",
            "objective": 0,
            "cut_indices": [],
            "potentials": [0] * n_nodes,
            "time_s": time.perf_counter() - t0,
            "stats": {},
        }

    all_editable = all(e[3] for e in edges)
    uf_parent = list(range(n_nodes))
    uf_shift = [0] * n_nodes

    def uf_find(x):
        path = []
        while uf_parent[x] != x:
            path.append(x)
            x = uf_parent[x]
        acc = 0
        for node in reversed(path):
            acc += uf_shift[node]
            uf_shift[node] = acc
            uf_parent[node] = x
        return x, acc

    def uf_union(u, v, d):
        ru, su = uf_find(u)
        rv, sv = uf_find(v)
        if ru == rv:
            return (sv - su) == d
        uf_parent[rv] = ru
        uf_shift[rv] = d + su - sv
        return True

    if not all_editable:
        for u, v, d, ed in edges:
            if not ed:
                if not uf_union(u, v, int(d)):
                    return {
                        "status": "infeasible",
                        "objective": None,
                        "cut_indices": None,
                        "potentials": None,
                        "time_s": time.perf_counter() - t0,
                        "stats": {"reason": "inconsistent non-editable cycle"},
                    }

    cut_indices = []
    non_loop_edges = []
    for i, (u, v, d, ed) in enumerate(edges):
        ru, su = uf_find(u)
        rv, sv = uf_find(v)
        dc = int(d) + su - sv
        if ru == rv:
            if dc != 0:
                cut_indices.append(i)
        else:
            if ed:
                non_loop_edges.append((ru, rv, dc, True, i))

    bccs = _tarjan_bcc(n_nodes, non_loop_edges)
    bridges_count = sum(1 for c in bccs if len(c) == 1)
    multi_bccs = [c for c in bccs if len(c) >= 2]

    incoherent_bccs = 0
    reduced_edges_total = 0
    overall_status = "optimal"
    bcc_details = []

    for comp in multi_bccs:
        comp_nodes = sorted({non_loop_edges[ei][0] for ei in comp} | {non_loop_edges[ei][1] for ei in comp})
        nmap = {v: idx for idx, v in enumerate(comp_nodes)}
        n_loc = len(comp_nodes)
        loc_edges_raw = [
            (nmap[non_loop_edges[ei][0]], nmap[non_loop_edges[ei][1]],
             non_loop_edges[ei][2], non_loop_edges[ei][3], non_loop_edges[ei][4])
            for ei in comp
        ]

        p_loc = _bfs_potentials(n_loc, [(u, v, d) for u, v, d, _, _ in loc_edges_raw])
        shifted = []
        any_nz = False
        for u, v, d, ed, orig_i in loc_edges_raw:
            ds = d - (p_loc[v] - p_loc[u])
            if ds != 0:
                any_nz = True
            shifted.append((u, v, ds, ed, orig_i))
        if not any_nz:
            continue

        incoherent_bccs += 1
        n_red, red_edges, forced = _series_reduce_bcc(n_loc, shifted)
        cut_indices.extend(forced)
        reduced_edges_total += len(red_edges)

        if not red_edges:
            continue

        rem_t = max(0.2, time_limit - (time.perf_counter() - t0))
        st, red_cuts, _obj, info = _solve_bcc_exact(n_red, red_edges, rem_t)
        if st == "infeasible":
            return {
                "status": "infeasible",
                "objective": None,
                "cut_indices": None,
                "potentials": None,
                "time_s": time.perf_counter() - t0,
                "stats": {"reason": "bcc_infeasible"},
            }
        if st != "optimal":
            overall_status = "timeout"
        if red_cuts is not None:
            for rci in red_cuts:
                cut_indices.append(red_edges[rci][4])
        bcc_details.append({"n_orig": n_loc, "m_orig": len(comp), "n_red": n_red, "m_red": len(red_edges), **info})

    cut_set = set(cut_indices)
    kept_uvd = [(u, v, int(d)) for i, (u, v, d, _ed) in enumerate(edges) if i not in cut_set]
    potentials = _bfs_potentials(n_nodes, kept_uvd)
    final_cuts = sorted(i for i in cut_set if potentials[edges[i][1]] - potentials[edges[i][0]] != int(edges[i][2]))
    elapsed = time.perf_counter() - t0

    return {
        "status": overall_status,
        "objective": len(final_cuts),
        "cut_indices": final_cuts,
        "potentials": potentials,
        "time_s": elapsed,
        "stats": {
            "total_edges": m,
            "bridges_pruned": bridges_count,
            "multi_bccs": len(multi_bccs),
            "incoherent_bccs": incoherent_bccs,
            "reduced_edges_in_incoherent_bccs": reduced_edges_total,
            "bcc_details": bcc_details,
        },
    }


# ---------------------------------------------------------------------------
# (c) Independent exact `fractions.Fraction` verifier
# ---------------------------------------------------------------------------

def verify_solution_fraction(n_nodes, edges, cut_indices, potentials=None):
    """Independent zero-dependency exactness check using `fractions.Fraction`."""
    cut_set = set(cut_indices)
    for idx in cut_set:
        if not (0 <= idx < len(edges)):
            return False, {"error": f"invalid cut index {idx}"}
        if not edges[idx][3]:
            return False, {"error": f"non-editable edge {idx} was cut"}

    adj = [[] for _ in range(n_nodes)]
    for i, (u, v, d, _ed) in enumerate(edges):
        if i in cut_set:
            continue
        fd = Fraction(int(d))
        adj[u].append((v, fd))
        adj[v].append((u, -fd))

    frac_pot = [None] * n_nodes
    for s in range(n_nodes):
        if frac_pot[s] is not None:
            continue
        frac_pot[s] = Fraction(0)
        dq = deque([s])
        while dq:
            u = dq.popleft()
            pu = frac_pot[u]
            for v, fd in adj[u]:
                if frac_pot[v] is None:
                    frac_pot[v] = pu + fd
                    dq.append(v)

    kept_violations = 0
    for i, (u, v, d, _ed) in enumerate(edges):
        if i in cut_set:
            continue
        if frac_pot[v] - frac_pot[u] != Fraction(int(d)):
            kept_violations += 1

    provided_violations = 0
    if potentials is not None:
        for i, (u, v, d, _ed) in enumerate(edges):
            if i in cut_set:
                continue
            if Fraction(int(potentials[v])) - Fraction(int(potentials[u])) != Fraction(int(d)):
                provided_violations += 1

    redundant_cuts = 0
    for idx in cut_set:
        u, v, d, _ed = edges[idx]
        if frac_pot[v] - frac_pot[u] == Fraction(int(d)):
            redundant_cuts += 1

    ok = (kept_violations == 0) and (provided_violations == 0) and (redundant_cuts == 0)
    return ok, {
        "kept_violations": kept_violations,
        "provided_violations": provided_violations,
        "redundant_cuts": redundant_cuts,
        "num_cuts": len(cut_set),
    }


# ---------------------------------------------------------------------------
# (d) Minimal 7-node / 14-edge counterexample against unweighted minimum-cut
# ---------------------------------------------------------------------------

def run_mincut_counterexample():
    """Minimal 7-node / 14-edge counterexample where 3 correlated jumped fiber links
    are beaten by 2 authentic links under unweighted minimum-cut (recall 0.0)."""
    n_nodes = 7
    edges = []
    for u in range(4):
        for v in range(u + 1, 4):
            edges.append((u, v, 0, True))
    for u in range(4, 7):
        for v in range(u + 1, 7):
            edges.append((u, v, 0, True))
    authentic_indices = [len(edges), len(edges) + 1]
    edges.append((0, 4, 0, True))
    edges.append((1, 5, 0, True))
    jumped_indices = [len(edges), len(edges) + 1, len(edges) + 2]
    edges.append((2, 4, 1, True))
    edges.append((2, 6, 1, True))
    edges.append((3, 6, 1, True))

    assert n_nodes == 7 and len(edges) == 14

    r_villa = solve_min_edge_fix_villa(n_nodes, edges, time_limit=5.0)
    r_impr = solve_min_edge_fix_improved(n_nodes, edges, time_limit=5.0)
    ok_v, _ = verify_solution_fraction(n_nodes, edges, r_villa["cut_indices"], r_villa["potentials"])
    ok_i, _ = verify_solution_fraction(n_nodes, edges, r_impr["cut_indices"], r_impr["potentials"])

    M = 20.0
    m = len(edges)
    rows, cols, vals, ub = [], [], [], []
    rc = 0
    for i, (pu, pv, D, _ed) in enumerate(edges):
        rows += [rc, rc, rc]; cols += [pv, pu, 7 + i]; vals += [1.0, -1.0, -M]; ub.append(float(D)); rc += 1
        rows += [rc, rc, rc]; cols += [pv, pu, 7 + i]; vals += [-1.0, 1.0, -M]; ub.append(float(-D)); rc += 1
    for ji in jumped_indices:
        rows += [rc, rc]; cols += [7 + ji, 7 + m]; vals += [1.0, -1.0]; ub.append(0.0); rc += 1
    A_g = coo_matrix((vals, (rows, cols)), shape=(rc, 7 + m + 1)).tocsr()
    lb_g = np.concatenate([np.full(7, -10.0), np.zeros(m + 1)])
    hi_g = np.concatenate([np.full(7, 10.0), np.ones(m + 1)])
    lb_g[0] = hi_g[0] = 0.0
    c_g = np.zeros(7 + m + 1)
    for ai in range(m):
        if ai not in jumped_indices:
            c_g[7 + ai] = 1.0
    c_g[7 + m] = 1.0
    res_g = milp(c_g, constraints=LinearConstraint(A_g, -np.inf, np.array(ub)),
                 integrality=np.ones(7 + m + 1), bounds=Bounds(lb_g, hi_g))
    ug = np.rint(res_g.x[:7]).astype(int)
    cuts_g = [i for i, (pu, pv, D, _ed) in enumerate(edges) if ug[pv] - ug[pu] != D]
    ok_g, _ = verify_solution_fraction(n_nodes, edges, cuts_g, ug.tolist())

    recall_mincut = len(set(r_impr["cut_indices"]) & set(jumped_indices)) / len(jumped_indices)
    recall_group = len(set(cuts_g) & set(jumped_indices)) / len(jumped_indices)

    return {
        "n_nodes": n_nodes,
        "n_edges": len(edges),
        "ground_truth_jumped_indices": jumped_indices,
        "authentic_cross_indices": authentic_indices,
        "villa_objective": r_villa["objective"],
        "villa_cuts": r_villa["cut_indices"],
        "villa_verified": ok_v,
        "improved_objective": r_impr["objective"],
        "improved_cuts": r_impr["cut_indices"],
        "improved_verified": ok_i,
        "mincut_recall_on_true_jumps": recall_mincut,
        "group_sparse_objective_groups": int(round(res_g.fun)),
        "group_sparse_cuts": cuts_g,
        "group_sparse_recall_on_true_jumps": recall_group,
        "group_sparse_verified": ok_g,
        "reproduced": (
            r_villa["objective"] == 2
            and r_impr["objective"] == 2
            and set(r_impr["cut_indices"]) == set(authentic_indices)
            and recall_mincut == 0.0
            and recall_group == 1.0
            and ok_v and ok_i and ok_g
        ),
    }


# ---------------------------------------------------------------------------
# (e) Synthetic cylindrical graphs & Real PHercParis4 graph loader
# ---------------------------------------------------------------------------

def make_cylindrical_graph(target_edges, jump_rate, seed):
    """Build a realistic cylindrical scroll patch graph (~`target_edges` edges)."""
    rng = np.random.default_rng(seed)
    n_theta = 16 if target_edges <= 1500 else 32
    n_z = max(6, round(target_edges / (2.25 * n_theta)))
    V_cyl = n_theta * n_z

    def nid(it, iz):
        return (it % n_theta) * n_z + iz

    w_true = np.zeros(V_cyl, dtype=np.int64)
    for it in range(n_theta):
        for iz in range(n_z):
            w_true[nid(it, iz)] = (iz // 4)

    edges_raw = []
    for it in range(n_theta):
        for iz in range(n_z):
            u = nid(it, iz)
            v = nid(it + 1, iz)
            edges_raw.append((u, v, int(w_true[v] - w_true[u])))

    for it in range(n_theta):
        for iz in range(n_z - 1):
            u = nid(it, iz)
            v = nid(it, iz + 1)
            edges_raw.append((u, v, int(w_true[v] - w_true[u])))

    n_diag = max(1, (target_edges - len(edges_raw)))
    for _ in range(n_diag):
        it = int(rng.integers(0, n_theta))
        iz = int(rng.integers(0, n_z - 1))
        u = nid(it, iz)
        v = nid(it + 1, iz + 1)
        edges_raw.append((u, v, int(w_true[v] - w_true[u])))

    n_bridges = max(2, V_cyl // 25)
    n_total = V_cyl + n_bridges
    w_all = np.zeros(n_total, dtype=np.int64)
    w_all[:V_cyl] = w_true
    for b_i in range(n_bridges):
        u = int(rng.integers(0, V_cyl))
        v = V_cyl + b_i
        w_all[v] = w_all[u] + int(rng.integers(-2, 3))
        edges_raw.append((u, v, int(w_all[v] - w_all[u])))

    gauge = rng.integers(-5, 6, size=n_total, dtype=np.int64)
    gauge[0] = 0
    edges_gauged = []
    for u, v, d in edges_raw:
        edges_gauged.append([u, v, d + int(gauge[v] - gauge[u]), True])

    m = len(edges_gauged)
    n_jumps = max(1, int(round(jump_rate * m)))
    jump_idx = rng.choice(m, size=n_jumps, replace=False)
    for idx in jump_idx:
        mag = 1 if rng.random() < 0.8 else 2
        sgn = -1 if rng.random() < 0.5 else 1
        edges_gauged[idx][2] += sgn * mag

    return n_total, [tuple(e) for e in edges_gauged], n_jumps


def load_real_paris4_graph():
    """Load the real PHercParis4 unpruned human winding-constraint graph from local files."""
    ant_dir = r"<local-path> files\IA\research\vesuvius\lab\2026-11-29-antinuous\elagage-avant"
    human_dir = r"<local-path> files\IA\research\vesuvius\lab\2026-11-29-prix-20k-fits\out\s1\extracted\human"
    att_path = r"<local-path> files\IA\research\vesuvius\lab\2026-11-29-antinuous\essai-local\out-avant\attachments.json"
    umb_path = r"<local-path> files\IA\research\vesuvius\lab\2026-11-27-fit-h100\inputs-small\umbilicus.json"

    for p in (ant_dir, human_dir, att_path, umb_path):
        if not os.path.exists(p):
            return None

    sys.path.insert(0, ant_dir)
    import wgraph

    umb = wgraph.Umbilicus(umb_path)
    cols = []
    for src in wgraph.SOURCES:
        sp = os.path.join(human_dir, src)
        if os.path.exists(sp):
            _, c = wgraph.load_collections(sp, src)
            cols.extend(c)
    att, _ = wgraph.load_attachments(att_path)
    g = wgraph.build_graph(cols, att, None, umb, s=1, abs_mode="chain")
    edges = [(int(g.a[i]), int(g.b[i]), int(g.m[i]), True) for i in range(len(g.a))]
    return {
        "n_nodes": int(g.n),
        "edges": edges,
        "sources": {
            "human_dir": human_dir,
            "attachments": att_path,
            "umbilicus": umb_path,
        },
    }


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    time_cap = 10.0

    print("=== 1. Counterexample 7 nodes / 14 edges vs min-cut ===", flush=True)
    cex = run_mincut_counterexample()
    print(json.dumps(cex, indent=2), flush=True)
    assert cex["reproduced"], "Counterexample failed!"

    print("\n=== 2. Synthetic Cylindrical Benchmarks (1k & 5k; 0.5%, 2%, 5%; 3 seeds; cap=10s) ===", flush=True)
    synth_results = []
    parity_checked = 0
    parity_passed = 0
    improved_optimal = 0
    improved_verified = 0

    for target_m in (1000, 5000):
        for jr in (0.005, 0.02, 0.05):
            for seed in (0, 1, 2):
                n_nodes, edges, n_jumps = make_cylindrical_graph(target_m, jr, seed)
                r_v = solve_min_edge_fix_villa(n_nodes, edges, time_limit=time_cap)
                ok_v = False
                if r_v["cut_indices"] is not None:
                    ok_v, _ = verify_solution_fraction(n_nodes, edges, r_v["cut_indices"], r_v["potentials"])

                r_i = solve_min_edge_fix_improved(n_nodes, edges, time_limit=time_cap)
                ok_i = False
                if r_i["cut_indices"] is not None:
                    ok_i, _ = verify_solution_fraction(n_nodes, edges, r_i["cut_indices"], r_i["potentials"])

                if r_i["status"] == "optimal":
                    improved_optimal += 1
                if ok_i:
                    improved_verified += 1

                parity = None
                if r_v["status"] == "optimal" and r_i["status"] == "optimal":
                    parity_checked += 1
                    parity = (r_v["objective"] == r_i["objective"])
                    if parity:
                        parity_passed += 1
                    assert parity, f"Parity mismatch at m={len(edges)}, jr={jr}, seed={seed}: {r_v['objective']} vs {r_i['objective']}"

                rec = {
                    "target_edges": target_m,
                    "actual_nodes": n_nodes,
                    "actual_edges": len(edges),
                    "jump_rate": jr,
                    "n_jumps_injected": n_jumps,
                    "seed": seed,
                    "villa": {
                        "status": r_v["status"],
                        "objective": r_v["objective"],
                        "time_s": round(r_v["time_s"], 4),
                        "verified": ok_v,
                        "big_M": r_v["big_M"],
                    },
                    "improved": {
                        "status": r_i["status"],
                        "objective": r_i["objective"],
                        "time_s": round(r_i["time_s"], 4),
                        "verified": ok_i,
                        "stats": r_i["stats"],
                    },
                    "exact_parity": parity,
                }
                synth_results.append(rec)
                print(
                    f"  m={len(edges):4d} jr={jr*100:4.1f}% s={seed} | "
                    f"villa: {r_v['status']:7s} obj={str(r_v['objective']):>4s} t={r_v['time_s']:6.3f}s | "
                    f"impr: {r_i['status']:7s} obj={str(r_i['objective']):>4s} t={r_i['time_s']:6.4f}s "
                    f"verif={'PASS' if ok_i else 'FAIL'} parity={parity}",
                    flush=True,
                )

    print("\n=== 3. Real PHercParis4 Human Winding-Constraint Graph ===", flush=True)
    real_data = load_real_paris4_graph()
    real_result = None
    if real_data is not None:
        n_r, e_r = real_data["n_nodes"], real_data["edges"]
        r_v_real = solve_min_edge_fix_villa_guarded(n_r, e_r, time_limit=time_cap, hard_cap=15.0)
        ok_vr = False
        if r_v_real["cut_indices"] is not None:
            ok_vr, _ = verify_solution_fraction(n_r, e_r, r_v_real["cut_indices"], r_v_real["potentials"])

        r_i_real = solve_min_edge_fix_improved(n_r, e_r, time_limit=time_cap)
        ok_ir, det_ir = verify_solution_fraction(n_r, e_r, r_i_real["cut_indices"], r_i_real["potentials"])

        real_result = {
            "n_nodes": n_r,
            "n_edges": len(e_r),
            "sources": real_data["sources"],
            "villa": {
                "status": r_v_real["status"],
                "solver_status": r_v_real["solver_status"],
                "objective": r_v_real["objective"],
                "time_s": round(r_v_real["time_s"], 4),
                "verified": ok_vr,
                "big_M": r_v_real["big_M"],
            },
            "improved": {
                "status": r_i_real["status"],
                "objective": r_i_real["objective"],
                "time_s": round(r_i_real["time_s"], 4),
                "verified": ok_ir,
                "verifier_details": det_ir,
                "cut_indices": r_i_real["cut_indices"],
                "stats": r_i_real["stats"],
            },
        }
        print(
            f"  Paris4 ({n_r} nodes, {len(e_r)} edges) | "
            f"villa: {r_v_real['status']} ({r_v_real['solver_status']}) obj={r_v_real['objective']} t={r_v_real['time_s']:.3f}s | "
            f"impr: {r_i_real['status']} obj={r_i_real['objective']} t={r_i_real['time_s']:.4f}s "
            f"verif={'PASS' if ok_ir else 'FAIL'}",
            flush=True,
        )
    else:
        print("  Paris4 local graph not found.", flush=True)

    summary = {
        "total_synthetic": len(synth_results),
        "improved_optimal": improved_optimal,
        "improved_verified": improved_verified,
        "villa_optimal": sum(1 for r in synth_results if r["villa"]["status"] == "optimal"),
        "villa_timeouts": sum(1 for r in synth_results if r["villa"]["status"] == "timeout"),
        "parity_checked": parity_checked,
        "parity_passed": parity_passed,
    }

    payload = {
        "environment": {
            "python": sys.version.split()[0],
            "time_cap_s": time_cap,
            "ortools_installed": False,
        },
        "counterexample_7nodes_14edges": cex,
        "synthetic_summary": summary,
        "synthetic_runs": synth_results,
        "real_paris4": real_result,
    }

    res_path = os.path.join(out_dir, "results_winding.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {res_path}", flush=True)


if __name__ == "__main__":
    main()

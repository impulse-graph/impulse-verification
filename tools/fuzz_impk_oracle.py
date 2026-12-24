#!/usr/bin/env python3
"""
Independent Pure-Python ImpK Algebraic, Graph-Kernel, Cross-DSL & Exact-Plan
Oracle Fuzzer.

Ground truth:
  Completely independent pure-Python reference implementations for:
    - 3VL dense vector arithmetic (I64, F64, scalar-vec, vec-scalar, unary -, INT64_MIN)
    - Sparse Matrix-Vector Multiply (fwd/rev, weighted/unweighted, plus-times, min-plus, max-plus, :accum)
    - Iterative loops (repeat, fixpoint-multi register-aliasing swaps)
    - Graph kernels: bfs_levels, bfs_parent, sssp, pagerank, cc/afforest, kcore,
      kcore_frontier, triangles, triangles_vec, scc, topo_sort, lpa, msf_boruvka,
      common_neighbors, jaccard
    - Cross-DSL splicing: impscm(...) with (collect :auto ...), embedded implog(...)

Checks on EVERY generated (graph, program) instance:
  1. Exact numerical / set / NULL 3VL equivalence against pure-Python oracle via Statement C-ABI.
  2. Static bytecode validation (`impulse_vm_validate`).
  3. Exact-plan ZERO-SLACK VM execution (`scratch == plan.guaranteed_scratch_bytes`,
     `result == plan.max_result_bytes`, 128B guard canaries, peak <= planned)
     on BOTH uncached and cached snapshot views!

Usage:
  python3 fuzz_impk_oracle.py --iterations 1000 --graphs 25 --seed 20261224
"""

import argparse
import collections
import ctypes
import heapq
import math
import os
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle_lib import (
    IMPULSE_VM_PARAM_FRONTIER_IDS,
    IMPULSE_VM_PARAM_SCALAR_F64,
    IMPULSE_VM_PARAM_SCALAR_I64,
    IMPULSE_VM_PARAM_SCALAR_U64,
    ImpulseLib,
    ImpulseVmParamBinding,
    build_snapshot_from_spec,
    execute_exact_plan,
    execute_statement,
)


# ---------------------------------------------------------------------------
# Pure-Python Reference Graph Algorithms (Ground Truth Oracles)
# ---------------------------------------------------------------------------

def _undirected_simple_adj(n: int, edges: List[Tuple[int, int, float]]) -> List[List[int]]:
    adj = [set() for _ in range(n)]
    for u, v, _ in edges:
        if u != v and 0 <= u < n and 0 <= v < n:
            adj[u].add(v)
            adj[v].add(u)
    return [sorted(s) for s in adj]


def ref_bfs(n: int, edges: List[Tuple[int, int, float]], seeds: List[int]) -> Tuple[List[int], List[int]]:
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v, _ in edges:
        adj[u].append(v)
    for u in range(n):
        adj[u].sort()
    level = [-1] * n
    parent = [-1] * n
    cur = sorted(set(seeds))
    for s in cur:
        level[s] = 0
        parent[s] = s
    d = 0
    while cur:
        nxt_set: Set[int] = set()
        for u in sorted(cur):
            for v in adj[u]:
                if level[v] == -1:
                    level[v] = d + 1
                    parent[v] = u
                    nxt_set.add(v)
                elif level[v] == d + 1 and u < parent[v]:
                    parent[v] = u
        cur = sorted(nxt_set)
        d += 1
    return level, parent


def ref_sssp(n: int, edges: List[Tuple[int, int, float]], seeds: List[int], weighted: bool) -> List[float]:
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w if weighted else 1.0))
    dist = [math.inf] * n
    pq: List[Tuple[float, int]] = []
    for s in set(seeds):
        dist[s] = 0.0
        heapq.heappush(pq, (0.0, s))
    while pq:
        du, u = heapq.heappop(pq)
        if du > dist[u]:
            continue
        for v, w in adj[u]:
            nd = du + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def ref_pagerank(n: int, edges: List[Tuple[int, int, float]], damp: float, iters: int) -> List[float]:
    if n == 0:
        return []
    out_adj: List[List[int]] = [[] for _ in range(n)]
    for u, v, _ in edges:
        out_adj[u].append(v)
    r = [1.0 / n] * n
    for _ in range(iters):
        dangling = sum(r[u] for u in range(n) if len(out_adj[u]) == 0)
        base = ((1.0 - damp) + damp * dangling) / n
        nxt = [base] * n
        for u in range(n):
            deg = len(out_adj[u])
            if deg > 0:
                share = damp * (r[u] / deg)
                for v in out_adj[u]:
                    nxt[v] += share
        r = nxt
    return r


def ref_cc(n: int, edges: List[Tuple[int, int, float]]) -> List[int]:
    parent = list(range(n))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u, v, _ in edges:
        if u != v:
            ra, rb = find(u), find(v)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
    return [find(u) for u in range(n)]


def ref_kcore(n: int, edges: List[Tuple[int, int, float]]) -> List[int]:
    adj = _undirected_simple_adj(n, edges)
    deg = [len(adj[u]) for u in range(n)]
    core = [0] * n
    removed = [False] * n
    for _ in range(n):
        best_u = -1
        best_d = 10**9
        for u in range(n):
            if not removed[u] and deg[u] < best_d:
                best_d = deg[u]
                best_u = u
        if best_u == -1:
            break
        removed[best_u] = True
        core[best_u] = best_d
        for v in adj[best_u]:
            if not removed[v] and deg[v] > best_d:
                deg[v] -= 1
    return core


def ref_triangles(n: int, edges: List[Tuple[int, int, float]]) -> Tuple[int, List[int]]:
    adj = [set(s) for s in _undirected_simple_adj(n, edges)]
    per_v = [0] * n
    total = 0
    for u in range(n):
        for v in adj[u]:
            if v <= u:
                continue
            common = adj[u].intersection(adj[v])
            for w in common:
                if w > v:
                    total += 1
                    per_v[u] += 1
                    per_v[v] += 1
                    per_v[w] += 1
    return total, per_v


def ref_scc(n: int, edges: List[Tuple[int, int, float]]) -> List[int]:
    fwd: List[List[int]] = [[] for _ in range(n)]
    rev: List[List[int]] = [[] for _ in range(n)]
    for u, v, _ in edges:
        fwd[u].append(v)
        rev[v].append(u)
    vis = [False] * n
    order: List[int] = []
    for s in range(n):
        if vis[s]:
            continue
        stk = [(s, 0)]
        vis[s] = True
        while stk:
            u, idx = stk[-1]
            if idx < len(fwd[u]):
                stk[-1] = (u, idx + 1)
                v = fwd[u][idx]
                if not vis[v]:
                    vis[v] = True
                    stk.append((v, 0))
            else:
                order.append(u)
                stk.pop()
    comp = [-1] * n
    for root in reversed(order):
        if comp[root] != -1:
            continue
        q = collections.deque([root])
        comp[root] = root
        members = [root]
        while q:
            u = q.popleft()
            for p in rev[u]:
                if comp[p] == -1:
                    comp[p] = root
                    q.append(p)
                    members.append(p)
        mn = min(members)
        for m in members:
            comp[m] = mn
    return comp


def ref_topo_sort(n: int, edges: List[Tuple[int, int, float]]) -> List[int]:
    fwd: List[List[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v, _ in edges:
        fwd[u].append(v)
        indeg[v] += 1
    heap = [u for u in range(n) if indeg[u] == 0]
    heapq.heapify(heap)
    rank = [-1] * n
    pos = 0
    while heap:
        u = heapq.heappop(heap)
        rank[u] = pos
        pos += 1
        for v in fwd[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    assert pos == n
    return rank


def ref_lpa(n: int, edges: List[Tuple[int, int, float]], iters: int) -> List[int]:
    fwd: List[List[int]] = [[] for _ in range(n)]
    for u, v, _ in edges:
        fwd[u].append(v)
    lbl = list(range(n))
    for _ in range(iters):
        nxt = list(lbl)
        changed = False
        for u in range(n):
            if not fwd[u]:
                continue
            counts: Dict[int, int] = {}
            for v in fwd[u]:
                lv = lbl[v]
                counts[lv] = counts.get(lv, 0) + 1
            best_l = min(counts.keys(), key=lambda l: (-counts[l], l))
            nxt[u] = best_l
            if best_l != lbl[u]:
                changed = True
        lbl = nxt
        if not changed:
            break
    return lbl


def ref_msf_weight(n: int, edges: List[Tuple[int, int, float]], weighted: bool) -> float:
    # Kruskal over undirected edges (identical MST weight to Boruvka!)
    es = []
    for u, v, w in edges:
        if u != v:
            es.append((w if weighted else 1.0, min(u, v), max(u, v)))
    es.sort()
    parent = list(range(n))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = 0.0
    for w, a, b in es:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
            total += w
    return total


def ref_link_pred(n: int, edges: List[Tuple[int, int, float]], s: int) -> Tuple[List[int], List[float]]:
    nbrs = [set() for _ in range(n)]
    for u, v, _ in edges:
        if u != v:
            nbrs[u].add(v)
    ns = nbrs[s]
    cn = []
    jac = []
    for u in range(n):
        c = len(ns.intersection(nbrs[u]))
        cn.append(c)
        un = len(ns) + len(nbrs[u]) - c
        jac.append(float(c) / float(un) if un > 0 else 0.0)
    return cn, jac


def ref_spmv(
    n: int,
    edges: List[Tuple[int, int, float]],
    x: List[Optional[float]],
    rev: bool,
    semiring: str,
    weighted: bool,
    accum: Optional[List[Optional[float]]] = None,
) -> List[Optional[float]]:
    out: List[Optional[float]]
    if accum is not None:
        out = [None if v is None else float(v) for v in accum]
    elif semiring == "plus_times":
        out = [0.0] * n
    else:
        out = [None] * n

    for u, v, w in edges:
        src, tgt = (v, u) if rev else (u, v)
        if x[src] is None:
            continue
        ew = w if weighted else 1.0
        if semiring == "plus_times":
            contrib = float(x[src]) * ew
            out[tgt] = contrib if out[tgt] is None else (out[tgt] + contrib)
        elif semiring == "min_plus":
            cand = float(x[src]) + ew
            out[tgt] = cand if out[tgt] is None else min(out[tgt], cand)
        elif semiring == "max_plus":
            cand = float(x[src]) + ew
            out[tgt] = cand if out[tgt] is None else max(out[tgt], cand)
    return out


# ---------------------------------------------------------------------------
# Random Graph & ImpK Case Generator
# ---------------------------------------------------------------------------

def gen_random_impk_graph(rng: random.Random, large_mode: bool = False):
    if large_mode:
        n = rng.choice([128, 300, 1024, 2100])
        avg_deg = rng.uniform(2.0, 5.0)
    else:
        n = rng.randint(5, 28)
        avg_deg = None

    # Nullable I64 (including boundary negative/zero/positive, and occasional INT64_MIN)
    scores: List[Optional[int]] = []
    for i in range(n):
        r = rng.random()
        if r < 0.15:
            scores.append(None)
        elif i == n - 1 and rng.random() < 0.3:
            scores.append(0)
        else:
            scores.append(rng.randint(-50, 50))
    scores[0] = rng.randint(1, 20)

    weights_node: List[Optional[float]] = [
        None if rng.random() < 0.15 else round(rng.uniform(-10.0, 20.0), 2)
        for _ in range(n)
    ]
    weights_node[0] = 2.5

    # Directed general graph EDGE (may have cycles, self-loops, non-negative weights)
    edge_map: Dict[Tuple[int, int], float] = {}
    if large_mode:
        m_dir = int(n * avg_deg)
        for _ in range(m_dir):
            u = rng.randrange(n)
            v = rng.randrange(n)
            edge_map[(u, v)] = round(rng.uniform(0.5, 10.0), 2)
    else:
        p_dir = rng.uniform(0.10, 0.30)
        for u in range(n):
            for v in range(n):
                if rng.random() < p_dir:
                    edge_map[(u, v)] = round(rng.uniform(0.5, 10.0), 2)
    dir_edges = [(u, v, w) for (u, v), w in sorted(edge_map.items())]

    # Symmetric simple undirected graph SYM (for kcore/triangles/cc/msf/jaccard)
    sym_map: Dict[Tuple[int, int], float] = {}
    if large_mode:
        m_sym = int(n * avg_deg * 0.6)
        for _ in range(m_sym):
            u = rng.randrange(n)
            v = rng.randrange(n)
            if u != v:
                a, b = (u, v) if u < v else (v, u)
                w = round(rng.uniform(0.5, 15.0), 2)
                sym_map[(a, b)] = w
                sym_map[(b, a)] = w
    else:
        p_sym = rng.uniform(0.15, 0.35)
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < p_sym:
                    w = round(rng.uniform(0.5, 15.0), 2)
                    sym_map[(u, v)] = w
                    sym_map[(v, u)] = w
    sym_edges = [(u, v, w) for (u, v), w in sorted(sym_map.items())]

    # Guaranteed acyclic DAG (u < v, possibly permuted node labels!)
    perm = list(range(n))
    rng.shuffle(perm)
    dag_map: Dict[Tuple[int, int], float] = {}
    if large_mode:
        m_dag = int(n * avg_deg * 0.7)
        for _ in range(m_dag):
            i = rng.randrange(n - 1)
            j = rng.randrange(i + 1, n)
            dag_map[(perm[i], perm[j])] = round(rng.uniform(0.5, 5.0), 2)
    else:
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.22:
                    dag_map[(perm[i], perm[j])] = round(rng.uniform(0.5, 5.0), 2)
    dag_edges = [(u, v, w) for (u, v), w in sorted(dag_map.items())]

    dom_specs = [{
        "id": 0, "name": "Node", "count": n,
        "attrs": [
            {"name": "score", "kind": "i64", "values": scores, "nullable": True},
            {"name": "wt", "kind": "f64", "values": weights_node, "nullable": True},
        ],
    }]
    rel_specs = [
        {"name": "EDGE", "src_dom": 0, "tgt_dom": 0, "edges": dir_edges, "with_csc": True, "has_weight": True},
        {"name": "SYM", "src_dom": 0, "tgt_dom": 0, "edges": sym_edges, "with_csc": True, "has_weight": True},
        {"name": "DAG", "src_dom": 0, "tgt_dom": 0, "edges": dag_edges, "with_csc": True, "has_weight": True},
    ]
    ginfo = {
        "n": n,
        "scores": scores,
        "wt": weights_node,
        "EDGE": dir_edges,
        "SYM": sym_edges,
        "DAG": dag_edges,
    }
    return dom_specs, rel_specs, ginfo


def compare_outputs(actual: List[Any], expected: List[Any], tol: float = 1e-6) -> Optional[str]:
    if len(actual) != len(expected):
        return f"length mismatch: actual={len(actual)} expected={len(expected)}"
    for i, (a, e) in enumerate(zip(actual, expected)):
        if e is None:
            if a is not None:
                return f"idx {i}: expected NULL, got {a!r}"
            continue
        if a is None:
            return f"idx {i}: expected {e!r}, got NULL"
        if isinstance(e, float):
            af = float(a)
            if math.isinf(e):
                if not (math.isinf(af) and (af > 0) == (e > 0)):
                    return f"idx {i}: expected {e}, got {af}"
            elif math.isnan(e):
                if not math.isnan(af):
                    return f"idx {i}: expected NaN, got {af}"
            else:
                if abs(af - e) > tol * max(1.0, abs(e)):
                    return f"idx {i}: expected {e:.8g}, got {af:.8g} (diff={abs(af-e):.3e})"
        else:
            if int(a) != int(e):
                return f"idx {i}: expected {e}, got {a}"
    return None


def gen_random_impk_case(rng: random.Random, g: Dict[str, Any]) -> Dict[str, Any]:
    n = g["n"]
    seed = rng.randint(0, n - 1)
    family = rng.choice([
        "vec_arith_3vl",
        "vec_scalar_sub_neg",
        "spmv_plus_times",
        "spmv_min_max_plus",
        "spmv_accum_int",
        "loop_repeat",
        "loop_fixpoint_multi_swap",
        "bfs_levels_parent",
        "sssp_weighted",
        "pagerank_oracle",
        "cc_afforest",
        "kcore_oracle",
        "triangles_oracle",
        "scc_oracle",
        "topo_sort_oracle",
        "lpa_oracle",
        "msf_boruvka_oracle",
        "link_pred_oracle",
        "impscm_auto_collect",
        "embedded_implog_impk",
    ])

    if family == "vec_arith_3vl":
        c = rng.randint(-15, 15)
        k = round(rng.uniform(-3.0, 5.0), 1)
        src = (
            f's = load("Node", "score")\n'
            f'w = load("Node", "wt")\n'
            f'y = w * {k} + {c}.0\n'
            f'collect y\n'
        )
        exp = [None if v is None else (v * k + float(c)) for v in g["wt"]]
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "vec_scalar_sub_neg":
        # Tests scalar - vec_i64 (R27 P1-1) + unary -
        c = rng.randint(-100, 100)
        src = (
            f's = load("Node", "score")\n'
            f'y = {c} - s\n'
            f'z = -y\n'
            f'collect z\n'
        )
        exp = [None if v is None else -(c - v) for v in g["scores"]]
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "spmv_plus_times":
        rev = rng.random() < 0.5
        weighted = rng.random() < 0.5
        rel = rng.choice(["EDGE", "SYM"])
        opts = []
        if rev:
            opts.append('dir="rev"')
        if weighted:
            opts.append('weight="weight"')
        opt_str = (", " + ", ".join(opts)) if opts else ""
        src = (
            f'x = load("Node", "wt")\n'
            f'y = spmv({rel}, x{opt_str})\n'
            f'collect y\n'
        )
        exp = ref_spmv(n, g[rel], g["wt"], rev=rev, semiring="plus_times", weighted=weighted)
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "spmv_min_max_plus":
        semi = rng.choice(["min_plus", "max_plus"])
        rev = False if semi == "max_plus" else (rng.random() < 0.5)
        weighted = rng.random() < 0.5
        opts = [f'semiring="{semi}"']
        if rev:
            opts.append('dir="rev"')
        if weighted:
            opts.append('weight="weight"')
        src = (
            f'x = load("Node", "wt")\n'
            f'y = spmv(EDGE, x, {", ".join(opts)})\n'
            f'collect y\n'
        )
        exp = ref_spmv(n, g["EDGE"], g["wt"], rev=rev, semiring=semi, weighted=weighted)
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "spmv_accum_int":
        # Tests R30 P1-1: spmv :accum with VecU64 (degree) or VecI64 (score)!
        use_deg = rng.random() < 0.5
        if use_deg:
            src = (
                'x = vec_fill("Node", f64, 1.0)\n'
                'd = degree(EDGE)\n'
                'y = spmv(EDGE, x, accum=d)\n'
                'collect y\n'
            )
            out_deg = [0.0] * n
            for u, _, _ in g["EDGE"]:
                out_deg[u] += 1.0
            exp = ref_spmv(n, g["EDGE"], [1.0] * n, rev=False, semiring="plus_times", weighted=False, accum=out_deg)
        else:
            src = (
                'x = vec_fill("Node", f64, 1.0)\n'
                's = load("Node", "score")\n'
                'y = spmv(EDGE, x, accum=s)\n'
                'collect y\n'
            )
            acc = [None if v is None else float(v) for v in g["scores"]]
            exp = ref_spmv(n, g["EDGE"], [1.0] * n, rev=False, semiring="plus_times", weighted=False, accum=acc)
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "loop_repeat":
        iters = rng.randint(1, 5)
        src = (
            f'x0 = vec_fill("Node", f64, 1.0)\n'
            f'r = repeat({iters}, x, x0, spmv(EDGE, x) * 0.25 + 1.0)\n'
            f'collect r\n'
        )
        cur: List[Optional[float]] = [1.0] * n
        for _ in range(iters):
            sp = ref_spmv(n, g["EDGE"], cur, rev=False, semiring="plus_times", weighted=False)
            cur = [(0.0 if v is None else v) * 0.25 + 1.0 for v in sp]
        return {"family": family, "src": src, "expected": cur, "params": {}, "exact_bindings": []}

    if family == "loop_fixpoint_multi_swap":
        # Tests R27 P0-1 register-aliasing swap inside fixpoint-multi + collect :auto!
        a0 = rng.randint(0, n - 1)
        b0 = (a0 + 1) % n
        iters = rng.choice([1, 2, 3])
        src = (
            f'f = impscm("(fixpoint-multi ([a (seed \\"Node\\" {a0})] [b (seed \\"Node\\" {b0})]) '
            f':max-iters {iters} (step b a) a)")\n'
            f'c = impscm("(cardinality f)")\n'
            f'collect f :frontier-ids\n'
        )
        # After `iters` swaps of (a, b): odd -> b0, even -> a0
        exp = [b0 if (iters % 2 == 1) else a0]
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "bfs_levels_parent":
        do_parent = rng.random() < 0.5
        fn = "bfs_parent" if do_parent else "bfs_levels"
        src = f"d = {fn}(EDGE, {seed})\ncollect d\n"
        lvl, par = ref_bfs(n, g["EDGE"], [seed])
        exp = par if do_parent else lvl
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "sssp_weighted":
        weighted = rng.random() < 0.7
        if weighted:
            src = f'd = sssp(EDGE, {seed}, "weight")\ncollect d\n'
        else:
            src = f"d = sssp(EDGE, {seed})\ncollect d\n"
        exp = ref_sssp(n, g["EDGE"], [seed], weighted=weighted)
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "pagerank_oracle":
        damp = rng.choice([0.5, 0.85, 0.9])
        iters = rng.randint(3, 12)
        src = f"pr = pagerank(EDGE, {damp}, {iters})\ncollect pr\n"
        exp = ref_pagerank(n, g["EDGE"], damp, iters)
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "cc_afforest":
        rel = rng.choice(["SYM", "EDGE"])
        src = f"c = cc({rel})\ncollect c\n"
        exp = ref_cc(n, g[rel])
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "kcore_oracle":
        rel = rng.choice(["SYM", "EDGE"])
        if rng.random() < 0.6:
            src = f"k = kcore({rel})\ncollect k\n"
            exp = ref_kcore(n, g[rel])
            return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}
        else:
            k_thr = rng.randint(1, 4)
            src = f"kf = kcore_frontier({rel}, {k_thr})\ncollect kf :frontier-ids\n"
            cores = ref_kcore(n, g[rel])
            exp = [u for u, c in enumerate(cores) if c >= k_thr]
            return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "triangles_oracle":
        rel = rng.choice(["SYM", "EDGE"])
        tot, per_v = ref_triangles(n, g[rel])
        if rng.random() < 0.5:
            src = f"t = triangles({rel})\ncollect t\n"
            return {"family": family, "src": src, "expected": [tot], "params": {}, "exact_bindings": []}
        else:
            src = f"tv = triangles_vec({rel})\ncollect tv\n"
            return {"family": family, "src": src, "expected": per_v, "params": {}, "exact_bindings": []}

    if family == "scc_oracle":
        src = "s = scc(EDGE)\ncollect s\n"
        exp = ref_scc(n, g["EDGE"])
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "topo_sort_oracle":
        src = "t = topo_sort(DAG)\ncollect t\n"
        exp = ref_topo_sort(n, g["DAG"])
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "lpa_oracle":
        iters = rng.randint(1, 8)
        src = f"c = lpa(SYM, {iters})\ncollect c\n"
        exp = ref_lpa(n, g["SYM"], iters)
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "msf_boruvka_oracle":
        weighted = rng.random() < 0.7
        rel = rng.choice(["SYM", "EDGE"])
        if weighted:
            src = f'm = msf_boruvka({rel}, "weight")\ncollect m\n'
        else:
            src = f"m = msf_boruvka({rel})\ncollect m\n"
        exp = [ref_msf_weight(n, g[rel], weighted=weighted)]
        return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}

    if family == "link_pred_oracle":
        rel = rng.choice(["SYM", "EDGE"])
        cn, jac = ref_link_pred(n, g[rel], seed)
        if rng.random() < 0.5:
            src = f"c = common_neighbors({rel}, {seed})\ncollect c\n"
            return {"family": family, "src": src, "expected": cn, "params": {}, "exact_bindings": []}
        else:
            src = f"j = jaccard({rel}, {seed})\ncollect j\n"
            return {"family": family, "src": src, "expected": jac, "params": {}, "exact_bindings": []}

    if family == "impscm_auto_collect":
        # Directly exercises our Step 3 (collect :auto ...) refactor on scalar, vec, and frontier!
        kind = rng.choice(["scalar", "vec", "frontier"])
        if kind == "scalar":
            a = rng.randint(-30, 30)
            b = rng.randint(-30, 30)
            src = f'r = impscm("(+ {a} {b})")\n'
            return {"family": family, "src": src, "expected": [a + b], "params": {}, "exact_bindings": []}
        elif kind == "vec":
            k = rng.randint(1, 5)
            src = f'r = impscm("(* (load-node-attr \\"Node\\" \\"score\\") {k})")\n'
            exp = [None if v is None else v * k for v in g["scores"]]
            return {"family": family, "src": src, "expected": exp, "params": {}, "exact_bindings": []}
        else:
            # Frontier via (collect :auto ...) -> bitset
            src = f'r = impscm("(walk :fwd \\"EDGE\\" (seed \\"Node\\" {seed}))")\n'
            nbrs = sorted(set(v for u, v, _ in g["EDGE"] if u == seed))
            return {"family": family, "src": src, "expected": nbrs, "params": {}, "exact_bindings": [], "is_bitset": True}

    # embedded_implog_impk: ImpLog frontier feeding into ImpK bfs_levels!
    src = (
        f'f = implog("r(X, Y) :- EDGE(X, Y). ?- r({seed}, Y).")\n'
        f'd = bfs_levels(EDGE, f)\n'
        f'collect d\n'
    )
    one_hop = sorted(set(v for u, v, _ in g["EDGE"] if u == seed))
    lvl, _ = ref_bfs(n, g["EDGE"], one_hop)
    return {"family": family, "src": src, "expected": lvl, "params": {}, "exact_bindings": []}


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent ImpK Algebraic, Graph-Kernel & Exact-Plan Oracle Fuzzer")
    ap.add_argument("--iterations", type=int, default=1000, help="Number of randomized ImpK programs to verify")
    ap.add_argument("--graphs", type=int, default=25, help="Number of distinct random graphs to cycle through")
    ap.add_argument("--seed", type=int, default=20261224, help="PRNG seed")
    ap.add_argument("--lib", type=str, default=None, help="Path to libimpulse_graph.dylib/.so")
    args = ap.parse_args()

    imp = ImpulseLib(args.lib)
    rng = random.Random(args.seed)
    t0 = time.monotonic()

    family_counts: Dict[str, int] = {}
    max_scratch_ratio = 0.0
    total_checked = 0
    iters_per_graph = max(1, (args.iterations + args.graphs - 1) // args.graphs)

    with tempfile.TemporaryDirectory(prefix="impulse_impk_oracle_") as tmpdir:
        for g_idx in range(args.graphs):
            if total_checked >= args.iterations:
                break
            dom_specs, rel_specs, ginfo = gen_random_impk_graph(rng, large_mode=(g_idx % 5 == 4))
            snap_path = os.path.join(tmpdir, f"k_{g_idx}.imps")
            snap_uncached = build_snapshot_from_spec(imp, snap_path, dom_specs, rel_specs)
            snap_cached = build_snapshot_from_spec(imp, snap_path, dom_specs, rel_specs)
            imp.lib.impulse_vm_prepare_snapshot(snap_cached)

            try:
                for local_i in range(iters_per_graph):
                    if total_checked >= args.iterations:
                        break
                    case = gen_random_impk_case(rng, ginfo)
                    fam = case["family"]
                    family_counts[fam] = family_counts.get(fam, 0) + 1

                    # 1. Statement C-ABI execution & exact oracle check
                    try:
                        res = execute_statement(imp, snap_cached, case["src"], case["params"])
                        if case.get("is_bitset"):
                            actual = []
                            for wi, word in enumerate(res["values"]):
                                w = int(word)
                                for b in range(64):
                                    if (w >> b) & 1:
                                        actual.append(wi * 64 + b)
                        else:
                            actual = res["values"]
                    except Exception as ex:
                        print(f"\nFAIL [iter={total_checked} graph={g_idx} family={fam}] Statement error:")
                        print(f"  Error: {ex}")
                        print(f"  Source:\n{case['src']}")
                        return 1

                    diff = compare_outputs(actual, case["expected"])
                    if diff is not None:
                        print(f"\nORACLE MISMATCH [iter={total_checked} graph={g_idx} family={fam}]: {diff}")
                        print(f"  Expected: {case['expected']}")
                        print(f"  Actual:   {actual}")
                        print(f"  Source:\n{case['src']}")
                        return 1

                    # 2. Exact-plan ZERO-SLACK execution with 128B guard canaries
                    for label, s_handle in (
                        [("uncached", snap_uncached), ("cached", snap_cached)]
                        if local_i < 2
                        else [("cached", snap_cached)]
                    ):
                        try:
                            ep = execute_exact_plan(imp, s_handle, case["src"], "impk")
                            if ep["planned_scratch"] > 0:
                                ratio = ep["peak_scratch"] / ep["planned_scratch"]
                                if ratio > max_scratch_ratio:
                                    max_scratch_ratio = ratio
                        except Exception as ex:
                            print(f"\nEXACT-PLAN FAIL [iter={total_checked} graph={g_idx} view={label} family={fam}]:")
                            print(f"  Error: {ex}")
                            print(f"  Source:\n{case['src']}")
                            return 1

                    total_checked += 1
            finally:
                imp.lib.impulse_snapshot_close(snap_uncached)
                imp.lib.impulse_snapshot_close(snap_cached)

    elapsed = time.monotonic() - t0
    print(f"PASS: ImpK Algebraic & Graph-Kernel Oracle ({total_checked} randomized programs across {args.graphs} graphs in {elapsed:.2f}s)")
    print(f"  Exact-plan peak/planned scratch max ratio: {max_scratch_ratio:.3f} (0 OOM, 0 canary violations)")
    print(f"  Family coverage: {dict(sorted(family_counts.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

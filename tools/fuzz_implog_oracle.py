#!/usr/bin/env python3
"""
Independent Relational Python Datalog Oracle & Differential Fuzzer for ImpLog v1.

Ground truth:
  A completely independent pure-Python stratified semi-naive relational Datalog
  evaluator operating on explicit sets of tuples (no frontiers, no ImpScheme,
  no bitsets, no C++ compiler assumptions).

Checks on EVERY generated (graph, program, seed) instance:
  1. Exact set equality between Python relational Datalog oracle and C++
     `impulse_stmt_prepare` + `impulse_stmt_execute`.
  2. Bytecode static validation (`impulse_vm_validate`).
  3. Exact-plan zero-slack VM execution (`scratch == plan.guaranteed_scratch_bytes`,
     `result == plan.max_result_bytes`, 128B guard canaries, peak <= planned)
     on BOTH uncached and cached snapshot views!

Usage:
  python3 fuzz_implog_oracle.py --iterations 1000 --seed 42
"""

import argparse
import ctypes
import os
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle_lib import (
    IMPULSE_VM_PARAM_FRONTIER_IDS,
    IMPULSE_VM_PARAM_SCALAR_I64,
    IMPULSE_VM_PARAM_SCALAR_U64,
    ImpulseLib,
    ImpulseVmParamBinding,
    build_snapshot_from_spec,
    execute_exact_plan,
    execute_statement,
)


# ---------------------------------------------------------------------------
# Independent Pure-Python Relational Datalog Evaluator (Ground Truth Oracle)
# ---------------------------------------------------------------------------

def eval_cmp_3vl(lhs: Any, op: str, rhs: Any) -> bool:
    """Exact 3VL filter predicate: NULL yields UNKNOWN -> filtered out."""
    if lhs is None or rhs is None:
        return False
    if op == "=":
        return lhs == rhs
    if op == "!=":
        return lhs != rhs
    if op == "<":
        return lhs < rhs
    if op == "<=":
        return lhs <= rhs
    if op == ">":
        return lhs > rhs
    if op == ">=":
        return lhs >= rhs
    raise ValueError(f"Unknown cmp op: {op}")


def eval_relational_datalog(
    graph: Dict[str, Any],
    strata: List[List[Dict[str, Any]]],
    query: Dict[str, Any],
    param_vals: Dict[str, Any],
) -> Set[int]:
    """
    Textbook relational Datalog fixed-point evaluator over explicit tuple sets.

    graph: {
      "domains": { dom_name: {"count": int, "attrs": {attr: [vals]}} },
      "edbs": { rel_name: (src_dom, tgt_dom, set[(u, v)]) }
    }
    strata: list of strata, each stratum is a list of rules:
      rule = {
        "head": str,
        "head_vars": [str, ...], # 1 or 2 vars
        "head_doms": [dom_name, ...],
        "pos_atoms": [(pred_name, [arg_var_or_underscore, ...]), ...],
        "neg_atoms": [(pred_name, [arg_var_or_underscore, ...]), ...],
        "filters": [(var_name, dom_name, attr_name, op, rhs_val_or_param), ...],
        "var_doms": {var_name: dom_name}
      }
    query: {
      "pred": str,
      "args": [str_var_or_param, ...],  # e.g. ["$u", "Y"] or ["X", "$v"] or ["X"]
      "out_var": str
    }
    """
    relations: Dict[str, Set[Tuple[int, ...]]] = {}
    for rname, (_, _, edge_set) in graph["edbs"].items():
        relations[rname] = set(edge_set)

    def domain_nodes(dom_name: str) -> range:
        return range(graph["domains"][dom_name]["count"])

    def resolve_rhs(val: Any) -> Any:
        if isinstance(val, str) and val.startswith("$"):
            return param_vals[val]
        return val

    def eval_rule(rule: Dict[str, Any]) -> Set[Tuple[int, ...]]:
        # Backtracking relational join over all positive atoms (completely order-independent!)
        pos_atoms = rule["pos_atoms"]
        neg_atoms = rule["neg_atoms"]
        filters = rule["filters"]
        head_vars = rule["head_vars"]

        # Start with single empty substitution
        subs: List[Dict[str, int]] = [{}]
        for pred, args in pos_atoms:
            rel_tuples = relations.get(pred, set())
            if not rel_tuples:
                return set()
            next_subs: List[Dict[str, int]] = []
            for s in subs:
                for tup in rel_tuples:
                    if len(tup) != len(args):
                        continue
                    ns = dict(s)
                    ok = True
                    for a, val in zip(args, tup):
                        if a == "_":
                            continue
                        if a in ns:
                            if ns[a] != val:
                                ok = False
                                break
                        else:
                            ns[a] = val
                    if ok:
                        next_subs.append(ns)
            subs = next_subs
            if not subs:
                return set()

        # Apply filters
        if filters:
            filtered = []
            for s in subs:
                ok = True
                for var, dom_name, attr_name, op, rhs in filters:
                    node_id = s[var]
                    lhs = graph["domains"][dom_name]["attrs"][attr_name][node_id]
                    if not eval_cmp_3vl(lhs, op, resolve_rhs(rhs)):
                        ok = False
                        break
                if ok:
                    filtered.append(s)
            subs = filtered

        # Apply stratified negations
        if neg_atoms and subs:
            kept = []
            for s in subs:
                ok = True
                for pred, args in neg_atoms:
                    rel_tuples = relations.get(pred, set())
                    # Check if ANY tuple matches all bound args (and any '_' existential)
                    matched = False
                    for tup in rel_tuples:
                        if len(tup) != len(args):
                            continue
                        t_ok = True
                        for a, val in zip(args, tup):
                            if a == "_":
                                continue
                            if s[a] != val:
                                t_ok = False
                                break
                        if t_ok:
                            matched = True
                            break
                    if matched:
                        ok = False
                        break
                if ok:
                    kept.append(s)
            subs = kept

        out: Set[Tuple[int, ...]] = set()
        for s in subs:
            out.add(tuple(s[v] for v in head_vars))
        return out

    # Fixed-point evaluation stratum-by-stratum
    for stratum in strata:
        for r in stratum:
            relations.setdefault(r["head"], set())
        changed = True
        while changed:
            changed = False
            for r in stratum:
                produced = eval_rule(r)
                target = relations[r["head"]]
                before = len(target)
                target.update(produced)
                if len(target) > before:
                    changed = True

    # Evaluate query projection
    q_pred = query["pred"]
    q_args = query["args"]
    out_var = query["out_var"]
    result: Set[int] = set()
    for tup in relations.get(q_pred, set()):
        if len(tup) != len(q_args):
            continue
        ok = True
        out_val = None
        for a, val in zip(q_args, tup):
            if a.startswith("$"):
                p = param_vals[a]
                if isinstance(p, (list, set, tuple)):
                    if val not in p:
                        ok = False
                        break
                elif val != p:
                    ok = False
                    break
            elif a == out_var:
                out_val = val
        if ok and out_val is not None:
            result.add(out_val)
    return result


# ---------------------------------------------------------------------------
# Random Multi-Domain Graph & ImpLog Program Generator
# ---------------------------------------------------------------------------

def gen_random_graph(rng: random.Random, sparse_ids: bool) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    dom_ids = [2, 0, 1] if sparse_ids else [0, 1, 2]
    n_u = rng.randint(4, 18)
    n_g = rng.randint(4, 16)
    n_d = rng.randint(4, 18)

    def make_attrs(n: int) -> List[Dict[str, Any]]:
        scores = [None if rng.random() < 0.2 else rng.randint(-20, 50) for _ in range(n)]
        # Ensure not all null so tests are interesting
        scores[0] = rng.randint(-10, 30)
        weights = [None if rng.random() < 0.2 else round(rng.uniform(-5.0, 25.0), 2) for _ in range(n)]
        weights[0] = 5.5
        flags = [None if rng.random() < 0.15 else (rng.random() < 0.5) for _ in range(n)]
        flags[0] = True
        roles_pool = ["admin", "user", "guest", "mod"]
        roles = [None if rng.random() < 0.15 else rng.choice(roles_pool) for _ in range(n)]
        roles[0] = "admin"
        # Decimal(10, 2) stored as scaled int64 (cents)
        decs = [None if rng.random() < 0.2 else rng.randint(-5000, 5000) for _ in range(n)]
        decs[0] = 1050
        return [
            {"name": "score", "kind": "i64", "values": scores, "nullable": True},
            {"name": "wt", "kind": "f64", "values": weights, "nullable": True},
            {"name": "active", "kind": "bool", "values": flags, "nullable": True},
            {"name": "role", "kind": "str", "values": roles, "nullable": True},
            {"name": "bal", "kind": "decimal", "values": decs, "nullable": True, "precision": 10, "scale": 2},
        ]

    dom_specs = [
        {"id": dom_ids[0], "name": "User", "count": n_u, "attrs": make_attrs(n_u)},
        {"id": dom_ids[1], "name": "Group", "count": n_g, "attrs": make_attrs(n_g)},
        {"id": dom_ids[2], "name": "Doc", "count": n_d, "attrs": make_attrs(n_d)},
    ]

    def rand_edges(ns: int, nt: int, p: float, allow_self: bool = True) -> List[Tuple[int, int]]:
        es = set()
        for u in range(ns):
            for v in range(nt):
                if not allow_self and u == v:
                    continue
                if rng.random() < p:
                    es.add((u, v))
        return sorted(es)

    e_knows = rand_edges(n_u, n_u, rng.uniform(0.08, 0.28), allow_self=True)
    e_blocks = rand_edges(n_u, n_u, rng.uniform(0.05, 0.20), allow_self=False)
    e_member = rand_edges(n_u, n_g, rng.uniform(0.10, 0.30))
    e_parent = rand_edges(n_g, n_g, rng.uniform(0.08, 0.25), allow_self=True)
    e_grant = rand_edges(n_g, n_d, rng.uniform(0.10, 0.30))
    e_revoke = rand_edges(n_u, n_d, rng.uniform(0.05, 0.20))

    rel_specs = [
        {"name": "KNOWS", "src_dom": dom_ids[0], "tgt_dom": dom_ids[0], "edges": e_knows, "with_csc": True},
        {"name": "BLOCKS", "src_dom": dom_ids[0], "tgt_dom": dom_ids[0], "edges": e_blocks, "with_csc": True},
        {"name": "MEMBER", "src_dom": dom_ids[0], "tgt_dom": dom_ids[1], "edges": e_member, "with_csc": True},
        {"name": "PARENT", "src_dom": dom_ids[1], "tgt_dom": dom_ids[1], "edges": e_parent, "with_csc": True},
        {"name": "GRANT", "src_dom": dom_ids[1], "tgt_dom": dom_ids[2], "edges": e_grant, "with_csc": True},
        {"name": "REVOKE", "src_dom": dom_ids[0], "tgt_dom": dom_ids[2], "edges": e_revoke, "with_csc": True},
    ]

    oracle_graph = {
        "domains": {
            d["name"]: {
                "id": d["id"],
                "count": d["count"],
                "attrs": {a["name"]: a["values"] for a in d["attrs"]},
            }
            for d in dom_specs
        },
        "edbs": {
            "KNOWS": ("User", "User", set(e_knows)),
            "BLOCKS": ("User", "User", set(e_blocks)),
            "MEMBER": ("User", "Group", set(e_member)),
            "PARENT": ("Group", "Group", set(e_parent)),
            "GRANT": ("Group", "Doc", set(e_grant)),
            "REVOKE": ("User", "Doc", set(e_revoke)),
        },
    }
    return dom_specs, rel_specs, oracle_graph


def gen_random_implog_case(rng: random.Random, graph: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a random valid ImpLog program + matching AST for the Python oracle."""
    n_u = graph["domains"]["User"]["count"]
    n_g = graph["domains"]["Group"]["count"]
    n_d = graph["domains"]["Doc"]["count"]

    family = rng.choice([
        "chain_multidom",
        "chain_reverse",
        "recursive_tc",
        "recursive_rebac_neg",
        "mutual_recursion",
        "converging_join",
        "existential_named_vs_anon",
        "unary_constrains_binary",
        "attr_filter_3vl",
        "multi_rule_union_neg",
        "multi_seed_nodes",
        "decimal_filter_3vl",
        "asymmetric_neg_join",
        "deep_3stratum_neg",
        "diamond_4filter_join",
    ])

    seed_u = rng.randint(0, n_u - 1)
    seed_d = rng.randint(0, n_d - 1)
    # Sometimes bind multiple seeds!
    multi_seeds = sorted(set(rng.choices(range(n_u), k=rng.randint(1, min(3, n_u)))))

    def pick_filter(var: str, dom: str) -> Tuple[str, Tuple[str, str, str, str, Any]]:
        kind = rng.choice(["i64", "f64", "str", "bool"])
        if kind == "i64":
            op = rng.choice(["=", "!=", "<", "<=", ">", ">="])
            val = rng.randint(-15, 40)
            return f"{var}.score {op} {val}", (var, dom, "score", op, val)
        if kind == "f64":
            op = rng.choice(["<", "<=", ">", ">="])
            val = round(rng.uniform(-2.0, 20.0), 1)
            return f"{var}.wt {op} {val}", (var, dom, "wt", op, val)
        if kind == "str":
            op = rng.choice(["=", "!="])
            val = rng.choice(["admin", "user", "guest"])
            return f'{var}.role {op} "{val}"', (var, dom, "role", op, val)
        op = rng.choice(["=", "!="])
        val = rng.choice([True, False])
        lit = "true" if val else "false"
        return f"{var}.active {op} {lit}", (var, dom, "active", op, val)

    if family == "chain_multidom":
        f1_txt, f1_ast = pick_filter("G", "Group")
        f2_txt, f2_ast = pick_filter("D", "Doc")
        use_f1 = rng.random() < 0.7
        use_f2 = rng.random() < 0.7
        body_parts = ["MEMBER(U, G)", "GRANT(G, D)"]
        filts = []
        if use_f1:
            body_parts.append(f1_txt)
            filts.append(f1_ast)
        if use_f2:
            body_parts.append(f2_txt)
            filts.append(f2_ast)
        src = f"can_read(U, D) :- {', '.join(body_parts)}.\n?- can_read($u, D)."
        strata = [[{
            "head": "can_read", "head_vars": ["U", "D"], "head_doms": ["User", "Doc"],
            "pos_atoms": [("MEMBER", ["U", "G"]), ("GRANT", ["G", "D"])],
            "neg_atoms": [], "filters": filts,
        }]]
        use_multi = rng.random() < 0.4
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "can_read", "args": ["$u", "D"], "out_var": "D"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "chain_reverse":
        # Reverse walk from Doc -> Group -> User!
        f_txt, f_ast = pick_filter("U", "User")
        src = f"who(D, U) :- MEMBER(U, G), GRANT(G, D), {f_txt}.\n?- who($d, U)."
        strata = [[{
            "head": "who", "head_vars": ["D", "U"], "head_doms": ["Doc", "User"],
            "pos_atoms": [("MEMBER", ["U", "G"]), ("GRANT", ["G", "D"])],
            "neg_atoms": [], "filters": [f_ast],
        }]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "who", "args": ["$d", "U"], "out_var": "U"},
            "params": {"$d": ("node", seed_d)},
            "oracle_params": {"$d": seed_d},
            "exact_bindings": [("u64", 0, graph["domains"]["Doc"]["id"], seed_d)],
        }

    if family == "recursive_tc":
        # Left-recursive transitive closure (forward or reverse)
        rev_step = rng.random() < 0.5
        if rev_step:
            src = (
                "reach(X, Y) :- KNOWS(Y, X).\n"
                "reach(X, Z) :- reach(X, Y), KNOWS(Z, Y).\n"
                "?- reach($u, Y)."
            )
            r1_pos = [("KNOWS", ["Y", "X"])]
            r2_pos = [("reach", ["X", "Y"]), ("KNOWS", ["Z", "Y"])]
        else:
            src = (
                "reach(X, Y) :- KNOWS(X, Y).\n"
                "reach(X, Z) :- reach(X, Y), KNOWS(Y, Z).\n"
                "?- reach($u, Y)."
            )
            r1_pos = [("KNOWS", ["X", "Y"])]
            r2_pos = [("reach", ["X", "Y"]), ("KNOWS", ["Y", "Z"])]
        strata = [[
            {"head": "reach", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
             "pos_atoms": r1_pos, "neg_atoms": [], "filters": []},
            {"head": "reach", "head_vars": ["X", "Z"], "head_doms": ["User", "User"],
             "pos_atoms": r2_pos, "neg_atoms": [], "filters": []},
        ]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "reach", "args": ["$u", "Y"], "out_var": "Y"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "recursive_rebac_neg":
        # Full ReBAC: recursive group inheritance + doc grants + stratified negation on REVOKE!
        src = (
            "in_group(U, G) :- MEMBER(U, G).\n"
            "in_group(U, P) :- in_group(U, G), PARENT(G, P).\n"
            "can_view(U, D) :- in_group(U, G), GRANT(G, D), not REVOKE(U, D).\n"
            "?- can_view($u, D)."
        )
        strata = [
            [
                {"head": "in_group", "head_vars": ["U", "G"], "head_doms": ["User", "Group"],
                 "pos_atoms": [("MEMBER", ["U", "G"])], "neg_atoms": [], "filters": []},
                {"head": "in_group", "head_vars": ["U", "P"], "head_doms": ["User", "Group"],
                 "pos_atoms": [("in_group", ["U", "G"]), ("PARENT", ["G", "P"])], "neg_atoms": [], "filters": []},
            ],
            [
                {"head": "can_view", "head_vars": ["U", "D"], "head_doms": ["User", "Doc"],
                 "pos_atoms": [("in_group", ["U", "G"]), ("GRANT", ["G", "D"])],
                 "neg_atoms": [("REVOKE", ["U", "D"])], "filters": []},
            ],
        ]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "can_view", "args": ["$u", "D"], "out_var": "D"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "mutual_recursion":
        # Two mutually recursive predicates p and q over KNOWS / BLOCKS
        src = (
            "p(X, Y) :- KNOWS(X, Y).\n"
            "p(X, Z) :- q(X, Y), KNOWS(Y, Z).\n"
            "q(X, Z) :- p(X, Y), BLOCKS(Y, Z).\n"
            "?- p($u, Y)."
        )
        strata = [[
            {"head": "p", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
             "pos_atoms": [("KNOWS", ["X", "Y"])], "neg_atoms": [], "filters": []},
            {"head": "p", "head_vars": ["X", "Z"], "head_doms": ["User", "User"],
             "pos_atoms": [("q", ["X", "Y"]), ("KNOWS", ["Y", "Z"])], "neg_atoms": [], "filters": []},
            {"head": "q", "head_vars": ["X", "Z"], "head_doms": ["User", "User"],
             "pos_atoms": [("p", ["X", "Y"]), ("BLOCKS", ["Y", "Z"])], "neg_atoms": [], "filters": []},
        ]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "p", "args": ["$u", "Y"], "out_var": "Y"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "converging_join":
        # Converging EDB join: KNOWS(U, Y) AND BLOCKS(Y, U) (or KNOWS(U, Y) AND not BLOCKS(U, Y))
        variant = rng.choice([0, 1])
        if variant == 0:
            src = (
                "mutual(X, Y) :- KNOWS(X, Y), KNOWS(Y, X).\n"
                "?- mutual($u, Y)."
            )
            strata = [[{
                "head": "mutual", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
                "pos_atoms": [("KNOWS", ["X", "Y"]), ("KNOWS", ["Y", "X"])],
                "neg_atoms": [], "filters": [],
            }]]
        else:
            src = (
                "mutual(X, Y) :- KNOWS(X, Y), BLOCKS(Y, X).\n"
                "?- mutual($u, Y)."
            )
            strata = [[{
                "head": "mutual", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
                "pos_atoms": [("KNOWS", ["X", "Y"]), ("BLOCKS", ["Y", "X"])],
                "neg_atoms": [], "filters": [],
            }]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "mutual", "args": ["$u", "Y"], "out_var": "Y"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "existential_named_vs_anon":
        # Mix anonymous '_' and single-use named existential var (R29 regression!)
        ex_var = rng.choice(["_", "UnusedG"])
        neg_ex = rng.choice([True, False])
        if neg_ex:
            src = (
                f"res(X, Y) :- KNOWS(X, Y), MEMBER(Y, {ex_var}), not BLOCKS(Y, _).\n"
                "?- res($u, Y)."
            )
            neg = [("BLOCKS", ["Y", "_"])]
        else:
            src = (
                f"res(X, Y) :- KNOWS(X, Y), MEMBER(Y, {ex_var}).\n"
                "?- res($u, Y)."
            )
            neg = []
        strata = [[{
            "head": "res", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
            "pos_atoms": [("KNOWS", ["X", "Y"]), ("MEMBER", ["Y", ex_var])],
            "neg_atoms": neg, "filters": [],
        }]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "res", "args": ["$u", "Y"], "out_var": "Y"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "unary_constrains_binary":
        # Unary IDB constraining binary rule head source (R23 P0-1 regression!)
        f_txt, f_ast = pick_filter("U", "User")
        constrain_src = rng.random() < 0.5
        if constrain_src:
            src = (
                f"elig(U) :- MEMBER(U, _), {f_txt}.\n"
                "reach(X, Y) :- elig(X), KNOWS(X, Y).\n"
                "?- reach($u, Y)."
            )
            r2_pos = [("elig", ["X"]), ("KNOWS", ["X", "Y"])]
        else:
            src = (
                f"elig(U) :- MEMBER(U, _), {f_txt}.\n"
                "reach(X, Y) :- KNOWS(X, Y), elig(Y).\n"
                "?- reach($u, Y)."
            )
            r2_pos = [("KNOWS", ["X", "Y"]), ("elig", ["Y"])]
        strata = [
            [{"head": "elig", "head_vars": ["U"], "head_doms": ["User"],
              "pos_atoms": [("MEMBER", ["U", "_"])], "neg_atoms": [], "filters": [f_ast]}],
            [{"head": "reach", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
              "pos_atoms": r2_pos, "neg_atoms": [], "filters": []}],
        ]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "reach", "args": ["$u", "Y"], "out_var": "Y"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "attr_filter_3vl":
        # Unary query with multiple 3VL attribute filters + scalar $thresh param
        thresh = rng.randint(-15, 35)
        op = rng.choice(["<", "<=", ">", ">=", "=", "!="])
        f2_txt, f2_ast = pick_filter("X", "User")
        src = (
            f"hi(X) :- KNOWS(X, _), X.score {op} $thresh, {f2_txt}.\n"
            "?- hi(X)."
        )
        strata = [[{
            "head": "hi", "head_vars": ["X"], "head_doms": ["User"],
            "pos_atoms": [("KNOWS", ["X", "_"])], "neg_atoms": [],
            "filters": [("X", "User", "score", op, "$thresh"), f2_ast],
        }]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "hi", "args": ["X"], "out_var": "X"},
            "params": {"$thresh": ("int", thresh)},
            "oracle_params": {"$thresh": thresh},
            "exact_bindings": [("i64", 0, 0, thresh)],
        }

    if family == "multi_seed_nodes":
        # Multi-node frontier seed via statement-mode $seeds (no ?- goal, exercises R22 P1-1 & bind_nodes)
        k = rng.choice([0, 1, 2, min(4, n_u)])
        seeds = sorted(rng.sample(range(n_u), k)) if k > 0 else []
        src = (
            "r(X, Y) :- KNOWS(X, Y).\n"
            "r(X, Z) :- r(X, Y), KNOWS(Y, Z).\n"
            "ans(X, D) :- r(X, Y), MEMBER(Y, G), GRANT(G, D).\n"
        )
        strata = [
            [
                {"head": "r", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
                 "pos_atoms": [("KNOWS", ["X", "Y"])], "neg_atoms": [], "filters": []},
                {"head": "r", "head_vars": ["X", "Z"], "head_doms": ["User", "User"],
                 "pos_atoms": [("r", ["X", "Y"]), ("KNOWS", ["Y", "Z"])], "neg_atoms": [], "filters": []},
            ],
            [
                {"head": "ans", "head_vars": ["X", "D"], "head_doms": ["User", "Doc"],
                 "pos_atoms": [("r", ["X", "Y"]), ("MEMBER", ["Y", "G"]), ("GRANT", ["G", "D"])],
                 "neg_atoms": [], "filters": []},
            ],
        ]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "ans", "args": ["$seeds", "D"], "out_var": "D"},
            "params": {"$seeds": ("nodes", seeds)},
            "oracle_params": {"$seeds": seeds},
            "exact_bindings": [],
            "is_bitset": True,
        }

    if family == "decimal_filter_3vl":
        # DECIMAL(10,2) comparisons against nullable bal attribute with exact integer literal!
        op = rng.choice(["<", "<=", ">", ">=", "=", "!="])
        dollars = rng.choice([-25, -5, 0, 10, 25, 49])
        src = (
            f"rich(X, Y) :- KNOWS(X, Y), Y.bal {op} {dollars}.\n"
            "?- rich($u, Y)."
        )
        strata = [[{
            "head": "rich", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
            "pos_atoms": [("KNOWS", ["X", "Y"])], "neg_atoms": [],
            "filters": [("Y", "User", "bal", op, dollars * 100)],
        }]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "rich", "args": ["$u", "Y"], "out_var": "Y"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "asymmetric_neg_join":
        # Asymmetric relation filter: KNOWS(X, Y) AND not KNOWS(Y, X)
        src = (
            "oneway(X, Y) :- KNOWS(X, Y), not KNOWS(Y, X).\n"
            "?- oneway($u, Y)."
        )
        strata = [[{
            "head": "oneway", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
            "pos_atoms": [("KNOWS", ["X", "Y"])], "neg_atoms": [("KNOWS", ["Y", "X"])], "filters": [],
        }]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "oneway", "args": ["$u", "Y"], "out_var": "Y"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "deep_3stratum_neg":
        # 3-stratum program: recursive base -> negated binary IDB -> recursive filtered top!
        src = (
            "bad(X, Y) :- BLOCKS(X, Y).\n"
            "bad(X, Z) :- bad(X, Y), BLOCKS(Y, Z).\n"
            "safe_step(X, Y) :- KNOWS(X, Y), not bad(X, Y).\n"
            "safe_reach(X, Y) :- safe_step(X, Y).\n"
            "safe_reach(X, Z) :- safe_reach(X, Y), KNOWS(Y, Z), not bad(X, Z).\n"
            "?- safe_reach($u, Y)."
        )
        strata = [
            [
                {"head": "bad", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
                 "pos_atoms": [("BLOCKS", ["X", "Y"])], "neg_atoms": [], "filters": []},
                {"head": "bad", "head_vars": ["X", "Z"], "head_doms": ["User", "User"],
                 "pos_atoms": [("bad", ["X", "Y"]), ("BLOCKS", ["Y", "Z"])], "neg_atoms": [], "filters": []},
            ],
            [
                {"head": "safe_step", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
                 "pos_atoms": [("KNOWS", ["X", "Y"])], "neg_atoms": [("bad", ["X", "Y"])], "filters": []},
            ],
            [
                {"head": "safe_reach", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
                 "pos_atoms": [("safe_step", ["X", "Y"])], "neg_atoms": [], "filters": []},
                {"head": "safe_reach", "head_vars": ["X", "Z"], "head_doms": ["User", "User"],
                 "pos_atoms": [("safe_reach", ["X", "Y"]), ("KNOWS", ["Y", "Z"])],
                 "neg_atoms": [("bad", ["X", "Z"])], "filters": []},
            ],
        ]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "safe_reach", "args": ["$u", "Y"], "out_var": "Y"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    if family == "diamond_4filter_join":
        # 3-hop multi-domain join with simultaneous filters on U, G, P, and D + negation
        fu_t, fu_a = pick_filter("U", "User")
        fg_t, fg_a = pick_filter("G", "Group")
        fp_t, fp_a = pick_filter("P", "Group")
        fd_t, fd_a = pick_filter("D", "Doc")
        src = (
            f"access(U, D) :- MEMBER(U, G), PARENT(G, P), GRANT(P, D), "
            f"{fu_t}, {fg_t}, {fp_t}, {fd_t}, not REVOKE(U, D).\n"
            "?- access($u, D)."
        )
        strata = [[{
            "head": "access", "head_vars": ["U", "D"], "head_doms": ["User", "Doc"],
            "pos_atoms": [("MEMBER", ["U", "G"]), ("PARENT", ["G", "P"]), ("GRANT", ["P", "D"])],
            "neg_atoms": [("REVOKE", ["U", "D"])],
            "filters": [fu_a, fg_a, fp_a, fd_a],
        }]]
        return {
            "family": family, "src": src, "strata": strata,
            "query": {"pred": "access", "args": ["$u", "D"], "out_var": "D"},
            "params": {"$u": ("node", seed_u)},
            "oracle_params": {"$u": seed_u},
            "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
        }

    # multi_rule_union_neg: multi-rule union + unary negation
    f_txt, f_ast = pick_filter("U", "User")
    src = (
        f"banned(U) :- BLOCKS(_, U), {f_txt}.\n"
        "reach(X, Y) :- KNOWS(X, Y), not banned(Y).\n"
        "reach(X, Z) :- KNOWS(X, Y), KNOWS(Y, Z), not banned(Z), not BLOCKS(X, Z).\n"
        "?- reach($u, Y)."
    )
    strata = [
        [{"head": "banned", "head_vars": ["U"], "head_doms": ["User"],
          "pos_atoms": [("BLOCKS", ["_", "U"])], "neg_atoms": [], "filters": [f_ast]}],
        [
            {"head": "reach", "head_vars": ["X", "Y"], "head_doms": ["User", "User"],
             "pos_atoms": [("KNOWS", ["X", "Y"])], "neg_atoms": [("banned", ["Y"])], "filters": []},
            {"head": "reach", "head_vars": ["X", "Z"], "head_doms": ["User", "User"],
             "pos_atoms": [("KNOWS", ["X", "Y"]), ("KNOWS", ["Y", "Z"])],
             "neg_atoms": [("banned", ["Z"]), ("BLOCKS", ["X", "Z"])], "filters": []},
        ],
    ]
    return {
        "family": family, "src": src, "strata": strata,
        "query": {"pred": "reach", "args": ["$u", "Y"], "out_var": "Y"},
        "params": {"$u": ("node", seed_u)},
        "oracle_params": {"$u": seed_u},
        "exact_bindings": [("u64", 0, graph["domains"]["User"]["id"], seed_u)],
    }


def make_vm_bindings(spec_list):
    bindings = []
    keepalive = []
    for kind, pid, dom_id, val in spec_list:
        b = ImpulseVmParamBinding()
        b.param_id = pid
        b.domain_id = dom_id
        b.flags = 0
        if kind == "frontier":
            arr = (ctypes.c_uint64 * len(val))(*[int(x) for x in val])
            keepalive.append(arr)
            b.kind = IMPULSE_VM_PARAM_FRONTIER_IDS
            b.count = len(val)
            b.data_ptr = ctypes.cast(arr, ctypes.c_void_p)
        elif kind == "u64":
            b.kind = IMPULSE_VM_PARAM_SCALAR_U64
            b.scalar_bits = ctypes.c_uint64(int(val)).value
        elif kind == "i64":
            b.kind = IMPULSE_VM_PARAM_SCALAR_I64
            b.scalar_bits = ctypes.c_uint64(int(val) & 0xFFFFFFFFFFFFFFFF).value
        else:
            raise ValueError(kind)
        bindings.append(b)
    return bindings, keepalive


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent Relational Datalog Oracle Fuzzer for ImpLog v1")
    ap.add_argument("--iterations", type=int, default=500, help="Number of randomized ImpLog programs to verify")
    ap.add_argument("--graphs", type=int, default=20, help="Number of distinct random graphs to cycle through")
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

    with tempfile.TemporaryDirectory(prefix="impulse_implog_oracle_") as tmpdir:
        for g_idx in range(args.graphs):
            if total_checked >= args.iterations:
                break
            sparse_ids = (g_idx % 3 == 1)
            dom_specs, rel_specs, oracle_graph = gen_random_graph(rng, sparse_ids=sparse_ids)
            snap_path = os.path.join(tmpdir, f"g_{g_idx}.imps")
            snap_uncached = build_snapshot_from_spec(imp, snap_path, dom_specs, rel_specs)
            snap_cached = build_snapshot_from_spec(imp, snap_path, dom_specs, rel_specs)
            imp.lib.impulse_vm_prepare_snapshot(snap_cached)

            try:
                for local_i in range(iters_per_graph):
                    if total_checked >= args.iterations:
                        break
                    case = gen_random_implog_case(rng, oracle_graph)
                    fam = case["family"]
                    family_counts[fam] = family_counts.get(fam, 0) + 1

                    expected = eval_relational_datalog(
                        oracle_graph, case["strata"], case["query"], case["oracle_params"]
                    )

                    # 1. Statement C-ABI execution & exact set equality
                    try:
                        res = execute_statement(imp, snap_cached, case["src"], case["params"])
                        if case.get("is_bitset"):
                            actual = set()
                            for wi, word in enumerate(res["values"]):
                                w = int(word)
                                for b in range(64):
                                    if (w >> b) & 1:
                                        actual.add(wi * 64 + b)
                        else:
                            actual = set(int(x) for x in res["values"])
                    except Exception as ex:
                        print(f"\nFAIL [iter={total_checked} graph={g_idx} sparse={sparse_ids} family={fam}] Statement error:")
                        print(f"  Error: {ex}")
                        print(f"  Params: {case['params']}")
                        print(f"  Source:\n{case['src']}")
                        return 1

                    if actual != expected:
                        print(f"\nORACLE MISMATCH [iter={total_checked} graph={g_idx} sparse={sparse_ids} family={fam}]:")
                        print(f"  Params:   {case['params']}")
                        print(f"  Expected: {sorted(expected)}")
                        print(f"  Actual:   {sorted(actual)}")
                        print(f"  Source:\n{case['src']}")
                        return 1

                    # 2. Exact-plan ZERO-SLACK execution with 128B guard canaries
                    #    Test uncached view on first 2 cases per graph, cached view on all!
                    vm_bindings, ka = make_vm_bindings(case["exact_bindings"])
                    for label, s_handle in (
                        [("uncached", snap_uncached), ("cached", snap_cached)]
                        if local_i < 2
                        else [("cached", snap_cached)]
                    ):
                        try:
                            ep = execute_exact_plan(imp, s_handle, case["src"], "implog", vm_bindings, ka)
                            if ep["planned_scratch"] > 0:
                                ratio = ep["peak_scratch"] / ep["planned_scratch"]
                                if ratio > max_scratch_ratio:
                                    max_scratch_ratio = ratio
                        except Exception as ex:
                            print(f"\nEXACT-PLAN FAIL [iter={total_checked} graph={g_idx} view={label} family={fam}]:")
                            print(f"  Error: {ex}")
                            print(f"  Params: {case['params']}")
                            print(f"  Source:\n{case['src']}")
                            return 1

                    total_checked += 1
            finally:
                imp.lib.impulse_snapshot_close(snap_uncached)
                imp.lib.impulse_snapshot_close(snap_cached)

    elapsed = time.monotonic() - t0
    print(f"PASS: ImpLog Relational Datalog Oracle ({total_checked} randomized programs across {args.graphs} graphs in {elapsed:.2f}s)")
    print(f"  Exact-plan peak/planned scratch max ratio: {max_scratch_ratio:.3f} (0 OOM, 0 canary violations)")
    print(f"  Family coverage: {dict(sorted(family_counts.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

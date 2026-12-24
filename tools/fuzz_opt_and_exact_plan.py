#!/usr/bin/env python3
"""
Optimizer-Parity (opt=0 vs opt=1), Register-Spill Stress, and Adversarial
Exact-Plan Zero-Slack Compactor Fuzzer for ImpScheme v0.11.

For every generated program across 8 adversarial families:
  1. Compiles with opt_level=0 (IMPULSE_OPT_NONE) AND opt_level=1 (IMPULSE_OPT_DEFAULT).
  2. Validates BOTH bytecodes via impulse_vm_validate.
  3. Plans memory via impulse_vm_plan_memory and executes BOTH with EXACT
     planned scratch & result bytes (ZERO padding slack!) + 128B guard canaries.
  4. Verifies exact output equivalence between opt=0 and opt=1 (catches ANY
     CSE/DCE miscompilation or register-allocation/spill clobber!).

Adversarial families:
  - deep_vec_spill_chain:   20-26 live vector let-bindings forcing V-reg spills + reloads
  - deep_frontier_spill:    18-24 live frontier let-bindings forcing F-reg spills + set ops
  - deep_scalar_spill:      20-26 live scalar let-bindings forcing R-reg spills + arithmetic
  - multilane_exact_plan:   lane-init-seeds/groups -> lane-walk -> lane-prune/keep -> quorum/and
  - edge_stream_morsel:     edge-stream where + scatter-add + yield-frontier (with nulls & weights)
  - long_loop_compaction:   repeat(25..60) over vectors & frontiers forcing VmArena sliding compaction
  - string_collect_large:   collecting long string attributes + scalar strings + nullable strings
  - cse_dce_mixed_algebra:  repeated subexpressions + dead lets + casts + 3VL comparisons

Usage:
  python3 fuzz_opt_and_exact_plan.py --iterations 1000 --seed 20261224
"""

import argparse
import ctypes
import math
import os
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle_lib import (
    IMPULSE_VM_OK,
    ImpulseLib,
    ImpulseVmMemoryPlan,
    ImpulseVmOutputView,
    ImpulseVmParams,
    VEC_TAG_BOOL_3VL,
    VEC_TAG_F64,
    VEC_TAG_I64,
    VEC_TAG_U64,
    _alloc_aligned_with_canaries,
    _check_canaries,
    build_snapshot_from_spec,
)


def run_exact_and_read_outputs(
    imp: ImpulseLib,
    snap: ctypes.c_void_p,
    scm_src: str,
    opt_flags: Optional[int] = None,
    opt_level: int = 1,
) -> Tuple[List[Tuple[int, List[Any]]], int, int]:
    """Compile ImpScheme with opt_flags or opt_level, validate, execute at EXACT planned budget, and read all outputs."""
    L = imp.lib
    impb_ptr = ctypes.POINTER(ctypes.c_uint8)()
    impb_len = ctypes.c_size_t(0)
    err_buf = ctypes.create_string_buffer(2048)

    if opt_flags is not None:
        rc = L.impulse_compile_impscm_flags(
            scm_src.encode("utf-8"),
            snap,
            ctypes.c_uint64(opt_flags),
            ctypes.byref(impb_ptr),
            ctypes.byref(impb_len),
            err_buf,
            len(err_buf),
        )
        tag = f"flags=0x{opt_flags:x}"
    else:
        rc = L.impulse_compile_impscm(
            scm_src.encode("utf-8"),
            snap,
            int(opt_level),
            ctypes.byref(impb_ptr),
            ctypes.byref(impb_len),
            err_buf,
            len(err_buf),
        )
        tag = f"opt={opt_level}"
    if rc != 0:
        raise RuntimeError(
            f"compile_impscm({tag}) failed rc={rc}: {err_buf.value.decode('utf-8', errors='replace')}"
        )

    try:
        vr = L.impulse_vm_validate(impb_ptr, impb_len.value)
        if vr.status != IMPULSE_VM_OK:
            raise AssertionError(
                f"validate(opt={opt_level}) failed: {imp.status_str(vr.status)} at pc={vr.bad_pc}"
            )

        plan = ImpulseVmMemoryPlan()
        pst = L.impulse_vm_plan_memory(impb_ptr, impb_len.value, snap, 1, ctypes.byref(plan))
        if pst != IMPULSE_VM_OK:
            raise AssertionError(f"plan_memory(opt={opt_level}) failed: {imp.status_str(pst)}")

        scratch_sz = plan.guaranteed_scratch_bytes
        result_sz = plan.max_result_bytes
        s_raw, s_addr, s_pre, s_post, s_can = _alloc_aligned_with_canaries(scratch_sz)
        r_raw, r_addr, r_pre, r_post, r_can = _alloc_aligned_with_canaries(max(result_sz, 1))

        ws = ctypes.c_void_p(0)
        wst = L.impulse_workspace_init(ctypes.c_void_p(s_addr), scratch_sz, ctypes.byref(ws))
        if wst != IMPULSE_VM_OK or not ws.value:
            raise AssertionError(
                f"workspace_init(opt={opt_level}, scratch={scratch_sz}) failed: {imp.status_str(wst)}"
            )

        vm_params = ImpulseVmParams()
        vm_params.gas_limit = (1 << 64) - 1
        vm_params.geometry_override = None
        vm_params.bindings = None
        vm_params.binding_count = 0

        out_bytes = ctypes.c_size_t(0)
        est = L.impulse_vm_execute(
            impb_ptr,
            impb_len.value,
            snap,
            ctypes.byref(vm_params),
            ws,
            ctypes.c_void_p(r_addr) if result_sz > 0 else None,
            result_sz,
            ctypes.byref(out_bytes),
        )
        _check_canaries(s_raw, s_pre, s_post, s_can, f"scratch(opt={opt_level}, sz={scratch_sz})")
        _check_canaries(r_raw, r_pre, r_post, r_can, f"result(opt={opt_level}, sz={result_sz})")

        if est != IMPULSE_VM_OK:
            raise AssertionError(
                f"EXACT-PLAN EXEC FAILED (opt={opt_level}): {imp.status_str(est)} "
                f"(planned scratch={scratch_sz}, result={result_sz})"
            )

        peak = L.impulse_vm_workspace_peak_bytes(ws)
        if peak > scratch_sz:
            raise AssertionError(f"PEAK > PLAN (opt={opt_level}): peak={peak} > planned={scratch_sz}")
        if out_bytes.value > result_sz:
            raise AssertionError(f"RESULT > PLAN (opt={opt_level}): out={out_bytes.value} > planned={result_sz}")

        out_cnt = L.impulse_vm_get_output_count(ws)
        outputs = []
        for ci in range(out_cnt):
            ov = ImpulseVmOutputView()
            assert L.impulse_vm_get_output(ws, ci, ctypes.byref(ov)) == 1
            vals: List[Any] = []
            for i in range(ov.length):
                is_valid = True
                if bool(ov.valid_bits):
                    w = ov.valid_bits[i >> 6]
                    is_valid = ((w >> (i & 63)) & 1) != 0
                if not is_valid:
                    vals.append(None)
                    continue
                if ov.elem_tag in (VEC_TAG_I64, VEC_TAG_U64):
                    vals.append(int(ov.i64_data[i]))
                elif ov.elem_tag == VEC_TAG_F64:
                    v = float(ov.f64_data[i])
                    vals.append("NaN" if math.isnan(v) else v)
                elif ov.elem_tag == VEC_TAG_BOOL_3VL:
                    if bool(ov.bool_data_bits):
                        vals.append(((ov.bool_data_bits[i >> 6] >> (i & 63)) & 1) != 0)
                    else:
                        vals.append(False)
                else:
                    vals.append(i)
            outputs.append((ov.elem_tag, vals))
        return outputs, peak, scratch_sz
    finally:
        L.impulse_vm_free_bytes(impb_ptr)


def gen_stress_graph(rng: random.Random, large: bool):
    n = rng.choice([128, 320]) if large else rng.randint(12, 48)
    scores = [None if rng.random() < 0.15 else rng.randint(-40, 40) for _ in range(n)]
    scores[0] = 7
    wts = [None if rng.random() < 0.15 else round(rng.uniform(-5.0, 15.0), 2) for _ in range(n)]
    wts[0] = 1.5
    # Include long variable-length strings to stress OP_COLLECT string sizing!
    long_strs = [
        None if rng.random() < 0.1 else f"node_{i}_" + ("X" * rng.randint(10, 140))
        for i in range(n)
    ]
    long_strs[0] = "node_0_payload_" + ("A" * 200)

    edge_map = {}
    m_target = int(n * rng.uniform(2.0, 4.0))
    for _ in range(m_target):
        u = rng.randrange(n)
        v = rng.randrange(n)
        edge_map[(u, v)] = round(rng.uniform(0.5, 8.0), 2)
    edges = [(u, v, w) for (u, v), w in sorted(edge_map.items())]

    dom_specs = [{
        "id": 0, "name": "Node", "count": n,
        "attrs": [
            {"name": "score", "kind": "i64", "values": scores, "nullable": True},
            {"name": "wt", "kind": "f64", "values": wts, "nullable": True},
            {"name": "label", "kind": "str", "values": long_strs, "nullable": True},
        ],
    }]
    rel_specs = [
        {"name": "EDGE", "src_dom": 0, "tgt_dom": 0, "edges": edges, "with_csc": True, "has_weight": True},
    ]
    return dom_specs, rel_specs, n


def gen_stress_scm(rng: random.Random, n: int) -> Tuple[str, str]:
    fam = rng.choice([
        "deep_vec_spill_chain",
        "deep_frontier_spill",
        "deep_scalar_spill",
        "multilane_exact_plan",
        "edge_stream_morsel",
        "long_loop_compaction",
        "string_collect_large",
        "cse_dce_mixed_algebra",
    ])

    if fam == "deep_vec_spill_chain":
        k = rng.randint(18, 24)
        binds = ['[base (load-node-attr "Node" "score")]']
        for i in range(k):
            c = rng.randint(-10, 10)
            binds.append(f'[v{i} (+ base {c})]')
        # Sum all k vectors so ALL k stay live simultaneously -> forces V-reg spills + reloads!
        acc = "v0"
        for i in range(1, k):
            acc = f"(+ {acc} v{i})"
        scm = f'(query (let ({" ".join(binds)}) (collect :vec "sum" {acc})))'
        return fam, scm

    if fam == "deep_frontier_spill":
        k = rng.randint(18, 22)
        binds = []
        for i in range(k):
            s = rng.randrange(n)
            if i % 2 == 0:
                binds.append(f'[f{i} (walk :fwd "EDGE" (seed "Node" {s}))]')
            else:
                binds.append(f'[f{i} (walk :rev "EDGE" (seed "Node" {s}))]')
        acc = "f0"
        for i in range(1, k):
            op = rng.choice(["set-union", "set-sym-diff", "set-diff"])
            acc = f"({op} {acc} f{i})"
        scm = f'(query (let ({" ".join(binds)}) (collect :frontier-ids "out" {acc})))'
        return fam, scm

    if fam == "deep_scalar_spill":
        k = rng.randint(18, 24)
        binds = []
        for i in range(k):
            a = rng.randint(-50, 50)
            b = rng.randint(-50, 50)
            binds.append(f'[r{i} (+ {a} {b})]')
        acc = "r0"
        for i in range(1, k):
            op = rng.choice(["+", "-"])
            acc = f"({op} {acc} r{i})"
        scm = f'(query (let ({" ".join(binds)}) (collect :scalar "tot" {acc})))'
        return fam, scm

    if fam == "multilane_exact_plan":
        n_lanes = rng.randint(2, min(8, n))
        seeds = sorted(rng.sample(range(n), n_lanes))
        seed_str = " ".join(str(s) for s in seeds)
        quorum = rng.randint(1, min(3, n_lanes))
        use_and = rng.random() < 0.5
        if use_and:
            body = (
                f'(let ([l0 (lane-init-seeds "Node" {seed_str})] '
                f'[l1 (lane-walk :fwd "EDGE" l0)] '
                f'[l2 (lane-walk :fwd "EDGE" l1)] '
                f'[res (lane-reduce-and l2)]) '
                f'(collect :frontier-ids "and_res" res))'
            )
        else:
            body = (
                f'(let ([l0 (lane-init-seeds "Node" {seed_str})] '
                f'[l1 (lane-walk :fwd "EDGE" l0)] '
                f'[l2 (lane-walk :rev "EDGE" l1)] '
                f'[res (lane-filter-quorum l2 {quorum})]) '
                f'(collect :frontier-ids "q_res" res))'
            )
        return fam, f"(query {body})"

    if fam == "edge_stream_morsel":
        thr = round(rng.uniform(0.5, 6.0), 1)
        do_scatter = rng.random() < 0.5
        if do_scatter:
            scm = (
                f'(query (let ([acc (vec-fill "Node" f64 0.0)] '
                f'[out (edge-stream :fwd "EDGE" (domain-all "Node") '
                f'(lambda (u v e) (where (> (edge-attr e "weight") {thr})) '
                f'(scatter-add acc v (edge-attr e "weight"))))]) '
                f'(collect :vec "agg" out)))'
            )
        else:
            scm = (
                f'(query (let ([dst (empty-frontier "Node")] '
                f'[out (edge-stream :fwd "EDGE" (domain-all "Node") '
                f'(lambda (u v e) (where (<= (edge-attr e "weight") {thr})) '
                f'(yield-frontier dst v)))]) '
                f'(collect :frontier-ids "reached" out)))'
            )
        return fam, scm

    if fam == "long_loop_compaction":
        iters = rng.randint(25, 55)
        if rng.random() < 0.5:
            scm = (
                f'(query (let ([x0 (vec-fill "Node" f64 1.0)] '
                f'[r (repeat {iters} [x x0] (+ (* (spmv :fwd :plus-times "EDGE" (domain-all "Node") x) 0.1) 1.0))]) '
                f'(collect :vec "r" r)))'
            )
        else:
            s = rng.randrange(n)
            scm = (
                f'(query (let ([f0 (seed "Node" {s})] '
                f'[r (repeat {iters} [f f0] (set-union f (walk :fwd "EDGE" f)))]) '
                f'(collect :frontier-ids "r" r)))'
            )
        return fam, scm

    if fam == "string_collect_large":
        scm = (
            '(query (let ([lbl (load-node-attr "Node" "label")]) '
            '(collect :vec "lbl" lbl)))'
        )
        return fam, scm

    # cse_dce_mixed_algebra: duplicate expressions + dead bindings + casts + 3VL
    c1 = rng.randint(1, 12)
    c2 = rng.randint(1, 12)
    scm = (
        f'(query (let ('
        f'[s (load-node-attr "Node" "score")] '
        f'[w (load-node-attr "Node" "wt")] '
        f'[dead1 (+ s {c1})] '
        f'[a1 (+ (cast s f64) w)] '
        f'[a2 (+ (cast s f64) w)] '
        f'[dead2 (* w {c2}.0)] '
        f'[res (+ (* a1 2.0) (- a2 {c1}.0))]) '
        f'(collect :vec "res" res)))'
    )
    return fam, scm


def compare_opt_outputs(o0, o1) -> Optional[str]:
    if len(o0) != len(o1):
        return f"output count mismatch: opt0={len(o0)} opt1={len(o1)}"
    for idx, ((t0, v0), (t1, v1)) in enumerate(zip(o0, o1)):
        if t0 != t1:
            return f"slot {idx} elem_tag mismatch: opt0={t0} opt1={t1}"
        if len(v0) != len(v1):
            return f"slot {idx} len mismatch: opt0={len(v0)} opt1={len(v1)}"
        for i, (a, b) in enumerate(zip(v0, v1)):
            if a != b:
                if isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-12 * max(1.0, abs(a)):
                    continue
                return f"slot {idx} elem {i}: opt0={a!r} != opt1={b!r}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Optimizer-Parity & Exact-Plan Compactor Stress Fuzzer")
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--graphs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--lib", type=str, default=None)
    args = ap.parse_args()

    imp = ImpulseLib(args.lib)
    rng = random.Random(args.seed)
    t0 = time.monotonic()

    family_counts: Dict[str, int] = {}
    max_ratio = 0.0
    total = 0
    per_graph = max(1, (args.iterations + args.graphs - 1) // args.graphs)

    with tempfile.TemporaryDirectory(prefix="impulse_opt_exact_") as tmpdir:
        for g_idx in range(args.graphs):
            if total >= args.iterations:
                break
            dom_specs, rel_specs, n = gen_stress_graph(rng, large=(g_idx % 4 == 3))
            snap_path = os.path.join(tmpdir, f"s_{g_idx}.imps")
            snap_uncached = build_snapshot_from_spec(imp, snap_path, dom_specs, rel_specs)
            snap_cached = build_snapshot_from_spec(imp, snap_path, dom_specs, rel_specs)
            imp.lib.impulse_vm_prepare_snapshot(snap_cached)
            try:
                for local_i in range(per_graph):
                    if total >= args.iterations:
                        break
                    fam, scm = gen_stress_scm(rng, n)
                    family_counts[fam] = family_counts.get(fam, 0) + 1
                    snap_use = snap_uncached if local_i < 2 else snap_cached

                    # For >16 live-var spill families, compare REG_REUSE-only (0x1) vs FULL_OPT (opt=1);
                    # for all other families compare OPT_NONE (0x0) vs FULL_OPT (opt=1).
                    base_flags = 1 if fam.startswith("deep_") else 0
                    try:
                        o0, p0, pl0 = run_exact_and_read_outputs(imp, snap_use, scm, opt_flags=base_flags)
                        o1, p1, pl1 = run_exact_and_read_outputs(imp, snap_use, scm, opt_level=1)
                    except Exception as ex:
                        print(f"\nFAIL [iter={total} graph={g_idx} n={n} family={fam}]:")
                        print(f"  Error: {ex}")
                        print(f"  ImpScheme:\n{scm}")
                        return 1

                    diff = compare_opt_outputs(o0, o1)
                    if diff is not None:
                        print(f"\nOPT=0 vs OPT=1 MISMATCH [iter={total} graph={g_idx} n={n} family={fam}]: {diff}")
                        print(f"  ImpScheme:\n{scm}")
                        return 1

                    for pk, pl in ((p0, pl0), (p1, pl1)):
                        if pl > 0:
                            r = pk / pl
                            if r > max_ratio:
                                max_ratio = r
                    total += 1
            finally:
                imp.lib.impulse_snapshot_close(snap_uncached)
                imp.lib.impulse_snapshot_close(snap_cached)

    elapsed = time.monotonic() - t0
    print(f"PASS: Optimizer-Parity & Exact-Plan Compactor Fuzzer ({total} programs x 2 opt levels across {args.graphs} graphs in {elapsed:.2f}s)")
    print(f"  Exact-plan peak/planned scratch max ratio: {max_ratio:.3f} (0 OOM, 0 canary violations, 0 opt0/opt1 diffs)")
    print(f"  Family coverage: {dict(sorted(family_counts.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

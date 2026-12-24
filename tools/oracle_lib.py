#!/usr/bin/env python3
"""
Shared ctypes C-ABI bridge and exact-plan zero-slack canary harness for
Impulse Graph Engine automated oracle fuzzers (ImpLog, ImpK, ImpScheme).

Features:
  1. Loads libimpulse_graph.dylib / .so cleanly (configurable via IMPULSE_LIB_PATH).
  2. Builds real binary .imps v0.11 snapshots via impulse_writer_* C-ABI with:
       - Multiple domains (including optional sparse domain IDs, e.g. 0, 2, 5)
       - CSR + CSC + csc_edge_ids relations (self-loops, multi-domain, cycles)
       - Nullable & non-nullable node attributes (I64, U64, F64, F32, BOOL, STR, DECIMAL64)
       - Edge attributes (F64 weights)
  3. Executes queries via Statement C-ABI (impulse_stmt_prepare / bind / execute).
  4. Executes compiled bytecode with ZERO PADDING SLACK at exact planned sizes:
       - scratch_buf = plan.guaranteed_scratch_bytes (128B-aligned, 128B guard canaries)
       - result_buf  = plan.max_result_bytes         (128B-aligned, 128B guard canaries)
       - Verifies canary integrity, IMPULSE_VM_OK, and peak_bytes <= plan.guaranteed_scratch_bytes
       - Tests BOTH uncached snapshot view (fresh open) AND cached view (impulse_vm_prepare_snapshot).
"""

import ctypes
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# C-ABI constants
IMPULSE_OK = 0
IMPULSE_VM_OK = 0
IMPULSE_GLOBAL_FEAT_4KB_PAGE_ALIGNED = 1 << 0

# Snapshot attribute type codes (from impulse_graph / test_impk_graph_kernels)
ATTR_I64 = 0x04
ATTR_F32 = 0x06
ATTR_F64 = 0x07
ATTR_STR = 0x0B
ATTR_BOOL = 0x0F
ATTR_U64 = 0x14
ATTR_DECIMAL64 = 0x15
ATTR_NULLABLE_BIT = 0x80

# VM param kinds
IMPULSE_VM_PARAM_SCALAR_NULL = 0
IMPULSE_VM_PARAM_SCALAR_I64 = 1
IMPULSE_VM_PARAM_SCALAR_U64 = 2
IMPULSE_VM_PARAM_SCALAR_F64 = 3
IMPULSE_VM_PARAM_SCALAR_BOOL = 4
IMPULSE_VM_PARAM_SCALAR_STR = 5
IMPULSE_VM_PARAM_FRONTIER_IDS = 6
IMPULSE_VM_PARAM_VEC_I64 = 7
IMPULSE_VM_PARAM_VEC_U64 = 8
IMPULSE_VM_PARAM_VEC_F64 = 9
IMPULSE_VM_PARAM_VEC_F32 = 10
IMPULSE_VM_PARAM_FRONTIER_BITSET = 11

# Output vector element tags
VEC_TAG_I64 = 0
VEC_TAG_U64 = 1
VEC_TAG_F64 = 4
VEC_TAG_BOOL_3VL = 6
VEC_TAG_STR = 7

# Statement column type codes (impulse_statement_c_api.cpp)
COL_TYPE_I64 = 4
COL_TYPE_U64 = 8
COL_TYPE_F64 = 10
COL_TYPE_STR = 11
COL_TYPE_BOOL = 15
COL_TYPE_DECIMAL64 = 21


class ImpulseVmMemoryPlan(ctypes.Structure):
    _fields_ = [
        ("min_scratch_bytes", ctypes.c_size_t),
        ("guaranteed_scratch_bytes", ctypes.c_size_t),
        ("max_result_bytes", ctypes.c_size_t),
    ]


class ImpulseVmValidation(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("bad_pc", ctypes.c_uint32),
    ]


class ImpulseVmParamBinding(ctypes.Structure):
    _fields_ = [
        ("param_id", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("domain_id", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("count", ctypes.c_uint32),
        ("scalar_bits", ctypes.c_uint64),
        ("data_ptr", ctypes.c_void_p),
        ("valid_bits", ctypes.POINTER(ctypes.c_uint64)),
    ]


class ImpulseVmParams(ctypes.Structure):
    _fields_ = [
        ("gas_limit", ctypes.c_uint64),
        ("geometry_override", ctypes.c_void_p),
        ("bindings", ctypes.POINTER(ImpulseVmParamBinding)),
        ("binding_count", ctypes.c_uint32),
    ]


class ImpulseVmOutputView(ctypes.Structure):
    _fields_ = [
        ("slot", ctypes.c_uint16),
        ("elem_tag", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("length", ctypes.c_uint32),
        ("i64_data", ctypes.POINTER(ctypes.c_int64)),
        ("f64_data", ctypes.POINTER(ctypes.c_double)),
        ("valid_bits", ctypes.POINTER(ctypes.c_uint64)),
        ("bool_data_bits", ctypes.POINTER(ctypes.c_uint64)),
    ]


def find_lib_path() -> str:
    env_p = os.environ.get("IMPULSE_LIB_PATH")
    if env_p and os.path.exists(env_p):
        return env_p
    candidates = [
        "/Users/jesse/impulse/impulse-graph-core/impulse-cpp/build/libimpulse_graph.dylib",
        "/Users/jesse/impulse/impulse-graph-core/impulse-cpp/build/libimpulse_graph.so",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        "Could not locate libimpulse_graph.dylib/.so. Set IMPULSE_LIB_PATH."
    )


class ImpulseLib:
    def __init__(self, lib_path: Optional[str] = None):
        self.lib_path = lib_path or find_lib_path()
        self.lib = ctypes.CDLL(self.lib_path)
        self._bind()

    def _bind(self) -> None:
        L = self.lib
        c_vp = ctypes.c_void_p
        c_cp = ctypes.c_char_p
        c_sz = ctypes.c_size_t
        c_u64 = ctypes.c_uint64
        c_i64 = ctypes.c_int64
        c_u32 = ctypes.c_uint32
        c_u16 = ctypes.c_uint16
        c_u8 = ctypes.c_uint8
        c_i32 = ctypes.c_int32

        L.impulse_get_last_error.argtypes = []
        L.impulse_get_last_error.restype = c_cp

        # Writer API
        L.impulse_writer_create.argtypes = [c_cp, c_u64]
        L.impulse_writer_create.restype = c_vp
        L.impulse_writer_destroy.argtypes = [c_vp]
        L.impulse_writer_destroy.restype = None
        L.impulse_writer_finalize.argtypes = [c_vp]
        L.impulse_writer_finalize.restype = c_i32
        L.impulse_writer_add_domain.argtypes = [c_vp, c_u16, c_u8, c_cp]
        L.impulse_writer_add_domain.restype = c_i32
        L.impulse_writer_set_domain_node_count.argtypes = [c_vp, c_u16, c_u64]
        L.impulse_writer_set_domain_node_count.restype = c_i32
        L.impulse_writer_add_domain_attribute.argtypes = [
            c_vp, c_u16, c_cp, c_u8, c_u32, c_vp, c_u64, c_vp, c_u64
        ]
        L.impulse_writer_add_domain_attribute.restype = c_i32
        L.impulse_writer_add_domain_attribute_decimal64.argtypes = [
            c_vp, c_u16, c_cp, c_u8, c_u32, c_u16, c_u8, c_vp, c_u64
        ]
        L.impulse_writer_add_domain_attribute_decimal64.restype = c_i32
        L.impulse_writer_add_relation_ex.argtypes = [
            c_vp, c_u16, c_u16, c_u8, c_u8, c_u8, c_u64, c_u64, c_u64,
            c_vp, c_u64, c_vp, c_u64,
            c_vp, c_u64, c_vp, c_u64,
            c_vp, c_u64, c_vp, c_u64, c_vp, c_u64, c_u8,
        ]
        L.impulse_writer_add_relation_ex.restype = c_i32
        L.impulse_writer_set_relation_csc_edge_ids.argtypes = [c_vp, c_u16, c_vp, c_u64]
        L.impulse_writer_set_relation_csc_edge_ids.restype = c_i32
        L.impulse_writer_set_relation_name.argtypes = [c_vp, c_u16, c_cp]
        L.impulse_writer_set_relation_name.restype = c_i32
        L.impulse_writer_add_attribute.argtypes = [
            c_vp, c_u16, c_cp, c_u8, c_u32, c_vp, c_u64, c_vp, c_u64
        ]
        L.impulse_writer_add_attribute.restype = c_i32

        # Snapshot open/close
        L.impulse_snapshot_open.argtypes = [c_cp, ctypes.POINTER(c_i32)]
        L.impulse_snapshot_open.restype = c_vp
        L.impulse_snapshot_close.argtypes = [c_vp]
        L.impulse_snapshot_close.restype = None

        # Compiler C-ABI
        for fn in (L.impulse_compile_impscm, L.impulse_compile_impk, L.impulse_compile_implog):
            fn.argtypes = [
                c_cp, c_vp, ctypes.c_int,
                ctypes.POINTER(ctypes.POINTER(c_u8)), ctypes.POINTER(c_sz),
                c_cp, c_sz,
            ]
            fn.restype = ctypes.c_int
        L.impulse_compile_impscm_flags.argtypes = [
            c_cp, c_vp, c_u64,
            ctypes.POINTER(ctypes.POINTER(c_u8)), ctypes.POINTER(c_sz),
            c_cp, c_sz,
        ]
        L.impulse_compile_impscm_flags.restype = ctypes.c_int
        L.impulse_vm_free_bytes.argtypes = [ctypes.POINTER(c_u8)]
        L.impulse_vm_free_bytes.restype = None

        # VM API
        L.impulse_vm_status_string.argtypes = [c_u32]
        L.impulse_vm_status_string.restype = c_cp
        L.impulse_workspace_init.argtypes = [c_vp, c_sz, ctypes.POINTER(c_vp)]
        L.impulse_workspace_init.restype = c_u32
        L.impulse_vm_validate.argtypes = [c_vp, c_sz]
        L.impulse_vm_validate.restype = ImpulseVmValidation
        L.impulse_vm_plan_memory.argtypes = [
            c_vp, c_sz, c_vp, c_u16, ctypes.POINTER(ImpulseVmMemoryPlan)
        ]
        L.impulse_vm_plan_memory.restype = c_u32
        L.impulse_vm_prepare_snapshot.argtypes = [c_vp]
        L.impulse_vm_prepare_snapshot.restype = c_u32
        L.impulse_vm_execute.argtypes = [
            c_vp, c_sz, c_vp, ctypes.POINTER(ImpulseVmParams),
            c_vp, c_vp, c_sz, ctypes.POINTER(c_sz),
        ]
        L.impulse_vm_execute.restype = c_u32
        L.impulse_vm_get_output_count.argtypes = [c_vp]
        L.impulse_vm_get_output_count.restype = c_u32
        L.impulse_vm_get_output.argtypes = [c_vp, c_u32, ctypes.POINTER(ImpulseVmOutputView)]
        L.impulse_vm_get_output.restype = ctypes.c_int
        L.impulse_vm_workspace_peak_bytes.argtypes = [c_vp]
        L.impulse_vm_workspace_peak_bytes.restype = c_sz

        # Statement C-ABI
        L.impulse_stmt_prepare.argtypes = [c_vp, c_cp, ctypes.POINTER(c_vp)]
        L.impulse_stmt_prepare.restype = c_i32
        L.impulse_stmt_buffer_size.argtypes = [c_vp]
        L.impulse_stmt_buffer_size.restype = c_sz
        L.impulse_stmt_finalize.argtypes = [c_vp]
        L.impulse_stmt_finalize.restype = None
        L.impulse_stmt_bind_node.argtypes = [c_vp, c_cp, c_u64]
        L.impulse_stmt_bind_node.restype = c_i32
        L.impulse_stmt_bind_nodes.argtypes = [c_vp, c_cp, ctypes.POINTER(c_u64), c_sz]
        L.impulse_stmt_bind_nodes.restype = c_i32
        L.impulse_stmt_bind_int.argtypes = [c_vp, c_cp, c_i64]
        L.impulse_stmt_bind_int.restype = c_i32
        L.impulse_stmt_bind_uint.argtypes = [c_vp, c_cp, c_u64]
        L.impulse_stmt_bind_uint.restype = c_i32
        L.impulse_stmt_bind_float.argtypes = [c_vp, c_cp, ctypes.c_double]
        L.impulse_stmt_bind_float.restype = c_i32
        L.impulse_stmt_bind_str.argtypes = [c_vp, c_cp, c_cp]
        L.impulse_stmt_bind_str.restype = c_i32
        L.impulse_stmt_execute.argtypes = [c_vp, c_vp, c_sz]
        L.impulse_stmt_execute.restype = c_i32
        L.impulse_stmt_row_count.argtypes = [c_vp]
        L.impulse_stmt_row_count.restype = c_sz
        L.impulse_stmt_column_count.argtypes = [c_vp]
        L.impulse_stmt_column_count.restype = c_u32
        L.impulse_stmt_column_name.argtypes = [c_vp, c_u32]
        L.impulse_stmt_column_name.restype = c_cp
        L.impulse_stmt_column_type.argtypes = [c_vp, c_u32]
        L.impulse_stmt_column_type.restype = c_u8
        L.impulse_stmt_column_data.argtypes = [c_vp, c_u32]
        L.impulse_stmt_column_data.restype = c_vp
        L.impulse_stmt_column_is_null.argtypes = [c_vp, c_u32, c_sz]
        L.impulse_stmt_column_is_null.restype = ctypes.c_bool

    def last_error(self) -> str:
        s = self.lib.impulse_get_last_error()
        return s.decode("utf-8", errors="replace") if s else ""

    def status_str(self, st: int) -> str:
        s = self.lib.impulse_vm_status_string(st)
        return s.decode("utf-8", errors="replace") if s else f"status={st}"


def _pad_validity_bytes(valid: Sequence[bool]) -> bytes:
    n = len(valid)
    raw_len = (n + 7) // 8
    padded_len = ((raw_len + 127) // 128) * 128 if raw_len > 0 else 128
    buf = bytearray(padded_len)
    for i, ok in enumerate(valid):
        if ok:
            buf[i >> 3] |= (1 << (i & 7))
    return bytes(buf)


def build_snapshot_from_spec(
    imp: ImpulseLib,
    path: str,
    domains: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
) -> ctypes.c_void_p:
    """
    Build a real v0.11 .imps file and return an opened snapshot handle.

    domains: list of {
        "id": int, "name": str, "count": int,
        "attrs": [
            {"name": str, "kind": "i64"|"u64"|"f64"|"bool"|"str"|"decimal",
             "values": list[Optional[val]], "nullable": bool,
             "precision": int (decimal), "scale": int (decimal)}
        ]
    }
    relations: list of {
        "name": str, "src_dom": int, "tgt_dom": int,
        "edges": list[tuple[int, int]] | list[tuple[int, int, float]],
        "with_csc": bool (default True),
        "weights": Optional[list[float]],
        "features": int (default 0)
    }
    """
    L = imp.lib
    w = L.impulse_writer_create(path.encode("utf-8"), IMPULSE_GLOBAL_FEAT_4KB_PAGE_ALIGNED)
    if not w:
        raise RuntimeError(f"impulse_writer_create failed: {imp.last_error()}")

    dom_id_to_count = {d["id"]: d["count"] for d in domains}
    keepalive = []
    try:
        for d_idx, dom in enumerate(domains):
            rc = L.impulse_writer_add_domain(w, dom["id"], 1, dom["name"].encode("utf-8"))
            if rc != IMPULSE_OK:
                raise RuntimeError(f"add_domain({dom['name']}) rc={rc}: {imp.last_error()}")
            rc = L.impulse_writer_set_domain_node_count(w, d_idx, dom["count"])
            if rc != IMPULSE_OK:
                raise RuntimeError(f"set_domain_node_count rc={rc}: {imp.last_error()}")

            n = dom["count"]
            for attr in dom.get("attrs", []):
                aname = attr["name"].encode("utf-8")
                kind = attr["kind"]
                vals = attr["values"]
                assert len(vals) == n
                nullable = bool(attr.get("nullable", any(v is None for v in vals)))
                valid_flags = [v is not None for v in vals]

                if kind == "i64":
                    payload = struct.pack(f"<{n}q", *[0 if v is None else int(v) for v in vals])
                    tc = ATTR_I64 | (ATTR_NULLABLE_BIT if nullable else 0)
                    raw = (_pad_validity_bytes(valid_flags) + payload) if nullable else payload
                    buf = ctypes.create_string_buffer(raw, len(raw))
                    keepalive.append(buf)
                    rc = L.impulse_writer_add_domain_attribute(w, d_idx, aname, tc, 1, buf, len(raw), None, 0)
                elif kind == "u64":
                    payload = struct.pack(f"<{n}Q", *[0 if v is None else int(v) for v in vals])
                    tc = ATTR_U64 | (ATTR_NULLABLE_BIT if nullable else 0)
                    raw = (_pad_validity_bytes(valid_flags) + payload) if nullable else payload
                    buf = ctypes.create_string_buffer(raw, len(raw))
                    keepalive.append(buf)
                    rc = L.impulse_writer_add_domain_attribute(w, d_idx, aname, tc, 1, buf, len(raw), None, 0)
                elif kind == "f64":
                    payload = struct.pack(f"<{n}d", *[0.0 if v is None else float(v) for v in vals])
                    tc = ATTR_F64 | (ATTR_NULLABLE_BIT if nullable else 0)
                    raw = (_pad_validity_bytes(valid_flags) + payload) if nullable else payload
                    buf = ctypes.create_string_buffer(raw, len(raw))
                    keepalive.append(buf)
                    rc = L.impulse_writer_add_domain_attribute(w, d_idx, aname, tc, 1, buf, len(raw), None, 0)
                elif kind == "bool":
                    nbytes = max(8, ((n + 63) // 64) * 8)
                    bdata = bytearray(nbytes)
                    for i, v in enumerate(vals):
                        if v:
                            bdata[i >> 3] |= (1 << (i & 7))
                    tc = ATTR_BOOL | (ATTR_NULLABLE_BIT if nullable else 0)
                    raw = (_pad_validity_bytes(valid_flags) + bytes(bdata)) if nullable else bytes(bdata)
                    buf = ctypes.create_string_buffer(raw, len(raw))
                    keepalive.append(buf)
                    rc = L.impulse_writer_add_domain_attribute(w, d_idx, aname, tc, 1, buf, len(raw), None, 0)
                elif kind == "str":
                    sbytes = bytearray()
                    offs = [0]
                    for v in vals:
                        if v is not None:
                            sbytes.extend(v.encode("utf-8"))
                        offs.append(len(sbytes))
                    off_raw = struct.pack(f"<{n + 1}I", *offs)
                    tc = ATTR_STR | (ATTR_NULLABLE_BIT if nullable else 0)
                    raw = (_pad_validity_bytes(valid_flags) + bytes(sbytes)) if nullable else bytes(sbytes)
                    if len(raw) == 0:
                        raw = b"\x00"
                    dbuf = ctypes.create_string_buffer(raw, len(raw))
                    obuf = ctypes.create_string_buffer(off_raw, len(off_raw))
                    keepalive.extend([dbuf, obuf])
                    rc = L.impulse_writer_add_domain_attribute(
                        w, d_idx, aname, tc, 1, dbuf, len(raw), obuf, len(off_raw)
                    )
                elif kind == "decimal":
                    prec = int(attr.get("precision", 12))
                    scale = int(attr.get("scale", 2))
                    payload = struct.pack(f"<{n}q", *[0 if v is None else int(v) for v in vals])
                    tc = ATTR_DECIMAL64 | (ATTR_NULLABLE_BIT if nullable else 0)
                    raw = (_pad_validity_bytes(valid_flags) + payload) if nullable else payload
                    buf = ctypes.create_string_buffer(raw, len(raw))
                    keepalive.append(buf)
                    rc = L.impulse_writer_add_domain_attribute_decimal64(
                        w, d_idx, aname, tc, 1, prec, scale, buf, len(raw)
                    )
                else:
                    raise ValueError(f"Unsupported attr kind: {kind}")

                if rc != IMPULSE_OK:
                    raise RuntimeError(f"add_domain_attribute({attr['name']}) rc={rc}: {imp.last_error()}")

        for r_idx, rel in enumerate(relations):
            src_dom = rel["src_dom"]
            tgt_dom = rel["tgt_dom"]
            n_src = dom_id_to_count[src_dom]
            n_tgt = dom_id_to_count[tgt_dom]
            edges = rel["edges"]
            weights = rel.get("weights")
            with_csc = rel.get("with_csc", True)
            features = int(rel.get("features", 0))

            # Build CSR sorted by (u, v) preserving edge weights
            indexed = []
            for e_i, edge in enumerate(edges):
                u, v = int(edge[0]), int(edge[1])
                wt = float(weights[e_i]) if weights is not None else (float(edge[2]) if len(edge) > 2 else 1.0)
                indexed.append((u, v, wt))
            indexed.sort(key=lambda t: (t[0], t[1]))

            csr_off = [0] * (n_src + 1)
            for u, _, _ in indexed:
                csr_off[u + 1] += 1
            for i in range(n_src):
                csr_off[i + 1] += csr_off[i]
            csr_tgt = [v for _, v, _ in indexed]
            sorted_weights = [wt for _, _, wt in indexed]
            m = len(indexed)

            csr_off_raw = struct.pack(f"<{n_src + 1}I", *csr_off)
            csr_tgt_raw = struct.pack(f"<{m}I", *csr_tgt) if m > 0 else b""
            b_csr_off = ctypes.create_string_buffer(csr_off_raw, len(csr_off_raw))
            b_csr_tgt = ctypes.create_string_buffer(csr_tgt_raw, len(csr_tgt_raw)) if m > 0 else None
            keepalive.extend([b_csr_off, b_csr_tgt])

            b_csc_off = None
            b_csc_src = None
            b_csc_eid = None
            csc_off_len = 0
            csc_src_len = 0
            csc_eid_len = 0
            if with_csc:
                csc_items = [(v, u, e_i) for e_i, (u, v, _) in enumerate(indexed)]
                csc_items.sort(key=lambda t: (t[0], t[1], t[2]))
                csc_off = [0] * (n_tgt + 1)
                for v, _, _ in csc_items:
                    csc_off[v + 1] += 1
                for i in range(n_tgt):
                    csc_off[i + 1] += csc_off[i]
                csc_src = [u for _, u, _ in csc_items]
                csc_eid = [eid for _, _, eid in csc_items]

                csc_off_raw = struct.pack(f"<{n_tgt + 1}I", *csc_off)
                csc_src_raw = struct.pack(f"<{m}I", *csc_src) if m > 0 else b""
                csc_eid_raw = struct.pack(f"<{m}I", *csc_eid) if m > 0 else b""
                b_csc_off = ctypes.create_string_buffer(csc_off_raw, len(csc_off_raw))
                b_csc_src = ctypes.create_string_buffer(csc_src_raw, len(csc_src_raw)) if m > 0 else None
                b_csc_eid = ctypes.create_string_buffer(csc_eid_raw, len(csc_eid_raw)) if m > 0 else None
                csc_off_len = len(csc_off_raw)
                csc_src_len = len(csc_src_raw)
                csc_eid_len = len(csc_eid_raw)
                keepalive.extend([b_csc_off, b_csc_src, b_csc_eid])

            rc = L.impulse_writer_add_relation_ex(
                w, src_dom, tgt_dom, 0, 4, 4, n_src, m, features,
                b_csr_off, len(csr_off_raw), b_csr_tgt, len(csr_tgt_raw),
                b_csc_off, csc_off_len, b_csc_src, csc_src_len,
                None, 0, None, 0, None, 0, 0,
            )
            if rc != IMPULSE_OK:
                raise RuntimeError(f"add_relation_ex({rel['name']}) rc={rc}: {imp.last_error()}")
            if with_csc and b_csc_eid is not None:
                rc = L.impulse_writer_set_relation_csc_edge_ids(w, r_idx, b_csc_eid, csc_eid_len)
                if rc != IMPULSE_OK:
                    raise RuntimeError(f"set_relation_csc_edge_ids rc={rc}: {imp.last_error()}")
            rc = L.impulse_writer_set_relation_name(w, r_idx, rel["name"].encode("utf-8"))
            if rc != IMPULSE_OK:
                raise RuntimeError(f"set_relation_name rc={rc}: {imp.last_error()}")

            if rel.get("has_weight") or weights is not None or (edges and len(edges[0]) > 2):
                w_raw = struct.pack(f"<{m}d", *sorted_weights) if m > 0 else b""
                b_w = ctypes.create_string_buffer(w_raw, len(w_raw)) if m > 0 else None
                keepalive.append(b_w)
                rc = L.impulse_writer_add_attribute(
                    w, r_idx, b"weight", ATTR_F64, 1, b_w, len(w_raw), None, 0
                )
                if rc != IMPULSE_OK:
                    raise RuntimeError(f"add_attribute(weight) rc={rc}: {imp.last_error()}")

        rc = L.impulse_writer_finalize(w)
        if rc != IMPULSE_OK:
            raise RuntimeError(f"impulse_writer_finalize rc={rc}: {imp.last_error()}")
    finally:
        L.impulse_writer_destroy(w)

    st = ctypes.c_int32(0)
    snap = L.impulse_snapshot_open(path.encode("utf-8"), ctypes.byref(st))
    if not snap or st.value != IMPULSE_OK:
        raise RuntimeError(f"impulse_snapshot_open failed st={st.value}: {imp.last_error()}")
    return snap


def _alloc_aligned_with_canaries(size: int, align: int = 128, guard: int = 128):
    """
    Allocate a buffer with `guard` canary bytes immediately before and after
    the `align`-aligned usable region of exact byte length `size`.
    Returns (raw_buf, usable_addr, pre_offset, post_offset, canary_pattern).
    """
    canary = bytes([(0xA5 ^ (i * 37)) & 0xFF for i in range(guard)])
    total = size + align + 2 * guard
    raw = (ctypes.c_ubyte * total)()
    base_addr = ctypes.addressof(raw)
    # First aligned address with >= guard bytes available before it
    min_usable = base_addr + guard
    rem = min_usable % align
    usable_addr = min_usable if rem == 0 else (min_usable + align - rem)
    pre_off = usable_addr - base_addr - guard
    post_off = usable_addr - base_addr + size
    ctypes.memmove(base_addr + pre_off, canary, guard)
    ctypes.memmove(base_addr + post_off, canary, guard)
    return raw, usable_addr, pre_off, post_off, canary


def _check_canaries(raw, pre_off: int, post_off: int, canary: bytes, label: str) -> None:
    guard = len(canary)
    pre = bytes(raw[pre_off : pre_off + guard])
    post = bytes(raw[post_off : post_off + guard])
    if pre != canary:
        raise AssertionError(f"CANARY CORRUPTION (underflow) in {label}!")
    if post != canary:
        raise AssertionError(f"CANARY CORRUPTION (overflow) in {label}!")


def execute_statement(
    imp: ImpulseLib,
    snap: ctypes.c_void_p,
    query: str,
    params: Optional[Dict[str, Tuple[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Prepare, bind, execute, and read back column 0 from impulse_stmt_*.
    params: { "$name": ("node"|"nodes"|"int"|"uint"|"float"|"str", value) }
    """
    L = imp.lib
    stmt = ctypes.c_void_p(0)
    rc = L.impulse_stmt_prepare(snap, query.encode("utf-8"), ctypes.byref(stmt))
    if rc != IMPULSE_OK or not stmt.value:
        raise RuntimeError(f"impulse_stmt_prepare failed rc={rc}: {imp.last_error()}")

    keepalive = []
    try:
        for pname, (pkind, pval) in (params or {}).items():
            pn = pname.encode("utf-8")
            if pkind == "node":
                rc = L.impulse_stmt_bind_node(stmt, pn, int(pval))
            elif pkind == "nodes":
                arr = (ctypes.c_uint64 * len(pval))(*[int(x) for x in pval])
                keepalive.append(arr)
                rc = L.impulse_stmt_bind_nodes(stmt, pn, arr, len(pval))
            elif pkind == "int":
                rc = L.impulse_stmt_bind_int(stmt, pn, int(pval))
            elif pkind == "uint":
                rc = L.impulse_stmt_bind_uint(stmt, pn, int(pval))
            elif pkind == "float":
                rc = L.impulse_stmt_bind_float(stmt, pn, float(pval))
            elif pkind == "str":
                rc = L.impulse_stmt_bind_str(stmt, pn, str(pval).encode("utf-8"))
            else:
                raise ValueError(f"Unsupported bind kind {pkind}")
            if rc != IMPULSE_OK:
                raise RuntimeError(f"bind {pname} ({pkind}) failed rc={rc}: {imp.last_error()}")

        buf_sz = L.impulse_stmt_buffer_size(stmt)
        raw, addr, pre_off, post_off, canary = _alloc_aligned_with_canaries(max(buf_sz, 128))
        rc = L.impulse_stmt_execute(stmt, ctypes.c_void_p(addr), buf_sz)
        _check_canaries(raw, pre_off, post_off, canary, "statement_buf")
        if rc != IMPULSE_OK:
            raise RuntimeError(f"impulse_stmt_execute failed rc={rc}: {imp.last_error()}")

        nrows = L.impulse_stmt_row_count(stmt)
        ncols = L.impulse_stmt_column_count(stmt)
        if ncols == 0:
            return {"rows": 0, "cols": 0, "type": 0, "values": []}

        col_type = L.impulse_stmt_column_type(stmt, 0)
        data_ptr = L.impulse_stmt_column_data(stmt, 0)
        vals: List[Any] = []
        for i in range(nrows):
            if L.impulse_stmt_column_is_null(stmt, 0, i):
                vals.append(None)
                continue
            if col_type == COL_TYPE_I64 or col_type == COL_TYPE_DECIMAL64:
                vals.append(ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_int64))[i])
            elif col_type == COL_TYPE_U64:
                vals.append(ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_uint64))[i])
            elif col_type == COL_TYPE_F64:
                vals.append(ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_double))[i])
            elif col_type == COL_TYPE_BOOL:
                vals.append(bool(ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_uint8))[i]))
            else:
                vals.append(ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_uint64))[i])
        return {"rows": nrows, "cols": ncols, "type": col_type, "values": vals}
    finally:
        L.impulse_stmt_finalize(stmt)


def execute_exact_plan(
    imp: ImpulseLib,
    snap: ctypes.c_void_p,
    source: str,
    lang: str,
    bindings: Optional[List[ImpulseVmParamBinding]] = None,
    keepalive: Optional[List[Any]] = None,
    opt_level: int = 1,
) -> Dict[str, Any]:
    """
    Compile `source` (`implog`, `impk`, or `impscm`), validate bytecode,
    run `impulse_vm_plan_memory`, and execute with EXACT planned scratch &
    result buffers (0 extra bytes!) wrapped in 128-byte guard canaries.
    """
    L = imp.lib
    fn_map = {
        "implog": L.impulse_compile_implog,
        "impk": L.impulse_compile_impk,
        "impscm": L.impulse_compile_impscm,
    }
    compile_fn = fn_map[lang]
    impb_ptr = ctypes.POINTER(ctypes.c_uint8)()
    impb_len = ctypes.c_size_t(0)
    err_buf = ctypes.create_string_buffer(2048)

    rc = compile_fn(
        source.encode("utf-8"),
        snap,
        int(opt_level),
        ctypes.byref(impb_ptr),
        ctypes.byref(impb_len),
        err_buf,
        len(err_buf),
    )
    if rc != 0:
        raise RuntimeError(f"compile_{lang} failed rc={rc}: {err_buf.value.decode('utf-8', errors='replace')}")

    try:
        vr = L.impulse_vm_validate(impb_ptr, impb_len.value)
        if vr.status != IMPULSE_VM_OK:
            raise AssertionError(
                f"Bytecode validation failed: {imp.status_str(vr.status)} at pc={vr.bad_pc}"
            )

        plan = ImpulseVmMemoryPlan()
        pst = L.impulse_vm_plan_memory(impb_ptr, impb_len.value, snap, 1, ctypes.byref(plan))
        if pst != IMPULSE_VM_OK:
            raise AssertionError(f"impulse_vm_plan_memory failed: {imp.status_str(pst)}")

        # EXACT planned scratch & result buffers — ZERO extra padding slack!
        scratch_sz = plan.guaranteed_scratch_bytes
        result_sz = plan.max_result_bytes

        s_raw, s_addr, s_pre, s_post, s_can = _alloc_aligned_with_canaries(scratch_sz)
        r_raw, r_addr, r_pre, r_post, r_can = _alloc_aligned_with_canaries(max(result_sz, 1))

        ws = ctypes.c_void_p(0)
        wst = L.impulse_workspace_init(ctypes.c_void_p(s_addr), scratch_sz, ctypes.byref(ws))
        if wst != IMPULSE_VM_OK or not ws.value:
            raise AssertionError(
                f"EXACT-PLAN workspace_init failed (planned scratch={scratch_sz}): {imp.status_str(wst)}"
            )

        vm_params = ImpulseVmParams()
        vm_params.gas_limit = (1 << 64) - 1
        vm_params.geometry_override = None
        b_arr = None
        if bindings:
            b_arr = (ImpulseVmParamBinding * len(bindings))(*bindings)
            vm_params.bindings = b_arr
            vm_params.binding_count = len(bindings)
        else:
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
        _check_canaries(s_raw, s_pre, s_post, s_can, f"exact_scratch(sz={scratch_sz})")
        _check_canaries(r_raw, r_pre, r_post, r_can, f"exact_result(sz={result_sz})")

        if est != IMPULSE_VM_OK:
            raise AssertionError(
                f"EXACT-PLAN EXECUTION FAILED: {imp.status_str(est)} "
                f"(planned scratch={scratch_sz}, planned result={result_sz}, out_bytes={out_bytes.value})"
            )

        peak = L.impulse_vm_workspace_peak_bytes(ws)
        if peak > scratch_sz:
            raise AssertionError(
                f"PEAK SCRATCH EXCEEDED PLAN: peak={peak} > planned={scratch_sz}"
            )
        if out_bytes.value > result_sz:
            raise AssertionError(
                f"RESULT BYTES EXCEEDED PLAN: out_bytes={out_bytes.value} > planned={result_sz}"
            )

        return {
            "status": est,
            "planned_scratch": scratch_sz,
            "peak_scratch": peak,
            "planned_result": result_sz,
            "actual_result": out_bytes.value,
            "output_count": L.impulse_vm_get_output_count(ws),
        }
    finally:
        L.impulse_vm_free_bytes(impb_ptr)

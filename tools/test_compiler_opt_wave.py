#!/usr/bin/env python3
"""
Compiler Optimization Wave (Items 1-6 + Stage 5 2^7 OptFlags Sweep) Cross-Language Parity & Opcode Proof Suite.

Covers Items 1-6 of the ImpulseVM v0.11 ImpScheme compiler optimization wave plus exhaustive bitmask verification:
  - Stage 1 (Item 1): Register Liveness & Free-List Reuse (R0..R15, F0..F15, V0..V7, dead-local pruning)
  - Stage 2 (Item 2): Straight-Line CSE & Peephole Deduplication (OP_LOAD_COLUMN, OP_LOAD_CONST i32/i64, overwrite safety)
  - Stage 3 (Item 3): Conjunctive Filter Splitting (mixed idx+unidx, 3-way/nested BETWEEN_CC, multi-index intersect,
                      flipped cmp, non-domain-all chained OP_NODE_FILTER, mixed idx+general vec, const-false/null 3-word collapse)
  - Stage 4 (Item 4): Morsel-Block Backward DCE (dead yield-frontier 3-word collapse, dead scatter-add,
                      live+dead morsels, in-place mutated empty-frontier preservation)
  - Stage 4b (Item 5): Walk + Filter Fusion (fwd/rev fused OP_WALK_MORSEL, lambda flipped cmp, nullable 3VL,
                      fused walk+filter followed by const-false 3-word DCE collapse)
  - Stage 4c (Item 6): Advisory Cost-Based `.imps` Statistics (`OPT_COST_BASED_PLANNING`, Bit 6) & Poisoned/Malformed
                      Stats Adversarial Tests (high-selectivity index skip, low-selectivity index retain,
                      conjunct reordering, disjoint-range non-pruning, malformed/inverted JSON resilience)
  - Stage 5 (2^7 Sweep): Exhaustive 0..127 64-bit OptFlags sweep across C++ (`impulse_compile_impscm_flags`)
                      and Java (`ImpScmCompiler.compile(src, snap, long optFlags)`) across 5 sweep queries
                      (640 total masks exercising all 7 active bits 0..6) verifying validation,
                      byte-exact `.impb` parity, and execution output identity for every mask, plus explicit
                      `OPT_NONE` vs `OPT_REGISTER_REUSE` check on `01_scalar_r_chain_18`.
"""

import csv
import ctypes
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


# ---------------------------------------------------------------------------
# ImpOps v0.11 Opcode & Subop Constants
# ---------------------------------------------------------------------------
FLAG_EXTENDED = 0x8

OP_HALT = 0x00
OP_LOAD_CONST = 0x05
OP_MOV = 0x08
OP_SPILL = 0x0A
OP_RELOAD = 0x0B
OP_FSEED = 0x20
OP_INIT_DOMAIN_SPAN = 0x21
OP_SET_OP = 0x22
OP_WALK = 0x30
OP_WALK_MORSEL = 0x35
OP_MORSEL_COMMIT = 0x37
OP_MORSEL_END = 0x38
OP_LOAD_COLUMN = 0x40
OP_NODE_FILTER = 0x44
OP_VEC_INIT = 0x50
OP_INDEX_SCAN = 0x54
OP_COLLECT = 0x57

SUBOP_FSEED_EMPTY = 0
SUBOP_SET_OP_INTERSECT = 1
SUBOP_WALK_MORSEL_REV = 1
SUBOP_INDEX_SCAN_BETWEEN_CC = 1

IMPULSE_VM_OK = 0
IMPULSE_VM_PARAM_SCALAR_I64 = 1
IMPULSE_VM_PARAM_SCALAR_U64 = 2

# 64-bit ImpScheme compiler optimization flag bitmask constants (matching impulse_vm.h / ImpScmCompiler.java)
OPT_NONE = 0
OPT_REGISTER_REUSE = 1 << 0
OPT_CSE_PEEPHOLE = 1 << 1
OPT_INDEX_PUSHDOWN = 1 << 2
OPT_CONJUNCTIVE_SPLIT = 1 << 3
OPT_DCE = 1 << 4
OPT_WALK_FILTER_FUSION = 1 << 5
OPT_COST_BASED_PLANNING = 1 << 6
OPT_DEFAULT = (1 << 7) - 1  # 127 (all 7 passes)

OPCODE_NAMES = {
    OP_HALT: "OP_HALT",
    OP_LOAD_CONST: "OP_LOAD_CONST",
    OP_MOV: "OP_MOV",
    OP_SPILL: "OP_SPILL",
    OP_RELOAD: "OP_RELOAD",
    OP_FSEED: "OP_FSEED",
    OP_INIT_DOMAIN_SPAN: "OP_INIT_DOMAIN_SPAN",
    OP_SET_OP: "OP_SET_OP",
    OP_WALK: "OP_WALK",
    OP_WALK_MORSEL: "OP_WALK_MORSEL",
    OP_MORSEL_COMMIT: "OP_MORSEL_COMMIT",
    OP_MORSEL_END: "OP_MORSEL_END",
    OP_LOAD_COLUMN: "OP_LOAD_COLUMN",
    OP_NODE_FILTER: "OP_NODE_FILTER",
    OP_VEC_INIT: "OP_VEC_INIT",
    OP_INDEX_SCAN: "OP_INDEX_SCAN",
    OP_COLLECT: "OP_COLLECT",
}


# ---------------------------------------------------------------------------
# C-ABI Structs (matching impulse_vm.h)
# ---------------------------------------------------------------------------
class ParamBindingV11(ctypes.Structure):
    _fields_ = [
        ("param_id", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("domain_id", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
        ("count", ctypes.c_uint32),
        ("scalar_bits", ctypes.c_uint64),
        ("data_ptr", ctypes.c_void_p),
        ("valid_bits", ctypes.c_void_p),
    ]


class ParamsV11(ctypes.Structure):
    _fields_ = [
        ("gas_limit", ctypes.c_uint64),
        ("geometry_override", ctypes.c_void_p),
        ("bindings", ctypes.POINTER(ParamBindingV11)),
        ("binding_count", ctypes.c_uint32),
    ]


class OutputViewV11(ctypes.Structure):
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


class ValidationResultV11(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("bad_pc", ctypes.c_uint32),
    ]


# ---------------------------------------------------------------------------
# Artifact Discovery
# ---------------------------------------------------------------------------
def _workspace_root() -> Path:
    root = Path(__file__).resolve().parent.parent.parent
    if root.parent.name == ".worktrees":
        root = root.parent.parent
    if root.parent.name == ".worktrees":
        root = root.parent.parent
    return root


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libimpulse_graph.dylib"
    if sys.platform == "win32":
        return "impulse_graph.dll"
    return "libimpulse_graph.so"


def _find_cpp_lib(build_name: str = "build_on") -> Path:
    env_dir = os.environ.get("IMPULSE_CPP_DIR")
    if env_dir:
        cand = Path(env_dir) / _lib_filename()
        if cand.exists():
            return cand
    cand = _workspace_root() / "impulse-graph-core" / "impulse-cpp" / build_name / _lib_filename()
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Could not locate {_lib_filename()} in {cand.parent}")


def _find_cli_bin() -> Path:
    env_cli = os.environ.get("IMPULSE_CLI_BIN")
    if env_cli and Path(env_cli).exists():
        return Path(env_cli)
    exe = "impulse-graph.exe" if sys.platform == "win32" else "impulse-graph"
    cand = _workspace_root() / "impulse-graph-core" / "impulse-cli" / "target" / "release" / exe
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Could not locate impulse-graph CLI binary at {cand}")


def _find_java_dir() -> Path:
    java_dir = _workspace_root() / "impulse-graph-java"
    if not java_dir.exists():
        raise FileNotFoundError(f"Could not locate impulse-graph-java at {java_dir}")
    return java_dir


# ---------------------------------------------------------------------------
# .impb Bytecode Inspection & Diff Helpers
# ---------------------------------------------------------------------------
def unpack_code_words(impb: bytes) -> list[int]:
    assert len(impb) >= 32, f".impb too short: {len(impb)}B"
    magic, isa_ver, _flags, _depth, code_word_count = struct.unpack_from("<IHBBI", impb, 0)
    assert magic == 0x494D5042, f"Bad IMPB magic: 0x{magic:08x}"
    assert isa_ver == 0x000B, f"Unexpected ISA version: 0x{isa_ver:04x}"
    assert len(impb) >= 32 + code_word_count * 8
    return list(struct.unpack_from(f"<{code_word_count}Q", impb, 32))


def iter_instructions(impb: bytes):
    """Yield (pc, op, subop, flags, word, ext_word_or_None) skipping extended payload words."""
    words = unpack_code_words(impb)
    i = 0
    while i < len(words):
        w = words[i]
        op = w & 0xFF
        subop = (w >> 8) & 0x0F
        flags = (w >> 12) & 0x0F
        ext = None
        pc = i
        if flags & FLAG_EXTENDED:
            ext = words[i + 1] if i + 1 < len(words) else None
            i += 2
        else:
            i += 1
        yield pc, op, subop, flags, w, ext


def count_opcode(impb: bytes, target_op: int) -> int:
    return sum(1 for _pc, op, _sub, _fl, _w, _ext in iter_instructions(impb) if op == target_op)


def count_opcode_subop(impb: bytes, target_op: int, target_subop: int) -> int:
    return sum(
        1
        for _pc, op, sub, _fl, _w, _ext in iter_instructions(impb)
        if op == target_op and sub == target_subop
    )


def node_filter_attr_ids(impb: bytes) -> list[int]:
    """Return the ordered list of attr_id (upper 16 bits of imm32) for each OP_NODE_FILTER."""
    return [
        (w >> 48) & 0xFFFF
        for _pc, op, _sub, _fl, w, _ext in iter_instructions(impb)
        if op == OP_NODE_FILTER
    ]


def format_disasm(impb: bytes) -> list[str]:
    lines = []
    for pc, op, sub, fl, w, ext in iter_instructions(impb):
        name = OPCODE_NAMES.get(op, f"OP_0x{op:02X}")
        s1 = (w >> 16) & 0x0F
        dst = (w >> 20) & 0x0F
        s3 = (w >> 24) & 0x0F
        s2 = (w >> 28) & 0x0F
        imm32 = (w >> 32) & 0xFFFFFFFF
        ext_str = f" ext=0x{ext:016x}" if ext is not None else ""
        lines.append(
            f"  pc={pc:02d}: {name:<20s} sub={sub:2d} fl=0x{fl:x} dst={dst:2d} s1={s1:2d} s2={s2:2d} s3={s3:2d} imm32=0x{imm32:08x}{ext_str}"
        )
    return lines


def format_impb_diff(cpp_impb: bytes, java_impb: bytes) -> str:
    cpp_hdr = cpp_impb[:32]
    java_hdr = java_impb[:32]
    out = [f"  Byte length: C++={len(cpp_impb)}B vs Java={len(java_impb)}B"]
    if cpp_hdr != java_hdr:
        out.append(f"  Header mismatch:\n    C++ : {cpp_hdr.hex()}\n    Java: {java_hdr.hex()}")
    c_lines = format_disasm(cpp_impb)
    j_lines = format_disasm(java_impb)
    out.append("  C++ disassembly:")
    out.extend(c_lines)
    out.append("  Java disassembly:")
    out.extend(j_lines)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# C++ Engine Wrapper
# ---------------------------------------------------------------------------
class CppEngine:
    def __init__(self, lib_path: Path):
        self.lib = ctypes.CDLL(str(lib_path))
        lib = self.lib

        lib.impulse_snapshot_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        lib.impulse_snapshot_open.restype = ctypes.c_void_p
        lib.impulse_snapshot_close.argtypes = [ctypes.c_void_p]
        lib.impulse_snapshot_close.restype = None

        lib.impulse_vm_prepare_snapshot.argtypes = [ctypes.c_void_p]
        lib.impulse_vm_prepare_snapshot.restype = ctypes.c_uint32

        lib.impulse_compile_impscm.argtypes = [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.impulse_compile_impscm.restype = ctypes.c_int

        lib.impulse_compile_impscm_flags.argtypes = [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.impulse_compile_impscm_flags.restype = ctypes.c_int

        lib.impulse_vm_free_bytes.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        lib.impulse_vm_free_bytes.restype = None

        lib.impulse_vm_validate.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.impulse_vm_validate.restype = ValidationResultV11

        lib.impulse_workspace_init.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)
        ]
        lib.impulse_workspace_init.restype = ctypes.c_uint32

        lib.impulse_vm_execute.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.POINTER(ParamsV11), ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.impulse_vm_execute.restype = ctypes.c_uint32

        lib.impulse_vm_get_output_count.argtypes = [ctypes.c_void_p]
        lib.impulse_vm_get_output_count.restype = ctypes.c_uint32
        lib.impulse_vm_get_output.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(OutputViewV11)
        ]
        lib.impulse_vm_get_output.restype = ctypes.c_int

        self._ws_bytes = 4 * 1024 * 1024
        self._raw_buf = (ctypes.c_uint8 * (self._ws_bytes + 128))()
        aligned = (ctypes.addressof(self._raw_buf) + 127) & ~127
        self._ws = ctypes.c_void_p()
        rc = lib.impulse_workspace_init(
            ctypes.c_void_p(aligned), self._ws_bytes, ctypes.byref(self._ws)
        )
        assert rc == 0, f"impulse_workspace_init failed: {rc}"

    def open_snapshot(self, path: Path) -> ctypes.c_void_p:
        st = ctypes.c_int(0)
        snap = self.lib.impulse_snapshot_open(str(path).encode("utf-8"), ctypes.byref(st))
        assert snap and st.value == 0, f"impulse_snapshot_open({path}) failed: status={st.value}"
        prep = self.lib.impulse_vm_prepare_snapshot(snap)
        assert prep == 0, f"impulse_vm_prepare_snapshot({path}) failed: status={prep}"
        return snap

    def close_snapshot(self, snap: ctypes.c_void_p) -> None:
        if snap:
            self.lib.impulse_snapshot_close(snap)

    def validate(self, impb: bytes) -> tuple[int, int]:
        res = self.lib.impulse_vm_validate(impb, len(impb))
        return int(res.status), int(res.bad_pc)

    def _validate_and_exec(
        self, impb: bytes, snap: ctypes.c_void_p, params_spec: list[tuple[str, int]]
    ) -> dict:
        val_st, bad_pc = self.validate(impb)

        if params_spec:
            bindings = (ParamBindingV11 * len(params_spec))()
            for i, (kind, val) in enumerate(params_spec):
                bindings[i].param_id = i
                bindings[i].kind = (
                    IMPULSE_VM_PARAM_SCALAR_U64 if kind == "u64" else IMPULSE_VM_PARAM_SCALAR_I64
                )
                bindings[i].scalar_bits = val & 0xFFFFFFFFFFFFFFFF
            params = ParamsV11(
                gas_limit=1_000_000,
                geometry_override=None,
                bindings=bindings,
                binding_count=len(params_spec),
            )
        else:
            params = ParamsV11(
                gas_limit=1_000_000, geometry_override=None, bindings=None, binding_count=0
            )

        vm_st = int(
            self.lib.impulse_vm_execute(
                impb, len(impb), snap, ctypes.byref(params), self._ws, None, 0, None
            )
        )
        outputs = []
        if vm_st == IMPULSE_VM_OK:
            n_out = int(self.lib.impulse_vm_get_output_count(self._ws))
            for idx in range(n_out):
                ov = OutputViewV11()
                assert self.lib.impulse_vm_get_output(self._ws, idx, ctypes.byref(ov)) != 0
                length = int(ov.length)
                elem_tag = int(ov.elem_tag)
                if elem_tag == 4:  # F64
                    vals = []
                    for k in range(length):
                        w = k >> 6
                        bit = 1 << (k & 63)
                        valid = True if not ov.valid_bits else bool(ov.valid_bits[w] & bit)
                        vals.append(float(ov.f64_data[k]) if valid else None)
                    outputs.append({"tag": elem_tag, "values": vals})
                elif elem_tag == 6:  # BOOL_3VL
                    vals = []
                    for k in range(length):
                        w = k >> 6
                        bit = 1 << (k & 63)
                        valid = True if not ov.valid_bits else bool(ov.valid_bits[w] & bit)
                        if not valid:
                            vals.append(None)
                        elif ov.bool_data_bits:
                            vals.append(1 if (ov.bool_data_bits[w] & bit) else 0)
                        else:
                            vals.append(int(ov.i64_data[k]))
                    outputs.append({"tag": elem_tag, "values": vals})
                else:  # I64 / U64 / FRONTIER_IDS
                    vals = []
                    for k in range(length):
                        w = k >> 6
                        bit = 1 << (k & 63)
                        valid = True if not ov.valid_bits else bool(ov.valid_bits[w] & bit)
                        vals.append(int(ov.i64_data[k]) if valid else None)
                    outputs.append({"tag": elem_tag, "values": vals})

        return {
            "status": "ok",
            "val_status": val_st,
            "val_bad_pc": bad_pc,
            "vm_status": vm_st,
            "impb": impb,
            "outputs": outputs,
        }

    def compile_and_exec(
        self, src: str, snap: ctypes.c_void_p, opt: bool, params_spec: list[tuple[str, int]]
    ) -> dict:
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t(0)
        err_buf = ctypes.create_string_buffer(1024)
        rc = self.lib.impulse_compile_impscm(
            src.encode("utf-8"),
            snap,
            1 if opt else 0,
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
            err_buf,
            1024,
        )
        if rc != 0:
            return {
                "status": "compile_error",
                "error": err_buf.value.decode("utf-8", errors="replace"),
            }
        impb = bytes(out_ptr[: out_len.value])
        self.lib.impulse_vm_free_bytes(out_ptr)
        return self._validate_and_exec(impb, snap, params_spec)

    def compile_and_exec_flags(
        self, src: str, snap: ctypes.c_void_p, opt_flags: int, params_spec: list[tuple[str, int]]
    ) -> dict:
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t(0)
        err_buf = ctypes.create_string_buffer(1024)
        rc = self.lib.impulse_compile_impscm_flags(
            src.encode("utf-8"),
            snap,
            ctypes.c_uint64(opt_flags),
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
            err_buf,
            1024,
        )
        if rc != 0:
            return {
                "status": "compile_error",
                "error": err_buf.value.decode("utf-8", errors="replace"),
            }
        impb = bytes(out_ptr[: out_len.value])
        self.lib.impulse_vm_free_bytes(out_ptr)
        return self._validate_and_exec(impb, snap, params_spec)


# ---------------------------------------------------------------------------
# Batched Java Runner (Single JVM Invocation)
# ---------------------------------------------------------------------------
JAVA_BATCH_RUNNER_SRC = r"""
import org.impulsegraph.compiler.impscm.ImpScmCompiler;
import org.impulsegraph.storage.csr.BinarySnapshotLoader;
import org.impulsegraph.storage.csr.GraphSnapshot;
import org.impulsegraph.vm.ImpulseInterpreter;
import org.impulsegraph.vm.ImpulseIsaTables;
import org.impulsegraph.vm.ImpulseSnapshotAdapter;
import org.impulsegraph.vm.ImpulseSnapshotView;
import org.impulsegraph.vm.ImpulseValidator;
import org.impulsegraph.vm.ImpulseVector;
import org.impulsegraph.vm.ImpulseWorkspace;

import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;

public class OptWaveBatchRunner {
    private record LoadedSnap(GraphSnapshot snap, ImpulseInterpreter.SnapshotBinding binding) {}

    private static String esc(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "");
    }

    public static void main(String[] args) throws Exception {
        Path manifestPath = Path.of(args[0]);
        List<String> lines = Files.readAllLines(manifestPath);
        Map<String, String> srcCache = new HashMap<>();
        Map<String, LoadedSnap> snapCache = new HashMap<>();

        try (Arena arena = Arena.ofConfined()) {
            for (String line : lines) {
                if (line.isBlank()) continue;
                String[] parts = line.split("\t", -1);
                String caseId = parts[0];
                long optFlags = Long.parseLong(parts[1]);
                String queryPathStr = parts[2];
                String paramSpec = parts[3];
                String snapPathStr = parts[4];

                LoadedSnap loaded = snapCache.get(snapPathStr);
                if (loaded == null) {
                    GraphSnapshot snap = BinarySnapshotLoader.loadSnapshot(Path.of(snapPathStr), arena).graph();
                    ImpulseSnapshotView view = ImpulseSnapshotAdapter.from(snap);
                    int[] domCards = new int[view.domainCards.length];
                    for (int i = 0; i < domCards.length; i++) {
                        domCards[i] = (int) view.domainCards[i];
                    }
                    ImpulseInterpreter.SnapshotBinding binding = new ImpulseInterpreter.SnapshotBinding(domCards, view);
                    loaded = new LoadedSnap(snap, binding);
                    snapCache.put(snapPathStr, loaded);
                }
                GraphSnapshot snap = loaded.snap();
                ImpulseInterpreter.SnapshotBinding binding = loaded.binding();

                String src = srcCache.get(queryPathStr);
                if (src == null) {
                    src = Files.readString(Path.of(queryPathStr));
                    srcCache.put(queryPathStr, src);
                }

                ImpScmCompiler.CompileResult cr;
                try {
                    cr = ImpScmCompiler.compile(src, snap, optFlags);
                } catch (RuntimeException ex) {
                    System.out.println("{\"case_id\":\"" + esc(caseId) + "\",\"opt_flags\":" + optFlags
                            + ",\"status\":\"compile_error\",\"error\":\"" + esc(ex.getMessage()) + "\"}");
                    continue;
                }

                var valRes = ImpulseValidator.validate(cr.codeWords());
                ImpulseWorkspace ws = new ImpulseWorkspace(16);
                if (!paramSpec.isEmpty()) {
                    String[] pItems = paramSpec.split(",");
                    for (int p = 0; p < pItems.length; p++) {
                        String[] kv = pItems[p].split(":");
                        int scalarType = "u64".equals(kv[0])
                                ? ImpulseIsaTables.SCALAR_U64
                                : ImpulseIsaTables.SCALAR_I64;
                        long val = Long.parseLong(kv[1]);
                        ws.params.put(p, new ImpulseWorkspace.ParamScalar(scalarType, true, val));
                    }
                }

                int vmStatus = ImpulseInterpreter.execute(cr.codeWords(), binding, ws);
                StringBuilder outs = new StringBuilder("[");
                if (vmStatus == ImpulseIsaTables.IMPULSE_VM_OK) {
                    for (int s = 0; s < cr.outputNames().size(); s++) {
                        if (s > 0) outs.append(",");
                        ImpulseVector v = ws.outputs.get(s);
                        int tag = v != null ? v.elemTag : 0;
                        outs.append("{\"tag\":").append(tag).append(",\"values\":[");
                        if (v != null) {
                            for (int k = 0; k < v.length; k++) {
                                if (k > 0) outs.append(",");
                                boolean valid = (v.validBits == null)
                                        || (((v.validBits[k >>> 6] >>> (k & 63)) & 1L) != 0L);
                                if (!valid) {
                                    outs.append("null");
                                } else if (tag == ImpulseVector.TAG_F64) {
                                    outs.append(v.f64Data[k]);
                                } else if (tag == ImpulseVector.TAG_BOOL_3VL) {
                                    int bit = (v.boolDataBits != null)
                                            ? (int) ((v.boolDataBits[k >>> 6] >>> (k & 63)) & 1L)
                                            : (int) v.i64Data[k];
                                    outs.append(bit);
                                } else {
                                    outs.append(v.i64Data[k]);
                                }
                            }
                        }
                        outs.append("]}");
                    }
                }
                outs.append("]");

                String hex = HexFormat.of().formatHex(cr.impbBytes());
                System.out.println("{\"case_id\":\"" + esc(caseId) + "\",\"opt_flags\":" + optFlags
                        + ",\"status\":\"ok\",\"val_status\":" + valRes.status()
                        + ",\"val_bad_pc\":" + valRes.badPc()
                        + ",\"vm_status\":" + vmStatus
                        + ",\"impb_hex\":\"" + hex + "\",\"outputs\":" + outs + "}");
            }
        }
    }
}
"""


def run_java_batch(
    snap_paths: dict[str, Path],
    cases: list["OptCase"],
    sweep_cases: list["OptCase"],
    extra_flag_jobs: list[tuple["OptCase", int]],
    tmp_dir: Path,
) -> dict[tuple[str, int], dict]:
    java_dir = _find_java_dir()
    cp_sep = ";" if sys.platform == "win32" else ":"
    cp = cp_sep.join(
        str(java_dir / mod / "target" / "classes")
        for mod in ("impulse-compiler", "impulse-vm", "impulse-api", "impulse-storage")
    )

    runner_java = tmp_dir / "OptWaveBatchRunner.java"
    runner_java.write_text(JAVA_BATCH_RUNNER_SRC, encoding="utf-8")

    query_paths: dict[str, Path] = {}
    manifest_lines: list[str] = []
    seen_jobs: set[tuple[str, int]] = set()

    def _add_job(c: "OptCase", opt_flags: int) -> None:
        key = (c.case_id, opt_flags)
        if key in seen_jobs:
            return
        seen_jobs.add(key)
        q_path = query_paths.get(c.case_id)
        if q_path is None:
            q_path = tmp_dir / f"q_{len(query_paths):02d}_{c.case_id}.impscm"
            q_path.write_text(c.query, encoding="utf-8")
            query_paths[c.case_id] = q_path
        p_spec = ",".join(f"{k}:{v}" for k, v in c.params)
        s_path = snap_paths[c.snapshot_key]
        manifest_lines.append(f"{c.case_id}\t{opt_flags}\t{q_path}\t{p_spec}\t{s_path}")

    # Stage 1-4c jobs (OPT_DEFAULT and OPT_NONE)
    for c in cases:
        _add_job(c, OPT_DEFAULT)
        _add_job(c, OPT_NONE)

    # Stage 5 exhaustive 2^7 (0..127) bitmask sweep jobs
    for sc in sweep_cases:
        for mask in range(128):
            _add_job(sc, mask)

    # Explicit flag checks (e.g. 01_scalar_r_chain_18, 23_cost_high_sel_skips_index without Bit 6)
    for c, mask in extra_flag_jobs:
        _add_job(c, mask)

    manifest_path = tmp_dir / "java_batch_manifest.tsv"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    cmd = [
        "java",
        "--add-modules",
        "jdk.incubator.vector",
        "-cp",
        cp,
        str(runner_java),
        str(manifest_path),
    ]
    res = subprocess.run(cmd, cwd=java_dir, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Batched Java runner failed (rc={res.returncode}):\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"
        )

    results: dict[tuple[str, int], dict] = {}
    for line in res.stdout.splitlines():
        if line.startswith("{"):
            obj = json.loads(line)
            if obj["status"] == "ok":
                obj["impb"] = bytes.fromhex(obj["impb_hex"])
            results[(obj["case_id"], int(obj["opt_flags"]))] = obj
    return results


# ---------------------------------------------------------------------------
# Snapshot Builder (Official impulse-graph CLI ONLY — per AGENTS.md §3.17)
# ---------------------------------------------------------------------------
def _run_cli(cli: Path, args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    res = subprocess.run([str(cli), *args], cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"CLI command failed (rc={res.returncode}): {cli.name} {' '.join(args)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def build_snapshot_via_cli(cli: Path, tmp_dir: Path) -> tuple[dict[str, Path], dict]:
    """
    Build three 10-node `Node` indexed snapshots using the official `impulse-graph` CLI
    (`build` with manifest metadata + `snapshot index add` + `snapshot validate`):
      - `opt_wave.imps` (`base`): indexed snapshot (`idx_a` Permutation, `idx_b` ZoneMap)
      - `stats_snap.imps` (`stats`): indexed snapshot with valid advisory stats metadata
      - `poisoned_snap.imps` (`poisoned`): indexed snapshot with disjoint/malformed/inverted stats metadata
    """
    nodes = [
        {"id": 0, "idx_a": 5, "idx_b": 50, "unidx_c": 1, "fval": 1.0},
        {"id": 1, "idx_a": 10, "idx_b": 10, "unidx_c": 1, "fval": 2.0},
        {"id": 2, "idx_a": 20, "idx_b": 100, "unidx_c": 1, "fval": 3.0},
        {"id": 3, "idx_a": 20, "idx_b": 200, "unidx_c": 2, "fval": 4.0},
        {"id": 4, "idx_a": 30, "idx_b": 150, "unidx_c": None, "fval": 5.0},
        {"id": 5, "idx_a": 50, "idx_b": 50, "unidx_c": 1, "fval": 6.0},
        {"id": 6, "idx_a": 15, "idx_b": 80, "unidx_c": 2, "fval": 7.0},
        {"id": 7, "idx_a": 25, "idx_b": 120, "unidx_c": 1, "fval": 8.0},
        {"id": 8, "idx_a": 40, "idx_b": 90, "unidx_c": None, "fval": 9.0},
        {"id": 9, "idx_a": 60, "idx_b": 200, "unidx_c": 1, "fval": 10.0},
    ]

    with (tmp_dir / "nodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "idx_a", "idx_b", "unidx_c", "fval"])
        for n in nodes:
            w.writerow([
                n["id"],
                n["idx_a"],
                n["idx_b"],
                "" if n["unidx_c"] is None else n["unidx_c"],
                f"{n['fval']:.1f}",
            ])

    edges = []
    adj: dict[int, list[tuple[int, float]]] = {i: [] for i in range(10)}
    rev_adj: dict[int, list[tuple[int, float]]] = {i: [] for i in range(10)}
    for tgt in (1, 2, 3, 4, 5):
        weight = 10.0 + float(tgt)
        edges.append((0, tgt, weight))
        adj[0].append((tgt, weight))
        rev_adj[tgt].append((0, weight))
    for src in range(1, 10):
        tgt = (src + 1) % 10
        weight = float((src + 1) * 10 + tgt)
        edges.append((src, tgt, weight))
        adj[src].append((tgt, weight))
        rev_adj[tgt].append((src, weight))

    with (tmp_dir / "edges_r.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src", "tgt", "w"])
        for src, tgt, weight in edges:
            w.writerow([src, tgt, f"{weight:.1f}"])

    manifest = {
        "version": "0.10.0",
        "domains": [
            {
                "id": 0,
                "name": "Node",
                "key_type": "uint32",
                "file": "nodes.csv",
                "format": "csv",
                "id_column": "id",
                "attributes": [
                    {"name": "idx_a", "column": "idx_a", "type": "int64"},
                    {"name": "idx_b", "column": "idx_b", "type": "int64"},
                    {"name": "unidx_c", "column": "unidx_c", "type": "nullable_int64"},
                    {"name": "fval", "column": "fval", "type": "float64"},
                ],
            }
        ],
        "relations": [
            {
                "name": "R",
                "src_domain": 0,
                "tgt_domain": 0,
                "encoding": "raw_uint32",
                "include_csc": True,
                "file": "edges_r.csv",
                "format": "csv",
                "src_column": "src",
                "tgt_column": "tgt",
                "attributes": [
                    {"name": "w", "column": "w", "type": "float64"},
                ],
            }
        ],
    }
    manifest_path = tmp_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    base_imps = tmp_dir / "base.imps"
    indexed_imps = tmp_dir / "opt_wave.imps"

    _run_cli(cli, ["build", "-m", str(manifest_path), "-o", str(base_imps)], tmp_dir)
    _run_cli(
        cli,
        [
            "snapshot",
            "index",
            "add",
            "-i",
            str(base_imps),
            "-o",
            str(indexed_imps),
            "-s",
            "Node.idx_a:permutation",
            "-s",
            "Node.idx_b:zonemap",
        ],
        tmp_dir,
    )
    _run_cli(cli, ["snapshot", "validate", str(indexed_imps)], tmp_dir)

    def _build_meta_indexed(name: str, metadata: dict[str, str]) -> Path:
        m_copy = dict(manifest)
        m_copy["metadata"] = metadata
        m_path = tmp_dir / f"manifest_{name}.json"
        m_path.write_text(json.dumps(m_copy, indent=2) + "\n", encoding="utf-8")
        raw_imps = tmp_dir / f"{name}_base.imps"
        out_imps = tmp_dir / f"{name}_snap.imps"
        _run_cli(cli, ["build", "-m", str(m_path), "-o", str(raw_imps)], tmp_dir)
        _run_cli(
            cli,
            [
                "snapshot",
                "index",
                "add",
                "-i",
                str(raw_imps),
                "-o",
                str(out_imps),
                "-s",
                "Node.idx_a:permutation",
                "-s",
                "Node.idx_b:zonemap",
            ],
            tmp_dir,
        )
        _run_cli(cli, ["snapshot", "validate", str(out_imps)], tmp_dir)
        return out_imps

    stats_imps = _build_meta_indexed(
        "stats",
        {
            "impulse.stats.attr.0.0": '{"min":0,"max":90,"ndv":10}',
            "impulse.stats.attr.0.1": '{"min":0,"max":900,"ndv":10}',
            "impulse.stats.attr.0.2": '{"min":1,"max":3,"ndv":3}',
        },
    )
    poisoned_imps = _build_meta_indexed(
        "poisoned",
        {
            "impulse.stats.attr.0.0": '{"min":5000,"max":6000,"ndv":50000,"count":50000}',
            "impulse.stats.attr.0.1": "{bad_json",
            "impulse.stats.attr.0.2": '{"min":100,"max":10,"ndv":0}',
        },
    )

    snap_paths = {
        "base": indexed_imps,
        "stats": stats_imps,
        "poisoned": poisoned_imps,
    }
    return snap_paths, {"nodes": nodes, "edges": edges, "adj": adj, "rev_adj": rev_adj}


# ---------------------------------------------------------------------------
# Case Definition & Output Normalization
# ---------------------------------------------------------------------------
@dataclass
class OptCase:
    stage: str
    case_id: str
    title: str
    query: str
    expected: list[list]
    params: list[tuple[str, int]] = field(default_factory=list)
    frontier_slots: set[int] = field(default_factory=set)
    allow_unopt_reg_exhaustion: bool = False
    proof: Callable[[bytes, bytes | None], list[str]] | None = None
    snapshot_key: str = "base"


def normalize_outputs(outputs: list[dict], frontier_slots: set[int]) -> list[list]:
    norm = []
    for idx, out in enumerate(outputs):
        vals = list(out["values"])
        if idx in frontier_slots:
            vals = sorted(vals)
        norm.append(vals)
    return norm


def outputs_equal(a: list[list], b: list[list]) -> bool:
    if len(a) != len(b):
        return False
    for va, vb in zip(a, b):
        if len(va) != len(vb):
            return False
        for x, y in zip(va, vb):
            if x is None or y is None:
                if x is not y:
                    return False
            elif isinstance(x, float) or isinstance(y, float):
                if not math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-9):
                    return False
            else:
                if x != y:
                    return False
    return True


# ---------------------------------------------------------------------------
# Build All 18+ Test Cases Across Stages 1-4
# ---------------------------------------------------------------------------
def build_cases(ds: dict) -> list[OptCase]:
    nodes = ds["nodes"]
    adj = ds["adj"]

    def walk_step(frontier: set[int]) -> set[int]:
        nxt: set[int] = set()
        for u in frontier:
            for v, _w in adj[u]:
                nxt.add(v)
        return nxt

    cases: list[OptCase] = []

    # =========================================================================
    # Stage 1 (Item 1 — Register Liveness & Free-List Reuse)
    # =========================================================================

    # 1. 18-binding scalar R chain (tests R0..R15 reuse)
    r_lines = ["(query (param $x i64)", "  (let ([r0 (+ $x 1)]"]
    for i in range(1, 18):
        r_lines.append(f"        [r{i} (+ r{i - 1} {i + 1})]")
    r_lines.append("       )")
    r_lines.append('    (collect :scalar "sum" r17)))')
    # 100 + sum(1..18) = 100 + 171 = 271
    cases.append(
        OptCase(
            stage="Stage 1 (Item 1)",
            case_id="01_scalar_r_chain_18",
            title="18-binding scalar R chain (R0..R15 reuse)",
            query="\n".join(r_lines),
            params=[("i64", 100)],
            expected=[[271]],
            allow_unopt_reg_exhaustion=True,
        )
    )

    # 2. 10-step frontier F chain (tests F0..F7 reuse)
    f_lines = ["(query", '  (let ([f0 (seed "Node" 1)]']
    for i in range(1, 11):
        f_lines.append(f'        [f{i} (walk :fwd "R" f{i - 1})]')
    f_lines.append("       )")
    f_lines.append('    (collect :frontier-ids "out" f10)))')
    cur = {1}
    for _ in range(10):
        cur = walk_step(cur)
    cases.append(
        OptCase(
            stage="Stage 1 (Item 1)",
            case_id="02_frontier_f_chain_10",
            title="10-step frontier F chain (F0..F7 reuse)",
            query="\n".join(f_lines),
            expected=[sorted(cur)],
            frontier_slots={0},
            allow_unopt_reg_exhaustion=True,
        )
    )

    # 3. 10-binding V vector chain (tests V0..V7 reuse)
    v_lines = ["(query", '  (let ([v0 (load-node-attr "Node" "fval")]']
    for i in range(1, 10):
        v_lines.append(f"        [v{i} (+ v{i - 1} 1.0)]")
    v_lines.append("        [total (reduce :sum v9)])")
    v_lines.append('    (collect :scalar "v_sum" total)))')
    # sum(1..10) + 10*9 = 55 + 90 = 145.0
    cases.append(
        OptCase(
            stage="Stage 1 (Item 1)",
            case_id="03_vector_v_chain_10",
            title="10-binding V vector chain (V0..V7 reuse)",
            query="\n".join(v_lines),
            expected=[[145.0]],
            allow_unopt_reg_exhaustion=True,
        )
    )

    # 4. Dead-local let pruning around a live expression
    def proof_dead_local(opt_impb: bytes, _unopt_impb: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_LOAD_COLUMN) != 0:
            errs.append(f"expected 0 OP_LOAD_COLUMN, got {count_opcode(opt_impb, OP_LOAD_COLUMN)}")
        if count_opcode(opt_impb, OP_WALK) != 0:
            errs.append(f"expected 0 OP_WALK, got {count_opcode(opt_impb, OP_WALK)}")
        if count_opcode(opt_impb, OP_FSEED) != 0:
            errs.append(f"expected 0 OP_FSEED, got {count_opcode(opt_impb, OP_FSEED)}")
        return errs

    cases.append(
        OptCase(
            stage="Stage 1 (Item 1)",
            case_id="04_dead_local_pruning",
            title="Dead-local let pruning around live expression",
            query="""
(query (param $x i64)
  (let ([d0 (+ $x 10)]
        [d1 (+ d0 20)]
        [d2 (load-node-attr "Node" "fval")]
        [live (+ $x 7)]
        [d3 (walk :fwd "R" (seed "Node" 0))])
    (collect :scalar "out" live)))
""".strip(),
            params=[("i64", 35)],
            expected=[[42]],
            proof=proof_dead_local,
        )
    )

    # =========================================================================
    # Stage 2 (Item 2 — Straight-Line CSE & Peephole Deduplication)
    # =========================================================================

    # 5. Duplicate load-node-attr (OP_LOAD_COLUMN 2 -> 1)
    def proof_dup_load_col(opt_impb: bytes, unopt_impb: bytes | None) -> list[str]:
        errs = []
        opt_c = count_opcode(opt_impb, OP_LOAD_COLUMN)
        if opt_c != 1:
            errs.append(f"opt expected 1 OP_LOAD_COLUMN, got {opt_c}")
        if unopt_impb is not None:
            unopt_c = count_opcode(unopt_impb, OP_LOAD_COLUMN)
            if unopt_c != 2:
                errs.append(f"unopt expected 2 OP_LOAD_COLUMN, got {unopt_c}")
        return errs

    sum_idx_a = sum(n["idx_a"] for n in nodes)  # 275 -> 2*275 = 550.0
    cases.append(
        OptCase(
            stage="Stage 2 (Item 2)",
            case_id="05_cse_dup_load_node_attr",
            title="Duplicate load-node-attr (OP_LOAD_COLUMN 2 -> 1)",
            query="""
(query
  (let ([sumVec (+ (load-node-attr "Node" "idx_a") (load-node-attr "Node" "idx_a"))]
        [total (reduce :sum sumVec)])
    (collect :scalar "total" total)))
""".strip(),
            expected=[[float(2 * sum_idx_a)]],
            proof=proof_dup_load_col,
        )
    )

    # 6. Duplicate inline i32 & extended i64 OP_LOAD_CONST deduplication
    def proof_dup_load_const(opt_impb: bytes, unopt_impb: bytes | None) -> list[str]:
        errs = []
        opt_c = count_opcode(opt_impb, OP_LOAD_CONST)
        if opt_c != 3:
            errs.append(f"opt expected 3 unique OP_LOAD_CONST (1, 2, 5000000000), got {opt_c}")
        if unopt_impb is not None:
            unopt_c = count_opcode(unopt_impb, OP_LOAD_CONST)
            if opt_c >= unopt_c:
                errs.append(f"expected opt OP_LOAD_CONST ({opt_c}) < unopt ({unopt_c})")
        return errs

    cnt_ge1 = sum(1 for n in nodes if n["unidx_c"] is not None and n["unidx_c"] >= 1)
    cnt_gt1 = sum(1 for n in nodes if n["unidx_c"] is not None and n["unidx_c"] > 1)
    cnt_le2 = sum(1 for n in nodes if n["unidx_c"] is not None and 1 <= n["unidx_c"] <= 2)
    cases.append(
        OptCase(
            stage="Stage 2 (Item 2)",
            case_id="06_cse_dup_load_const_i32_i64",
            title="Duplicate i32 & extended i64 OP_LOAD_CONST deduplication",
            query="""
(query
  (let ([f0 (domain-all "Node")]
        [f1 (node-filter f0 "unidx_c" >= 1)]
        [f3 (node-filter f0 "unidx_c" > 1)]
        [f2 (node-filter f1 "unidx_c" <= 2)]
        [c1 5000000000]
        [c2 5000000000]
        [big (+ c1 c2)]
        [cnt (+ (cardinality f2) (cardinality f3))])
    (collect :scalar "cnt" cnt)
    (collect :scalar "big" big)))
""".strip(),
            expected=[[cnt_le2 + cnt_gt1], [10_000_000_000]],
            proof=proof_dup_load_const,
        )
    )

    # 7. Overwrite safety across intervening register churn
    cases.append(
        OptCase(
            stage="Stage 2 (Item 2)",
            case_id="07_cse_overwrite_safety",
            title="CSE overwrite safety across intervening register churn",
            query="""
(query (param $x i64)
  (let ([a (+ $x 10)]
        [b (+ $x 10)]
        [t0 (+ a 1)]
        [t1 (+ t0 2)]
        [t2 (+ t1 3)]
        [t3 (+ t2 4)]
        [t4 (+ t3 5)]
        [t5 (+ t4 6)]
        [res (+ (+ b t5) 10)])
    (collect :scalar "res" res)))
""".strip(),
            params=[("i64", 5)],
            # a=15, b=15, t5 = 15 + 21 = 36, res = 15 + 36 + 10 = 61
            expected=[[61]],
            allow_unopt_reg_exhaustion=True,
        )
    )

    # =========================================================================
    # Stage 3 (Item 3 — Conjunctive Filter Splitting)
    # =========================================================================

    # 8. Mixed indexed + unindexed
    def proof_mixed_idx_unidx(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 1:
            errs.append(f"expected 1 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 1:
            errs.append(f"expected 1 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        if count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN) != 0:
            errs.append(f"expected 0 OP_INIT_DOMAIN_SPAN, got {count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN)}")
        if count_opcode(opt_impb, OP_LOAD_COLUMN) != 0:
            errs.append(f"expected 0 OP_LOAD_COLUMN, got {count_opcode(opt_impb, OP_LOAD_COLUMN)}")
        return errs

    exp_8 = sorted(n["id"] for n in nodes if n["idx_a"] >= 10 and n["unidx_c"] == 1)
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="08_conj_mixed_idx_unidx",
            title="Mixed indexed + unindexed (OP_INDEX_SCAN + OP_NODE_FILTER)",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (>= (attr u "idx_a") 10) (= (attr u "unidx_c") 1))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[exp_8],
            frontier_slots={0},
            proof=proof_mixed_idx_unidx,
        )
    )

    # 9a & 9b. 3-way flat & nested `and` (BETWEEN_CC + unindexed residual)
    def proof_between_plus_nf(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode_subop(opt_impb, OP_INDEX_SCAN, SUBOP_INDEX_SCAN_BETWEEN_CC) != 1:
            errs.append(
                f"expected 1 OP_INDEX_SCAN.between_cc, got {count_opcode_subop(opt_impb, OP_INDEX_SCAN, SUBOP_INDEX_SCAN_BETWEEN_CC)}"
            )
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 1:
            errs.append(f"expected 1 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 1:
            errs.append(f"expected 1 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        if count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN) != 0:
            errs.append(f"expected 0 OP_INIT_DOMAIN_SPAN, got {count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN)}")
        if count_opcode(opt_impb, OP_LOAD_COLUMN) != 0:
            errs.append(f"expected 0 OP_LOAD_COLUMN, got {count_opcode(opt_impb, OP_LOAD_COLUMN)}")
        return errs

    exp_9 = sorted(n["id"] for n in nodes if 10 <= n["idx_a"] <= 30 and n["unidx_c"] == 1)
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="09a_conj_3way_between_residual",
            title="3-way flat `and` (BETWEEN_CC + unindexed residual)",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (>= (attr u "idx_a") 10) (= (attr u "unidx_c") 1) (<= (attr u "idx_a") 30))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[exp_9],
            frontier_slots={0},
            proof=proof_between_plus_nf,
        )
    )
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="09b_conj_nested_and_between_residual",
            title="Nested `and` (BETWEEN_CC + unindexed residual)",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (and (>= (attr u "idx_a") 10) (= (attr u "unidx_c") 1)) (<= (attr u "idx_a") 30))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[exp_9],
            frontier_slots={0},
            proof=proof_between_plus_nf,
        )
    )

    # 10. Multi-index intersection (idx_a Permutation + idx_b ZoneMap -> 2x OP_INDEX_SCAN + OP_SET_OP.intersect)
    def proof_multi_index(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 2:
            errs.append(f"expected 2 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode_subop(opt_impb, OP_SET_OP, SUBOP_SET_OP_INTERSECT) != 1:
            errs.append(
                f"expected 1 OP_SET_OP.intersect, got {count_opcode_subop(opt_impb, OP_SET_OP, SUBOP_SET_OP_INTERSECT)}"
            )
        if count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN) != 0:
            errs.append(f"expected 0 OP_INIT_DOMAIN_SPAN, got {count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 0:
            errs.append(f"expected 0 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        if count_opcode(opt_impb, OP_LOAD_COLUMN) != 0:
            errs.append(f"expected 0 OP_LOAD_COLUMN, got {count_opcode(opt_impb, OP_LOAD_COLUMN)}")
        return errs

    exp_10 = sorted(n["id"] for n in nodes if n["idx_a"] == 20 and n["idx_b"] >= 100)
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="10_conj_multi_index_intersect",
            title="Multi-index intersection (Permutation + ZoneMap)",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (= (attr u "idx_a") 20) (>= (attr u "idx_b") 100))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[exp_10],
            frontier_slots={0},
            proof=proof_multi_index,
        )
    )

    # 11. Flipped comparisons -> OP_INDEX_SCAN.between_cc
    def proof_flipped_between(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode_subop(opt_impb, OP_INDEX_SCAN, SUBOP_INDEX_SCAN_BETWEEN_CC) != 1:
            errs.append(
                f"expected 1 OP_INDEX_SCAN.between_cc, got {count_opcode_subop(opt_impb, OP_INDEX_SCAN, SUBOP_INDEX_SCAN_BETWEEN_CC)}"
            )
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 1:
            errs.append(f"expected 1 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN) != 0:
            errs.append(f"expected 0 OP_INIT_DOMAIN_SPAN, got {count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 0:
            errs.append(f"expected 0 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        if count_opcode(opt_impb, OP_LOAD_COLUMN) != 0:
            errs.append(f"expected 0 OP_LOAD_COLUMN, got {count_opcode(opt_impb, OP_LOAD_COLUMN)}")
        return errs

    exp_11 = sorted(n["id"] for n in nodes if 10 <= n["idx_a"] <= 30)
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="11_conj_flipped_cmp_between",
            title="Flipped comparisons -> OP_INDEX_SCAN.between_cc",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (<= 10 (attr u "idx_a")) (>= 30 (attr u "idx_a")))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[exp_11],
            frontier_slots={0},
            proof=proof_flipped_between,
        )
    )

    # 12. Non-domain-all frontier (after walk :fwd "R") -> chained OP_NODE_FILTER, 0 OP_LOAD_COLUMN
    def proof_non_dom_all_chained(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 0:
            errs.append(f"expected 0 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 2:
            errs.append(f"expected 2 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        if count_opcode(opt_impb, OP_LOAD_COLUMN) != 0:
            errs.append(f"expected 0 OP_LOAD_COLUMN, got {count_opcode(opt_impb, OP_LOAD_COLUMN)}")
        return errs

    walk0 = walk_step({0})  # {1, 2, 3, 4, 5}
    exp_12 = sorted(
        uid for uid in walk0 if nodes[uid]["unidx_c"] is not None and nodes[uid]["unidx_c"] > 0 and nodes[uid]["idx_a"] < 40
    )
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="12_conj_non_domain_all_chained_nf",
            title="Non-domain-all frontier -> chained OP_NODE_FILTER, 0 OP_LOAD_COLUMN",
            query="""
(query
  (let ([s (seed "Node" 0)]
        [w (walk :fwd "R" s)]
        [f (node-filter w
             (lambda (u) (and (> (attr u "unidx_c") 0) (< (attr u "idx_a") 40))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[exp_12],
            frontier_slots={0},
            proof=proof_non_dom_all_chained,
        )
    )

    # 13a & 13b. Mixed indexed + complex general-vector predicate (or / cross-attr comparison)
    def proof_mixed_general_vec(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 1:
            errs.append(f"expected 1 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode_subop(opt_impb, OP_SET_OP, SUBOP_SET_OP_INTERSECT) != 1:
            errs.append(
                f"expected 1 OP_SET_OP.intersect, got {count_opcode_subop(opt_impb, OP_SET_OP, SUBOP_SET_OP_INTERSECT)}"
            )
        if count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN) != 0:
            errs.append(f"expected 0 OP_INIT_DOMAIN_SPAN, got {count_opcode(opt_impb, OP_INIT_DOMAIN_SPAN)}")
        return errs

    exp_13a = sorted(n["id"] for n in nodes if n["idx_a"] >= 10 and n["unidx_c"] in (1, 2))
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="13a_conj_mixed_idx_or_vec",
            title="Mixed indexed + general-vector `or` predicate",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (>= (attr u "idx_a") 10)
                              (or (= (attr u "unidx_c") 1) (= (attr u "unidx_c") 2)))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[exp_13a],
            frontier_slots={0},
            proof=proof_mixed_general_vec,
        )
    )

    exp_13b = sorted(n["id"] for n in nodes if n["idx_a"] >= 10 and n["idx_a"] == n["idx_b"])
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="13b_conj_mixed_idx_col_cmp",
            title="Mixed indexed + cross-attr comparison predicate",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (>= (attr u "idx_a") 10) (= (attr u "idx_a") (attr u "idx_b")))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[exp_13b],
            frontier_slots={0},
            proof=proof_mixed_general_vec,
        )
    )

    # 14a & 14b. Mixed indexed + constant-false (= 1 0) and null literal -> 3 words (0 OP_INDEX_SCAN)
    def proof_three_word_empty(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        words = unpack_code_words(opt_impb)
        if len(words) != 3:
            errs.append(f"expected 3 code words, got {len(words)}")
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 0:
            errs.append(f"expected 0 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode_subop(opt_impb, OP_FSEED, SUBOP_FSEED_EMPTY) != 1:
            errs.append(f"expected 1 OP_FSEED.empty, got {count_opcode_subop(opt_impb, OP_FSEED, SUBOP_FSEED_EMPTY)}")
        if count_opcode(opt_impb, OP_COLLECT) != 1:
            errs.append(f"expected 1 OP_COLLECT, got {count_opcode(opt_impb, OP_COLLECT)}")
        if count_opcode(opt_impb, OP_HALT) != 1:
            errs.append(f"expected 1 OP_HALT, got {count_opcode(opt_impb, OP_HALT)}")
        return errs

    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="14a_conj_const_false_3word",
            title="Mixed indexed + constant-false (= 1 0) -> 3-word collapse",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (>= (attr u "idx_a") 10) (= 1 0))))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[[]],
            frontier_slots={0},
            proof=proof_three_word_empty,
        )
    )
    cases.append(
        OptCase(
            stage="Stage 3 (Item 3)",
            case_id="14b_conj_null_literal_3word",
            title="Mixed indexed + null literal -> 3-word collapse",
            query="""
(query
  (let ([f (node-filter (domain-all "Node")
             (lambda (u) (and (>= (attr u "idx_a") 10) null)))])
    (collect :frontier-ids "hits" f)))
""".strip(),
            expected=[[]],
            frontier_slots={0},
            proof=proof_three_word_empty,
        )
    )

    # =========================================================================
    # Stage 4 (Item 4 — Morsel-Block Backward DCE)
    # =========================================================================

    # 15. Dead edge-stream (yield-frontier) before node-filter(1 == 0) -> 3 words (0 OP_WALK_MORSEL)
    def proof_dead_yield_morsel(opt_impb: bytes, unopt_impb: bytes | None) -> list[str]:
        errs = proof_three_word_empty(opt_impb, unopt_impb)
        if count_opcode(opt_impb, OP_WALK_MORSEL) != 0:
            errs.append(f"expected 0 OP_WALK_MORSEL, got {count_opcode(opt_impb, OP_WALK_MORSEL)}")
        if count_opcode(opt_impb, OP_MORSEL_COMMIT) != 0:
            errs.append(f"expected 0 OP_MORSEL_COMMIT, got {count_opcode(opt_impb, OP_MORSEL_COMMIT)}")
        if count_opcode(opt_impb, OP_MORSEL_END) != 0:
            errs.append(f"expected 0 OP_MORSEL_END, got {count_opcode(opt_impb, OP_MORSEL_END)}")
        if unopt_impb is not None and count_opcode(unopt_impb, OP_WALK_MORSEL) != 1:
            errs.append(f"unopt expected 1 OP_WALK_MORSEL, got {count_opcode(unopt_impb, OP_WALK_MORSEL)}")
        return errs

    cases.append(
        OptCase(
            stage="Stage 4 (Item 4)",
            case_id="15_morsel_dead_yield_3word",
            title="Dead yield-frontier edge-stream before (= 1 0) -> 3 words",
            query="""
(query
  (let ([outF (empty-frontier "Node")]
        [src  (seed "Node" 0)]
        [f    (edge-stream :fwd "R" src
                (lambda (u v e) (yield-frontier outF v)))]
        [g    (node-filter f (lambda (u) (= 1 0)))])
    (collect :frontier-ids "hits" g)))
""".strip(),
            expected=[[]],
            frontier_slots={0},
            proof=proof_dead_yield_morsel,
        )
    )

    # 16. Dead edge-stream (scatter-add) -> 0 OP_WALK_MORSEL, 0 OP_VEC_INIT
    def proof_dead_scatter_add(opt_impb: bytes, unopt_impb: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_WALK_MORSEL) != 0:
            errs.append(f"expected 0 OP_WALK_MORSEL, got {count_opcode(opt_impb, OP_WALK_MORSEL)}")
        if count_opcode(opt_impb, OP_MORSEL_COMMIT) != 0:
            errs.append(f"expected 0 OP_MORSEL_COMMIT, got {count_opcode(opt_impb, OP_MORSEL_COMMIT)}")
        if count_opcode(opt_impb, OP_MORSEL_END) != 0:
            errs.append(f"expected 0 OP_MORSEL_END, got {count_opcode(opt_impb, OP_MORSEL_END)}")
        if count_opcode(opt_impb, OP_VEC_INIT) != 0:
            errs.append(f"expected 0 OP_VEC_INIT, got {count_opcode(opt_impb, OP_VEC_INIT)}")
        if count_opcode(opt_impb, OP_LOAD_CONST) != 0:
            errs.append(f"expected 0 OP_LOAD_CONST, got {count_opcode(opt_impb, OP_LOAD_CONST)}")
        if unopt_impb is not None:
            if count_opcode(unopt_impb, OP_WALK_MORSEL) != 1:
                errs.append(f"unopt expected 1 OP_WALK_MORSEL, got {count_opcode(unopt_impb, OP_WALK_MORSEL)}")
            if count_opcode(unopt_impb, OP_VEC_INIT) < 1:
                errs.append(f"unopt expected >=1 OP_VEC_INIT, got {count_opcode(unopt_impb, OP_VEC_INIT)}")
        return errs

    cases.append(
        OptCase(
            stage="Stage 4 (Item 4)",
            case_id="16_morsel_dead_scatter_add",
            title="Dead scatter-add edge-stream -> 0 OP_WALK_MORSEL, 0 OP_VEC_INIT",
            query="""
(query
  (let ([lo       10]
        [src      (seed "Node" 0)]
        [deadAcc  (vec-fill "Node" f64 0.0)]
        [deadRes  (edge-stream :fwd "R" src
                    (lambda (u v e)
                      (where (>= (attr u "idx_a") lo))
                      (scatter-add deadAcc v (edge-attr e "w"))))]
        [liveAll  (domain-all "Node")])
    (collect :frontier-ids "live" liveAll)))
""".strip(),
            expected=[list(range(10))],
            frontier_slots={0},
            proof=proof_dead_scatter_add,
        )
    )

    # 17. Live edge-stream (yield-frontier + scatter-add) alongside dead edge-stream -> live kept, dead eliminated
    def proof_live_and_dead_morsels(opt_impb: bytes, unopt_impb: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_WALK_MORSEL) != 1:
            errs.append(f"expected 1 OP_WALK_MORSEL, got {count_opcode(opt_impb, OP_WALK_MORSEL)}")
        if count_opcode(opt_impb, OP_MORSEL_END) != 1:
            errs.append(f"expected 1 OP_MORSEL_END, got {count_opcode(opt_impb, OP_MORSEL_END)}")
        if count_opcode(opt_impb, OP_MORSEL_COMMIT) != 2:
            errs.append(f"expected 2 OP_MORSEL_COMMIT, got {count_opcode(opt_impb, OP_MORSEL_COMMIT)}")
        if unopt_impb is not None and count_opcode(unopt_impb, OP_WALK_MORSEL) != 2:
            errs.append(f"unopt expected 2 OP_WALK_MORSEL, got {count_opcode(unopt_impb, OP_WALK_MORSEL)}")
        return errs

    exp_17_ids: set[int] = set()
    exp_17_weights = [0.0] * 10
    for src, tgt, weight in ds["edges"]:
        if nodes[src]["idx_a"] >= 20:
            exp_17_ids.add(tgt)
            exp_17_weights[tgt] += weight

    cases.append(
        OptCase(
            stage="Stage 4 (Item 4)",
            case_id="17_morsel_live_and_dead",
            title="Live (yield+scatter-add) + dead edge-stream -> live kept, dead eliminated",
            query="""
(query
  (let ([unusedConst (+ 111 222)]
        [lo          20]
        [src         (domain-all "Node")]
        [deadOut     (empty-frontier "Node")]
        [deadMorsel  (edge-stream :fwd "R" src
                       (lambda (u v e) (yield-frontier deadOut v)))]
        [liveOut     (empty-frontier "Node")]
        [liveAcc     (vec-fill "Node" f64 0.0)]
        [liveMorsel  (edge-stream :fwd "R" src
                       (lambda (u v e)
                         (where (>= (attr u "idx_a") lo))
                         (yield-frontier liveOut v)
                         (scatter-add liveAcc v (edge-attr e "w"))))])
    (collect :frontier-ids "hits" liveOut)
    (collect :vec "weights" liveAcc)))
""".strip(),
            expected=[sorted(exp_17_ids), exp_17_weights],
            frontier_slots={0},
            proof=proof_live_and_dead_morsels,
        )
    )

    # 18. empty-frontier mutated in-place by yield-frontier then node-filter -> live morsel preserved
    def proof_mutated_empty_frontier(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_WALK_MORSEL) != 1:
            errs.append(f"expected 1 OP_WALK_MORSEL, got {count_opcode(opt_impb, OP_WALK_MORSEL)}")
        if count_opcode(opt_impb, OP_MORSEL_COMMIT) != 1:
            errs.append(f"expected 1 OP_MORSEL_COMMIT, got {count_opcode(opt_impb, OP_MORSEL_COMMIT)}")
        if count_opcode(opt_impb, OP_MORSEL_END) != 1:
            errs.append(f"expected 1 OP_MORSEL_END, got {count_opcode(opt_impb, OP_MORSEL_END)}")
        return errs

    exp_18 = sorted(v for v, _w in adj[0] if nodes[v]["idx_a"] >= 20)
    cases.append(
        OptCase(
            stage="Stage 4 (Item 4)",
            case_id="18_morsel_mutated_empty_frontier",
            title="In-place mutated empty-frontier -> node-filter preserves live morsel",
            query="""
(query
  (let ([outF (empty-frontier "Node")])
    (edge-stream :fwd "R" (seed "Node" 0)
      (lambda (u v e) (yield-frontier outF v)))
    (collect :frontier-ids "hits"
      (node-filter outF (lambda (u) (>= (attr u "idx_a") 20))))))
""".strip(),
            expected=[exp_18],
            frontier_slots={0},
            proof=proof_mutated_empty_frontier,
        )
    )

    # =========================================================================
    # Stage 4b (Item 5 — Walk + Filter Fusion)
    # =========================================================================
    rev_adj = ds["rev_adj"]

    # 19. Forward walk + filter fused into OP_WALK_MORSEL (0 OP_WALK, 0 OP_NODE_FILTER)
    def proof_walk_filter_fwd_fused(opt_impb: bytes, unopt_impb: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_WALK_MORSEL) != 1:
            errs.append(f"expected 1 OP_WALK_MORSEL, got {count_opcode(opt_impb, OP_WALK_MORSEL)}")
        if count_opcode(opt_impb, OP_WALK) != 0:
            errs.append(f"expected 0 OP_WALK, got {count_opcode(opt_impb, OP_WALK)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 0:
            errs.append(f"expected 0 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        if unopt_impb is not None and count_opcode(unopt_impb, OP_WALK) != 1:
            errs.append(f"unopt expected 1 OP_WALK, got {count_opcode(unopt_impb, OP_WALK)}")
        return errs

    exp_19 = sorted(v for v, _w in adj[0] if nodes[v]["idx_a"] >= 20)
    cases.append(
        OptCase(
            stage="Stage 4b (Item 5)",
            case_id="19_walk_filter_fwd_fused",
            title="Forward walk + filter fused -> OP_WALK_MORSEL (0 OP_WALK, 0 OP_NODE_FILTER)",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter (walk :fwd "R" (seed "Node" 0)) "idx_a" ">=" 20)))
""".strip(),
            expected=[exp_19],
            frontier_slots={0},
            proof=proof_walk_filter_fwd_fused,
        )
    )

    # 20. Reverse walk + lambda flipped comparison fused into OP_WALK_MORSEL (subop=1, 0 OP_WALK)
    def proof_walk_filter_rev_fused(opt_impb: bytes, unopt_impb: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_WALK_MORSEL) != 1:
            errs.append(f"expected 1 OP_WALK_MORSEL, got {count_opcode(opt_impb, OP_WALK_MORSEL)}")
        if count_opcode_subop(opt_impb, OP_WALK_MORSEL, SUBOP_WALK_MORSEL_REV) != 1:
            errs.append(
                f"expected 1 OP_WALK_MORSEL(subop=1 rev), got {count_opcode_subop(opt_impb, OP_WALK_MORSEL, SUBOP_WALK_MORSEL_REV)}"
            )
        if count_opcode(opt_impb, OP_WALK) != 0:
            errs.append(f"expected 0 OP_WALK, got {count_opcode(opt_impb, OP_WALK)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 0:
            errs.append(f"expected 0 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        if unopt_impb is not None and count_opcode(unopt_impb, OP_WALK) != 1:
            errs.append(f"unopt expected 1 OP_WALK, got {count_opcode(unopt_impb, OP_WALK)}")
        return errs

    exp_20 = sorted(u for u, _w in rev_adj[5] if 10 <= nodes[u]["idx_a"])
    cases.append(
        OptCase(
            stage="Stage 4b (Item 5)",
            case_id="20_walk_filter_rev_fused",
            title="Reverse walk + lambda flipped cmp fused -> OP_WALK_MORSEL(sub=1)",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter (walk :rev "R" (seed "Node" 5))
      (lambda (u) (<= 10 (attr u "idx_a"))))))
""".strip(),
            expected=[exp_20],
            frontier_slots={0},
            proof=proof_walk_filter_rev_fused,
        )
    )

    # 21. Forward walk + nullable 3VL != 99 fused into OP_WALK_MORSEL (NULL nodes excluded)
    def proof_walk_filter_nullable_3vl(opt_impb: bytes, _unopt_impb: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_WALK_MORSEL) != 1:
            errs.append(f"expected 1 OP_WALK_MORSEL, got {count_opcode(opt_impb, OP_WALK_MORSEL)}")
        if count_opcode(opt_impb, OP_WALK) != 0:
            errs.append(f"expected 0 OP_WALK, got {count_opcode(opt_impb, OP_WALK)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 0:
            errs.append(f"expected 0 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        return errs

    exp_21 = sorted(
        v for v, _w in adj[0] if nodes[v]["unidx_c"] is not None and nodes[v]["unidx_c"] != 99
    )
    cases.append(
        OptCase(
            stage="Stage 4b (Item 5)",
            case_id="21_walk_filter_nullable_3vl",
            title="Forward walk + nullable 3VL != 99 fused -> OP_WALK_MORSEL (NULLs excluded)",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter (walk :fwd "R" (seed "Node" 0)) "unidx_c" "!=" 99)))
""".strip(),
            expected=[exp_21],
            frontier_slots={0},
            proof=proof_walk_filter_nullable_3vl,
        )
    )

    # 22. Fused walk+filter followed by const-false (= 1 0) -> 3-word DCE collapse (0 OP_WALK_MORSEL, 0 OP_WALK)
    def proof_walk_filter_fused_dce_3word(opt_impb: bytes, _unopt_impb: bytes | None) -> list[str]:
        errs = proof_three_word_empty(opt_impb, _unopt_impb)
        if count_opcode(opt_impb, OP_WALK_MORSEL) != 0:
            errs.append(f"expected 0 OP_WALK_MORSEL, got {count_opcode(opt_impb, OP_WALK_MORSEL)}")
        if count_opcode(opt_impb, OP_WALK) != 0:
            errs.append(f"expected 0 OP_WALK, got {count_opcode(opt_impb, OP_WALK)}")
        return errs

    cases.append(
        OptCase(
            stage="Stage 4b (Item 5)",
            case_id="22_walk_filter_fused_dce_3word",
            title="Fused walk+filter + (= 1 0) -> 3-word DCE collapse (0 OP_WALK_MORSEL)",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter
      (node-filter (walk :fwd "R" (seed "Node" 0)) "idx_a" ">" 10)
      (lambda (u) (= 1 0)))))
""".strip(),
            expected=[[]],
            frontier_slots={0},
            proof=proof_walk_filter_fused_dce_3word,
        )
    )

    # =========================================================================
    # Stage 4c (Item 6 — Advisory Cost-Based Stats & Poisoned-Stats Adversarial)
    # =========================================================================

    # 23. High selectivity (idx_a >= 10, sel=80/90=0.89 > 0.50) skips index scan
    def proof_cost_high_sel_skips_index(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 0:
            errs.append(f"expected 0 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 1:
            errs.append(f"expected 1 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        return errs

    exp_23 = sorted(n["id"] for n in nodes if n["idx_a"] >= 10)
    cases.append(
        OptCase(
            stage="Stage 4c (Item 6)",
            case_id="23_cost_high_sel_skips_index",
            title="High selectivity (sel=0.89 > 0.50) skips OP_INDEX_SCAN -> OP_NODE_FILTER",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter (domain-all "Node") "idx_a" ">=" 10)))
""".strip(),
            expected=[exp_23],
            frontier_slots={0},
            proof=proof_cost_high_sel_skips_index,
            snapshot_key="stats",
        )
    )

    # 24. Low selectivity (idx_a >= 70, sel=20/90=0.22 <= 0.50) keeps index scan
    def proof_cost_low_sel_keeps_index(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 1:
            errs.append(f"expected 1 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 0:
            errs.append(f"expected 0 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        return errs

    exp_24 = sorted(n["id"] for n in nodes if n["idx_a"] >= 70)
    cases.append(
        OptCase(
            stage="Stage 4c (Item 6)",
            case_id="24_cost_low_sel_keeps_index",
            title="Low selectivity (sel=0.22 <= 0.50) keeps OP_INDEX_SCAN (0 OP_NODE_FILTER)",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter (domain-all "Node") "idx_a" ">=" 70)))
""".strip(),
            expected=[exp_24],
            frontier_slots={0},
            proof=proof_cost_low_sel_keeps_index,
            snapshot_key="stats",
        )
    )

    # 25. Conjunct reordering: idx_a >= 10 (sel=0.89) demoted & ordered AFTER unidx_c = 1 (sel=0.33)
    def proof_cost_conjunct_reorder(opt_impb: bytes, _unopt: bytes | None) -> list[str]:
        errs = []
        if count_opcode(opt_impb, OP_INDEX_SCAN) != 0:
            errs.append(f"expected 0 OP_INDEX_SCAN, got {count_opcode(opt_impb, OP_INDEX_SCAN)}")
        if count_opcode(opt_impb, OP_NODE_FILTER) != 2:
            errs.append(f"expected 2 OP_NODE_FILTER, got {count_opcode(opt_impb, OP_NODE_FILTER)}")
        attr_order = node_filter_attr_ids(opt_impb)
        if attr_order != [2, 0]:
            errs.append(f"expected OP_NODE_FILTER attr_id order [2 (unidx_c), 0 (idx_a)], got {attr_order}")
        return errs

    exp_25 = sorted(n["id"] for n in nodes if n["idx_a"] >= 10 and n["unidx_c"] == 1)
    cases.append(
        OptCase(
            stage="Stage 4c (Item 6)",
            case_id="25_cost_conjunct_reorder",
            title="Conjunct reorder: unidx_c=1 (sel=0.33) before demoted idx_a>=10 (sel=0.89)",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter (domain-all "Node")
      (lambda (u) (and (>= (attr u "idx_a") 10) (= (attr u "unidx_c") 1))))))
""".strip(),
            expected=[exp_25],
            frontier_slots={0},
            proof=proof_cost_conjunct_reorder,
            snapshot_key="stats",
        )
    )

    # 26. Poisoned stats: disjoint range [5000, 6000] must NEVER prune actual [0..90] rows to empty
    exp_26 = sorted(n["id"] for n in nodes if n["idx_a"] <= 50)
    cases.append(
        OptCase(
            stage="Stage 4c (Item 6)",
            case_id="26_poisoned_stats_disjoint_range",
            title="Poisoned disjoint stats [5000,6000] never prunes idx_a <= 50 to empty",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter (domain-all "Node") "idx_a" "<=" 50)))
""".strip(),
            expected=[exp_26],
            frontier_slots={0},
            snapshot_key="poisoned",
        )
    )

    # 27. Malformed JSON ({bad_json) & inverted stats (min=100 > max=10, ndv=0) -> zero exceptions, 4-way parity
    exp_27 = sorted(n["id"] for n in nodes if n["idx_b"] >= 200 and n["unidx_c"] == 1)
    cases.append(
        OptCase(
            stage="Stage 4c (Item 6)",
            case_id="27_malformed_and_inverted_stats",
            title="Malformed JSON + inverted stats (min>max, ndv=0) -> graceful fallback",
            query="""
(query
  (collect :frontier-ids "hits"
    (node-filter (domain-all "Node")
      (lambda (u) (and (>= (attr u "idx_b") 200) (= (attr u "unidx_c") 1))))))
""".strip(),
            expected=[exp_27],
            frontier_slots={0},
            snapshot_key="poisoned",
        )
    )

    return cases


# ---------------------------------------------------------------------------
# Stage 5: Exhaustive 2^7 (0..127) OptFlags Sweep Cases
# ---------------------------------------------------------------------------
def build_stage5_sweep_cases(ds: dict) -> list[OptCase]:
    nodes = ds["nodes"]
    edges = ds["edges"]

    # Q1: CSE + Conjunctive Split + Index Pushdown + DCE
    # Duplicate load-node-attr + mixed indexed/unindexed conjunctive filter + dead let binding
    sum_idx_a = sum(n["idx_a"] for n in nodes)  # 275 -> 2*275 = 550.0
    exp_q1_hits = sorted(n["id"] for n in nodes if n["idx_a"] >= 20 and n["unidx_c"] == 1)
    q1 = OptCase(
        stage="Stage 5 (2^7 Sweep)",
        case_id="S5_Q1_cse_conj_idx_dce",
        title="Q1: CSE + Conjunctive Split + Index Pushdown + DCE (0..127)",
        query="""
(query
  (let ([deadConst (+ 111 222)]
        [vSum (+ (load-node-attr "Node" "idx_a") (load-node-attr "Node" "idx_a"))]
        [total (reduce :sum vSum)]
        [f (node-filter (domain-all "Node")
             (lambda (u) (and (>= (attr u "idx_a") 20) (= (attr u "unidx_c") 1))))])
    (collect :frontier-ids "hits" f)
    (collect :scalar "total" total)))
""".strip(),
        expected=[exp_q1_hits, [float(2 * sum_idx_a)]],
        frontier_slots={0},
    )

    # Q2: Morsel DCE + Index Pushdown + Register Reuse
    # Live edge-stream (yield-frontier) + dead edge-stream (scatter-add) + dead constant
    exp_q2_hits = sorted({tgt for src, tgt, _w in edges if nodes[src]["idx_a"] >= 20})
    q2 = OptCase(
        stage="Stage 5 (2^7 Sweep)",
        case_id="S5_Q2_morsel_dce_idx_reuse",
        title="Q2: Morsel DCE + Index Pushdown + Register Reuse (0..127)",
        query="""
(query
  (let ([deadConst (+ 111 222)]
        [src (node-filter (domain-all "Node") (lambda (u) (>= (attr u "idx_a") 20)))]
        [deadAcc (vec-fill "Node" f64 0.0)]
        [deadMorsel (edge-stream :fwd "R" src
                      (lambda (u v e)
                        (scatter-add deadAcc v (edge-attr e "w"))))]
        [liveOut (empty-frontier "Node")]
        [liveMorsel (edge-stream :fwd "R" src
                      (lambda (u v e)
                        (yield-frontier liveOut v)))])
    (collect :frontier-ids "hits" liveOut)))
""".strip(),
        expected=[exp_q2_hits],
        frontier_slots={0},
    )

    # Q3: 3VL null + BETWEEN + flipped comparison + CSE (duplicate consts)
    exp_q3_hits = sorted(
        n["id"]
        for n in nodes
        if 20 <= n["idx_a"] <= 60 and n["unidx_c"] is not None and n["unidx_c"] != 2
    )
    q3 = OptCase(
        stage="Stage 5 (2^7 Sweep)",
        case_id="S5_Q3_3vl_between_flipped_cse",
        title="Q3: 3VL null + BETWEEN + flipped cmp + CSE (0..127)",
        query="""
(query
  (let ([c1 20]
        [c2 20]
        [c3 60]
        [c4 60]
        [span (+ (+ c1 c2) (+ c3 c4))]
        [f (node-filter (domain-all "Node")
             (lambda (u)
               (and (<= 20 (attr u "idx_a"))
                    (>= 60 (attr u "idx_a"))
                    (!= (attr u "unidx_c") 2))))])
    (collect :frontier-ids "hits" f)
    (collect :scalar "span" span)))
""".strip(),
        expected=[exp_q3_hits, [160]],
        frontier_slots={0},
    )

    # Q4: Walk + Filter Fusion + Dead let binding + Duplicate consts (0..127)
    adj = ds["adj"]
    exp_q4_hits = sorted(v for v, _w in adj[0] if nodes[v]["idx_a"] >= 20)
    q4 = OptCase(
        stage="Stage 5 (2^7 Sweep)",
        case_id="S5_Q4_walk_filter_fusion_dce",
        title="Q4: Walk + Filter Fusion + Dead let + Dup consts (0..127)",
        query="""
(query
  (let ([deadConst (+ 111 222)]
        [c1 20]
        [c2 20]
        [bonus (+ c1 c2)]
        [f (node-filter (walk :fwd "R" (seed "Node" 0)) "idx_a" ">=" 20)])
    (collect :frontier-ids "hits" f)
    (collect :scalar "bonus" bonus)))
""".strip(),
        expected=[exp_q4_hits, [40]],
        frontier_slots={0},
    )

    # Q5: Cost-Based Planning (Bit 6) + Conjunctive Split + Index Pushdown + CSE + DCE (0..127) on stats_snap.imps
    exp_q5_hits = sorted(n["id"] for n in nodes if n["idx_a"] >= 10 and n["unidx_c"] == 1)
    q5 = OptCase(
        stage="Stage 5 (2^7 Sweep)",
        case_id="S5_Q5_cost_based_stats_sweep",
        title="Q5: Cost-Based Stats (Bit 6) + Conj Split + CSE + DCE (0..127)",
        query="""
(query
  (let ([deadConst (+ 111 222)]
        [c1 10]
        [c2 10]
        [bonus (+ c1 c2)]
        [f (node-filter (domain-all "Node")
             (lambda (u) (and (>= (attr u "idx_a") 10) (= (attr u "unidx_c") 1))))])
    (collect :frontier-ids "hits" f)
    (collect :scalar "bonus" bonus)))
""".strip(),
        expected=[exp_q5_hits, [20]],
        frontier_slots={0},
        snapshot_key="stats",
    )

    return [q1, q2, q3, q4, q5]


# ---------------------------------------------------------------------------
# Main Suite Runner
# ---------------------------------------------------------------------------
def main() -> int:
    t0 = time.monotonic()
    cli = _find_cli_bin()
    cpp_lib = _find_cpp_lib("build_on")
    cpp = CppEngine(cpp_lib)

    print("===========================================================================")
    print(" ImpulseVM v0.11 Compiler Optimization Wave Parity Suite (Items 1-6 + 2^7)")
    print("===========================================================================")

    with tempfile.TemporaryDirectory(prefix="impulse_opt_wave_") as td:
        tmp_dir = Path(td)
        snap_paths, ds = build_snapshot_via_cli(cli, tmp_dir)
        cases = build_cases(ds)
        sweep_cases = build_stage5_sweep_cases(ds)
        case_r_chain = next(c for c in cases if c.case_id == "01_scalar_r_chain_18")
        case_cost_high = next(c for c in cases if c.case_id == "23_cost_high_sel_skips_index")
        mask_no_cost = OPT_DEFAULT & ~OPT_COST_BASED_PLANNING
        extra_flag_jobs = [
            (case_r_chain, OPT_NONE),
            (case_r_chain, OPT_REGISTER_REUSE),
            (case_cost_high, mask_no_cost),
        ]

        t_java0 = time.monotonic()
        java_results = run_java_batch(snap_paths, cases, sweep_cases, extra_flag_jobs, tmp_dir)
        t_java = time.monotonic() - t_java0

        snaps = {k: cpp.open_snapshot(p) for k, p in snap_paths.items()}
        passed = 0
        failed = 0
        validated_count = 0
        byte_exact_count = 0
        sweep_masks_checked = 0
        sweep_masks_passed = 0
        sweep_byte_exact = 0
        current_stage = None

        try:
            # -----------------------------------------------------------------
            # Stages 1-4c
            # -----------------------------------------------------------------
            for c in cases:
                if c.stage != current_stage:
                    current_stage = c.stage
                    print(f"\n--- {current_stage} ---")

                snap = snaps[c.snapshot_key]
                c_opt = cpp.compile_and_exec(c.query, snap, True, c.params)
                c_unopt = cpp.compile_and_exec(c.query, snap, False, c.params)
                j_opt = java_results[(c.case_id, OPT_DEFAULT)]
                j_unopt = java_results[(c.case_id, OPT_NONE)]

                errs: list[str] = []

                # 1. Both opt-ON engines must compile, validate, and execute cleanly
                for label, res in (("C++ opt=True", c_opt), ("Java opt=True", j_opt)):
                    if res["status"] != "ok":
                        errs.append(f"{label} compile failed: {res.get('error')}")
                    else:
                        if res["val_status"] != IMPULSE_VM_OK:
                            errs.append(f"{label} validate failed: status={res['val_status']} pc={res['val_bad_pc']}")
                        else:
                            validated_count += 1
                        if res["vm_status"] != IMPULSE_VM_OK:
                            errs.append(f"{label} VM execute failed: status={res['vm_status']}")

                # Validate Java opt-ON .impb with C++ impulse_vm_validate as well
                if j_opt["status"] == "ok":
                    jv_st, jv_pc = cpp.validate(j_opt["impb"])
                    if jv_st != IMPULSE_VM_OK:
                        errs.append(f"C++ impulse_vm_validate rejected Java opt=True .impb: status={jv_st} pc={jv_pc}")

                # 2. Byte-exact .impb parity: C++ opt=True == Java opt=True
                impb_exact = False
                if c_opt["status"] == "ok" and j_opt["status"] == "ok":
                    if c_opt["impb"] == j_opt["impb"]:
                        impb_exact = True
                        byte_exact_count += 1
                    else:
                        errs.append(
                            "BYTE-EXACT .impb DIVERGENCE (C++ opt=True != Java opt=True):\n"
                            + format_impb_diff(c_opt["impb"], j_opt["impb"])
                        )

                # 3. Execution parity on opt=True vs expected
                if c_opt["status"] == "ok" and c_opt["vm_status"] == IMPULSE_VM_OK:
                    c_opt_norm = normalize_outputs(c_opt["outputs"], c.frontier_slots)
                    if not outputs_equal(c_opt_norm, c.expected):
                        errs.append(f"C++ opt=True output mismatch: got {c_opt_norm}, expected {c.expected}")
                if j_opt["status"] == "ok" and j_opt["vm_status"] == IMPULSE_VM_OK:
                    j_opt_norm = normalize_outputs(j_opt["outputs"], c.frontier_slots)
                    if not outputs_equal(j_opt_norm, c.expected):
                        errs.append(f"Java opt=True output mismatch: got {j_opt_norm}, expected {c.expected}")

                # 4. opt=False validation & execution parity (or expected register exhaustion on high-pressure cases)
                unopt_mode = "4-way"
                for label, res in (("C++ opt=False", c_unopt), ("Java opt=False", j_unopt)):
                    if res["status"] != "ok":
                        if c.allow_unopt_reg_exhaustion and "REGISTER_EXHAUSTION" in res.get("error", ""):
                            unopt_mode = "opt-ON-only (unopt reg-exhausted)"
                        else:
                            errs.append(f"{label} unexpected compile error: {res.get('error')}")
                    else:
                        if res["val_status"] != IMPULSE_VM_OK:
                            errs.append(f"{label} validate failed: status={res['val_status']} pc={res['val_bad_pc']}")
                        else:
                            validated_count += 1
                        if res["vm_status"] != IMPULSE_VM_OK:
                            errs.append(f"{label} VM execute failed: status={res['vm_status']}")
                        else:
                            norm = normalize_outputs(res["outputs"], c.frontier_slots)
                            if not outputs_equal(norm, c.expected):
                                errs.append(f"{label} output mismatch: got {norm}, expected {c.expected}")

                # 5. Opcode proofs on opt=True .impb
                if c.proof is not None and c_opt["status"] == "ok":
                    unopt_bytes = c_unopt["impb"] if c_unopt["status"] == "ok" else None
                    for perr in c.proof(c_opt["impb"], unopt_bytes):
                        errs.append(f"opcode proof failed: {perr}")

                # 5b. For 23_cost_high_sel_skips_index, verify OPT_DEFAULT & ~OPT_COST_BASED_PLANNING emits OP_INDEX_SCAN == 1
                if c.case_id == "23_cost_high_sel_skips_index":
                    c_nc = cpp.compile_and_exec_flags(c.query, snap, mask_no_cost, c.params)
                    j_nc = java_results[(c.case_id, mask_no_cost)]
                    for label, res in (("C++ no_cost", c_nc), ("Java no_cost", j_nc)):
                        if res["status"] != "ok":
                            errs.append(f"{label} compile failed: {res.get('error')}")
                        else:
                            if res["val_status"] != IMPULSE_VM_OK:
                                errs.append(f"{label} validate failed: status={res['val_status']} pc={res['val_bad_pc']}")
                            else:
                                validated_count += 1
                            if res["vm_status"] != IMPULSE_VM_OK:
                                errs.append(f"{label} VM execute failed: status={res['vm_status']}")
                            else:
                                norm = normalize_outputs(res["outputs"], c.frontier_slots)
                                if not outputs_equal(norm, c.expected):
                                    errs.append(f"{label} output mismatch: got {norm}, expected {c.expected}")
                    if j_nc["status"] == "ok":
                        jv_st, jv_pc = cpp.validate(j_nc["impb"])
                        if jv_st != IMPULSE_VM_OK:
                            errs.append(f"C++ impulse_vm_validate rejected Java no_cost .impb: status={jv_st} pc={jv_pc}")
                    if c_nc["status"] == "ok" and j_nc["status"] == "ok":
                        if c_nc["impb"] != j_nc["impb"]:
                            errs.append(
                                "BYTE-EXACT .impb DIVERGENCE (no_cost C++ != Java):\n"
                                + format_impb_diff(c_nc["impb"], j_nc["impb"])
                            )
                        if count_opcode(c_nc["impb"], OP_INDEX_SCAN) != 1:
                            errs.append(
                                f"no_cost expected 1 OP_INDEX_SCAN, got {count_opcode(c_nc['impb'], OP_INDEX_SCAN)}"
                            )

                if errs:
                    failed += 1
                    print(f"  [FAIL] {c.case_id}: {c.title}")
                    for e in errs:
                        print(f"         -> {e}")
                else:
                    passed += 1
                    n_words = len(unpack_code_words(c_opt["impb"]))
                    print(
                        f"  [PASS] {c.case_id:<36s} ({n_words:2d}w, impb_exact={impb_exact}, {unopt_mode})"
                    )

            # -----------------------------------------------------------------
            # Stage 5: Exhaustive 2^7 (0..127) 64-bit OptFlags Sweep
            # -----------------------------------------------------------------
            print("\n--- Stage 5 (Exhaustive 2^7 = 128 OptFlags Sweep) ---")
            for sc in sweep_cases:
                sc_snap = snaps[sc.snapshot_key]
                sc_errs: list[str] = []
                sc_exact = 0
                distinct_impbs: set[bytes] = set()
                for mask in range(128):
                    sweep_masks_checked += 1
                    c_res = cpp.compile_and_exec_flags(sc.query, sc_snap, mask, sc.params)
                    j_res = java_results[(sc.case_id, mask)]
                    m_errs: list[str] = []

                    for label, res in ((f"C++ mask=0x{mask:02x}", c_res), (f"Java mask=0x{mask:02x}", j_res)):
                        if res["status"] != "ok":
                            m_errs.append(f"{label} compile failed: {res.get('error')}")
                        else:
                            if res["val_status"] != IMPULSE_VM_OK:
                                m_errs.append(
                                    f"{label} validate failed: status={res['val_status']} pc={res['val_bad_pc']}"
                                )
                            else:
                                validated_count += 1
                            if res["vm_status"] != IMPULSE_VM_OK:
                                m_errs.append(f"{label} VM execute failed: status={res['vm_status']}")

                    if j_res["status"] == "ok":
                        jv_st, jv_pc = cpp.validate(j_res["impb"])
                        if jv_st != IMPULSE_VM_OK:
                            m_errs.append(
                                f"C++ impulse_vm_validate rejected Java mask=0x{mask:02x} .impb: status={jv_st} pc={jv_pc}"
                            )

                    if c_res["status"] == "ok" and j_res["status"] == "ok":
                        distinct_impbs.add(c_res["impb"])
                        if c_res["impb"] == j_res["impb"]:
                            sc_exact += 1
                            sweep_byte_exact += 1
                        else:
                            m_errs.append(
                                f"BYTE-EXACT .impb DIVERGENCE at mask=0x{mask:02x} ({mask:07b}):\n"
                                + format_impb_diff(c_res["impb"], j_res["impb"])
                            )

                    if c_res["status"] == "ok" and c_res["vm_status"] == IMPULSE_VM_OK:
                        c_norm = normalize_outputs(c_res["outputs"], sc.frontier_slots)
                        if not outputs_equal(c_norm, sc.expected):
                            m_errs.append(f"C++ mask=0x{mask:02x} output mismatch: got {c_norm}, expected {sc.expected}")
                    if j_res["status"] == "ok" and j_res["vm_status"] == IMPULSE_VM_OK:
                        j_norm = normalize_outputs(j_res["outputs"], sc.frontier_slots)
                        if not outputs_equal(j_norm, sc.expected):
                            m_errs.append(f"Java mask=0x{mask:02x} output mismatch: got {j_norm}, expected {sc.expected}")

                    if not m_errs:
                        sweep_masks_passed += 1
                    else:
                        if len(sc_errs) < 5:
                            sc_errs.extend(m_errs)
                        elif len(sc_errs) == 5:
                            sc_errs.append("... (additional mask failures truncated)")

                if sc_errs:
                    failed += 1
                    print(f"  [FAIL] {sc.case_id}: {sc.title}")
                    for e in sc_errs:
                        print(f"         -> {e}")
                else:
                    passed += 1
                    byte_exact_count += 1
                    print(
                        f"  [PASS] {sc.case_id:<36s} (128/128 masks, impb_exact={sc_exact}/128, {len(distinct_impbs)} distinct .impb)"
                    )

            # Explicit OPT_NONE (m=0) vs OPT_REGISTER_REUSE (m=1) check on 01_scalar_r_chain_18
            r_errs: list[str] = []
            r_snap = snaps[case_r_chain.snapshot_key]
            c_m0 = cpp.compile_and_exec_flags(case_r_chain.query, r_snap, OPT_NONE, case_r_chain.params)
            j_m0 = java_results[(case_r_chain.case_id, OPT_NONE)]
            for label, res in (("C++ m=0", c_m0), ("Java m=0", j_m0)):
                if res["status"] == "ok":
                    r_errs.append(f"{label} unexpectedly compiled (expected REGISTER_EXHAUSTION)")
                elif "REGISTER_EXHAUSTION" not in res.get("error", ""):
                    r_errs.append(f"{label} failed with unexpected error (expected REGISTER_EXHAUSTION): {res.get('error')}")

            c_m1 = cpp.compile_and_exec_flags(case_r_chain.query, r_snap, OPT_REGISTER_REUSE, case_r_chain.params)
            j_m1 = java_results[(case_r_chain.case_id, OPT_REGISTER_REUSE)]
            for label, res in (("C++ m=1", c_m1), ("Java m=1", j_m1)):
                if res["status"] != "ok":
                    r_errs.append(f"{label} compile failed: {res.get('error')}")
                else:
                    if res["val_status"] != IMPULSE_VM_OK:
                        r_errs.append(f"{label} validate failed: status={res['val_status']} pc={res['val_bad_pc']}")
                    else:
                        validated_count += 1
                    if res["vm_status"] != IMPULSE_VM_OK:
                        r_errs.append(f"{label} VM execute failed: status={res['vm_status']}")
                    else:
                        norm = normalize_outputs(res["outputs"], case_r_chain.frontier_slots)
                        if not outputs_equal(norm, case_r_chain.expected):
                            r_errs.append(f"{label} output mismatch: got {norm}, expected {case_r_chain.expected}")
            if j_m1["status"] == "ok":
                jv_st, jv_pc = cpp.validate(j_m1["impb"])
                if jv_st != IMPULSE_VM_OK:
                    r_errs.append(f"C++ impulse_vm_validate rejected Java m=1 .impb: status={jv_st} pc={jv_pc}")
            if c_m1["status"] == "ok" and j_m1["status"] == "ok":
                if c_m1["impb"] != j_m1["impb"]:
                    r_errs.append(
                        "BYTE-EXACT .impb DIVERGENCE (01_scalar_r_chain_18 m=1):\n"
                        + format_impb_diff(c_m1["impb"], j_m1["impb"])
                    )

            if r_errs:
                failed += 1
                print("  [FAIL] S5_r_chain_m0_vs_m1: 01_scalar_r_chain_18 (OPT_NONE fails, OPT_REGISTER_REUSE passes)")
                for e in r_errs:
                    print(f"         -> {e}")
            else:
                passed += 1
                byte_exact_count += 1
                n_words = len(unpack_code_words(c_m1["impb"]))
                print(
                    f"  [PASS] {'S5_r_chain_m0_vs_m1':<36s} (m=0 REGISTER_EXHAUSTION, m=1 {n_words:2d}w impb_exact=True)"
                )
        finally:
            for s in snaps.values():
                cpp.close_snapshot(s)

    total_cases = len(cases) + len(sweep_cases) + 1
    elapsed = time.monotonic() - t0
    print("\n===========================================================================")
    print(
        f"Compiler Opt Wave Parity Result: {passed}/{total_cases} passed, {failed} failed "
        f"| byte-exact={byte_exact_count}/{total_cases} "
        f"| sweep_masks={sweep_masks_passed}/{sweep_masks_checked} (byte-exact={sweep_byte_exact}/{sweep_masks_checked}) "
        f"| validated={validated_count} "
        f"| total={elapsed:.2f}s (java_batch={t_java:.2f}s)"
    )
    print("===========================================================================")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

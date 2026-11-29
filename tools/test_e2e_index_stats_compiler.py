#!/usr/bin/env python3
"""
E2E Index, Statistics, Transmute, & Compiler Optimization Verification Suite.

Exercises the full vertical slice using the official `impulse-graph` CLI and
the C++20 `libimpulse_graph` C-ABI:
  - Stage A: Official CLI snapshot build, validate, stats, secondary index add
             (permutation + zonemap), CSC transmute (--add-csc / --drop-csc /
             --infer-multiplicity), and C-ABI index/metadata introspection.
  - Stage B: E2E Index Execution & Automatic Pushdown (`base.imps` vs `perm.imps`
             vs `zmap.imps`) with exact sorted ID parity and `.impb` opcode proofs.
  - Stage C: E2E CSC Transmute & Multi-Hop Traversal Parity (`walk :fwd` / `:rev`).
  - Stage D: E2E Compiler Optimizations (`opt-ON` vs `opt-OFF` differential parity):
             DECIMAL64 constant folding, overflow/div-by-zero runtime fallback,
             forward dead-frontier DCE, 3VL Kleene scalar & vector logic, and
             universal `impulse_vm_validate` static verification.
"""

import ctypes
import csv
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Opcode & Status Constants (ImpOps v0.11)
# ---------------------------------------------------------------------------
OP_SCALAR_DECIMAL_ALU = 0x15
OP_WALK = 0x30
OP_NODE_FILTER = 0x44
OP_INDEX_SCAN = 0x54

IMPULSE_VM_OK = 0
IMPULSE_VM_ERR_ARITHMETIC_OVERFLOW = 16
IMPULSE_VM_ERR_DIV_BY_ZERO = 17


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


# ---------------------------------------------------------------------------
# C++ Engine Wrapper
# ---------------------------------------------------------------------------
class ImpulseEngine:
    def __init__(self, lib_path: Path):
        self.lib = ctypes.CDLL(str(lib_path))
        lib = self.lib

        lib.impulse_snapshot_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        lib.impulse_snapshot_open.restype = ctypes.c_void_p
        lib.impulse_snapshot_close.argtypes = [ctypes.c_void_p]
        lib.impulse_snapshot_close.restype = None

        lib.impulse_snapshot_get_index_count.argtypes = [ctypes.c_void_p]
        lib.impulse_snapshot_get_index_count.restype = ctypes.c_uint16
        lib.impulse_snapshot_get_metadata_count.argtypes = [ctypes.c_void_p]
        lib.impulse_snapshot_get_metadata_count.restype = ctypes.c_uint32

        lib.impulse_vm_prepare_snapshot.argtypes = [ctypes.c_void_p]
        lib.impulse_vm_prepare_snapshot.restype = ctypes.c_uint32

        lib.impulse_compile_impscm.argtypes = [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.impulse_compile_impscm.restype = ctypes.c_int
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

        # Reusable 128-byte aligned workspace (4 MiB)
        self._ws_bytes = 4 * 1024 * 1024
        self._raw_buf = (ctypes.c_uint8 * (self._ws_bytes + 128))()
        aligned = (ctypes.addressof(self._raw_buf) + 127) & ~127
        self._ws = ctypes.c_void_p()
        rc = lib.impulse_workspace_init(
            ctypes.c_void_p(aligned), self._ws_bytes, ctypes.byref(self._ws)
        )
        assert rc == 0, f"impulse_workspace_init failed: {rc}"

        self.validated_programs = 0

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

    def index_count(self, snap: ctypes.c_void_p) -> int:
        return int(self.lib.impulse_snapshot_get_index_count(snap))

    def metadata_count(self, snap: ctypes.c_void_p) -> int:
        return int(self.lib.impulse_snapshot_get_metadata_count(snap))

    def compile(self, src: str, snap: ctypes.c_void_p | None, opt_level: int = 1) -> tuple[bytes | None, str]:
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t(0)
        err_buf = ctypes.create_string_buffer(1024)
        rc = self.lib.impulse_compile_impscm(
            src.encode("utf-8"),
            snap,
            opt_level,
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
            err_buf,
            1024,
        )
        if rc != 0:
            return None, err_buf.value.decode("utf-8", errors="replace")
        impb = bytes(out_ptr[: out_len.value])
        self.lib.impulse_vm_free_bytes(out_ptr)

        # Universal static validator gate on every compiled .impb
        val = self.lib.impulse_vm_validate(impb, len(impb))
        assert val.status == 0, (
            f"impulse_vm_validate failed (status={val.status}, bad_pc={val.bad_pc}) for:\n{src}"
        )
        self.validated_programs += 1
        return impb, ""

    def execute(self, impb: bytes, snap: ctypes.c_void_p | None) -> tuple[int, list[dict]]:
        params = ParamsV11(gas_limit=1_000_000, geometry_override=None, bindings=None, binding_count=0)
        vm_st = int(
            self.lib.impulse_vm_execute(
                impb, len(impb), snap, ctypes.byref(params), self._ws, None, 0, None
            )
        )
        if vm_st != IMPULSE_VM_OK:
            return vm_st, []

        n_out = int(self.lib.impulse_vm_get_output_count(self._ws))
        outputs = []
        for idx in range(n_out):
            ov = OutputViewV11()
            ok = self.lib.impulse_vm_get_output(self._ws, idx, ctypes.byref(ov))
            assert ok != 0, f"impulse_vm_get_output({idx}) failed"
            length = int(ov.length)
            elem_tag = int(ov.elem_tag)

            if elem_tag == 6:  # BOOL_3VL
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
            elif elem_tag == 4:  # F64
                vals = []
                for k in range(length):
                    w = k >> 6
                    bit = 1 << (k & 63)
                    valid = True if not ov.valid_bits else bool(ov.valid_bits[w] & bit)
                    vals.append(float(ov.f64_data[k]) if valid else None)
                outputs.append({"tag": elem_tag, "values": vals})
            else:  # I64 / U64 / DECIMAL64 / FRONTIER_IDS
                vals = []
                for k in range(length):
                    w = k >> 6
                    bit = 1 << (k & 63)
                    valid = True if not ov.valid_bits else bool(ov.valid_bits[w] & bit)
                    vals.append(int(ov.i64_data[k]) if valid else None)
                outputs.append({"tag": elem_tag, "values": vals})
        return vm_st, outputs


# ---------------------------------------------------------------------------
# .impb Bytecode Inspection Helper
# ---------------------------------------------------------------------------
def decode_opcodes(impb: bytes) -> list[int]:
    assert len(impb) >= 32, f".impb too short: {len(impb)}B"
    magic, isa_ver, _flags, _depth, code_word_count = struct.unpack_from("<IHBBI", impb, 0)
    assert magic == 0x494D5042, f"Bad IMPB magic: 0x{magic:08x}"
    assert isa_ver == 0x000B, f"Unexpected ISA version: 0x{isa_ver:04x}"
    assert len(impb) >= 32 + code_word_count * 8
    words = struct.unpack_from(f"<{code_word_count}Q", impb, 32)
    return [w & 0xFF for w in words]


def count_opcode(impb: bytes, op: int) -> int:
    return sum(1 for x in decode_opcodes(impb) if x == op)


# ---------------------------------------------------------------------------
# CLI Runner & Dataset Generator (Stage A)
# ---------------------------------------------------------------------------
def _run_cli(cli: Path, args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    res = subprocess.run([str(cli), *args], cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"CLI command failed (rc={res.returncode}): {cli.name} {' '.join(args)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def generate_dataset(tmp_dir: Path) -> dict:
    """
    Generate deterministic multi-domain CSVs + manifest.json:
      - Account: 200 nodes with int64 id_num (bijection 0..199, unsorted),
                 float64 score (-25.0..74.5 step 0.5, unsorted),
                 nullable_int64 tag (1, 2, or NULL for i % 3 == 2).
      - Merchant: 50 nodes with int64 category (0..4).
      - TRANSFER: Account -> Account (400 deterministic edges, include_csc=False).
      - PURCHASE: Account -> Merchant (400 deterministic edges, include_csc=False).
    """
    accounts = []
    with (tmp_dir / "accounts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "id_num", "score", "tag"])
        for i in range(200):
            id_num = (i * 37 + 11) % 200          # gcd(37, 200) == 1 -> bijection 0..199
            score = ((i * 53 + 7) % 200) * 0.5 - 25.0  # -25.0 .. 74.5, exact binary float
            tag = None if (i % 3 == 2) else (1 if (i % 3 == 0) else 2)
            accounts.append({"id": i, "id_num": id_num, "score": score, "tag": tag})
            w.writerow([i, id_num, f"{score:.1f}", "" if tag is None else tag])

    merchants = []
    with (tmp_dir / "merchants.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category"])
        for i in range(50):
            cat = i % 5
            merchants.append({"id": i, "category": cat})
            w.writerow([i, cat])

    transfer_fwd: dict[int, set[int]] = {i: set() for i in range(200)}
    transfer_rev: dict[int, set[int]] = {i: set() for i in range(200)}
    with (tmp_dir / "transfer.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src", "tgt"])
        for i in range(200):
            t1 = (i + 1) % 200
            t2 = (i * 3 + 7) % 200
            for t in sorted({t1, t2}):
                w.writerow([i, t])
                transfer_fwd[i].add(t)
                transfer_rev[t].add(i)

    purchase_fwd: dict[int, set[int]] = {i: set() for i in range(200)}
    purchase_rev: dict[int, set[int]] = {i: set() for i in range(50)}
    with (tmp_dir / "purchase.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src", "tgt"])
        for i in range(200):
            m1 = (i * 7 + 3) % 50
            m2 = (i * 11 + 1) % 50
            for m in sorted({m1, m2}):
                w.writerow([i, m])
                purchase_fwd[i].add(m)
                purchase_rev[m].add(i)

    manifest = {
        "version": "0.10.0",
        "domains": [
            {
                "id": 0,
                "name": "Account",
                "key_type": "uint32",
                "file": "accounts.csv",
                "format": "csv",
                "id_column": "id",
                "attributes": [
                    {"name": "id_num", "column": "id_num", "type": "int64"},
                    {"name": "score", "column": "score", "type": "float32"},
                    {"name": "tag", "column": "tag", "type": "nullable_int64"},
                ],
            },
            {
                "id": 1,
                "name": "Merchant",
                "key_type": "uint32",
                "file": "merchants.csv",
                "format": "csv",
                "id_column": "id",
                "attributes": [
                    {"name": "category", "column": "category", "type": "int64"},
                ],
            },
        ],
        "relations": [
            {
                "name": "TRANSFER",
                "src_domain": 0,
                "tgt_domain": 0,
                "encoding": "raw_uint32",
                "include_csc": False,
                "file": "transfer.csv",
                "format": "csv",
                "src_column": "src",
                "tgt_column": "tgt",
            },
            {
                "name": "PURCHASE",
                "src_domain": 0,
                "tgt_domain": 1,
                "encoding": "raw_uint32",
                "include_csc": False,
                "file": "purchase.csv",
                "format": "csv",
                "src_column": "src",
                "tgt_column": "tgt",
            },
        ],
    }
    manifest_path = tmp_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "manifest": manifest_path,
        "accounts": accounts,
        "merchants": merchants,
        "transfer_fwd": transfer_fwd,
        "transfer_rev": transfer_rev,
        "purchase_fwd": purchase_fwd,
        "purchase_rev": purchase_rev,
    }


# ---------------------------------------------------------------------------
# Stage Runners
# ---------------------------------------------------------------------------
def run_stage_a(cli: Path, eng: ImpulseEngine, tmp_dir: Path, ds: dict) -> tuple[dict[str, Path], int]:
    print("\n--- Stage A: Official CLI Snapshot, Index & Stats Lifecycle ---")
    checks = 0

    base_p = tmp_dir / "base.imps"
    perm_p = tmp_dir / "perm.imps"
    zmap_p = tmp_dir / "zmap.imps"
    csc_p = tmp_dir / "csc.imps"
    nocsc_p = tmp_dir / "nocsc.imps"

    # 1. Build base.imps
    _run_cli(cli, ["build", "-m", str(ds["manifest"]), "-o", str(base_p)], tmp_dir)
    assert base_p.exists() and base_p.stat().st_size > 0
    checks += 1

    # 2. Validate & stats on base.imps
    _run_cli(cli, ["snapshot", "validate", str(base_p)], tmp_dir)
    stats_txt = _run_cli(cli, ["snapshot", "stats", str(base_p)], tmp_dir)
    stats_json = _run_cli(cli, ["snapshot", "stats", "--format", "json", str(base_p)], tmp_dir)
    assert len(stats_txt.stdout.strip()) > 0
    json.loads(stats_json.stdout)
    checks += 3

    # 3. Add permutation indexes
    _run_cli(
        cli,
        [
            "snapshot", "index", "add",
            "-i", str(base_p), "-o", str(perm_p),
            "-s", "Account.id_num:permutation",
            "-s", "Account.score:permutation",
        ],
        tmp_dir,
    )
    checks += 1

    # 4. Add zonemap indexes
    _run_cli(
        cli,
        [
            "snapshot", "index", "add",
            "-i", str(base_p), "-o", str(zmap_p),
            "-s", "Account.id_num:zonemap",
            "-s", "Account.score:zonemap",
        ],
        tmp_dir,
    )
    checks += 1

    # 5. Transmute --add-csc all --infer-multiplicity, then --drop-csc all
    _run_cli(
        cli,
        ["snapshot", "transmute", "--add-csc", "all", "--infer-multiplicity", "-o", str(csc_p), str(base_p)],
        tmp_dir,
    )
    _run_cli(
        cli,
        ["snapshot", "transmute", "--drop-csc", "all", "-o", str(nocsc_p), str(csc_p)],
        tmp_dir,
    )
    checks += 2

    # 6. Validate all 5 snapshots + check C-ABI index_count & metadata_count
    paths = {
        "base": base_p,
        "perm": perm_p,
        "zmap": zmap_p,
        "csc": csc_p,
        "nocsc": nocsc_p,
    }
    # Base build creates 2 MPHF _domain_index entries (one per domain); perm/zmap add 2 secondary indexes each;
    # transmute rewrites topology without carrying _domain_index entries (0 indexes).
    expected_idx_counts = {"base": 2, "perm": 4, "zmap": 4, "csc": 0, "nocsc": 0}
    meta_counts = {}
    for name, p in paths.items():
        _run_cli(cli, ["snapshot", "validate", str(p)], tmp_dir)
        snap = eng.open_snapshot(p)
        try:
            ic = eng.index_count(snap)
            mc = eng.metadata_count(snap)
            assert ic == expected_idx_counts[name], (
                f"{name}.imps: expected index_count={expected_idx_counts[name]}, got {ic}"
            )
            meta_counts[name] = mc
        finally:
            eng.close_snapshot(snap)
        checks += 2

    assert meta_counts["csc"] > meta_counts["base"], (
        f"Expected --infer-multiplicity to add metadata entries: csc={meta_counts['csc']} vs base={meta_counts['base']}"
    )
    checks += 1

    print(
        f"  [PASS] Stage A: 5 CLI snapshots built & validated "
        f"(index_counts={expected_idx_counts}, meta_counts base={meta_counts['base']} csc={meta_counts['csc']}) "
        f"[{checks} checks]"
    )
    return paths, checks


def run_stage_b(eng: ImpulseEngine, snaps: dict[str, ctypes.c_void_p], ds: dict) -> int:
    print("\n--- Stage B: E2E Index Execution & Automatic Pushdown ---")
    accounts = ds["accounts"]
    cases = 0

    def expected_ids(pred) -> list[int]:
        return sorted(a["id"] for a in accounts if pred(a))

    def exec_ids(src: str, snap_name: str, opt_level: int = 1) -> tuple[list[int], bytes]:
        impb, err = eng.compile(src, snaps[snap_name], opt_level)
        assert impb is not None, f"Compile failed on {snap_name}: {err}\nQuery: {src}"
        st, outs = eng.execute(impb, snaps[snap_name])
        assert st == IMPULSE_VM_OK, f"VM error {st} on {snap_name} for:\n{src}"
        assert len(outs) == 1, f"Expected 1 output, got {len(outs)}"
        return sorted(outs[0]["values"]), impb

    # Automatic node-filter (domain-all ...) -> OP_INDEX_SCAN pushdown cases
    pushdown_cases = [
        ("id_num = 42",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" = 42)))',
         lambda a: a["id_num"] == 42),
        ("id_num < 15",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" < 15)))',
         lambda a: a["id_num"] < 15),
        ("id_num <= 15",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" <= 15)))',
         lambda a: a["id_num"] <= 15),
        ("id_num > 185",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" > 185)))',
         lambda a: a["id_num"] > 185),
        ("id_num >= 185",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" >= 185)))',
         lambda a: a["id_num"] >= 185),
        ("compound range [40, 60]",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (and (>= (attr u "id_num") 40) (<= (attr u "id_num") 60))))))',
         lambda a: 40 <= a["id_num"] <= 60),
        ("compound range [40, 60)",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (and (>= (attr u "id_num") 40) (< (attr u "id_num") 60))))))',
         lambda a: 40 <= a["id_num"] < 60),
        ("let-bound domain-all = 100",
         '(query (let ((all (domain-all "Account"))) (collect :frontier-ids "ids" (node-filter all "id_num" = 100))))',
         lambda a: a["id_num"] == 100),
        ("empty match id_num = 9999",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" = 9999)))',
         lambda a: False),
        ("empty match id_num < 0",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" < 0)))',
         lambda a: False),
        ("empty match id_num > 199",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" > 199)))',
         lambda a: False),
        ("full match id_num >= 0",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" >= 0)))',
         lambda a: True),
        ("full match id_num <= 199",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" <= 199)))',
         lambda a: True),
        ("min boundary id_num = 0",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" = 0)))',
         lambda a: a["id_num"] == 0),
        ("max boundary id_num = 199",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" = 199)))',
         lambda a: a["id_num"] == 199),
        ("f64 score = 10.5",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "score" = 10.5)))',
         lambda a: a["score"] == 10.5),
        ("f64 score < -20.0",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "score" < -20.0)))',
         lambda a: a["score"] < -20.0),
        ("f64 score >= 70.0",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "score" >= 70.0)))',
         lambda a: a["score"] >= 70.0),
        ("f64 score range [10.0, 25.0]",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (and (>= (attr u "score") 10.0) (<= (attr u "score") 25.0))))))',
         lambda a: 10.0 <= a["score"] <= 25.0),
        ("f64 score empty match > 100.0",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "score" > 100.0)))',
         lambda a: False),
    ]

    for label, query, pred in pushdown_cases:
        exp = expected_ids(pred)
        base_ids, base_impb = exec_ids(query, "base")
        perm_ids, perm_impb = exec_ids(query, "perm")
        zmap_ids, zmap_impb = exec_ids(query, "zmap")

        assert base_ids == exp, f"[{label}] base mismatch: {base_ids} != {exp}"
        assert perm_ids == exp, f"[{label}] perm mismatch: {perm_ids} != {exp}"
        assert zmap_ids == exp, f"[{label}] zmap mismatch: {zmap_ids} != {exp}"

        # Bytecode proof: base uses OP_NODE_FILTER (0x44) for single-predicate (and 0 OP_INDEX_SCAN for all),
        # while perm & zmap push down to 1 OP_INDEX_SCAN (0x54) and 0 OP_NODE_FILTER (0x44).
        is_lambda = "(lambda " in query
        if is_lambda:
            assert count_opcode(base_impb, OP_INDEX_SCAN) == 0, (
                f"[{label}] base lambda expected 0 OP_INDEX_SCAN, got IS={count_opcode(base_impb, OP_INDEX_SCAN)}"
            )
        else:
            assert count_opcode(base_impb, OP_NODE_FILTER) == 1 and count_opcode(base_impb, OP_INDEX_SCAN) == 0, (
                f"[{label}] base expected 1 OP_NODE_FILTER & 0 OP_INDEX_SCAN, got NF={count_opcode(base_impb, OP_NODE_FILTER)} IS={count_opcode(base_impb, OP_INDEX_SCAN)}"
            )
        assert count_opcode(perm_impb, OP_INDEX_SCAN) == 1 and count_opcode(perm_impb, OP_NODE_FILTER) == 0, (
            f"[{label}] perm expected 1 OP_INDEX_SCAN & 0 OP_NODE_FILTER, got IS={count_opcode(perm_impb, OP_INDEX_SCAN)} NF={count_opcode(perm_impb, OP_NODE_FILTER)}"
        )
        assert count_opcode(zmap_impb, OP_INDEX_SCAN) == 1 and count_opcode(zmap_impb, OP_NODE_FILTER) == 0, (
            f"[{label}] zmap expected 1 OP_INDEX_SCAN & 0 OP_NODE_FILTER, got IS={count_opcode(zmap_impb, OP_INDEX_SCAN)} NF={count_opcode(zmap_impb, OP_NODE_FILTER)}"
        )
        cases += 1

    # Explicit (index-scan ... between / between-co ...) on perm & zmap vs base node-filter
    explicit_cases = [
        ("explicit between i64 [40, 60]",
         '(query (collect :frontier-ids "ids" (index-scan "Account" "id_num" between 40 60)))',
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (and (>= (attr u "id_num") 40) (<= (attr u "id_num") 60))))))',
         lambda a: 40 <= a["id_num"] <= 60),
        ("explicit between-co i64 [40, 60)",
         '(query (collect :frontier-ids "ids" (index-scan "Account" "id_num" between-co 40 60)))',
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (and (>= (attr u "id_num") 40) (< (attr u "id_num") 60))))))',
         lambda a: 40 <= a["id_num"] < 60),
        ("explicit between f64 [10.0, 25.0]",
         '(query (collect :frontier-ids "ids" (index-scan "Account" "score" between 10.0 25.0)))',
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (and (>= (attr u "score") 10.0) (<= (attr u "score") 25.0))))))',
         lambda a: 10.0 <= a["score"] <= 25.0),
        ("explicit between-co f64 [10.0, 25.0)",
         '(query (collect :frontier-ids "ids" (index-scan "Account" "score" between-co 10.0 25.0)))',
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (and (>= (attr u "score") 10.0) (< (attr u "score") 25.0))))))',
         lambda a: 10.0 <= a["score"] < 25.0),
    ]

    for label, idx_q, base_q, pred in explicit_cases:
        exp = expected_ids(pred)
        base_ids, base_impb = exec_ids(base_q, "base")
        perm_ids, perm_impb = exec_ids(idx_q, "perm")
        zmap_ids, zmap_impb = exec_ids(idx_q, "zmap")

        assert base_ids == exp and perm_ids == exp and zmap_ids == exp, (
            f"[{label}] mismatch: exp={len(exp)} base={len(base_ids)} perm={len(perm_ids)} zmap={len(zmap_ids)}"
        )
        assert count_opcode(base_impb, OP_INDEX_SCAN) == 0
        assert count_opcode(perm_impb, OP_INDEX_SCAN) == 1 and count_opcode(perm_impb, OP_NODE_FILTER) == 0
        assert count_opcode(zmap_impb, OP_INDEX_SCAN) == 1 and count_opcode(zmap_impb, OP_NODE_FILTER) == 0
        cases += 1

    # Negative pushdown: != MUST remain OP_NODE_FILTER (0x33) and emit 0 OP_INDEX_SCAN (0x54)
    ne_cases = [
        ("id_num != 42",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "id_num" != 42)))',
         lambda a: a["id_num"] != 42),
        ("score != 10.5",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") "score" != 10.5)))',
         lambda a: a["score"] != 10.5),
    ]

    for label, query, pred in ne_cases:
        exp = expected_ids(pred)
        for snap_name in ("base", "perm", "zmap"):
            ids, impb = exec_ids(query, snap_name)
            assert ids == exp, f"[{label}] {snap_name} mismatch"
            assert count_opcode(impb, OP_NODE_FILTER) == 1 and count_opcode(impb, OP_INDEX_SCAN) == 0, (
                f"[{label}] {snap_name}: != must stay OP_NODE_FILTER, got NF={count_opcode(impb, OP_NODE_FILTER)} IS={count_opcode(impb, OP_INDEX_SCAN)}"
            )
        cases += 1

    print(
        f"  [PASS] Stage B: {cases} index execution & pushdown cases "
        f"(base=OP_NODE_FILTER vs perm/zmap=OP_INDEX_SCAN, exact sorted ID parity)"
    )
    return cases


def run_stage_c(eng: ImpulseEngine, snaps: dict[str, ctypes.c_void_p], ds: dict) -> int:
    print("\n--- Stage C: E2E CSC Transmute & Multi-Hop Traversal Parity ---")
    tf = ds["transfer_fwd"]
    tr = ds["transfer_rev"]
    pf = ds["purchase_fwd"]
    pr = ds["purchase_rev"]
    cases = 0

    def step(adj: dict[int, set[int]], seeds: set[int]) -> set[int]:
        out: set[int] = set()
        for s in seeds:
            out.update(adj[s])
        return out

    def exec_walk(src: str, snap_name: str) -> list[int]:
        impb, err = eng.compile(src, snaps[snap_name], 1)
        assert impb is not None, f"Compile failed on {snap_name}: {err}\nQuery: {src}"
        st, outs = eng.execute(impb, snaps[snap_name])
        assert st == IMPULSE_VM_OK, f"VM error {st} on {snap_name} for:\n{src}"
        assert len(outs) == 1
        return sorted(outs[0]["values"])

    # 1. Forward 1-hop TRANSFER (csc vs nocsc)
    q_fwd1 = '(query (collect :frontier-ids "out" (walk :fwd "TRANSFER" (seed "Account" 0 1 2))))'
    exp_fwd1 = sorted(step(tf, {0, 1, 2}))
    assert exec_walk(q_fwd1, "csc") == exp_fwd1
    assert exec_walk(q_fwd1, "nocsc") == exp_fwd1
    cases += 1

    # 2. Forward 2-hop TRANSFER (csc vs nocsc)
    q_fwd2 = '(query (collect :frontier-ids "out" (walk :fwd "TRANSFER" (walk :fwd "TRANSFER" (seed "Account" 0 1 2)))))'
    exp_fwd2 = sorted(step(tf, step(tf, {0, 1, 2})))
    assert exec_walk(q_fwd2, "csc") == exp_fwd2
    assert exec_walk(q_fwd2, "nocsc") == exp_fwd2
    cases += 1

    # 3. Cross-domain forward TRANSFER -> PURCHASE (csc vs nocsc)
    q_cross = '(query (collect :frontier-ids "out" (walk :fwd "PURCHASE" (walk :fwd "TRANSFER" (seed "Account" 5 10)))))'
    exp_cross = sorted(step(pf, step(tf, {5, 10})))
    assert exec_walk(q_cross, "csc") == exp_cross
    assert exec_walk(q_cross, "nocsc") == exp_cross
    cases += 1

    # 4. Reverse 1-hop TRANSFER on csc.imps
    q_rev1 = '(query (collect :frontier-ids "out" (walk :rev "TRANSFER" (seed "Account" 7 10 13))))'
    exp_rev1 = sorted(step(tr, {7, 10, 13}))
    assert exec_walk(q_rev1, "csc") == exp_rev1
    cases += 1

    # 5. Reverse 2-hop TRANSFER on csc.imps
    q_rev2 = '(query (collect :frontier-ids "out" (walk :rev "TRANSFER" (walk :rev "TRANSFER" (seed "Account" 7 10)))))'
    exp_rev2 = sorted(step(tr, step(tr, {7, 10})))
    assert exec_walk(q_rev2, "csc") == exp_rev2
    cases += 1

    # 6. Cross-domain round-trip forward->reverse PURCHASE (Account -> Merchant -> Account) on csc.imps
    q_rev_p = '(query (collect :frontier-ids "out" (walk :rev "PURCHASE" (walk :fwd "PURCHASE" (seed "Account" 0 1)))))'
    exp_rev_p = sorted(step(pr, step(pf, {0, 1})))
    assert exec_walk(q_rev_p, "csc") == exp_rev_p
    cases += 1

    # 7. Reverse walk on nocsc.imps must either fail cleanly (compile or VM error) or produce exact results
    impb_nocsc, err_nocsc = eng.compile(q_rev1, snaps["nocsc"], 1)
    if impb_nocsc is None:
        nocsc_mode = f"compile-rejected ({err_nocsc.strip()})"
    else:
        st_nocsc, outs_nocsc = eng.execute(impb_nocsc, snaps["nocsc"])
        if st_nocsc != IMPULSE_VM_OK:
            nocsc_mode = f"vm-rejected (status={st_nocsc})"
        else:
            assert sorted(outs_nocsc[0]["values"]) == exp_rev1, "nocsc reverse walk returned wrong IDs"
            nocsc_mode = "fallback-exact"
    cases += 1

    print(
        f"  [PASS] Stage C: {cases} forward/reverse multi-hop traversal cases "
        f"(csc exact parity; nocsc reverse={nocsc_mode})"
    )
    return cases


def run_stage_d(eng: ImpulseEngine, snaps: dict[str, ctypes.c_void_p], ds: dict) -> int:
    print("\n--- Stage D: E2E Compiler Optimizations (opt-ON vs opt-OFF Parity) ---")
    cases = 0

    def compile_and_exec(src: str, snap, opt_level: int):
        impb, err = eng.compile(src, snap, opt_level)
        assert impb is not None, f"Compile failed (opt={opt_level}): {err}\nQuery: {src}"
        st, outs = eng.execute(impb, snap)
        return impb, st, outs

    # 1. Decimal constant folding: 0 OP_SCALAR_DECIMAL_ALU (0x15) in opt-ON AND opt-ON == opt-OFF
    dec_fold_cases = [
        ("dec add", '(query (collect :scalar "v" (+ (dec "1.50" 10 2) (dec "0.005" 10 3))))', 1505),
        ("dec sub", '(query (collect :scalar "v" (- (dec "10.00" 10 2) (dec "0.005" 10 3))))', 9995),
        ("dec mul", '(query (collect :scalar "v" (* (dec "10.00" 10 2) (dec "1.0825" 10 4))))', 10825000),
        ("dec div", '(query (collect :scalar "v" (/ (dec "10.00" 10 2) (dec "4.00" 10 2))))', None),
        ("dec safe-div", '(query (collect :scalar "v" (safe-div (dec "10.00" 10 2) (dec "4.00" 10 2))))', None),
    ]
    for label, src, exp_val in dec_fold_cases:
        impb_on, st_on, out_on = compile_and_exec(src, None, 1)
        impb_off, st_off, out_off = compile_and_exec(src, None, 0)
        assert st_on == IMPULSE_VM_OK and st_off == IMPULSE_VM_OK, f"[{label}] status on={st_on} off={st_off}"
        assert out_on == out_off, f"[{label}] opt-ON={out_on} != opt-OFF={out_off}"
        if exp_val is not None:
            assert out_on[0]["values"] == [exp_val], f"[{label}] got {out_on[0]['values']}, expected [{exp_val}]"
        assert count_opcode(impb_on, OP_SCALAR_DECIMAL_ALU) == 0, (
            f"[{label}] opt-ON expected 0 OP_SCALAR_DECIMAL_ALU (0x15), got {count_opcode(impb_on, OP_SCALAR_DECIMAL_ALU)}"
        )
        cases += 1

    # 2. Overflow & div-by-zero runtime fallback (identical error status 16 / 17 in opt-ON & opt-OFF)
    dec_err_cases = [
        ("dec mul overflow",
         '(query (collect :scalar "v" (* (dec "999999999999999999" 18 0) (dec "10" 18 0))))',
         IMPULSE_VM_ERR_ARITHMETIC_OVERFLOW),
        ("dec div-by-zero",
         '(query (collect :scalar "v" (/ (dec "10.00" 10 2) (dec "0.00" 10 2))))',
         IMPULSE_VM_ERR_DIV_BY_ZERO),
    ]
    for label, src, exp_status in dec_err_cases:
        impb_on, st_on, _ = compile_and_exec(src, None, 1)
        impb_off, st_off, _ = compile_and_exec(src, None, 0)
        assert st_on == exp_status and st_off == exp_status, (
            f"[{label}] expected status={exp_status}, got on={st_on} off={st_off}"
        )
        assert count_opcode(impb_on, OP_SCALAR_DECIMAL_ALU) >= 1, (
            f"[{label}] opt-ON must fall back to runtime OP_SCALAR_DECIMAL_ALU"
        )
        cases += 1

    # 3. Forward dead-frontier DCE: 0 OP_WALK (0x30) in opt-ON, returns [], opt-ON == opt-OFF
    dce_cases = [
        ("1-hop empty-frontier DCE",
         '(query (let ((e (empty-frontier "Account"))) (let ((w (walk :fwd "TRANSFER" e))) (collect :frontier-ids "out" w))))'),
        ("2-hop empty-frontier DCE",
         '(query (let ((e (empty-frontier "Account"))) (let ((w1 (walk :fwd "TRANSFER" e))) (let ((w2 (walk :fwd "PURCHASE" w1))) (collect :frontier-ids "out" w2)))))'),
    ]
    for label, src in dce_cases:
        impb_on, st_on, out_on = compile_and_exec(src, snaps["base"], 1)
        impb_off, st_off, out_off = compile_and_exec(src, snaps["base"], 0)
        assert st_on == IMPULSE_VM_OK and st_off == IMPULSE_VM_OK
        assert out_on[0]["values"] == [] and out_off[0]["values"] == [], (
            f"[{label}] expected [], got on={out_on} off={out_off}"
        )
        assert count_opcode(impb_on, OP_WALK) == 0, (
            f"[{label}] opt-ON expected 0 OP_WALK (0x30), got {count_opcode(impb_on, OP_WALK)}"
        )
        cases += 1

    # 4. Scalar 3VL Kleene logic (and, or, not: full truth tables, opt-ON == opt-OFF)
    scalar_3vl_cases = [
        ("(and #t #t)", 1),
        ("(and #t #f)", 0),
        ("(and #f #t)", 0),
        ("(and #f #f)", 0),
        ("(and #f null)", 0),
        ("(and null #f)", 0),
        ("(and #t null)", None),
        ("(and null #t)", None),
        ("(and null null)", None),
        ("(or #t #t)", 1),
        ("(or #t #f)", 1),
        ("(or #f #t)", 1),
        ("(or #f #f)", 0),
        ("(or #t null)", 1),
        ("(or null #t)", 1),
        ("(or #f null)", None),
        ("(or null #f)", None),
        ("(or null null)", None),
        ("(not #t)", 0),
        ("(not #f)", 1),
        ("(not null)", None),
    ]
    for expr, exp in scalar_3vl_cases:
        src = f'(query (collect :scalar "b" {expr}))'
        _, st_on, out_on = compile_and_exec(src, None, 1)
        _, st_off, out_off = compile_and_exec(src, None, 0)
        assert st_on == IMPULSE_VM_OK and st_off == IMPULSE_VM_OK
        assert out_on == out_off, f"[3VL {expr}] opt-ON={out_on} != opt-OFF={out_off}"
        assert out_on[0]["values"] == [exp], f"[3VL {expr}] got {out_on[0]['values']}, expected [{exp}]"
        cases += 1

    # 5. Vector 3VL Kleene logic over nullable Account.tag (1, 2, NULL) in node-filter
    accounts = ds["accounts"]
    vec_3vl_cases = [
        ("vec 3VL and",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (and (= (attr u "tag") 1) (< (attr u "id_num") 50))))))',
         sorted(a["id"] for a in accounts if a["tag"] == 1 and a["id_num"] < 50)),
        ("vec 3VL or",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (or (= (attr u "id_num") 42) (= (attr u "tag") 1))))))',
         sorted(a["id"] for a in accounts if (a["id_num"] == 42) or (a["tag"] == 1))),
        ("vec 3VL not (NULL stays NULL, not true)",
         '(query (collect :frontier-ids "ids" (node-filter (domain-all "Account") (lambda (u) (not (= (attr u "tag") 1))))))',
         sorted(a["id"] for a in accounts if a["tag"] is not None and a["tag"] != 1)),
    ]
    for label, src, exp_ids in vec_3vl_cases:
        _, st_on, out_on = compile_and_exec(src, snaps["base"], 1)
        _, st_off, out_off = compile_and_exec(src, snaps["base"], 0)
        assert st_on == IMPULSE_VM_OK and st_off == IMPULSE_VM_OK
        ids_on = sorted(out_on[0]["values"])
        ids_off = sorted(out_off[0]["values"])
        assert ids_on == exp_ids and ids_off == exp_ids, (
            f"[{label}] exp={len(exp_ids)} on={len(ids_on)} off={len(ids_off)}"
        )
        cases += 1

    print(
        f"  [PASS] Stage D: {cases} compiler optimization & 3VL parity cases "
        f"(decimal folding, overflow/div0 fallback, dead-frontier DCE, 21 scalar + 3 vector 3VL)"
    )
    return cases


def main() -> int:
    cli = _find_cli_bin()
    lib_path = _find_cpp_lib("build_on")
    eng = ImpulseEngine(lib_path)

    print("=======================================================================")
    print(" E2E Index, Statistics, Transmute & Compiler Optimization Suite")
    print(f" CLI: {cli}")
    print(f" Lib: {lib_path}")
    print("=======================================================================")

    with tempfile.TemporaryDirectory(prefix="impulse_e2e_idx_") as td:
        tmp_dir = Path(td)
        ds = generate_dataset(tmp_dir)

        snap_paths, n_a = run_stage_a(cli, eng, tmp_dir, ds)
        snaps = {name: eng.open_snapshot(p) for name, p in snap_paths.items()}
        try:
            n_b = run_stage_b(eng, snaps, ds)
            n_c = run_stage_c(eng, snaps, ds)
            n_d = run_stage_d(eng, snaps, ds)
        finally:
            for s in snaps.values():
                eng.close_snapshot(s)

    total = n_a + n_b + n_c + n_d
    print("=======================================================================")
    print(
        f"ALL PASSED: {total} total checks "
        f"(Stage A={n_a}, Stage B={n_b}, Stage C={n_c}, Stage D={n_d}; "
        f"{eng.validated_programs} .impb programs statically validated)"
    )
    print("=======================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())

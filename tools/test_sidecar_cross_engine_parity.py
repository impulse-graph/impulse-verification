#!/usr/bin/env python3
"""
Cross-Engine Option B Vector & Frontier Sidecar Round-Trip Parity Suite (v0.12).

Exercises end-to-end binary compatibility across Python (NumPy) <-> C++ (impulse-python /
impulse_sidecar) <-> Java (DomainSidecar / SidecarExporter / GraphContext):
  1. Python np.save(<f4) with edge values (NaN, -0.0f, subnormal 1e-40f, +/-Inf, N=65)
     -> C++ mmap Sidecar.open_npy -> ImpScheme (param $temp (vec f32 "Cell"))
     -> C++ export_output_vec (.npy f32) + export_frontier (.bits)
  2. Java DomainSidecar.openNpy (C++ .npy) + openRaw (C++ .bits) -> GraphContext
     -> Java SidecarExporter (.npy f32) + exportFrontierBitset (.bits)
  3. C++ Sidecar.open_npy (Java .npy) + open_raw (Java .bits) + Python np.load
     -> bit-exact np.array_equal(..., equal_nan=True) and exact 2-hop frontier parity.
  4. Negative hardening parity across C++ and Java (truncated raw, bad .npy magic,
     big-endian >f4, 2-D shape, non-zero bitset tail bit, NAN_REJECT).
"""

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

JAVA_RUNNER_SRC = r'''
import org.impulsegraph.api.context.GraphContext;
import org.impulsegraph.api.context.GraphContextConfig;
import org.impulsegraph.api.context.QueryLanguage;
import org.impulsegraph.api.context.QueryParams;
import org.impulsegraph.api.context.QueryResult;
import org.impulsegraph.api.sidecar.DomainSidecar;
import org.impulsegraph.vm.context.GraphContextImpl;

import java.nio.file.Path;
import java.util.Arrays;

public final class SidecarParityRunner {
    public static void main(String[] args) throws Exception {
        String mode = args[0];
        if ("roundtrip".equals(mode)) {
            Path impsPath = Path.of(args[1]);
            Path cppNpyIn = Path.of(args[2]);
            Path cppBitsIn = Path.of(args[3]);
            Path javaNpyOut = Path.of(args[4]);
            Path javaBitsOut = Path.of(args[5]);
            int n = Integer.parseInt(args[6]);

            String vecQuery = """
                (query
                  (param $temp (vec f32 "Cell"))
                  (param $seed (frontier "Cell"))
                  (let ([shifted (+ $temp 2.0)])
                    (collect :vec "shifted" shifted)))
                """;
            String walkQuery = """
                (query
                  (param $seed (frontier "Cell"))
                  (let ([nxt (walk :fwd 0 $seed)])
                    (collect :frontier-ids "nxt" nxt)))
                """;

            try (GraphContext ctx = GraphContextImpl.open(impsPath, GraphContextConfig.defaults());
                 DomainSidecar scNpy = DomainSidecar.openNpy(cppNpyIn, "Cell", n);
                 DomainSidecar scNpyRead = DomainSidecar.openNpy(
                     cppNpyIn, "Cell", n, DomainSidecar.OpenOptions.of(DomainSidecar.IoMode.READ));
                 DomainSidecar scBits = DomainSidecar.openRaw(cppBitsIn, DomainSidecar.Dtype.FRONTIER_BITSET, "Cell", n)) {

                if (scNpy.dtype() != DomainSidecar.Dtype.F32 || scNpy.count() != n) {
                    throw new AssertionError("Unexpected Java openNpy metadata: " + scNpy.dtype() + " count=" + scNpy.count());
                }

                QueryResult rMmap = ctx.execute(QueryLanguage.IMPSCHEME, vecQuery,
                    QueryParams.builder().bindSidecar("$temp", scNpy).bindNodes("$seed", new long[]{0, 1}).build());
                QueryResult rRead = ctx.execute(QueryLanguage.IMPSCHEME, vecQuery,
                    QueryParams.builder().bindSidecar("$temp", scNpyRead).bindNodes("$seed", new long[]{0, 1}).build());

                double[] aMmap = rMmap.toDoubleArray();
                double[] aRead = rRead.toDoubleArray();
                for (int i = 0; i < n; i++) {
                    if (Double.isNaN(aMmap[i]) != Double.isNaN(aRead[i]) ||
                        (!Double.isNaN(aMmap[i]) && aMmap[i] != aRead[i])) {
                        throw new AssertionError("Java MMAP vs READ mismatch at " + i);
                    }
                }
                rMmap.exportVectorNpy(javaNpyOut, DomainSidecar.Dtype.F32);

                QueryResult w2 = ctx.execute(QueryLanguage.IMPSCHEME, walkQuery,
                    QueryParams.builder().bindSidecar("$seed", scBits).build());
                w2.exportFrontierBitset(javaBitsOut, n);

                System.out.println("WALK2=" + Arrays.toString(w2.toNodeVector()));
            }
        } else if ("matrix".equals(mode)) {
            Path impsPath = Path.of(args[1]);
            Path npyIn = Path.of(args[2]);
            Path vbPath = Path.of(args[3]); // "NONE" or path
            String dtypeStr = args[4];
            String addLit = args[5];
            Path npyOut = Path.of(args[6]);
            int n = Integer.parseInt(args[7]);

            String expr = ("f32".equals(dtypeStr) || "f64".equals(dtypeStr))
                ? "(+ $v " + addLit + ")"
                : "(+ (cast $v f64) " + addLit + ")";
            String q = "(query (param $v (vec " + dtypeStr + " \"Cell\")) "
                + "(let ([out " + expr + "]) (collect :vec \"out\" out)))";
            DomainSidecar.OpenOptions opts = "NONE".equals(vbPath.toString())
                ? DomainSidecar.OpenOptions.DEFAULT
                : new DomainSidecar.OpenOptions(DomainSidecar.IoMode.MMAP, DomainSidecar.NanPolicy.AS_NULL, vbPath);
            try (GraphContext ctx = GraphContextImpl.open(impsPath, GraphContextConfig.defaults());
                 DomainSidecar sc = DomainSidecar.openNpy(npyIn, "Cell", n, opts)) {
                QueryResult res = ctx.execute(QueryLanguage.IMPSCHEME, q,
                    QueryParams.builder().bindSidecar("$v", sc).build());
                DomainSidecar.Dtype outDt = ("f32".equals(dtypeStr)) ? DomainSidecar.Dtype.F32 : DomainSidecar.Dtype.F64;
                res.exportVectorNpy(npyOut, outDt);
            }
            System.out.println("JAVA_MATRIX_OK");
        } else if ("spmv_slab".equals(mode)) {
            Path impsPath = Path.of(args[1]);
            Path slabPath = Path.of(args[2]);
            long byteOff = Long.parseLong(args[3]);
            long byteLen = Long.parseLong(args[4]);
            int e = Integer.parseInt(args[5]);
            Path npyOut = Path.of(args[6]);

            try (GraphContext ctx = GraphContextImpl.open(impsPath, GraphContextConfig.defaults());
                 DomainSidecar scW = DomainSidecar.openRawRange(
                     slabPath, byteOff, byteLen, DomainSidecar.Dtype.F32, "NEXT", e,
                     DomainSidecar.OpenOptions.of(DomainSidecar.IoMode.MMAP, DomainSidecar.NanPolicy.REJECT))) {
                String relName = ctx.relationNames().iterator().next();
                String q = "(query (param $seed (frontier \"Cell\")) (param $arc_w (vec f32)) "
                    + "(let ([arr (spmv :fwd :max-plus \"" + relName + "\" $seed 0.0 :weight-vec $arc_w :dag)]) "
                    + "(collect :vec \"arr\" arr)))";
                QueryResult res = ctx.execute(QueryLanguage.IMPSCHEME, q,
                    QueryParams.builder().bindNodes("$seed", new long[]{0L}).bindSidecar("$arc_w", scW).build());
                res.exportVectorNpy(npyOut, DomainSidecar.Dtype.F64);
            }
            System.out.println("JAVA_SPMV_SLAB_OK");
        } else if ("composite".equals(mode)) {
            Path impsPath = Path.of(args[1]);
            Path delayPath = Path.of(args[2]);
            Path jOffPath = Path.of(args[3]);
            Path jColPath = Path.of(args[4]);
            int n = Integer.parseInt(args[5]);
            Path npyOut = Path.of(args[6]);

            try (org.impulsegraph.api.memory.OffHeapArena arena = org.impulsegraph.api.memory.OffHeapArena.ofShared();
                 DomainSidecar scDelay = DomainSidecar.openRaw(delayPath, DomainSidecar.Dtype.F32, "rel", n - 1);
                 DomainSidecar scJOff = DomainSidecar.openRaw(jOffPath, DomainSidecar.Dtype.U32, "JUMP2", n + 1);
                 DomainSidecar scJCol = DomainSidecar.openRaw(jColPath, DomainSidecar.Dtype.U32, "JUMP2", n - 2)) {
                org.impulsegraph.storage.csr.GraphSnapshot baseSnap =
                    (org.impulsegraph.storage.csr.GraphSnapshot) org.impulsegraph.storage.csr.BinarySnapshotLoader.loadSnapshot(impsPath, arena).graph();
                String relName = baseSnap.getRelationNames().iterator().next();
                org.impulsegraph.storage.csr.GraphSnapshot comp = org.impulsegraph.storage.csr.CompositeSnapshotBuilder.from(baseSnap)
                    .attachEdgeAttr(relName, "delay", scDelay)
                    .attachRelationCsr("JUMP2", "Cell", "Cell", scJOff, scJCol, null, null, null)
                    .build();
                try (GraphContext ctx = GraphContextImpl.wrap(comp, false, GraphContextConfig.defaults())) {
                    String q = "(query (param $seed (frontier \"Cell\")) "
                        + "(let ([arr (spmv :fwd :max-plus \"" + relName + "\" $seed 0.0 :edge-attr \"delay\" :dag)] "
                        + "      [j   (walk :fwd \"JUMP2\" $seed)]) "
                        + "  (collect :vec \"arr\" arr) (collect :frontier-ids \"j\" j)))";
                    QueryResult res = ctx.execute(QueryLanguage.IMPSCHEME, q,
                        QueryParams.builder().bindNodes("$seed", new long[]{0L, 1L}).build());
                    res.exportVectorNpy(npyOut, DomainSidecar.Dtype.F64);
                }
            }
            System.out.println("JAVA_COMPOSITE_OK");
        } else if ("negative".equals(mode)) {
            Path dir = Path.of(args[1]);
            int n = Integer.parseInt(args[2]);
            expectThrows(() -> DomainSidecar.openRaw(dir.resolve("trunc.f32"), DomainSidecar.Dtype.F32, "Cell", n), "trunc");
            expectThrows(() -> DomainSidecar.openRaw(dir.resolve("over.f32"), DomainSidecar.Dtype.F32, "Cell", n), "over");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("under.npy"), "Cell", n), "under_npy");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("over.npy"), "Cell", n), "over_npy");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("bad_magic.npy"), "Cell", n), "bad_magic");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("be_f4.npy"), "Cell", n), "be_f4");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("be_f8.npy"), "Cell", n), "be_f8");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("be_i8.npy"), "Cell", n), "be_i8");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("be_u8.npy"), "Cell", n), "be_u8");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("be_u4.npy"), "Cell", n), "be_u4");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("d2.npy"), "Cell", n), "2d_npy");
            expectThrows(() -> DomainSidecar.openRaw(dir.resolve("bad_tail.bits"), DomainSidecar.Dtype.FRONTIER_BITSET, "Cell", n), "bad_tail");
            expectThrows(() -> DomainSidecar.openRaw(dir.resolve("valid_1w.bits").getParent().resolve("trunc.f32"), DomainSidecar.Dtype.F32, "Cell", n), "vb_trunc");
            expectThrows(() -> DomainSidecar.openRaw(
                dir.resolve("nan.f32"), DomainSidecar.Dtype.F32, "Cell", n,
                DomainSidecar.OpenOptions.of(DomainSidecar.IoMode.MMAP, DomainSidecar.NanPolicy.REJECT)), "nan_reject");
            System.out.println("JAVA_NEGATIVES_OK");
        } else {
            throw new IllegalArgumentException("Unknown mode: " + mode);
        }
    }

    @FunctionalInterface
    interface ThrowingRunnable {
        void run() throws Exception;
    }

    private static void expectThrows(ThrowingRunnable r, String label) {
        try {
            r.run();
        } catch (IllegalArgumentException e) {
            return;
        } catch (Exception e) {
            throw new AssertionError("Expected IllegalArgumentException for " + label + ", got " + e);
        }
        throw new AssertionError("Expected failure for " + label + " but succeeded");
    }
}
'''


def _detect_java_home(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    if os.environ.get("JAVA_HOME"):
        return Path(os.environ["JAVA_HOME"])
    for cand in (
        Path("/opt/homebrew/Cellar/openjdk@25"),
        Path("/opt/homebrew/Cellar/openjdk@21"),
    ):
        if cand.exists():
            vers = sorted(cand.iterdir(), reverse=True)
            for v in vers:
                home = v / "libexec" / "openjdk.jdk" / "Contents" / "Home"
                if (home / "bin" / "javac").exists():
                    return home
    raise RuntimeError("Could not locate JAVA_HOME (pass --java-home)")


def _java_classpath(java_dir: Path) -> str:
    mods = ["impulse-spec", "impulse-api", "impulse-storage", "impulse-vm", "impulse-compiler"]
    entries = []
    for m in mods:
        cls_dir = java_dir / m / "target" / "classes"
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing compiled Java classes: {cls_dir} (run mvn test-compile first)")
        entries.append(str(cls_dir))
    return os.pathsep.join(entries)


def _compile_java_runner(tmp_dir: Path, java_home: Path, classpath: str) -> None:
    src_path = tmp_dir / "SidecarParityRunner.java"
    src_path.write_text(JAVA_RUNNER_SRC, encoding="utf-8")
    javac = java_home / "bin" / "javac"
    cmd = [str(javac)]
    if _is_jdk21(java_home):
        cmd.extend(["--enable-preview", "--release", "21"])
    cmd.extend(["-cp", classpath, "-d", str(tmp_dir), str(src_path)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"javac failed:\n{res.stdout}\n{res.stderr}")


def _is_jdk21(java_home: Path) -> bool:
    res = subprocess.run([str(java_home / "bin" / "java"), "-version"], capture_output=True, text=True)
    out = (res.stdout + res.stderr).splitlines()[0] if (res.stdout or res.stderr) else ""
    return '"21.' in out or "openjdk 21" in out.lower()


def _run_java_runner(tmp_dir: Path, java_home: Path, classpath: str, *runner_args: str) -> str:
    java_bin = java_home / "bin" / "java"
    full_cp = str(tmp_dir) + os.pathsep + classpath
    cmd = [str(java_bin)]
    if _is_jdk21(java_home):
        cmd.append("--enable-preview")
    cmd.extend([
        "--add-modules", "jdk.incubator.vector",
        "--enable-native-access=ALL-UNNAMED",
        "-cp", full_cp,
        "SidecarParityRunner",
        *runner_args,
    ])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Java runner failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def _make_npy_bytes(header_dict: str, payload: bytes) -> bytes:
    hb = header_dict.encode("ascii")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hb)) + hb + payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-engine Python <-> C++ <-> Java sidecar parity suite")
    root = Path(__file__).resolve().parent.parent.parent
    default_py = root / "wt-core-sidecar" / "impulse-python"
    if not default_py.exists():
        default_py = root / "impulse-graph-core" / "impulse-python"
    parser.add_argument("--python-dir", type=Path, default=default_py)
    parser.add_argument("--java-dir", type=Path, default=root / "impulse-graph-java")
    parser.add_argument("--java-home", type=str, default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(args.python_dir))
    import impulse_graph as ig
    from impulse_graph import _impulse_native as native

    java_home = _detect_java_home(args.java_home)
    classpath = _java_classpath(args.java_dir)

    n = 65
    with tempfile.TemporaryDirectory(prefix="impulse_sidecar_xengine_") as td:
        tmp = Path(td)
        _compile_java_runner(tmp, java_home, classpath)

        # Build shared .imps snapshot (65-node chain: 0->1->...->64)
        imps_path = tmp / "cells.imps"
        csr_off = np.zeros(n + 1, dtype=np.uint32)
        csr_col = np.arange(1, n, dtype=np.uint32)
        csr_off[:n] = np.arange(n, dtype=np.uint32)
        csr_off[n] = n - 1
        with ig.Writer(str(imps_path)) as w:
            w.add_domain(0, 2, "Cell")
            w.set_domain_node_count(0, n)
            w.add_relation(0, 0, 0, n, len(csr_col), 0, csr_off, csr_col)
            w.set_metadata("relation.0.name", "NEXT")
            w.finalize()

        # Step 1: Python generates f32 .npy with edge cases -> C++ mmap execute & export
        temps_in = np.array([70.0 + 0.5 * i for i in range(n)], dtype=np.float32)
        temps_in[7] = np.float32("nan")
        temps_in[13] = np.float32("-0.0")
        temps_in[19] = np.float32(1e-40)   # subnormal f32
        temps_in[23] = np.float32("inf")
        temps_in[29] = np.float32("-inf")

        py_npy_in = tmp / "py_in.npy"
        cpp_npy_out = tmp / "cpp_out.npy"
        cpp_bits_out = tmp / "cpp_walk1.bits"
        java_npy_out = tmp / "java_out.npy"
        java_bits_out = tmp / "java_walk2.bits"
        np.save(py_npy_in, temps_in)

        snap = ig.Snapshot(str(imps_path))
        try:
            vec_q = """
            (query
              (param $temp (vec f32 "Cell"))
              (param $seed (frontier "Cell"))
              (let ([shifted (+ $temp 1.5)])
                (collect :vec "shifted" shifted)))
            """
            walk_q = """
            (query
              (param $seed (frontier "Cell"))
              (let ([nxt (walk :out "NEXT" $seed)])
                (collect :frontier-ids "nxt" nxt)))
            """
            impb_vec = ig.compile_impscm(vec_q, snap).impb_bytes
            impb_walk = ig.compile_impscm(walk_q, snap).impb_bytes

            with ig.Sidecar.open_npy(str(py_npy_in), snapshot=snap._native, domain_id=0) as sc_in:
                with native.VmWorkspace(2 * 1024 * 1024) as ws:
                    rc = ws.execute_params(
                        impb_vec,
                        snap._native,
                        [
                            {"param_id": 0, "sidecar": sc_in},
                            {"param_id": 1, "kind": 6, "domain_id": 0, "ids": [0, 1]},
                        ],
                    )
                    assert rc == 0, f"C++ vec query failed: rc={rc}"
                    ws.export_output_vec(0, str(cpp_npy_out), format="npy", dtype="f32")

            with native.VmWorkspace(2 * 1024 * 1024) as ws_w1:
                rc = ws_w1.execute_params(
                    impb_walk,
                    snap._native,
                    [{"param_id": 0, "kind": 6, "domain_id": 0, "ids": [0, 10, 61]}],
                )
                assert rc == 0, f"C++ walk 1 failed: rc={rc}"
                ws_w1.export_frontier(1, str(cpp_bits_out), format="raw", dtype="bitset")

            # Step 2: Java reads C++'s .npy and .bits, runs +2.0 and Walk 2, exports Java .npy and .bits
            java_out = _run_java_runner(
                tmp, java_home, classpath,
                "roundtrip",
                str(imps_path), str(cpp_npy_out), str(cpp_bits_out),
                str(java_npy_out), str(java_bits_out), str(n),
            )
            assert "WALK2=[2, 12, 63]" in java_out, f"Unexpected Java walk2 output: {java_out}"

            # Step 3: Python np.load + C++ Sidecar read Java's exported .npy and .bits!
            expected = (temps_in.astype(np.float64) + 1.5).astype(np.float32)
            expected = (expected.astype(np.float64) + 2.0).astype(np.float32)
            java_loaded = np.load(java_npy_out)
            assert java_loaded.dtype == np.float32
            assert java_loaded.shape == (n,)
            assert np.array_equal(java_loaded, expected, equal_nan=True), (
                f"Python->C++->Java->Python round-trip mismatch!\nexpected={expected[:10]}\ngot={java_loaded[:10]}"
            )

            # C++ opens Java's .npy AND Java's .bits for Walk 3 ({3, 13, 64})
            with ig.Sidecar.open_npy(str(java_npy_out), snapshot=snap._native, domain_id=0) as sc_jnpy, \
                 ig.Sidecar.open_raw(str(java_bits_out), "bitset", snapshot=snap._native, domain_id=0) as sc_jbits:
                assert sc_jnpy.dtype == "f32" and sc_jnpy.count == n
                with native.VmWorkspace(2 * 1024 * 1024) as ws_w3:
                    rc = ws_w3.execute_params(
                        impb_walk, snap._native, [{"param_id": 0, "sidecar": sc_jbits}]
                    )
                    assert rc == 0, f"C++ walk 3 from Java .bits failed: rc={rc}"
                    out3 = ws_w3.get_output(0)["data"]
                    assert out3 == [3, 13, 64], f"Expected walk3 [3, 13, 64], got {out3}"

            # Step 4: Negative parity across C++ and Java (<, > domain, big-endian all dtypes, bad_magic, 2d, bad_tail, nan_reject)
            neg_dir = tmp / "neg"
            neg_dir.mkdir()
            (neg_dir / "trunc.f32").write_bytes(np.ones(n - 1, dtype=np.float32).tobytes())
            (neg_dir / "over.f32").write_bytes(np.ones(n + 1, dtype=np.float32).tobytes())
            np.save(neg_dir / "under.npy", np.ones(n - 1, dtype=np.float32))
            np.save(neg_dir / "over.npy", np.ones(n + 1, dtype=np.float32))
            (neg_dir / "bad_magic.npy").write_bytes(b"NOT_A_NPY_FILE!!")
            f65 = np.ones(n, dtype=np.float32).tobytes()
            for be_dt in (">f4", ">f8", ">i8", ">u8", ">u4"):
                np.save(neg_dir / f"be_{be_dt[1:]}.npy", np.ones(n, dtype=np.dtype(be_dt)))
            (neg_dir / "d2.npy").write_bytes(
                _make_npy_bytes("{'descr': '<f4', 'fortran_order': False, 'shape': (5, 13), }\n", f65)
            )
            (neg_dir / "bad_tail.bits").write_bytes(struct.pack("<QQ", 1, 2))
            nan_arr = np.ones(n, dtype=np.float32)
            nan_arr[3] = np.float32("nan")
            (neg_dir / "nan.f32").write_bytes(nan_arr.tobytes())

            # Verify C++ rejects all
            for label, fn in [
                ("trunc", lambda: ig.Sidecar.open_raw(str(neg_dir / "trunc.f32"), "f32", snap._native, 0)),
                ("over", lambda: ig.Sidecar.open_raw(str(neg_dir / "over.f32"), "f32", snap._native, 0)),
                ("under_npy", lambda: ig.Sidecar.open_npy(str(neg_dir / "under.npy"), snap._native, 0)),
                ("over_npy", lambda: ig.Sidecar.open_npy(str(neg_dir / "over.npy"), snap._native, 0)),
                ("bad_magic", lambda: ig.Sidecar.open_npy(str(neg_dir / "bad_magic.npy"), snap._native, 0)),
                ("be_f4", lambda: ig.Sidecar.open_npy(str(neg_dir / "be_f4.npy"), snap._native, 0)),
                ("be_f8", lambda: ig.Sidecar.open_npy(str(neg_dir / "be_f8.npy"), snap._native, 0)),
                ("be_i8", lambda: ig.Sidecar.open_npy(str(neg_dir / "be_i8.npy"), snap._native, 0)),
                ("be_u8", lambda: ig.Sidecar.open_npy(str(neg_dir / "be_u8.npy"), snap._native, 0)),
                ("be_u4", lambda: ig.Sidecar.open_npy(str(neg_dir / "be_u4.npy"), snap._native, 0)),
                ("2d_npy", lambda: ig.Sidecar.open_npy(str(neg_dir / "d2.npy"), snap._native, 0)),
                ("bad_tail", lambda: ig.Sidecar.open_raw(str(neg_dir / "bad_tail.bits"), "bitset", snap._native, 0)),
                ("nan_reject", lambda: ig.Sidecar.open_raw(str(neg_dir / "nan.f32"), "f32", snap._native, 0, "mmap", "reject")),
            ]:
                threw = False
                try:
                    sc_bad = fn()
                    sc_bad.close()
                except RuntimeError:
                    threw = True
                assert threw, f"C++ failed to reject negative case: {label}"

            # Verify Java rejects all identically
            neg_out = _run_java_runner(tmp, java_home, classpath, "negative", str(neg_dir), str(n))
            assert "JAVA_NEGATIVES_OK" in neg_out, f"Java negative check failed: {neg_out}"

            # Step 5: Full matrix parity across all 4 dtypes (f32, f64, i64, u64) x nullability (zero, partial, all-null)
            vb_zero = tmp / "vb_zero.bits"
            vb_part = tmp / "vb_part.bits"
            vb_all = tmp / "vb_all.bits"
            nw = (n + 63) // 64
            w_zero = np.zeros(nw, dtype=np.uint64)
            w_part = np.zeros(nw, dtype=np.uint64)
            for idx in range(n):
                w_zero[idx // 64] |= np.uint64(1 << (idx % 64))
                if idx not in (0, 7, 63, 64):
                    w_part[idx // 64] |= np.uint64(1 << (idx % 64))
            vb_zero.write_bytes(w_zero.tobytes())
            vb_part.write_bytes(w_part.tobytes())
            vb_all.write_bytes(np.zeros(nw, dtype=np.uint64).tobytes())

            for dt_str, np_dt, add_lit in [
                ("f32", np.float32, "2.5"),
                ("f64", np.float64, "2.5"),
                ("i64", np.int64, "10.0"),
                ("u64", np.uint64, "10.0"),
            ]:
                arr = np.array([10 + i for i in range(n)], dtype=np_dt)
                m_in = tmp / f"mat_{dt_str}.npy"
                np.save(m_in, arr)
                expr = f"(+ $v {add_lit})" if dt_str in ("f32", "f64") else f"(+ (cast $v f64) {add_lit})"
                q_mat = f'(query (param $v (vec {dt_str} "Cell")) (let ([out {expr}]) (collect :vec "out" out)))'
                impb_mat = ig.compile_impscm(q_mat, snap).impb_bytes
                out_dt = "f32" if dt_str == "f32" else "f64"

                for null_name, vb_arg in [("zero", vb_zero), ("partial", vb_part), ("all", vb_all)]:
                    cpp_out_p = tmp / f"cpp_mat_{dt_str}_{null_name}.npy"
                    java_out_p = tmp / f"java_mat_{dt_str}_{null_name}.npy"
                    with ig.Sidecar.open_npy(str(m_in), snap._native, 0, "mmap", "as_null", str(vb_arg)) as sc_m:
                        with native.VmWorkspace(2 * 1024 * 1024) as ws_m:
                            assert ws_m.execute_params(impb_mat, snap._native, [{"param_id": 0, "sidecar": sc_m}]) == 0
                            ws_m.export_output_vec(0, str(cpp_out_p), format="npy", dtype=out_dt)

                    j_out = _run_java_runner(
                        tmp, java_home, classpath,
                        "matrix", str(imps_path), str(m_in), str(vb_arg), dt_str, add_lit, str(java_out_p), str(n),
                    )
                    assert "JAVA_MATRIX_OK" in j_out
                    assert np.array_equal(np.load(cpp_out_p), np.load(java_out_p), equal_nan=True), (
                        f"Cross-engine mismatch for {dt_str} ({null_name})"
                    )

            # Step 6: P0+P1 Sub-slab open_raw_range + RELATION_BOUND + OP_SPMV :weight-vec :dag parity
            e_cnt = n - 1
            slab = np.zeros((4, e_cnt), dtype=np.float32)
            for c in range(4):
                slab[c] = np.array([float(c) + 0.25 * i for i in range(e_cnt)], dtype=np.float32)
            slab_path = tmp / "corners_slab.bin"
            slab_path.write_bytes(slab.tobytes())
            c_bytes = e_cnt * 4
            c2_off = 2 * c_bytes
            dag_q = """
            (query
              (param $seed (frontier "Cell"))
              (param $arc_w (vec f32))
              (let ([arr (spmv :fwd :max-plus "NEXT" $seed 0.0 :weight-vec $arc_w :dag)])
                (collect :vec "arr" arr)))
            """
            impb_dag = ig.compile_impscm(dag_q, snap).impb_bytes
            cpp_dag_out = tmp / "cpp_dag.npy"
            java_dag_out = tmp / "java_dag.npy"
            with ig.Sidecar.open_raw_range(
                str(slab_path), c2_off, c_bytes, "f32", snap._native, 0,
                io_mode="mmap", nan_policy="reject", relation_bound=True, strict_align_64=True,
            ) as sc_slab:
                with native.VmWorkspace(2 * 1024 * 1024) as ws_dag:
                    assert ws_dag.execute_params(
                        impb_dag, snap._native,
                        [{"param_id": 0, "kind": 6, "domain_id": 0, "ids": [0]}, {"param_id": 1, "sidecar": sc_slab}],
                    ) == 0
                    ws_dag.export_output_vec(0, str(cpp_dag_out), format="npy", dtype="f64")
            j_dag = _run_java_runner(
                tmp, java_home, classpath,
                "spmv_slab", str(imps_path), str(slab_path), str(c2_off), str(c_bytes), str(e_cnt), str(java_dag_out),
            )
            assert "JAVA_SPMV_SLAB_OK" in j_dag
            assert np.array_equal(np.load(cpp_dag_out), np.load(java_dag_out), equal_nan=True)
            assert math.isclose(float(np.load(cpp_dag_out)[64]), 632.0, abs_tol=1e-12)

            # Step 7: P2+P3 CompositeSnapshot (native :edge-attr overlay + virtual CSR JUMP2) C++ <-> Java parity
            delay_arr = np.array([2.0 + 0.25 * i for i in range(e_cnt)], dtype=np.float32)
            j_off = np.array([min(u, n - 2) for u in range(n)] + [n - 2], dtype=np.uint32)
            j_col = np.array([u + 2 for u in range(n - 2)], dtype=np.uint32)
            delay_p = tmp / "comp_delay.f32"
            j_off_p = tmp / "comp_joff.u32"
            j_col_p = tmp / "comp_jcol.u32"
            delay_p.write_bytes(delay_arr.tobytes())
            j_off_p.write_bytes(j_off.tobytes())
            j_col_p.write_bytes(j_col.tobytes())

            cb = ig.CompositeBuilder(snap._native)
            cb.attach_edge_attr(0, "delay", delay_arr, nan_policy="reject")
            cb.attach_relation_csr("JUMP2", 0, 0, j_off, j_col)
            comp_cpp = cb.build()
            comp_q = """
            (query
              (param $seed (frontier "Cell"))
              (let ([arr (spmv :fwd :max-plus "NEXT" $seed 0.0 :edge-attr "delay" :dag)]
                    [j   (walk :out "JUMP2" $seed)])
                (collect :vec "arr" arr)
                (collect :frontier-ids "j" j)))
            """
            impb_comp = ig.compile_impscm(comp_q, comp_cpp).impb_bytes
            cpp_comp_out = tmp / "cpp_comp.npy"
            java_comp_out = tmp / "java_comp.npy"
            with native.VmWorkspace(2 * 1024 * 1024) as ws_c:
                assert ws_c.execute_params(impb_comp, comp_cpp, [{"param_id": 0, "kind": 6, "domain_id": 0, "ids": [0, 1]}]) == 0
                assert ws_c.get_output(1)["data"] == [2, 3]
                ws_c.export_output_vec(0, str(cpp_comp_out), format="npy", dtype="f64")

            j_comp = _run_java_runner(
                tmp, java_home, classpath,
                "composite", str(imps_path), str(delay_p), str(j_off_p), str(j_col_p), str(n), str(java_comp_out),
            )
            assert "JAVA_COMPOSITE_OK" in j_comp
            assert np.array_equal(np.load(cpp_comp_out), np.load(java_comp_out), equal_nan=True)
            assert math.isclose(float(np.load(cpp_comp_out)[64]), 632.0, abs_tol=1e-12)
        finally:
            snap.close()

    print("test_sidecar_cross_engine_parity: ALL PASSED (Python <-> C++ <-> Java bit-exact + 6 negative parity cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

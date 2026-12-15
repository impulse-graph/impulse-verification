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
        } else if ("negative".equals(mode)) {
            Path dir = Path.of(args[1]);
            int n = Integer.parseInt(args[2]);
            expectThrows(() -> DomainSidecar.openRaw(dir.resolve("trunc.f32"), DomainSidecar.Dtype.F32, "Cell", n), "trunc");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("bad_magic.npy"), "Cell", n), "bad_magic");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("be.npy"), "Cell", n), "be_npy");
            expectThrows(() -> DomainSidecar.openNpy(dir.resolve("d2.npy"), "Cell", n), "2d_npy");
            expectThrows(() -> DomainSidecar.openRaw(dir.resolve("bad_tail.bits"), DomainSidecar.Dtype.FRONTIER_BITSET, "Cell", n), "bad_tail");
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
    cmd = [str(javac), "-cp", classpath, "-d", str(tmp_dir), str(src_path)]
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

            # Step 4: Negative parity across C++ and Java
            neg_dir = tmp / "neg"
            neg_dir.mkdir()
            (neg_dir / "trunc.f32").write_bytes(np.ones(n - 1, dtype=np.float32).tobytes())
            (neg_dir / "bad_magic.npy").write_bytes(b"NOT_A_NPY_FILE!!")
            f65 = np.ones(n, dtype=np.float32).tobytes()
            (neg_dir / "be.npy").write_bytes(
                _make_npy_bytes("{'descr': '>f4', 'fortran_order': False, 'shape': (65,), }\n", f65)
            )
            (neg_dir / "d2.npy").write_bytes(
                _make_npy_bytes("{'descr': '<f4', 'fortran_order': False, 'shape': (5, 13), }\n", f65)
            )
            (neg_dir / "bad_tail.bits").write_bytes(struct.pack("<QQ", 1, 2))
            nan_arr = np.ones(n, dtype=np.float32)
            nan_arr[3] = np.float32("nan")
            (neg_dir / "nan.f32").write_bytes(nan_arr.tobytes())

            # Verify C++ rejects all 6
            for label, fn in [
                ("trunc", lambda: ig.Sidecar.open_raw(str(neg_dir / "trunc.f32"), "f32", snap._native, 0)),
                ("bad_magic", lambda: ig.Sidecar.open_npy(str(neg_dir / "bad_magic.npy"), snap._native, 0)),
                ("be_npy", lambda: ig.Sidecar.open_npy(str(neg_dir / "be.npy"), snap._native, 0)),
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

            # Verify Java rejects all 6 identically
            neg_out = _run_java_runner(tmp, java_home, classpath, "negative", str(neg_dir), str(n))
            assert "JAVA_NEGATIVES_OK" in neg_out, f"Java negative check failed: {neg_out}"
        finally:
            snap.close()

    print("test_sidecar_cross_engine_parity: ALL PASSED (Python <-> C++ <-> Java bit-exact + 6 negative parity cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

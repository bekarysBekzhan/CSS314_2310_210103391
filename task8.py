#!/usr/bin/env python3
"""Task 8 (CPU path): 1024x1024 matrix multiplication -- tiled vs. non-tiled, across threads.

Pure-Python loops hide cache behaviour behind interpreter overhead, and numpy's `@` is already
tiled inside BLAS, so the inner kernels are a small C library embedded below. The script compiles
it at run time with gcc (MinGW on Windows is fine), loads it with ctypes, and drives it from
Python threads (ctypes releases the GIL during the call, so the threads run in parallel).
Each thread owns a disjoint band of rows of C, so there are no data races.

Variants (all float64, C = A x B):
  Non-tiled ijk : textbook loops; the inner loop walks B down a column (8 KB stride) -> a new
                  cache line on every multiply-add.
  Non-tiled ikj : same, but loop order fixed so B is read along rows (contiguous); isolates the
                  loop-order effect from the tiling effect. B (8 MB) is re-streamed once per row.
  Tiled 16x16   : 3 tiles = 6 KB working set, fits L1.
  Tiled 64x64   : 3 tiles = 96 KB working set, too big for most L1s but fits L2.

Python cannot read hardware cache-miss counters, so "cache miss latency" is INFERRED:
extra ns per multiply-add (per core) above the fastest variant is time lost to memory stalls.

Usage: python3 task8.py [max_threads]
"""
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N = 1024
REPEATS = 3

C_SRC = r"""
#include <stddef.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
#define MIN(a,b) ((a) < (b) ? (a) : (b))

EXPORT void mm_ijk(const double *__restrict A, const double *__restrict B,
                   double *__restrict C, int n, int r0, int r1) {
    for (int i = r0; i < r1; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s += A[(size_t)i*n + k] * B[(size_t)k*n + j];
            C[(size_t)i*n + j] = s;
        }
}

EXPORT void mm_ikj(const double *__restrict A, const double *__restrict B,
                   double *__restrict C, int n, int r0, int r1) {
    for (int i = r0; i < r1; i++)
        for (int k = 0; k < n; k++) {
            double a = A[(size_t)i*n + k];
            for (int j = 0; j < n; j++) C[(size_t)i*n + j] += a * B[(size_t)k*n + j];
        }
}

EXPORT void mm_tiled(const double *__restrict A, const double *__restrict B,
                     double *__restrict C, int n, int r0, int r1, int bs) {
    for (int ii = r0; ii < r1; ii += bs) {
        int imax = MIN(ii + bs, r1);
        for (int kk = 0; kk < n; kk += bs) {
            int kmax = MIN(kk + bs, n);
            for (int jj = 0; jj < n; jj += bs) {
                int jmax = MIN(jj + bs, n);
                for (int i = ii; i < imax; i++)
                    for (int k = kk; k < kmax; k++) {
                        double a = A[(size_t)i*n + k];
                        for (int j = jj; j < jmax; j++)
                            C[(size_t)i*n + j] += a * B[(size_t)k*n + j];
                    }
            }
        }
    }
}
"""


def build_kernel():
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        sys.exit("No C compiler (gcc/cc/clang) found on PATH. Install gcc (e.g. MinGW-w64 / MSYS2 on "
                 "Windows) and re-run.")
    d = tempfile.mkdtemp(prefix="task8_")
    src = os.path.join(d, "kernel.c")
    lib = os.path.join(d, "kernel.dll" if sys.platform == "win32" else "kernel.so")
    with open(src, "w") as f:
        f.write(C_SRC)
    cmd = [cc, "-O3", "-shared", src, "-o", lib]
    cmd += ["-static-libgcc"] if sys.platform == "win32" else ["-fPIC"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"Compile failed:\n{r.stderr}")
    return ctypes.CDLL(lib)


def main():
    lib = build_kernel()
    vp, ci = ctypes.c_void_p, ctypes.c_int
    lib.mm_ijk.argtypes = lib.mm_ikj.argtypes = [vp, vp, vp, ci, ci, ci]
    lib.mm_tiled.argtypes = [vp, vp, vp, ci, ci, ci, ci]
    lib.mm_ijk.restype = lib.mm_ikj.restype = lib.mm_tiled.restype = None

    rng = np.random.default_rng(0)
    A, B = rng.random((N, N)), rng.random((N, N))
    C = np.zeros((N, N))
    ref = A @ B
    pa, pb, pc = (vp(M.ctypes.data) for M in (A, B, C))

    variants = [
        ("Non-tiled ijk (strided B)", lambda r0, r1: lib.mm_ijk(pa, pb, pc, N, r0, r1), 0),
        ("Non-tiled ikj (row-wise B)", lambda r0, r1: lib.mm_ikj(pa, pb, pc, N, r0, r1), 0),
        ("Tiled 16x16", lambda r0, r1: lib.mm_tiled(pa, pb, pc, N, r0, r1, 16), 16),
        ("Tiled 64x64", lambda r0, r1: lib.mm_tiled(pa, pb, pc, N, r0, r1, 64), 64),
    ]

    max_threads = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    counts = sorted({1, max_threads})
    macs = N ** 3
    print(f"Matrix multiply {N}x{N} float64 ({2*macs/1e9:.2f} GFLOP) | logical cores: {os.cpu_count()} | "
          f"thread counts: {counts} | best of {REPEATS} runs")
    print("Tile working sets (3 tiles of bs*bs doubles): "
          f"16x16 = {3*16*16*8/1024:.0f} KB, 64x64 = {3*64*64*8/1024:.0f} KB; matrix B = {N*N*8/2**20:.0f} MB\n")

    for p in counts:
        bands = [(i * N // p, (i + 1) * N // p) for i in range(p)]
        rows = []
        with ThreadPoolExecutor(max_workers=p) as pool:
            for name, fn, _ in variants:
                best = float("inf")
                for _ in range(REPEATS):
                    C[:] = 0.0
                    t0 = time.perf_counter()
                    for f in [pool.submit(fn, r0, r1) for r0, r1 in bands]:
                        f.result()
                    best = min(best, time.perf_counter() - t0)
                assert np.allclose(C, ref, rtol=1e-9), f"wrong result: {name}"
                rows.append((name, best))

        per_core_ns = {name: t * p / macs * 1e9 for name, t in rows}   # ns per multiply-add per core
        best_ns = min(per_core_ns.values())
        slowest = max(t for _, t in rows)
        print(f"--- {p} thread(s) ---")
        hdr = (f"{'Variant':<27} | {'Time':>9} | {'GFLOP/s':>8} | {'ns/MAC/core':>11} | "
               f"{'Extra stall':>11} | {'vs slowest':>10}")
        print(hdr)
        print("-" * len(hdr))
        for name, t in rows:
            print(f"{name:<27} | {t*1000:>6.0f} ms | {2*macs/t/1e9:>8.2f} | {per_core_ns[name]:>11.3f} | "
                  f"{per_core_ns[name]-best_ns:>8.3f} ns | {slowest/t:>9.1f}x")
        t = dict(rows)
        print(f"\nNon-tiled ijk is {t[variants[0][0]]/t['Tiled 64x64']:.1f}x slower than Tiled 64x64; "
              f"Tiled 16x16 vs 64x64: {t['Tiled 16x16']/t['Tiled 64x64']:.2f}x.\n")

    print("'Extra stall' = per-core ns per multiply-add above the fastest variant: an inferred estimate of "
          "time spent waiting on cache misses\n(hardware miss counters are not readable from Python).")


if __name__ == "__main__":
    main()

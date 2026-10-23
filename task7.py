#!/usr/bin/env python3
"""Task 7: arithmetic intensity vs. memory bottlenecks.

Kernel A (memory-bound)  : B[i] = A[i]                         -> ~0 FLOPs per 16 bytes moved
Kernel B (compute-bound) : B[i] = sin(A[i])*cos(A[i]) + tan(A[i]) -> hundreds of cycles per 16 bytes

30,000,000 float64 elements (240 MB per array). Each run splits the array into one
contiguous chunk per worker thread (numpy releases the GIL inside these kernels, so the
threads really run in parallel). Kernel B is processed in cache-sized blocks so its
temporaries stay in L2 and it does not secretly become memory-bound.

Efficiency = Speedup / Cores, with Speedup = T(1) / T(p).

Usage: python3 task7.py [max_cores]     (default max_cores = all logical cores)
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N = 30_000_000
BLOCK = 16_384            # 128 KB per temporary: stays in cache
REPEATS_COPY = 5
REPEATS_MATH = 3
GAP = 0.15                # efficiency gap needed to call a kernel "stalled" vs. the other

A = B = None


def copy_chunk(bounds):
    lo, hi = bounds
    np.copyto(B[lo:hi], A[lo:hi])


def math_chunk(bounds):
    lo, hi = bounds
    t1 = np.empty(BLOCK)
    t2 = np.empty(BLOCK)
    for s in range(lo, hi, BLOCK):
        e = min(s + BLOCK, hi)
        n = e - s
        a, x, y = A[s:e], t1[:n], t2[:n]
        np.sin(a, out=x)
        np.cos(a, out=y)
        np.multiply(x, y, out=x)
        np.tan(a, out=y)
        np.add(x, y, out=B[s:e])


def run(kernel, p, repeats):
    parts = [(i * N // p, (i + 1) * N // p) for i in range(p)]
    best = float("inf")
    with ThreadPoolExecutor(max_workers=p) as pool:
        list(pool.map(kernel, [(0, 1)] * p))            # warm-up: start threads
        for _ in range(repeats):
            t0 = time.perf_counter()
            list(pool.map(kernel, parts))
            best = min(best, time.perf_counter() - t0)
    return best


def verify(kernel_name):
    idx = slice(None, None, 300)
    a = A[idx]
    if kernel_name == "copy":
        assert np.array_equal(B[idx], a), "copy result wrong"
    else:
        assert np.allclose(B[idx], np.sin(a) * np.cos(a) + np.tan(a)), "math result wrong"


def main():
    global A, B
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else (os.cpu_count() or 1)
    counts = sorted({1, 2, cores})

    A = np.random.default_rng(0).random(N)               # values in [0, 1)
    B = np.zeros(N)                                       # pre-touch pages so timing excludes page faults

    print(f"N = {N:,} float64 ({N*8/1e6:.0f} MB per array) | logical cores: {os.cpu_count()} | "
          f"core counts tested: {counts} | best of {REPEATS_COPY}/{REPEATS_MATH} runs")
    if os.cpu_count() and os.cpu_count() > 1:
        print("Note: 'max cores' counts logical CPUs; with hyper-threading the compute kernel also "
              "scales sub-linearly beyond the physical core count.")
    print()

    kernels = [
        ("A: Copy  B[i]=A[i]", "copy", copy_chunk, REPEATS_COPY),
        ("B: Math  sin*cos+tan", "math", math_chunk, REPEATS_MATH),
    ]
    eff_max = {}
    for title, name, fn, reps in kernels:
        times = {}
        for p in counts:
            B[:] = 0.0
            times[p] = run(fn, p, reps)
            verify(name)
        t1 = times[1]
        print(f"Kernel {title}")
        print(f"{'Cores':>6} | {'Time':>10} | {'Speedup':>8} | {'Efficiency':>10} | {'Throughput':>14}")
        print("-" * 6 + "-+-" + "-" * 10 + "-+-" + "-" * 8 + "-+-" + "-" * 10 + "-+-" + "-" * 14)
        for p in counts:
            s = t1 / times[p]
            thr = (f"{2*N*8/times[p]/1e9:7.1f} GB/s" if name == "copy"
                   else f"{N/times[p]/1e6:7.1f} Melem/s")
            print(f"{p:>6} | {times[p]*1000:>7.1f} ms | {s:>7.2f}x | {s/p*100:>9.0f}% | {thr:>14}")
        eff_max[name] = (t1 / times[counts[-1]]) / counts[-1]
        print()

    pmax = counts[-1]
    print("=== Verdict ===")
    if (os.cpu_count() or 1) < 2 and len(sys.argv) < 2:
        print("Cannot determine: only 1 CPU core is available, so extra workers just time-slice the "
              "same core.\nRe-run on a multi-core machine to see which kernel hits the memory-bandwidth wall.")
        return
    ec, em = eff_max["copy"], eff_max["math"]
    print(f"Efficiency at {pmax} cores: Copy = {ec*100:.0f}%, Math = {em*100:.0f}%")
    if ec < em - GAP:
        print("Kernel A (vector copy) stalled in scaling due to MEMORY CHANNEL SATURATION: adding cores "
              "did not add bandwidth.\nKernel B (sin*cos+tan) kept scaling because it is COMPUTE-BOUND "
              "(many cycles of math per byte fetched).")
    elif em < ec - GAP:
        print("Kernel B scaled worse than the copy kernel -- unexpected; likely hyper-threading/shared "
              "execution units or system noise. Re-run with fewer background tasks.")
    else:
        print("No clear separation: both kernels scaled similarly. The memory system may have enough "
              "channels for this core count; try more cores or a larger N.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Task 5: the overhead crossover point for y[i] = a * x[i] + b.

For each N it times
  * serial    : one call to the kernel over the whole array (single thread)
  * threads   : ThreadPoolExecutor, one chunk per core (numpy releases the GIL)
  * processes : multiprocessing.Pool, one chunk per core, arrays in shared memory
then reports the range of N where each parallel mode flips from SLOWER than
serial to FASTER, first on the test grid and then refined by bisection.

Pools are created once and warmed up before timing, so the numbers include the
per-call dispatch/synchronization cost but not one-time pool startup.

Usage: python3 task5.py [workers]      (default workers = all logical cores)
"""
import math
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool, shared_memory

import numpy as np

SIZES = [100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000]
A, B = 2.5, 1.0
REFINE_STEPS = 8

X = Y = None 


def _attach(name, n):
    global X, Y
    shm = shared_memory.SharedMemory(name=name)
    _attach.shm = shm                       
    X = np.ndarray((n,), dtype=np.float64, buffer=shm.buf)
    Y = np.ndarray((n,), dtype=np.float64, buffer=shm.buf, offset=n * 8)


def kernel(bounds):
    """y[lo:hi] = A * x[lo:hi] + B (in place, no temporaries)."""
    lo, hi = bounds
    np.multiply(X[lo:hi], A, out=Y[lo:hi])
    np.add(Y[lo:hi], B, out=Y[lo:hi])


def chunks(n, p):
    return [(i * n // p, (i + 1) * n // p) for i in range(p)]


def median_time(fn, n):
    reps = int(min(1000, max(5, 2e7 // n)))
    fn()                               
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return statistics.median(ts) / 1e9


def fmt_t(s):
    if s < 1e-3:
        return f"{s*1e6:8.1f} us"
    return f"{s*1e3:8.3f} ms"


def find_crossover(sizes, speedups):
    """Smallest grid index k such that parallel is faster (speedup > 1) for every N >= sizes[k]."""
    if speedups[-1] <= 1.0:
        return "never", None
    k = len(sizes) - 1
    while k > 0 and speedups[k - 1] > 1.0:
        k -= 1
    if k == 0:
        return "always", (None, sizes[0])
    return "crossover", (sizes[k - 1], sizes[k])


class Bench:
    def __init__(self, workers, max_n):
        self.p = workers
        self.shm = shared_memory.SharedMemory(create=True, size=2 * max_n * 8)
        global X, Y
        X = np.ndarray((max_n,), dtype=np.float64, buffer=self.shm.buf)
        Y = np.ndarray((max_n,), dtype=np.float64, buffer=self.shm.buf, offset=max_n * 8)
        X[:] = np.arange(max_n, dtype=np.float64) % 1000
        self.threads = ThreadPoolExecutor(max_workers=workers)
        self.procs = Pool(workers, initializer=_attach, initargs=(self.shm.name, max_n))
        self.procs.map(kernel, [(0, 1)] * workers)  
        list(self.threads.map(kernel, [(0, 1)] * workers))

    def close(self):
        global X, Y
        self.procs.close(); self.procs.join()
        self.threads.shutdown()
        X = Y = None
        self.shm.close(); self.shm.unlink()

    def _modes(self, n):
        parts = chunks(n, self.p)
        return {
            "serial":  lambda: kernel((0, n)),
            "threads": lambda: list(self.threads.map(kernel, parts)),
            "procs":   lambda: self.procs.map(kernel, parts, chunksize=1),
        }

    def measure(self, n):
        modes = self._modes(n)
        expected = A * X[:n] + B
        for name, fn in modes.items():                   
            Y[:n] = 0.0
            fn()
            assert np.allclose(Y[:n], expected), f"wrong result: {name}, N={n}"
        return {name: median_time(fn, n) for name, fn in modes.items()}

    def refine(self, mode, lo, hi):
        """Bisect (geometric midpoints) between lo (parallel slower) and hi (faster)."""
        for _ in range(REFINE_STEPS):
            mid = int(math.sqrt(lo * hi))
            if mid <= lo or mid >= hi:
                break
            t = self.measure(mid)
            if t["serial"] / t[mode] > 1.0:
                hi = mid
            else:
                lo = mid
        return lo, hi


def main():
    cores = os.cpu_count() or 1
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else cores
    print(f"y[i] = {A} * x[i] + {B} | float64 | logical cores: {cores} | workers: {workers}")
    print("Median per-call time; pools pre-started (startup excluded, per-call dispatch included)\n")

    bench = Bench(workers, max(SIZES))
    try:
        res = {n: bench.measure(n) for n in SIZES}

        hdr = f"{'N':>12} | {'Serial':>11} | {'Threads':>11} | {'Speedup':>8} | {'Processes':>11} | {'Speedup':>8}"
        print(hdr)
        print("-" * len(hdr))
        sp = {"threads": [], "procs": []}
        for n in SIZES:
            r = res[n]
            st, sq = r["serial"] / r["threads"], r["serial"] / r["procs"]
            sp["threads"].append(st); sp["procs"].append(sq)
            print(f"{n:>12,} | {fmt_t(r['serial'])} | {fmt_t(r['threads'])} | {st:>7.2f}x | "
                  f"{fmt_t(r['procs'])} | {sq:>7.2f}x")

        if workers == 1:
            print("\nCrossover analysis skipped: with 1 worker the 'parallel' run does the same work "
                  "as serial plus dispatch overhead,\nso it cannot legitimately win (any speedup > 1 "
                  "above is timing noise). Re-run on a multi-core CPU.")
        else:
            print("\nCrossover (parallel SLOWER than serial -> FASTER than serial):")
            for mode, label in (("threads", "Thread pool "), ("procs", "Process pool")):
                kind, br = find_crossover(SIZES, sp[mode])
                if kind == "never":
                    print(f"  {label}: never faster than serial for any tested N (up to {SIZES[-1]:,}).")
                elif kind == "always":
                    print(f"  {label}: already faster at the smallest tested N = {SIZES[0]:,}; "
                          f"crossover is below that.")
                else:
                    lo, hi = bench.refine(mode, *br)
                    print(f"  {label}: slower at N = {br[0]:,}, faster at N = {br[1]:,} (test grid)")
                    print(f"  {'':12}  refined by bisection: crossover between "
                          f"N = {lo:,} and N = {hi:,}")
    finally:
        bench.close()


if __name__ == "__main__":
    main()

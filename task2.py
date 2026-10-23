#!/usr/bin/env python3
"""Task 2: multi-core scaling of array summation vs. Amdahl's Law (P = 0.95)."""
import os
import time
from multiprocessing import Pool, shared_memory

import numpy as np

N = 32_000_000        
REPEATS = 5            
P_PARALLEL = 0.95       

_shm = None
_arr = None


def _init(name, n):
    """Attach each worker to the shared array (no copying / pickling of data)."""
    global _shm, _arr
    _shm = shared_memory.SharedMemory(name=name)
    _arr = np.ndarray((n,), dtype=np.int64, buffer=_shm.buf)


def _partial_sum(bounds):
    lo, hi = bounds
    return int(_arr[lo:hi].sum())


def chunks(n, p):
    step = -(-n // p)  # ceil division
    return [(i, min(i + step, n)) for i in range(0, n, step)]


def amdahl(p, par=P_PARALLEL):
    return 1.0 / ((1.0 - par) + par / p)


def bench(p, name, n, expected):
    parts = chunks(n, p)
    best = float("inf")
    with Pool(processes=p, initializer=_init, initargs=(name, n)) as pool:
        pool.map(_partial_sum, [(0, 1)] * p)  
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            total = sum(pool.map(_partial_sum, parts, chunksize=1))
            dt = time.perf_counter() - t0
            assert total == expected, f"wrong sum with p={p}"
            best = min(best, dt)
    return best


def main():
    max_cores = os.cpu_count() or 1
    counts = sorted({1, 2, 4, max_cores, max_cores * 2})

    shm = shared_memory.SharedMemory(create=True, size=N * 8)
    try:
        arr = np.ndarray((N,), dtype=np.int64, buffer=shm.buf)
        arr[:] = np.arange(N, dtype=np.int64) % 1000
        expected = int(arr.sum())

        print(f"Array size: {N:,} int64 | max_cores: {max_cores} | "
              f"best of {REPEATS} runs | Amdahl P = {P_PARALLEL}")
        print(f"Worker counts tested: {counts}\n")

        results = {p: bench(p, shm.name, N, expected) for p in counts}
    finally:
        del arr
        shm.close()
        shm.unlink()

    t1 = results[1]
    line = "+--------+-------------+---------+---------------------+"
    print(line)
    print(f"| {'Cores':>6} | {'Wall Time':>11} | {'Speedup':>7} | {'Amdahl Upper Bound':>19} |")
    print(line)
    for p in counts:
        print(f"| {p:>6} | {results[p]*1000:>8.2f} ms | {t1/results[p]:>6.2f}x | {amdahl(p):>18.2f}x |")
    print(line)
    print(f"\nAmdahl limit as p -> inf: {1/(1-P_PARALLEL):.1f}x")


if __name__ == "__main__":
    main()

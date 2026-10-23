#!/usr/bin/env python3
"""Task 3: cache line contention (false sharing) in Python.

Python threads are serialized by the GIL, so they cannot contend for a cache line.
We use worker *processes* writing into one shared-memory array instead.

Variants (each worker increments its own counter ITERS times):
  1. Unpadded shared : counts[i] adjacent 8-byte slots -> 8 slots per 64-byte line.
  2. Padded shared   : counts[i*8] -> one slot per 64-byte cache line.
  3. Local           : plain local variable, single write to shared slot at the end.

Usage: python3 task3.py [workers] [iters]   (default workers = physical core count)
"""
import glob
import multiprocessing as mp
import os
import sys
import time
from multiprocessing import shared_memory

ITERS = 50_000_000
CACHE_LINE = 64
SLOTS_PER_LINE = CACHE_LINE // 8


def physical_cores():
    """Unique (package, core_id) pairs from sysfs; fall back to logical CPU count."""
    pairs = set()
    for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology"):
        try:
            with open(f"{d}/physical_package_id") as f1, open(f"{d}/core_id") as f2:
                pairs.add((f1.read().strip(), f2.read().strip()))
        except OSError:
            return os.cpu_count() or 1
    return len(pairs) or os.cpu_count() or 1


def worker(name, idx, stride, mode, iters, barrier):
    shm = shared_memory.SharedMemory(name=name)
    counts = shm.buf.cast("Q")          # real uint64 slots in shared memory
    slot = idx * stride
    barrier.wait()                      # start all workers together
    if mode == "local":
        x = 0
        for _ in range(iters):
            x += 1
        counts[slot] = x                # single write at the end
    else:
        for _ in range(iters):
            counts[slot] += 1           # read-modify-write on the shared slot
    counts.release()
    shm.close()


def run(mode, n, iters):
    stride = SLOTS_PER_LINE if mode == "padded" else 1
    shm = shared_memory.SharedMemory(create=True, size=max(4096, n * stride * 8))
    try:
        shm.buf[:] = bytes(len(shm.buf))
        barrier = mp.Barrier(n + 1)
        procs = [mp.Process(target=worker, args=(shm.name, i, stride, mode, iters, barrier))
                 for i in range(n)]
        for p in procs:
            p.start()
        barrier.wait()
        t0 = time.perf_counter()
        for p in procs:
            p.join()
        dt = time.perf_counter() - t0
        counts = shm.buf.cast("Q")
        for i in range(n):              # verify
            assert counts[i * stride] == iters, f"bad count in worker {i}"
        counts.release()
        return dt
    finally:
        shm.close()
        shm.unlink()


def main():
    phys = physical_cores()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else phys
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else ITERS

    print(f"Physical cores: {phys} | logical CPUs: {os.cpu_count()} | workers used: {n}")
    print(f"Increments per worker: {iters:,} | cache line: {CACHE_LINE} bytes\n")

    t_un = run("unpadded", n, iters)
    t_pad = run("padded", n, iters)
    t_loc = run("local", n, iters)

    print(f"{'Variant':<30} {'Wall Time':>10}")
    print(f"{'-'*30} {'-'*10}")
    print(f"{'Unpadded shared (false share)':<30} {t_un:>8.2f} s")
    print(f"{'Padded shared (64B stride)':<30} {t_pad:>8.2f} s")
    print(f"{'Local + single final write':<30} {t_loc:>8.2f} s")
    print(f"\nExecution ratio  Unpadded / Padded : {t_un/t_pad:.2f}x")
    print(f"Execution ratio  Unpadded / Local  : {t_un/t_loc:.2f}x")


if __name__ == "__main__":
    main()

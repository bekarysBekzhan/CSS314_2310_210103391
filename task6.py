#!/usr/bin/env python3
"""Task 6: synchronization cost & data loss (race conditions).

4 threads each try to increment a shared counter 2,000,000 times (expected 8,000,000).

Two unsynchronized variants are shown, because CPython (3.10+) only switches threads
at certain points (loop back-edges, function calls):
  * plain   : `counter += 1`                     -- often loses NOTHING on modern CPython
                                                    (no switch point between load and store)
  * rmw     : `counter = add_one(counter)`        -- a non-atomic read-modify-write that spans
                                                    a function call, so a thread switch can land
                                                    between the read and the write => lost updates
                                                    (same bug as `x = x + compute()` in real code)
The correct version wraps the whole read-modify-write in a threading.Lock.
"""
import statistics
import sys
import threading
import time

THREADS = 4
PER_THREAD = 2_000_000
EXPECTED = THREADS * PER_THREAD
TRIALS = 3

counter = 0
lock = threading.Lock()


def add_one(v):
    return v + 1


def unsafe_plain():
    global counter
    for _ in range(PER_THREAD):
        counter += 1


def unsafe_rmw():
    global counter
    for _ in range(PER_THREAD):
        counter = add_one(counter)


def locked_plain():
    global counter
    for _ in range(PER_THREAD):
        with lock:
            counter += 1


def locked_rmw():
    global counter
    for _ in range(PER_THREAD):
        with lock:
            counter = add_one(counter)


def run(fn):
    global counter
    counter = 0
    barrier = threading.Barrier(THREADS + 1)

    def target():
        barrier.wait()
        fn()

    ths = [threading.Thread(target=target) for _ in range(THREADS)]
    for t in ths:
        t.start()
    barrier.wait()
    t0 = time.perf_counter()
    for t in ths:
        t.join()
    return counter, time.perf_counter() - t0


def report(title, unsafe_fn, locked_fn):
    print(f"=== {title} ===")
    u_times, l_times = [], []
    for k in range(1, TRIALS + 1):
        actual, dt = run(unsafe_fn)
        u_times.append(dt)
        lost = EXPECTED - actual
        print(f"[no lock] trial {k}: expected {EXPECTED:,} | actual {actual:>9,} | "
              f"lost {lost:>9,} ({lost / EXPECTED * 100:6.2f}%) | {dt:6.3f} s")
    for k in range(1, TRIALS + 1):
        actual, dt = run(locked_fn)
        l_times.append(dt)
        assert actual == EXPECTED, f"locked version lost updates: {actual}"
        print(f"[lock   ] trial {k}: expected {EXPECTED:,} | actual {actual:>9,} | "
              f"lost {0:>9,} ({0:6.2f}%) | {dt:6.3f} s")
    tu, tl = statistics.median(u_times), statistics.median(l_times)
    print(f"Median time  no lock: {tu:.3f} s | with lock: {tl:.3f} s")
    print(f"Synchronization penalty: +{tl - tu:.3f} s  ({tl / tu:.2f}x slower)\n")


def main():
    print(f"Python {sys.version.split()[0]} | {THREADS} threads x {PER_THREAD:,} increments | "
          f"expected final value: {EXPECTED:,} | median of {TRIALS} trials\n")
    report("Variant 1: plain `counter += 1`", unsafe_plain, locked_plain)
    report("Variant 2: read-modify-write spanning a call `counter = add_one(counter)`",
           unsafe_rmw, locked_rmw)


if __name__ == "__main__":
    main()

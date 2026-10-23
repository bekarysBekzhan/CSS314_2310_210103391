#!/usr/bin/env python3
"""Task 4: scheduling under skew -- static chunking vs. dynamic scheduling.

1,000 items; item i costs sleep(0.0001 * (i % 20)) seconds. 4 workers.
Sleeping releases the GIL, so Python threads genuinely overlap here.

  A  Static   : contiguous equal blocks (250 items per worker), decided up front.
  B1 Dynamic  : shared queue, chunk size 1; idle workers pull the next chunk.
  B2 Dynamic  : shared queue, chunk size 5.

Metrics: total wall time, and the finish-time delta between the first and last
worker to finish (idle time is what the fastest workers waste waiting).
"""
import queue
import statistics
import threading
import time

N_ITEMS = 1000
WORKERS = 4
REPEATS = 5
UNIT = 0.0001


def cost(i):
    return UNIT * (i % 20)


def do_item(i):
    time.sleep(cost(i))


def run(strategy, chunk=1):
    finish = [0.0] * WORKERS
    barrier = threading.Barrier(WORKERS + 1)

    if strategy == "static":
        per = N_ITEMS // WORKERS
        blocks = [range(w * per, (w + 1) * per if w < WORKERS - 1 else N_ITEMS)
                  for w in range(WORKERS)]
    else:
        q = queue.Queue()
        for s in range(0, N_ITEMS, chunk):
            q.put(range(s, min(s + chunk, N_ITEMS)))

    def worker(w):
        barrier.wait()
        if strategy == "static":
            for i in blocks[w]:
                do_item(i)
        else:
            while True:
                try:
                    items = q.get_nowait()
                except queue.Empty:
                    break
                for i in items:
                    do_item(i)
        finish[w] = time.perf_counter()

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(WORKERS)]
    for t in threads:
        t.start()
    barrier.wait()
    t0 = time.perf_counter()
    for t in threads:
        t.join()
    total = max(finish) - t0
    rel = [f - t0 for f in finish]
    return total, max(rel) - min(rel), rel


def bench(label, strategy, chunk=1):
    runs = [run(strategy, chunk) for _ in range(REPEATS)]
    runs.sort(key=lambda r: r[0])
    med = runs[len(runs) // 2]               # median run by total time
    return label, statistics.median(r[0] for r in runs), statistics.median(r[1] for r in runs), med[2]


def main():
    seq = sum(cost(i) for i in range(N_ITEMS))
    ideal = seq / WORKERS
    block = N_ITEMS // WORKERS
    block_costs = [sum(cost(i) for i in range(w * block, (w + 1) * block)) for w in range(WORKERS)]

    print(f"Items: {N_ITEMS} | workers: {WORKERS} | cost(i) = {UNIT} * (i % 20) s | "
          f"median of {REPEATS} runs")
    print(f"Total work: {seq*1000:.1f} ms | ideal parallel time (work/{WORKERS}): {ideal*1000:.1f} ms")
    print("Static block work (ms): " + ", ".join(f"{c*1000:.1f}" for c in block_costs) + "\n")

    results = [
        bench("A  Static (250/worker)", "static"),
        bench("B1 Dynamic (chunk=1)", "dynamic", 1),
        bench("B2 Dynamic (chunk=5)", "dynamic", 5),
    ]

    line = "+" + "-" * 24 + "+" + "-" * 12 + "+" + "-" * 15 + "+" + "-" * 12 + "+"
    print(line)
    print(f"| {'Strategy':<22} | {'Total Time':>10} | {'Min/Max Delta':>13} | {'vs Ideal':>10} |")
    print(line)
    for label, total, delta, _ in results:
        print(f"| {label:<22} | {total*1000:>7.1f} ms | {delta*1000:>10.1f} ms | {total/ideal:>9.2f}x |")
    print(line)

    print("\nPer-worker finish time in the median run (ms after start):")
    for label, _, _, rel in results:
        print(f"  {label:<22} " + "  ".join(f"W{w}={r*1000:7.1f}" for w, r in enumerate(rel)))


if __name__ == "__main__":
    main()

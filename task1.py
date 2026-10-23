import os

# Request one thread from common numerical-library runtimes before importing NumPy.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import platform
import time

import numpy as np

STUDENT_ID = 210103391
N_ELEMENTS = 20_000_000


def get_cpu_details():
    processor = platform.processor().strip()
    if processor:
        return processor

    # Windows may expose useful processor information through environment/platform data.
    if platform.system() == "Windows":
        name = os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
        if name:
            return name

    return platform.machine()


def main():
    print("=== TASK 1: HARDWARE PROBE & SERIAL BASELINE ===")
    print(f"Student ID: {STUDENT_ID}")
    print(f"Operating System: {platform.platform()}")
    print(f"CPU Model / Platform Details: {get_cpu_details()}")
    print(f"Logical Cores: {os.cpu_count()}")
    print(f"Array Elements: {N_ELEMENTS}")
    print("Data Type: float64")
    print("Execution Mode: Serial")
    print(f"Random Seed: {STUDENT_ID}")

    start = time.perf_counter()

    # Reproducible array with 20,000,000 float64 elements.
    rng = np.random.default_rng(STUDENT_ID)
    values = rng.random(N_ELEMENTS, dtype=np.float64)

    # Population standard deviation (ddof=0); both reductions run in this process
    # without parallel Python workers.
    total = np.sum(values, dtype=np.float64)
    std_dev = np.std(values, dtype=np.float64, ddof=0)

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    print(f"Mathematical Sum: {total:.12f}")
    print(f"Population Standard Deviation: {std_dev:.12f}")
    print(f"Wall-Clock Execution Time (ms): {elapsed_ms:.3f}")


if __name__ == "__main__":
    main()

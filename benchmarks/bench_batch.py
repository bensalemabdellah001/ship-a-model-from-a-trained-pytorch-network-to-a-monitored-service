"""
Benchmark (a): batch_predict latency and throughput across batch sizes 1–1024.

Usage: python benchmarks/bench_batch.py
"""

import statistics
import time

from ship_model import batch_predict, load_deliveries, train_model

WARMUP = 5
REPS = 50
SEED = 0
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


def bench():
    X, y = load_deliveries(n=2400, seed=11)
    model, _ = train_model(X[:1800], y[:1800], seed=SEED)
    # Pre-build row lists so list construction is not timed
    all_rows = {bs: X[:bs].tolist() for bs in BATCH_SIZES}

    print(f"\n{'batch_size':>12} {'median_ms':>10} {'p95_ms':>10} {'throughput_rps':>16}")
    print("-" * 54)
    results = []
    for bs in BATCH_SIZES:
        rows = all_rows[bs]
        for _ in range(WARMUP):
            batch_predict(model, rows, max_batch=bs)
        times = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            batch_predict(model, rows, max_batch=bs)
            times.append((time.perf_counter() - t0) * 1000)
        med = statistics.median(times)
        p95 = sorted(times)[int(0.95 * REPS)]
        rps = bs / (med / 1000)
        print(f"{bs:>12} {med:>10.3f} {p95:>10.3f} {rps:>16.0f}")
        results.append((bs, med, p95, rps))
    return results


if __name__ == "__main__":
    bench()

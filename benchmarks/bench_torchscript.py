"""
Benchmark (b): eager PyTorch vs TorchScript export latency.

Usage: python benchmarks/bench_torchscript.py
"""

import io
import statistics
import time

import torch

from ship_model import export_model, load_deliveries, predict_proba, train_model

WARMUP = 10
REPS = 200
SEED = 0
BATCH_SIZE = 64


def bench():
    X, y = load_deliveries(n=2400, seed=11)
    model, _ = train_model(X[:1800], y[:1800], seed=SEED)
    x_tensor = torch.as_tensor(X[1800:1800 + BATCH_SIZE])

    # Build TorchScript model
    script_bytes = export_model(model, x_tensor)
    ts_model = torch.jit.load(io.BytesIO(script_bytes))

    def time_fn(fn, reps):
        for _ in range(WARMUP):
            fn()
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000)
        return times

    eager_times = time_fn(lambda: predict_proba(model, X[1800:1800 + BATCH_SIZE]), REPS)
    with torch.no_grad():
        ts_times = time_fn(lambda: ts_model(x_tensor), REPS)

    def stats(times):
        return statistics.median(times), sorted(times)[int(0.95 * len(times))]

    e_med, e_p95 = stats(eager_times)
    t_med, t_p95 = stats(ts_times)

    print(f"\nBatch size: {BATCH_SIZE}")
    print(f"\n{'model':>14} {'median_ms':>10} {'p95_ms':>10}")
    print("-" * 36)
    print(f"{'eager':>14} {e_med:>10.3f} {e_p95:>10.3f}")
    print(f"{'torchscript':>14} {t_med:>10.3f} {t_p95:>10.3f}")
    speedup = e_med / t_med if t_med > 0 else float("inf")
    print(f"\nTorchScript speedup over eager: {speedup:.2f}x")

    return {"eager": (e_med, e_p95), "torchscript": (t_med, t_p95), "speedup": speedup}


if __name__ == "__main__":
    bench()

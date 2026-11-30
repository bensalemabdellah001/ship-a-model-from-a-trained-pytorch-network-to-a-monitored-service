"""
Benchmark (c): float32 model vs real int8 (torch.ao.quantization.quantize_dynamic)
vs simulated quantize_weights.

NOTE: quantize_weights() is a SIMULATION — it stores float32 weights rounded to
8-bit grid values.  It does not use integer arithmetic at runtime.  Real int8 uses
torch.ao.quantization.quantize_dynamic which performs actual integer matrix
multiplications and achieves genuine memory and compute savings.

Usage: python benchmarks/bench_quantization.py
"""

import io
import statistics
import time

import numpy as np
import torch
import torch.ao.quantization

from ship_model import load_deliveries, predict_proba, quantize_weights, train_model

WARMUP = 10
REPS = 200
SEED = 0
BATCH_SIZE = 64


def file_size_bytes(model):
    """Serialize model state dict to a temp file and return file size."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue())


def accuracy(model, X, y):
    return float(((predict_proba(model, X) >= 0.5) == (np.asarray(y) == 1)).mean())


def time_model(model, x_tensor, reps, warmup):
    model.eval()
    for _ in range(warmup):
        with torch.no_grad():
            model(x_tensor)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x_tensor)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench():
    X, y = load_deliveries(n=2400, seed=11)
    X_train, y_train = X[:1800], y[:1800]
    X_test, y_test = X[1800:], y[1800:]

    model, _ = train_model(X_train, y_train, seed=SEED)
    x_tensor = torch.as_tensor(X_test[:BATCH_SIZE])

    # --- simulated quantization (quantize_weights) ---
    sim_model, sim_size = quantize_weights(model, bits=8)

    # --- real int8 (quantize_dynamic) ---
    real_int8 = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )

    def stats(times):
        return statistics.median(times), sorted(times)[int(0.95 * len(times))]

    float_times = time_model(model, x_tensor, REPS, WARMUP)
    sim_times = time_model(sim_model, x_tensor, REPS, WARMUP)
    int8_times = time_model(real_int8, x_tensor, REPS, WARMUP)

    f_med, f_p95 = stats(float_times)
    s_med, s_p95 = stats(sim_times)
    i_med, i_p95 = stats(int8_times)

    float_bytes = file_size_bytes(model)
    sim_bytes = file_size_bytes(sim_model)
    int8_bytes = file_size_bytes(real_int8)

    float_acc = accuracy(model, X_test, y_test)
    sim_acc = accuracy(sim_model, X_test, y_test)
    int8_acc = accuracy(real_int8, X_test, y_test)

    print(f"\nBatch size: {BATCH_SIZE}")
    print(f"\n{'model':>22} {'size_bytes':>12} {'median_ms':>10} {'p95_ms':>10} {'accuracy':>10}")
    print("-" * 68)
    print(f"{'float32':>22} {float_bytes:>12} {f_med:>10.3f} {f_p95:>10.3f} {float_acc:>10.3f}")
    print(f"{'simulated int8*':>22} {sim_bytes:>12} {s_med:>10.3f} {s_p95:>10.3f} {sim_acc:>10.3f}")
    print(f"{'real int8 (dynamic)':>22} {int8_bytes:>12} {i_med:>10.3f} {i_p95:>10.3f} {int8_acc:>10.3f}")
    print()
    print("* simulated int8: quantize_weights() rounds weights to 8-bit grid but keeps")
    print("  float32 storage and arithmetic — file size does NOT shrink vs float32.")
    print("  Real int8 uses actual integer arithmetic via torch.ao.quantization.")

    return {
        "float": {"size": float_bytes, "median_ms": f_med, "p95_ms": f_p95, "accuracy": float_acc},
        "simulated": {"size": sim_bytes, "median_ms": s_med, "p95_ms": s_p95, "accuracy": sim_acc},
        "real_int8": {"size": int8_bytes, "median_ms": i_med, "p95_ms": i_p95, "accuracy": int8_acc},
    }


if __name__ == "__main__":
    bench()

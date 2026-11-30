# Ship a Model: From a Trained PyTorch Network to a Monitored Service

A delivery-delay classifier taken all the way from a reproducible training run to a
FastAPI service with drift monitoring, a full test suite, and benchmarked inference.
Started as the Deep-ML "Ship a Model" exercise (13 guided steps); everything beyond
the core functions was added on top.

---

## What it does

Given six features about a delivery order (distance, item count, hour, driver rating,
traffic index, rain flag) the model returns the probability that the order will arrive
late.  The repo covers the full lifecycle:

| Step | What |
|------|------|
| Reproducible training | Fixed seeds for Python, NumPy, and PyTorch so two runs give identical weights |
| Preprocessing inside the model | Mean/std buffers stored in the network; no separate scaler to manage |
| Request validation | Typed, range-checked, whole-number-checked before the tensor is ever built |
| Artifact packaging | State dict + metadata serialised to bytes; reloaded model gives bit-identical predictions |
| TorchScript export | Traced model verified to have zero divergence from the original |
| Batched inference | `batch_predict` chunks large request lists to cap peak memory |
| Simulated quantization | `quantize_weights` rounds to an 8-bit grid for accuracy-impact analysis |
| Drift detection | PSI per feature column; flags columns above a configurable threshold |
| Shadow deployment | Compares a candidate model against production on labeled traffic; outputs promote / hold / reject |
| FastAPI service | `/predict`, `/health`, `/drift` endpoints; validation errors returned as 422 with the full error list |

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

---

## Run

**Demo script** (reproduces the original Deep-ML output):

```bash
python scaffold.py
```

**Tests:**

```bash
pytest -q
```

**FastAPI service** (requires a saved artifact at `artifact.pt`, or set `MODEL_PATH`):

```bash
# Save an artifact first
python - <<'EOF'
from ship_model import load_deliveries, train_model, save_artifact
X, y = load_deliveries(n=2400, seed=11)
model, _ = train_model(X[:1800], y[:1800], seed=0)
open("artifact.pt", "wb").write(save_artifact(model, {"version": "1.0.0"}))
EOF

uvicorn service.app:app --reload
```

Then:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"payload": {"distance_km": 4.2, "items": 3, "hour": 18,
                   "driver_rating": 4.8, "traffic_index": 0.7, "rain": 1}}'
```

**Benchmarks:**

```bash
python benchmarks/bench_batch.py
python benchmarks/bench_torchscript.py
python benchmarks/bench_quantization.py
```

---

## Architecture

```
ship_model/
  data.py          load_deliveries, make_loader, FEATURES
  seeding.py       set_seed
  model.py         DeliveryNet, train_model, predict_proba
  serving.py       validate_request, batch_predict
  packaging.py     save_artifact, load_artifact, export_model
  quantization.py  quantize_weights
  monitoring.py    drift_report, shadow_compare

service/
  app.py           FastAPI app (POST /predict, GET /health, POST /drift)

tests/             95 pytest tests, all passing in < 6 s
benchmarks/        Three benchmark scripts + results.md
scaffold.py        Original Deep-ML demo (unchanged)
model.py           One-line shim so scaffold.py still imports everything
```

---

## Benchmark results

Full tables and machine spec are in [`benchmarks/results.md`](benchmarks/results.md).
Key figures (Intel i7-8565U, CPU, PyTorch 2.15):

### Batch latency (`batch_predict`, seed 0)

| batch_size | median_ms | p95_ms | throughput (req/s) |
|-----------:|----------:|-------:|-------------------:|
| 1          | 0.185     | 0.215  | 5 418              |
| 64         | 0.295     | 0.422  | 217 159            |
| 1024       | 0.975     | 1.393  | 1 050 012          |

### Eager vs TorchScript (batch 64)

| model       | median_ms | p95_ms |
|-------------|----------:|-------:|
| eager       | 0.319     | 0.341  |
| torchscript | 0.113     | 0.133  |

TorchScript is **2.82× faster** at this batch size.

### float32 vs quantization (batch 64)

| model               | size (bytes) | median_ms | accuracy |
|---------------------|-------------:|----------:|---------:|
| float32             | 8 653        | 0.115     | 0.697    |
| simulated int8 †    | 8 653        | 0.190     | 0.697    |
| real int8 (dynamic) | 6 969        | 0.514     | 0.707    |

† `quantize_weights()` is a **simulation** — it rounds weights to an 8-bit grid in
float32 storage.  File size is unchanged and there is no runtime speedup.  Real int8
(`torch.ao.quantization.quantize_dynamic`) reduces file size by ~19% but is slower on
this small model because integer pack/unpack overhead dominates at this scale.

---

## Design decisions

**Preprocessing inside the model.**  Mean and std are `register_buffer` tensors baked
into `DeliveryNet`.  Saving the model therefore saves the scaler too; there is no risk
of a train/serve skew from a separately serialised scaler.

**Seeded DataLoader generator.**  `make_loader` creates its own `torch.Generator` so
the shuffle order is reproducible independently of the global PyTorch RNG.  Callers can
disturb the global RNG between calls and still get the same batches.

**validate_request error ordering.**  Errors are appended in field-spec order first,
then unknown fields are appended sorted alphabetically.  This makes error messages
deterministic and easy to test.

**batch_predict is a simple loop.**  No threading, no async.  For a CPU-bound model at
this scale a single-threaded forward pass is fastest; parallelism would add overhead.

**Artifact format.**  `save_artifact` stores the state dict, the hidden-layer width,
and arbitrary metadata in a single `torch.save` blob.  `load_artifact` can reconstruct
the model without any out-of-band configuration.

**Shadow compare decision rule.**  `promote` requires `cand_accuracy - prod_accuracy >=
min_gain - 1e-12`.  The epsilon prevents floating-point noise from blocking a promotion
when the gain is exactly `min_gain`.

---

## Limitations

- **Synthetic data.**  `load_deliveries` generates data from a hand-crafted logistic
  model.  Accuracy numbers are not meaningful beyond showing that training works.
- **Simulated quantization.**  `quantize_weights` does not shrink the model on disk or
  speed up inference.  Use `torch.ao.quantization.quantize_dynamic` or
  [torchao](https://github.com/pytorch/ao) for production compression.
- **No real traffic.**  Drift and shadow-compare results are computed on a second
  synthetic dataset, not on real production logs.
- **Single-process service.**  The FastAPI app loads one model in one process with no
  request queuing, batching, or autoscaling.
- **No authentication.**  The `/predict` and `/drift` endpoints are unprotected.

---

## Origin

This project started from the Deep-ML "Ship a Model" exercise, which walks through 13
guided steps ending with a working `model.py`.  On top of that foundation this repo adds:
the `ship_model` package split, `pyproject.toml` with ruff and pytest config, a GitHub
Actions CI workflow, 95 deterministic tests, three benchmark scripts with real measured
numbers, and a FastAPI service with request validation and drift monitoring.

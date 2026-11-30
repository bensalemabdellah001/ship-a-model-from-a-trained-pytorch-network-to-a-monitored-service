# Benchmark Results

## Machine

| | |
|---|---|
| OS | Linux 6.17.0-35-generic x86_64 |
| CPU | Intel Core i7-8565U @ 1.80 GHz |
| RAM | 16 GB |
| Python | 3.12.3 |
| PyTorch | 2.15.0+cu132 (CPU path used for all runs) |

All timings are wall-clock, CPU only. Warm-up runs excluded. Median and p95 over 50–200 repetitions.

---

## (a) batch_predict latency and throughput — batch sizes 1 to 1024

Fixed seed 0, model trained on 1 800 rows, 50 repetitions per batch size.

| batch_size | median_ms | p95_ms | throughput (req/s) |
|-----------:|----------:|-------:|-------------------:|
| 1          | 0.185     | 0.215  | 5 418              |
| 2          | 0.196     | 0.222  | 10 206             |
| 4          | 0.193     | 0.223  | 20 690             |
| 8          | 0.194     | 0.317  | 41 240             |
| 16         | 0.227     | 0.383  | 70 335             |
| 32         | 0.245     | 0.341  | 130 822            |
| 64         | 0.295     | 0.422  | 217 159            |
| 128        | 0.360     | 0.591  | 355 812            |
| 256        | 0.501     | 0.842  | 511 169            |
| 512        | 0.653     | 1.143  | 784 310            |
| 1024       | 0.975     | 1.393  | 1 050 012          |

Latency grows sub-linearly with batch size; throughput scales well up to 1 024 rows per call.

---

## (b) Eager PyTorch vs TorchScript export — batch size 64, 200 repetitions

| model       | median_ms | p95_ms |
|-------------|----------:|-------:|
| eager       | 0.319     | 0.341  |
| torchscript | 0.113     | 0.133  |

**TorchScript speedup: 2.82×** at this batch size. The traced model eliminates Python dispatch overhead on every forward call.

---

## (c) float32 vs simulated int8 vs real int8 — batch size 64, 200 repetitions

> **Important:** `quantize_weights()` is a **simulation**. It rounds Linear layer
> weights to an 8-bit symmetric grid but keeps float32 storage and uses float32
> arithmetic at runtime. File size is therefore unchanged from float32, and there
> is no compute speedup. It is useful for measuring accuracy degradation, not for
> production compression.
>
> The "real int8" column uses `torch.ao.quantization.quantize_dynamic`, which
> performs actual integer matrix multiplications.

| model               | size (bytes) | median_ms | p95_ms | accuracy |
|---------------------|-------------:|----------:|-------:|---------:|
| float32             | 8 653        | 0.115     | 0.215  | 0.697    |
| simulated int8 *    | 8 653        | 0.190     | 0.232  | 0.697    |
| real int8 (dynamic) | 6 969        | 0.514     | 0.575  | 0.707    |

**Observations:**
- Simulated int8 has identical file size and is *slower* than float32 (the round+clamp operations add overhead; storage and arithmetic are still float32).
- Real int8 reduces file size by ~19% but is slower than float32 on this model. For small networks on a modern CPU, the integer pack/unpack overhead dominates over compute savings. Real int8 speedups appear at larger models or on hardware with dedicated int8 units.
- Accuracy is unchanged by simulated quantization; real int8 shows a small fluctuation (0.707 vs 0.697) due to quantization noise interacting with the random test split.

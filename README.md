# Atlas

A C++20 vector search engine (exact search and HNSW) and an adaptive query planner that picks a retrieval
plan per request under a latency deadline. Evaluated on Amazon ESCI product search (100K products, 1,000
held-out test queries) on one Apple M2 Pro laptop. Full tables: [reports/RESULTS.md](reports/RESULTS.md).

## Finding 1: the custom HNSW matches or beats FAISS at matched recall

Same 100K × 384 bge-small vectors, same test queries, both indexes in one process with queries interleaved
([run](results/native/full/interleaved-20261225-230200.json)). Each engine uses its own best configuration
for each recall target, chosen on validation queries.

| Recall@10 target | Custom p50 | FAISS p50 | Custom QPS (8 threads) | FAISS QPS (8 threads) | Build (1 thread) |
|---|---|---|---|---|---|
| 0.90 | 70 µs | 75 µs | 95.6K | 63.5K | 15 s vs 50 s |
| 0.95 | 128 µs | 135 µs | 40.9K | 28.5K | 15 s vs 50 s |
| 0.99 | 438 µs | 628 µs | 13.3K | 7.3K | 27 s vs 40 s |

Memory: 1,694 vs 1,808 bytes per vector (170 vs 215 MiB RSS) at the 0.90 point.
Single-thread latency at the 0.90 and 0.95 targets is within about 7%; the clear wins are throughput, build time and
the 0.99 tail. The [ablations](docs/PROFILE.md) attribute the speed to three changes, at identical recall (p50):

- NEON dot kernel with 4 accumulators: 292 → 114 µs. The compiler's auto-vectorized loop keeps a scalar add chain.
- Batched neighbor expansion (gather unvisited neighbors, prefetch, score 4 at a time): 188 → 114 µs.
- Reused per-thread search scratch: 126 → 114 µs.

Recall is identical with each change switched off.

## Finding 2: an online planner beats the unconstrained plan, but not the feasible fixed plan, on misses

Open-loop traffic at 26 QPS, a ramp to 3×, a 10× burst, then recovery. Deadline 100 ms, 4 workers, 3 runs
per policy, all 21 runs valid ([run](results/replay/full/20261227-094447/summaries.json)).
Deadline-aware NDCG@10 gives 0 to every rejected or late request.

| Policy | Deadline misses | p99 | Deadline-aware NDCG@10 |
|---|---|---|---|
| Fixed `exact_lexical`: strongest fixed plan with ≤1% misses on validation (the reference) | 0.0% | 6 ms | 0.443 |
| **Heuristic planner** | **0.8%** | 99 ms | **0.479** (108% of reference; Δ +0.035, 95% CI [+0.027, +0.043]) |
| Learned planner | 21.5% | 112 ms | 0.377 |
| Fixed `hybrid_rerank`: best unloaded quality, 0.539 | 26.5% | 116 ms | 0.353 |

The hypothesis was that a planner could cut deadline misses and p99 while keeping 95% of the reference's NDCG.
Against the reference it does not: lexical search never misses. The heuristic keeps 108% of the reference's
quality, and against the unconstrained plan it cuts misses from 26.5% to 0.8%. The learned policy is worse
than both. Its load-aware latency models under-predict (90% coverage of a p95 target) and have no backpressure.
With the same quality models but rolling-p95 latency instead (`learned-noload`), misses drop to 1.7%.
The cross-encoder's p95 (154 ms) never fits a 100 ms budget on this CPU, so no policy reranks.

![burst timeline](reports/figures/3_burst_timeline.png)

## Architecture

```
            query ──► features (text + corpus stats + queue/rolling load) ──► policy ──► plan
                                                                                       │
   bounded FIFO (64) ◄── open-loop arrivals          ┌─────────────────────────────────┘
          │  deadline from scheduled arrival         ▼
   4 workers ──► engine.execute(plan):  Tantivy BM25 ─┐
                                        bge-small ─► native HNSW (C++, pybind11) ─┴► RRF ─► [cross-encoder]
                                                                                       │
                       record: ok / late / rejected / error + explain trace  ◄─────────┘
```

- `cpp/`: native engine (exact + HNSW, snapshots, worker pool, NEON/AVX2/scalar kernels), GoogleTest, Google Benchmark, `atlas_bench`.
- `atlas/`: data pipeline, retrieval, planner runtime and policies, FastAPI service.
- `experiments/`: every benchmark and replay. Results land under `results/`, and `reports/RESULTS.md` is generated from them.
- FAISS appears only in `experiments/bench_*.py` as a comparison. The engine and query path do not link it.

## Reproduce

Fastest check: offline, no data or model downloads.

```bash
make setup build test smoke
```

Full pipeline at 100K (several hours on an M2 Pro; the test replay alone is about 25 minutes and the extras about 30). First put the ESCI parquet
files from [amazon-science/esci-data](https://github.com/amazon-science/esci-data) in `data/raw/`.

```bash
make data embed index offline bench-native calibrate traces train reference replay extras report CONFIG=full
```

`CONFIG=laptop` (10K products) runs the same pipeline on a smaller catalog. Then:

```bash
make demo CONFIG=full
```

```bash
make serve CONFIG=full
```

The service exposes `/search`, `/explain`, `/health`, `/ready` and `/metrics`.

Docs: [memo](docs/MEMO.md) · [demo script](docs/DEMO.md) · [engine](docs/ENGINE.md) · [profile](docs/PROFILE.md) ·
[planner](docs/PLANNER.md) · [data & evaluation](docs/EVALUATION.md) · [plan](docs/PLAN.md)

## Résumé bullets (each backed by a named run)

- Built a C++20 HNSW vector search engine (NEON SIMD, batched prefetching expansion, crash-safe snapshots)
  that reaches 1.5× FAISS's 8-thread throughput at 0.90 recall (95.6K vs 63.5K QPS), builds 3.3× faster and
  uses 21% less RSS on 100K ESCI product embeddings (`results/native/full/interleaved-20261225-230200.json`).
- Designed a deadline-aware query planner over five lexical, dense, hybrid and rerank plans. Under a 10× traffic burst
  it cut deadline misses from 26.5% to 0.8% versus the highest-quality plan, while delivering 8% more NDCG@10
  than the only fixed plan that met the deadline (`results/replay/full/20261227-094447`, 3 runs, paired bootstrap).

## What was not verified

- One machine (M2 Pro, macOS), shared with other workloads. The replay keeps only runs whose load-generator
  p99 lag is ≤ 10 ms, and lists the rejected attempts. Linux and x86 were not tested: the AVX2 kernel compiles only on x86, so it was neither built nor run here.
- 100K products, not the full 1.8M catalog: disk budget, see [docs/PLAN.md](docs/PLAN.md). Filler products are random,
  unjudged catalog items.
- The workload, fault and sweep experiments are single runs, without confidence intervals.
- FAISS is driven through its Python API with the same binding overhead as the custom engine. Its OpenMP build
  path was restricted to one thread to match.
- No result caching is implemented, so the "repeated" workload measures popularity skew only.

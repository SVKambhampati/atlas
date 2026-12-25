# Atlas — phased plan

## Machine inventory (2026-12-25)

| Item | Value |
|---|---|
| CPU | Apple M2 Pro, 10 cores (6 performance + 4 efficiency), arm64, NEON + DotProd |
| RAM | 16 GiB |
| Free disk | ~16 GiB (volume 97% full) — the binding constraint |
| Compiler | Apple clang 21.0.0, CMake 4.4, Ninja |
| Python | 3.12 venv (`.venv`), deps pinned in `requirements.lock` |
| Network | available for one-time dependency/data/model fetch; everything runs offline after that |

## Scale decision

Peak memory estimate at 100K products, d=384, float32:

| Component | Bytes |
|---|---|
| Vectors (custom) | 100K·384·4 = 147 MiB |
| HNSW base links (M0=32) | 100K·33·4 = 13 MiB (+ ~1 MiB upper layers) |
| FAISS copy (run in the same process only for comparison) | ~165 MiB |
| bge-small + MiniLM cross-encoder in RAM | ~0.5 GiB |
| Tantivy index | ~100–200 MiB on disk |

100K fits comfortably in RAM. 1M real products would need ~1.5 GiB of vectors, ~1 h of CPU embedding and
~2 GiB of raw/derived files against 16 GiB free disk, with a single-writer build of ~10+ min per graph per
sweep point. **1M is out of budget on this machine**; the ladder is 1K synthetic → 10K real → 100K real,
plus a synthetic 100K/1M-free native sweep. The `smoke` config (1K synthetic) works anywhere.

## Phases (each ends at the brief's gate)

1. **Native core** — vector store, exact top-k, HNSW, snapshot, worker pool, NEON/AVX2/scalar kernels;
   GoogleTest + CTest + ASan/UBSan + TSan; `atlas_bench` CLI on seeded synthetic vectors; Google Benchmark
   kernels. pybind11 module calling the same library.
2. **Baselines** — ESCI US prep with grouped splits + manifest; bge-small embeddings; Tantivy BM25 with
   field weights + identifier boost; FAISS comparison harness (separate script); recall–latency sweep;
   ESCI relevance metrics with hand-checked tests.
3. **Planner** — plans from config, features, fixed/heuristic/learned policies, oracle, explain traces,
   bounded queues, deadline propagation, fallbacks.
4. **Experiment** — open-loop generator, steady/ramp/burst/recovery, faults, 3 runs, bootstrap CIs,
   deadline-aware NDCG, ablations, three charts.
5. **Demo** — FastAPI endpoints + CLI demo, README, decision memo.

Stretch (online updates) only after 1–4.

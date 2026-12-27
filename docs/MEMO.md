# Atlas: engineering memo

**Question 1.** How close does a custom C++20 HNSW get to FAISS at matched recall, and why?
**Question 2.** At fixed traffic and hardware, can an online planner cut deadline misses and p99 while keeping
≥ 95% of the strongest feasible fixed plan's NDCG@10?

Setup: Amazon ESCI (US, small), 100K-product corpus, 1,000 held-out test queries, bge-small-en-v1.5 embeddings
(d = 384), one Apple M2 Pro (6P + 4E cores, 16 GiB), shared with other workloads. Numbers come from
`reports/RESULTS.md`, which is regenerated from `results/`.

## 1. Native engine vs FAISS

**Result.** With each engine at its own validation-chosen configuration for a recall target, and queries interleaved in
one process:

| Recall@10 | p50 custom / FAISS | 8-thread QPS custom / FAISS |
|---|---|---|
| 0.90 | 70 / 75 µs | 95.6K / 63.5K |
| 0.95 | 128 / 135 µs | 40.9K / 28.5K |
| 0.99 | 438 / 628 µs | 13.3K / 7.3K |

- **Build:** 15 s vs 50 s, single-threaded. FAISS needed M = 32 to reach 0.90 recall cheaply; the custom graph reached it at M = 16.
- **Memory:** 170 vs 215 MiB RSS.

**Why.**
- Profiling puts 69% of search time in the dot product and 30% in graph bookkeeping (`docs/PROFILE.md`).
- *NEON kernel:* clang auto-vectorizes the multiplies but keeps a strict-order scalar add chain. A hand-written kernel
  with four accumulators runs at 21 ns vs 224 ns per 384-d dot, and cuts end-to-end p50 by 2.6×.
- *Batched expansion:* collecting a node's unvisited neighbors first, prefetching their vectors, then scoring
  them four at a time with a bit-identical `dot4` hides memory latency: another 1.65×.
- *Scratch reuse:* the visited set (uint16 generation tags) and heaps are reused across queries: 1.1×.
- Each switch was ablated on its own. Recall is identical in every configuration, so the gains are pure speed.

The custom graph also prefers newer nodes when breaking exact ties during neighbor selection. Without that,
duplicate product vectors made 8% of layer 0 unreachable, an ESCI-specific bug caught by a test.

**Caveats.**
- Single-query latency differs by only 5–7% at 0.90 and 0.95, which is within cross-run noise on this machine. The
  defensible claims are throughput, build time and the 0.99 tail.
- ANN misses are not random: 43 of 1,000 test queries lost at least one useful product, and losses cluster (one
  query lost 9). The search converged in the wrong region rather than truncating the tail.

## 2. Adaptive planner under a burst

**Plans.**
- `exact_lexical` (BM25 with identifier boost), `dense_fast` (HNSW), `hybrid_light` and `hybrid_full` (RRF fusion).
- `hybrid_rerank` (fusion plus a MiniLM cross-encoder on the top 20).
- Unloaded test NDCG@10 rises from 0.444 to 0.539, and closed-loop capacity falls from 7,468 to 38 QPS.

**Protocol.**
- Open-loop Poisson traffic: 26 QPS steady, a ramp to 3×, a 10× burst, then recovery.
- 4 workers, a queue of 64, and a 100 ms deadline measured from scheduled arrival.
- 3 runs per policy, keeping only runs where the generator stayed within 10 ms of schedule (3 of 24 attempts retried).
- The fixed reference was chosen on validation traffic: the best plan with ≤ 1% misses. Only `exact_lexical` qualified.

| Policy | Misses | p99 | Deadline-aware NDCG@10 |
|---|---|---|---|
| Fixed `exact_lexical` (reference) | 0.0% | 6 ms | 0.443 |
| Heuristic planner | 0.8% | 99 ms | 0.479 (+0.035, 95% CI [0.027, 0.043]) |
| Learned planner | 21.5% | 112 ms | 0.377 |
| Fixed `hybrid_rerank` (unconstrained) | 26.5% | 116 ms | 0.353 |

**Answer.** Not as hypothesized.
- No planner can beat a lexical-only reference on misses or p99: that plan finishes in 6 ms at p99 and never misses.
- The useful result is the other trade. The heuristic keeps 108% of the reference's quality at 0.8% misses. It is the
  only policy that is both near-feasible and better than every fixed plan in deadline-aware NDCG.
- It works by ranking plans by validation quality for each query type, gating each plan on its rolling p95, and capping cost at
  `hybrid_light` while the queue is deep, with hysteresis.
- In run 0 it serves `hybrid_full` (93%) before the burst. During the 10× burst it shifts to about 55% `exact_lexical`
  and 45% `dense_fast`, keeping per-second misses at 0.4–1.7%. It returns to `hybrid_full` within the first second
  after the burst (`reports/figures/3_burst_timeline.png`).

**Why the learned policy failed.** Its quality regressors are weak: validation MAE 0.232–0.250 against a 0.243–0.266
mean-prediction baseline, correlation about 0.25. That alone would cost a little quality, not 20 points of misses. The
ablation isolates the cause:

| Variant (run 0) | Misses | Aware NDCG |
|---|---|---|
| learned | 15.1% | 0.405 |
| learned without query features | 19.8% | 0.387 |
| learned without load features (latency = rolling p95) | **1.7%** | **0.471** |

The latency models predict *this* request's service time from load features, but cover only 90–92% of a p95
target, and nothing in them stops the policy from feeding a growing queue. The heuristic's queue cap is that
missing backpressure. A fix would train the latency target on end-to-end time under load and add the same guard;
that has to be validated on validation traffic before touching test.

**Other observations.**
- The cross-encoder never fits: its p95 under concurrency is 154 ms, above the 100 ms deadline, so no policy chooses
  rerank. `fixed:hybrid_rerank` misses most at *low* load, because it attempts rerank only while the rolling
  estimate fits the budget.
- Faults: with dense retrieval down, the planners fall back to lexical and lose no deadlines. Slow rerank does not matter, because rerank
  is never chosen. CPU saturation (8 spinning threads) costs the heuristic 1.7% misses and 3 s to recover.
- Sweep (0.5–4× base): the heuristic stays at 0–0.06% misses and 0.50–0.53 NDCG; lexical stays at about 0.45.

## Limits

- One shared laptop.
- 100K products, not 1.8M.
- Workload, fault and sweep results are single runs.
- No caching.
- The quality signal is unloaded NDCG per query, while the planner needs it per query and plan, which is hard to learn from
  1,500 training queries. The heuristic's per-query-type order is a coarse but robust substitute.

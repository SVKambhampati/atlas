# Planner walkthrough

One request, start to finish. Code: `atlas/planner/{runtime,policies,features}.py`, `atlas/retrieval/engine.py`.

## 1. Arrival and admission (`runtime.Server.submit`)

Open-loop Poisson arrivals (`runtime.arrivals`, seeded, piecewise-constant rate in 50 ms bins) are
submitted at their scheduled time whether or not earlier requests finished. The **deadline clock starts at
the scheduled arrival**, so client-side lag counts against the request. The queue is a bounded FIFO
(capacity 64); a full queue rejects immediately with `queue_full`. Every offered request produces exactly
one record (`ok`, `late`, `rejected`, `error`), and every summary counts all of them.

## 2. Dequeue and features (`Server._loop`, `Server.features`)

A fixed pool of 4 workers is the CPU budget for every policy. When a worker takes a request it computes:

- **Query features** (`features.query_features`): tokens, characters, identifier count (model numbers,
  SKUs), digits, brand match against the catalog, min/mean log document frequency of the query terms, and the
  out-of-vocabulary rate. They come from the query text and corpus statistics only: no judgments, nothing about the future.
- **Load features**: queue depth, active workers, remaining budget (`deadline − now`), rolling mean
  embed/rerank/service ms over the last 50 completions (`RollingStats`).

If the remaining budget is below even `exact_lexical`'s rolling p95, the request is rejected as
`deadline_unreachable` rather than computed late (`reject_hopeless`).

## 3. Choosing a plan (`policies.py`)

Every policy has the same interface, `choose(features, stats) -> Decision`. The `Decision` carries the plan, a
human-readable reason, and per-plan predictions (quality, p95 latency, eligible, and the reason for any rejection).
`/explain` and `demo.py` print exactly that record.

| Policy | Quality signal | Latency signal |
|---|---|---|
| `fixed:<plan>` | none | none |
| `heuristic` | plan order measured on **validation** NDCG, separately for identifier and non-identifier queries | rolling p95 per plan; queue-depth hysteresis (enter overload ≥ 6, leave ≤ 1) caps cost at `hybrid_light` |
| `learned` | per-plan HistGradientBoosting regressor of unloaded NDCG@10, fit on **train** queries | per-plan quantile-0.95 regressor of service ms from query + load features, fit on random-plan traces |

Shared rule: among the plans whose predicted p95 fits the remaining budget, take the highest predicted quality.
Ties within 0.01 go to the cheapest plan. If nothing fits, use `exact_lexical`. The learned policy falls back to
the heuristic when its model file is missing or the rolling stats are more than 5 s old.

Per-decision overhead is 0.6 ms. Earlier it was 132 ms: sklearn's `predict()` spends about 0.8 ms per call on
input validation and OpenMP spin-up, so `_FastTrees` walks the fitted trees directly instead
(`tests/test_fast_trees.py` checks the result equals sklearn's).

## 4. Execution (`engine.Engine.execute`)

Stages: lexical (Tantivy BM25) runs alongside embed→ANN (native HNSW) on a branch pool, then
RRF fusion (k = 60), then optional cross-encoder rerank of the top N. Before reranking, the engine checks
the rolling rerank cost against the deadline. If it would overrun, it returns the fused list and records
`rerank_skipped_deadline`. Stage timings and per-document traces (lexical rank, dense rank, RRF contributions,
rerank score) come back in the `Outcome`.

## 5. Recording and scoring (`runtime.summarize`)

A result returned after the deadline counts as `late`. **Deadline-aware NDCG@10** gives 0 to every rejected, late
or errored request, so throwing work away never looks free. Summaries also report the miss rate (late + rejected
+ error), p50/p95/p99 end-to-end latency over all requests, the plan mix, and NDCG over completed requests only.

## 6. Where each input comes from (leakage audit)

| Input | Source split | Used by |
|---|---|---|
| Heuristic quality order | validation qrels | heuristic |
| Quality regressors | train qrels | learned |
| Latency models | random-plan traces on train queries | learned |
| Fixed reference plan | validation replay (`replay.py select-reference`) | reporting |
| Reported numbers | **test** queries, unseen by every step above | everything |

The current request's own runtime is never a feature: it is unknown at decision time, and the rolling
stats only include requests that have already finished.

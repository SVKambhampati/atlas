# Data and evaluation

## Dataset

Amazon Shopping Queries Dataset (ESCI), US locale, task-1 "small" version, Apache-2.0
([amazon-science/esci-data](https://github.com/amazon-science/esci-data)). Raw parquet lives in `data/raw/`
(gitignored). `atlas.data.prepare` writes the catalog, queries, qrels and a manifest with sha256 of every input and output
(`artifacts/<config>/manifest.json`).

| | full (100K) | laptop (10K) |
|---|---|---|
| Catalog | 100,000 products: 58,420 judged for a sampled query, plus 41,580 random US filler | 10,000 |
| Queries | train 1,500 · val 500 · test 1,000 | 120 · 80 · 150 |

- **Splits.** Test queries come from the official ESCI test split only. Train and val are a grouped split of the official
  train split by normalized query text, so one query string never appears in two splits. Dev queries whose text also
  appears in test are excluded (0 such duplicates in the full sample). Queries are sampled uniformly with a seed,
  independent of labels or models.
- **Corpus.** Every product judged for any sampled query (Exact, Substitute, Complement and Irrelevant, so hard negatives are
  included), plus uniform random filler. Every plan retrieves over the whole corpus.
- **Text.** Products are embedded as `title | Brand | Color | bullets[:500]` with bge-small-en-v1.5 (pinned revision), and queries
  with bge's retrieval instruction prefix. BM25 (Tantivy) indexes title, brand, color and bullets with field weights, plus
  a raw identifier field boosted 6× for model numbers and SKUs.

## Metrics

- **Primary:** NDCG@10 with graded gains Exact 3 / Substitute 2 / Complement 1 / Irrelevant 0, fixed before any run,
  linear DCG with log2 discount. Unjudged results get gain 0, and judged coverage@10 is reported alongside. IDCG uses all of the
  query's judgments.
- **Sensitivity:** KDD-Cup gains (1 / 0.1 / 0.01 / 0) and condensed lists (unjudged results removed). Plan rankings
  are the same under all three (see `reports/RESULTS.md` §2).
- **Binary:** MRR@10, P@10, R@10 and R@50, with Exact as the only positive.
- **Uncertainty:** bootstrap over queries for offline metrics; paired bootstrap over unique test queries (per-query
  mean across the 3 runs) for policy comparisons.
- **Under load:** deadline-aware NDCG@10 scores every offered request and gives 0 to rejected, late or failed
  ones; NDCG over completed requests only is shown next to it. Miss rate = (late + rejected + error) / offered.
  p50/p95/p99 are over all completed requests (rejections are counted in the miss rate, not hidden from latency).
- **ANN quality:** Recall@10 against exact inner-product search on the same vectors. The failure analysis counts how many of
  exact search's useful (Exact or Substitute) top-10 products the ANN result lost.

## Load protocol

- **Calibration:** closed-loop, 4 concurrent workers, 20 s per plan after a warmup, on validation queries. Base rate =
  0.7 × hybrid_rerank capacity = 26.4 QPS.
- **Primary trace:** 15 s steady at base → 15 s ramp to 3× → 8 s at 10× → 15 s recovery. Poisson arrivals
  with a seed per run, test queries sampled with replacement, 3 runs per policy in a seeded random order.
- **Validity:** a run counts only if the load generator's p99 lag behind schedule is ≤ 10 ms. Otherwise it is retried with
  the same seed. Every attempt is stored and invalid ones are listed in the report. Before each run the harness waits
  for the 1-minute load average to drop below 8.
- **Fixed reference:** chosen on validation traffic with the same trace. It is the highest-NDCG fixed plan whose miss rate is ≤ 1%.
  This selection finishes before any test replay starts.

## Leakage rules

Test judgments are used only to score finished runs. Policies see query text, corpus statistics and the load of
requests that have already finished; they never see judgments, future arrivals or the current request's runtime.
Quality models are fit on train queries, heuristic plan orders and the reference on validation queries, and latency
models on random-plan traces of train queries. The service logs a short hash of each query, never the raw text.

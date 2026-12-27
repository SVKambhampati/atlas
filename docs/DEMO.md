# Five-minute demo

Prerequisite: the full pipeline has run (`CONFIG=full`). Each block in the CLI output is labeled **LIVE**
(computed now on the local index), **RECORDED** (read from the replay run on disk) or **FIXTURE**. The transcript of
the last run is in `results/demo_full.txt`.

## 0:00. The question (30 s)

Open `README.md`. Two claims: a custom C++ HNSW that beats FAISS on throughput at matched recall, and a planner that
trades about 1% deadline misses for 8% more relevance than the only fixed plan that never misses.

## 0:30. One live query, explained (60 s)

```bash
.venv/bin/python experiments/demo.py --config full search "dewalt 20v max battery"
```

Point at the decision table. Every plan gets a predicted quality and p95 latency. `hybrid_rerank` is rejected because
its p95 (about 154 ms) exceeds the 100 ms budget, and the chosen plan runs in about 12 ms. The per-result trace shows
where each product came from: lexical rank, dense rank, RRF contribution, rerank score.

## 1:30. Same query, different load (60 s)

```bash
.venv/bin/python experiments/demo.py --config full load "gift for a dad who likes camping"
```

The query text is the same, and two load snapshots are taken from the recorded burst. When the system is calm,
`hybrid_light` is chosen with about 100 ms remaining. During the burst (queue depth 37, about 19 ms left) only
`exact_lexical` fits. Only the load features changed.

## 2:30. The result under traffic (90 s)

```bash
.venv/bin/python experiments/demo.py --config full compare
```

The table comes from the 3-run test replay; invalid attempts are excluded. Say plainly:

- `fixed:exact_lexical` never misses, so the planner cannot beat it on misses or p99.
- The heuristic gives 0.479 vs 0.443 deadline-aware NDCG at 0.8% misses.
- The learned policy loses: 21% misses, mostly late completions plus deadline-unreachable rejections. Open the
  feature-ablation table in `reports/RESULTS.md`: without its load-aware latency model it misses 1.7%.

The last block is a recorded failure case. 'coral sweaters for women' was served by lexical during the burst, at NDCG 0
against 0.89 for the rich plan. That is the cost of degrading.

## 4:00. Service and native engine (60 s)

```bash
make serve CONFIG=full
```

```bash
curl -s -X POST localhost:8000/explain -H 'content-type: application/json' -d '{"query":"dewalt 20v max battery"}'
```

```bash
curl -s localhost:8000/metrics
```

`/ready` turns true only after every plan has been warmed. Logs carry a query hash, never the text. To close, show
`reports/figures/1_recall_vs_latency.png` and the ablation table in `docs/PROFILE.md`: NEON kernel 2.6×, batched
expansion 1.65×, scratch reuse 1.1×.

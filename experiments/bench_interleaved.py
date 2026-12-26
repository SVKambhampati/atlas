"""Custom HNSW vs FAISS HNSW at matched recall, timed in ONE process with alternating queries.

Selection (VALIDATION queries, from the bench_native sweep): for each engine and recall target, every
(M, efC) graph contributes its smallest efSearch whose val recall@10 >= target; among those the one with
the fewest expected distance computations is kept (proxy: lowest sweep p50). Graph structure and recall
do not depend on the batched-expansion switch (bit-identical builds), so sweep recall stays valid.

Timing (TEST queries): both indexes resident; single-query latency alternates A,B per query for two
passes with the order flipped on the second; batched QPS alternates 0.5 s blocks, 3 rounds, median.
Also: single-thread build time of each selected graph, and an ANN failure analysis against ESCI labels.

  python experiments/bench_interleaved.py --config full
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
K = 10
TARGETS = (0.90, 0.95, 0.99)


def select(rows, engine, target):
    best = None
    for (m, c), g in rows[(rows.engine == engine) & (rows.kind == "hnsw")].groupby(["M", "efc"]):
        ok = g[g.recall_val >= target].sort_values("ef")
        if len(ok) and (best is None or ok.iloc[0].p50_us < best.p50_us):
            best = ok.iloc[0]
    return None if best is None else {"M": int(best.M), "efc": int(best.efc), "ef": int(best.ef),
                                       "recall_val": float(best.recall_val)}


def main():
    import faiss
    import atlas
    from atlas import config, manifest
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="full")
    ap.add_argument("--sweep", default=None, help="jsonl from bench_native (default: latest)")
    a = ap.parse_args()
    cfg = config.load(a.config)
    d = cfg["dir"]
    sweep = Path(a.sweep) if a.sweep else sorted((ROOT / "results" / "native" / a.config).glob("*.jsonl"))[-1]
    rows = pd.read_json(sweep, lines=True)
    rows = rows[rows.engine.isin(["atlas", "faiss"])]
    X = np.load(d / "products.npy")
    Q = np.load(d / "queries.npy")
    qs = pd.read_parquet(d / "queries.parquet")
    Qt = np.ascontiguousarray(Q[qs.split.to_numpy() == "test"])
    test_qids = qs.qid[qs.split == "test"].to_numpy()
    gt_s, gt_i = np.load(d / "gt_test.npy"), np.load(d / "gt_test_ids.npy")

    sel = {(e, t): select(rows, e, t) for e in ("atlas", "faiss") for t in TARGETS}
    graphs, built = {}, {}
    for (e, t), s in sel.items():
        if s is None:
            continue
        key = (e, s["M"], s["efc"])
        if key in graphs:
            continue
        t0 = time.perf_counter()
        if e == "faiss":
            faiss.omp_set_num_threads(1)
            idx = faiss.IndexHNSWFlat(X.shape[1], s["M"], faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = s["efc"]
            idx.add(X)
        else:
            idx = atlas.Index.build("hnsw", X, [str(i) for i in range(len(X))], metric="ip", M=s["M"], ef_construction=s["efc"])
        built[key] = time.perf_counter() - t0
        graphs[key] = idx
        print(f"built {key} in {built[key]:.1f}s", flush=True)

    def one(e, idx, ef, q):
        if e == "faiss":
            idx.hnsw.efSearch = max(ef, K)
            return idx.search(q[None, :], K)
        return idx.search(q, k=K, ef_search=ef)

    def batch(e, idx, ef, threads):
        if e == "faiss":
            faiss.omp_set_num_threads(threads)
            idx.hnsw.efSearch = max(ef, K)
            r = idx.search(Qt, K)
            faiss.omp_set_num_threads(1)
            return r[0], r[1]
        ids, sc = idx.search_batch(Qt, k=K, ef_search=ef, threads=threads)
        return sc, ids

    results = []
    for t in TARGETS:
        pair = [(e, sel[(e, t)]) for e in ("atlas", "faiss") if sel[(e, t)]]
        if len(pair) < 2:
            results.append({"target": t, "note": "unreachable for " + ",".join(e for e in ("atlas", "faiss") if not sel[(e, t)])})
            continue
        handles = [(e, graphs[(e, s["M"], s["efc"])], s) for e, s in pair]
        lat = {e: [] for e, _, _ in handles}
        for e, idx, s in handles:  # warm-up
            for q in Qt[:100]:
                one(e, idx, s["ef"], q)
        for p in range(2):
            order = handles if p == 0 else handles[::-1]
            for q in Qt:
                for e, idx, s in order:
                    t0 = time.perf_counter_ns()
                    one(e, idx, s["ef"], q)
                    lat[e].append((time.perf_counter_ns() - t0) / 1e3)
        qps = {e: {1: [], 8: []} for e, _, _ in handles}
        for rnd in range(3):
            for th in (1, 8):
                for e, idx, s in (handles if rnd % 2 == 0 else handles[::-1]):
                    n, t0 = 0, time.perf_counter()
                    while time.perf_counter() - t0 < 0.5:
                        batch(e, idx, s["ef"], th)
                        n += len(Qt)
                    qps[e][th].append(n / (time.perf_counter() - t0))
        for e, idx, s in handles:
            sc, ids = batch(e, idx, s["ef"], 8)
            rec = np.minimum((sc >= gt_s[:, K - 1:K] - 1e-5).sum(1), K) / K
            src = rows[(rows.engine == e) & (rows.kind == "hnsw") & (rows.M == s["M"]) & (rows.efc == s["efc"]) & (rows.ef == s["ef"])].iloc[0]
            results.append({"target": t, "engine": e, **s, "recall_test": float(rec.mean()),
                            "p50_us": float(np.percentile(lat[e], 50)), "p99_us": float(np.percentile(lat[e], 99)),
                            "n_latency": len(lat[e]), "qps_t1": float(np.median(qps[e][1])), "qps_t8": float(np.median(qps[e][8])),
                            "build_s_1thread": built[(e, s["M"], s["efc"])], "index_rss_bytes": int(src.index_rss_bytes),
                            "bytes_per_vector": float(src.bytes_per_vector)})
            print(json.dumps(results[-1]), flush=True)

    # ---- failure analysis: what did approximate retrieval lose in product-relevance terms?
    qr = pd.read_parquet(d / "qrels.parquet")
    qr = qr[qr.in_corpus]
    keys = pd.read_parquet(d / "catalog.parquet").key.to_numpy()
    titles = pd.read_parquet(d / "catalog.parquet").title.to_numpy()
    lab = {q: dict(zip(g.key, g.label)) for q, g in qr.groupby("qid")}
    s95 = sel[("atlas", 0.95)]
    idx = graphs[("atlas", s95["M"], s95["efc"])]
    ann, _ = idx.search_batch(Qt, k=K, ef_search=s95["ef"], threads=8)
    missed_useful, affected, examples, n_useful_exact = 0, 0, [], 0
    for i, qid in enumerate(test_qids):
        L = lab.get(qid, {})
        ex = [keys[j] for j in gt_i[i]]
        got = set(keys[j] for j in ann[i] if j >= 0)
        useful = [k for k in ex if L.get(k) in ("E", "S")]
        n_useful_exact += len(useful)
        miss = [k for k in useful if k not in got]
        missed_useful += len(miss)
        if miss:
            affected += 1
            if len(examples) < 5:
                kk = list(keys)
                examples.append({"qid": qid, "query": qs.set_index("qid").at[qid, "query"],
                                 "missed": [{"key": k, "label": L[k], "title": titles[kk.index(k)][:100],
                                             "exact_rank": ex.index(k) + 1} for k in miss]})
    fail = {"config": s95, "test_queries": len(test_qids), "queries_with_lost_useful_product": affected,
            "useful_in_exact_top10": n_useful_exact, "useful_lost_by_ann": missed_useful,
            "share_of_useful_lost": missed_useful / max(n_useful_exact, 1), "examples": examples}
    out = ROOT / "results" / "native" / a.config
    run_id = time.strftime("%Y%m%d-%H%M%S")
    (out / f"interleaved-{run_id}.json").write_text(json.dumps({"selection": {f"{e}@{t}": s for (e, t), s in sel.items()},
                                                                 "results": results, "failure_analysis": fail,
                                                                 "sweep": sweep.name}, indent=2))
    manifest.write(out / f"interleaved-{run_id}.manifest.json", config=a.config, k=K, targets=TARGETS,
                   selection_split="val", timing_split="test", method="one process, alternating queries")
    print(json.dumps(fail, indent=2)[:2000])


if __name__ == "__main__":
    main()

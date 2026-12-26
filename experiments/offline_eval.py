"""Unloaded relevance of every plan on every sampled query (no deadline, no queueing).

Outputs results/offline/<config>/per_query.parquet (qid, split, plan, metrics..., top10) and
summary.json. This is the Milestone-2 baseline table (lexical-only, ANN-only, hybrid,
hybrid+rerank), the relevance label source for the learned planner (train split only), and the
measured outcomes for the offline oracle.

  python experiments/offline_eval.py --config full
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas import config, manifest  # noqa: E402
from atlas.eval.metrics import all_metrics  # noqa: E402
from atlas.planner.features import query_features  # noqa: E402
from atlas.retrieval.engine import Engine  # noqa: E402


def labels_by_qid(cfg):
    qr = pd.read_parquet(cfg["dir"] / "qrels.parquet")
    qr = qr[qr.in_corpus]
    return {q: dict(zip(g.key, g.label)) for q, g in qr.groupby("qid")}


def bootstrap_ci(x, iters=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), (iters, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    cfg = config.load(a.config)
    eng = Engine(cfg)
    queries = pd.read_parquet(cfg["dir"] / "queries.parquet")
    labels = labels_by_qid(cfg)
    rows = []

    def run(item):
        qid, text, split = item
        out = []
        f = query_features(eng, text)
        for plan in eng.plans:
            t = time.perf_counter()
            o = eng.execute(plan, text, time.perf_counter() + 60)
            ms = (time.perf_counter() - t) * 1e3
            keys = [eng.keys[r] for r in o.rows[:50]]
            out.append({"qid": qid, "split": split, "plan": plan, "service_ms": ms, "stages": json.dumps(o.stage_ms),
                        "top10": keys[:10], **f, **all_metrics(keys, labels.get(qid, {}))})
        return out

    t0 = time.time()
    items = list(queries[["qid", "query", "split"]].itertuples(index=False, name=None))
    with ThreadPoolExecutor(a.threads) as ex:
        for i, r in enumerate(ex.map(run, items)):
            rows += r
            if i % 250 == 0:
                print(f"  {i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "offline" / a.config
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "per_query.parquet", index=False)
    summary = {}
    for split in ("val", "test"):
        d = df[df.split == split]
        summary[split] = {}
        for plan, g in d.groupby("plan"):
            m = {k: float(g[k].dropna().mean()) for k in ("ndcg10", "mrr10", "p10", "r10", "r50", "judged10",
                                                         "irrelevant10", "ndcg10_kdd", "ndcg10_condensed")}
            m["ndcg10_ci95"] = bootstrap_ci(g.ndcg10.dropna())
            m["n_queries"] = int(g.ndcg10.notna().sum())
            m["service_ms_p50_at_concurrency"] = float(g.service_ms.median())
            for name, sel in (("ident", g.n_ident > 0), ("non_ident", g.n_ident == 0)):
                m[f"ndcg10_{name}"] = float(g[sel].ndcg10.mean()) if sel.any() else None
                m[f"n_{name}"] = int(sel.sum())
            summary[split][plan] = m
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    manifest.write(out / "manifest.json", config=a.config, threads=a.threads, versions_engine=eng.versions,
                   note="service_ms measured with --threads concurrent queries; relevance is load-independent")
    for split in ("val", "test"):
        print(split)
        for plan, m in summary[split].items():
            print(f"  {plan:14s} ndcg10={m['ndcg10']:.4f} [{m['ndcg10_ci95'][0]:.4f},{m['ndcg10_ci95'][1]:.4f}] "
                  f"mrr={m['mrr10']:.3f} r50={m['r50']:.3f} judged10={m['judged10']:.2f} ident={m['ndcg10_ident']} "
                  f"(n={m['n_ident']}) non={m['ndcg10_non_ident']:.4f} svc={m['service_ms_p50_at_concurrency']:.1f}ms")


if __name__ == "__main__":
    main()

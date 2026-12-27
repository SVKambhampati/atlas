"""Five-minute demo CLI. Every block is labeled LIVE (computed now on the local index), RECORDED
(read from a replay run on disk) or FIXTURE.

  python experiments/demo.py --config full search "dewalt 20v battery"
  python experiments/demo.py --config full load "gift for a dad who likes camping"
  python experiments/demo.py --config full compare
"""
import argparse
import json
import sys
import time

import pandas as pd

from common import PLANS, ROOT, make_policy, quality_lookup
from atlas import config
from atlas.planner.features import query_features
from atlas.planner.runtime import RollingStats


def banner(kind, text):
    print(f"\n=== [{kind}] {text} " + "=" * max(0, 70 - len(text)))


def latest_run(cfg_name, phase_has="primary"):
    runs = sorted(p for p in (ROOT / "results" / "replay" / cfg_name).iterdir() if p.is_dir())
    for r in reversed(runs):
        s = json.loads((r / "summaries.json").read_text())
        if any(x["exp"] == phase_has and x["policy"] in ("learned", "heuristic") for x in s):
            return r, s
    raise SystemExit("no recorded replay run found; run experiments/replay.py first")


def priors(cfg_name):
    cal = json.loads((ROOT / "results" / "replay" / cfg_name / "calibration.json").read_text())
    return {p: v["p95_ms"] for p, v in cal["plans"].items()}


def print_decision(d, f):
    print(f"policy={d.policy}  chosen={d.plan}  remaining={f['remaining_ms']:.1f}ms  queue_depth={f['queue_depth']}")
    print(f"reason: {d.reason}")
    for p in PLANS:
        x = d.predictions.get(p, {})
        q = x.get("quality", x.get("quality_rank"))
        print(f"  {p:14s} quality={q if q is None else round(q, 3)!s:>6}  p95={x.get('latency_p95_ms', 0):7.1f}ms  "
              f"{'eligible' if x.get('eligible') else 'rejected: ' + str(x.get('why'))}")


def cmd_search(cfg, name, query, engine):
    for p in PLANS:  # warm models and caches so the timed call is not a cold start
        engine.execute(p, "warm up query", time.perf_counter() + 5)
    banner("LIVE", f"search: {query!r}")
    pol = make_policy("learned", cfg, name)
    stats = RollingStats(priors(name))
    f = query_features(engine, query) | dict(queue_depth=0, active=0, remaining_ms=100.0, roll_embed_ms=10.0,
                                              roll_rerank_ms=60.0, roll_service_ms=20.0)
    d = pol.choose(f, stats)
    print_decision(d, f)
    t = time.perf_counter()
    out = engine.execute(d.plan, query, t + 0.1)
    print(f"executed in {(time.perf_counter() - t) * 1e3:.1f}ms  stages={ {k: round(v, 1) for k, v in out.stage_ms.items()} }  "
          f"fallback={out.fallback}")
    for r in engine.explain_rows(out, 5):
        print(f"  #{r['rank']} {r['title'][:60]:60s} lex_rank={r['lexical_rank']} dense_rank={r['dense_rank']} "
              f"rrf={r['fused']:.4f} rerank={r['rerank'] if r['rerank'] is None else round(r['rerank'], 2)}")


def cmd_load(cfg, name, query, engine):
    run_dir, _ = latest_run(name)
    rec = pd.read_parquet(run_dir / "records.parquet")
    rec = rec[(rec.exp == "primary") & (rec.policy == "learned") & rec.plan.notna()]
    feats = rec.features.map(json.loads)
    calm = rec[feats.map(lambda f: f["queue_depth"] == 0)].iloc[0]
    busy_i = feats.map(lambda f: f["queue_depth"]).idxmax()
    busy = rec.loc[busy_i]
    banner("RECORDED", f"load snapshots from {run_dir.name} (learned policy, primary burst trace)")
    pol = make_policy("learned", cfg, name)
    stats = RollingStats(priors(name))
    qf = query_features(engine, query)
    for label, r in (("calm", calm), ("burst", busy)):
        lf = {k: json.loads(r.features)[k] for k in ("queue_depth", "active", "remaining_ms", "roll_embed_ms",
                                                    "roll_rerank_ms", "roll_service_ms")}
        banner("LIVE", f"decision for {query!r} under the {label} snapshot (t={r.t_rel:.1f}s)")
        f = qf | lf
        d = pol.choose(f, stats)
        print_decision(d, f)
    print("\nSame query text, different recorded load: any change in plan comes only from load features.")


def cmd_compare(cfg, name, engine):
    run_dir, summ = latest_run(name)
    banner("RECORDED", f"primary burst trace, test queries, run {run_dir.name}")
    df = pd.DataFrame([s for s in summ if s["exp"] == "primary" and s.get("valid", True)])  # invalid attempts excluded
    g = df.groupby("policy")[["deadline_miss_rate", "p99_ms", "ndcg_deadline_aware", "ndcg_completed", "goodput_qps"]]
    print(g.mean().round(4).sort_values("ndcg_deadline_aware", ascending=False).to_string())
    rec = pd.read_parquet(run_dir / "records.parquet")
    rec = rec[rec.exp == "primary"]
    if "attempt" in rec:  # keep records of valid attempts only
        valid = {(x["policy"], x["run"], x.get("attempt", 0)) for x in summ if x["exp"] == "primary" and x.get("valid", True)}
        rec = rec[[(p, r, a) in valid for p, r, a in zip(rec.policy, rec.run, rec.attempt)]]
    miss = rec[(rec.policy == "learned") & (rec.status != "ok")]
    print(f"\nlearned policy missed {len(miss)} of {(rec.policy == 'learned').sum()} requests; by reason:")
    print(miss.assign(why=miss.status + ":" + miss.reason.fillna("")).why.value_counts().head().to_string())
    quality = quality_lookup(cfg)
    off = pd.read_parquet(ROOT / "results" / "offline" / name / "per_query.parquet")
    rich = off[off.plan == "hybrid_rerank"].set_index("qid")
    ok = rec[(rec.policy == "learned") & (rec.status == "ok") & (rec.plan != "hybrid_rerank")].copy()
    ok["ndcg"] = [quality(q, json.loads(t)) for q, t in zip(ok.qid, ok.top)]
    ok["rich"] = ok.qid.map(rich.ndcg10)
    ok["loss"] = ok.rich - ok.ndcg
    ex = ok.sort_values("loss", ascending=False).iloc[0]
    qtext = pd.read_parquet(cfg["dir"] / "queries.parquet").set_index("qid").loc[ex.qid, "query"]
    banner("RECORDED", f"cheaper plan lost relevance: {qtext!r} served by {ex.plan} at t={ex.t_rel:.1f}s")
    print(f"NDCG@10 served={ex.ndcg:.3f} vs hybrid_rerank offline={ex.rich:.3f}; reason: {ex.decision_reason}")
    labels = pd.read_parquet(cfg["dir"] / "qrels.parquet")
    lab = dict(zip(labels[labels.qid == ex.qid].key, labels[labels.qid == ex.qid].label))
    title = dict(zip(engine.catalog.key, engine.catalog.title)) if engine else {}
    for nm, keys in (("served", json.loads(ex.top)), ("hybrid_rerank", list(rich.loc[ex.qid, "top10"]))):
        print(f"  {nm}:")
        for k in keys[:5]:
            print(f"    [{lab.get(k, '-')}] {title.get(k, k)[:80]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    ap.add_argument("cmd", choices=["search", "load", "compare"])
    ap.add_argument("query", nargs="?", default="")
    a = ap.parse_args()
    cfg = config.load(a.config)
    from atlas.retrieval.engine import Engine
    engine = Engine(cfg, load_reranker=True)
    {"search": lambda: cmd_search(cfg, a.config, a.query, engine),
     "load": lambda: cmd_load(cfg, a.config, a.query, engine),
     "compare": lambda: cmd_compare(cfg, a.config, engine)}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())

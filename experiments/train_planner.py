"""Fit the learned planner: per-plan NDCG regressors (query features -> unloaded NDCG@10 on TRAIN
queries) and per-plan p95 service-time quantile models (query + load features -> service ms, from
traces). Evaluated on VALIDATION queries / held-out trace rows: p95 coverage, MAE, quality regret,
planner overhead.   python experiments/train_planner.py --config full
"""
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from common import PLANS, ROOT
from atlas import config, manifest
from atlas.planner.policies import _FastTrees
from atlas.planner.features import LOAD_FEATURES, QUERY_FEATURES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    a = ap.parse_args()
    cfg = config.load(a.config)
    off = pd.read_parquet(ROOT / "results" / "offline" / a.config / "per_query.parquet")
    tr = pd.read_parquet(ROOT / "results" / "traces" / a.config / "traces.parquet")
    report = {"quality": {}, "latency": {}}
    quality, latency, mean_quality = {}, {}, {}

    train, val = off[off.split == "train"].dropna(subset=["ndcg10"]), off[off.split == "val"].dropna(subset=["ndcg10"])
    for plan in PLANS:
        t, v = train[train.plan == plan], val[val.plan == plan]
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
                                          random_state=0).fit(t[QUERY_FEATURES], t.ndcg10)
        quality[plan], mean_quality[plan] = m, float(t.ndcg10.mean())
        pred = m.predict(v[QUERY_FEATURES])
        report["quality"][plan] = {"val_mae": float(np.abs(pred - v.ndcg10).mean()),
                                   "val_mae_mean_baseline": float(np.abs(t.ndcg10.mean() - v.ndcg10).mean()),
                                   "val_corr": float(np.corrcoef(pred, v.ndcg10)[0, 1])}

    # Regret of the quality model's plan choice (unconstrained, cheapest within 0.01) on validation.
    piv = val.pivot_table(index="qid", columns="plan", values="ndcg10")
    feats = val[val.plan == PLANS[0]].set_index("qid").loc[piv.index, QUERY_FEATURES]
    preds = pd.DataFrame({p: quality[p].predict(feats) for p in PLANS}, index=piv.index)
    cost = {p: cfg["plans_cfg"]["plans"][p]["cost_rank"] for p in PLANS}
    choice = preds.apply(lambda r: min([p for p in PLANS if r[p] >= r.max() - 0.01], key=cost.get), axis=1)
    got = np.array([piv.at[q, c] for q, c in choice.items()])
    report["quality"]["val_choice"] = {
        "ndcg_of_choice": float(got.mean()), "ndcg_oracle": float(piv.max(1).mean()),
        "ndcg_best_fixed": float(piv.mean().max()), "best_fixed": piv.mean().idxmax(),
        "choice_distribution": choice.value_counts().to_dict()}

    # Latency: hold out 25% of trace rows by query id (grouped) for calibration checks.
    qids = tr.qid.unique()
    rng = np.random.default_rng(0)
    hold = set(rng.choice(qids, len(qids) // 4, replace=False))
    X = QUERY_FEATURES + LOAD_FEATURES
    for plan in PLANS:
        d = tr[tr.plan == plan]
        fit, ev = d[~d.qid.isin(hold)], d[d.qid.isin(hold)]
        m = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=200, learning_rate=0.05,
                                          max_leaf_nodes=15, min_samples_leaf=20, random_state=0).fit(fit[X], fit.service_ms)
        latency[plan] = m
        p = m.predict(ev[X])
        report["latency"][plan] = {"n_fit": len(fit), "n_eval": len(ev), "p95_coverage": float((ev.service_ms <= p).mean()),
                                   "mae_ms": float(np.abs(p - ev.service_ms).mean()),
                                   "median_service_ms": float(ev.service_ms.median())}
    # Planner overhead: one decision's model evaluations (all plans) on the runtime path (_FastTrees).
    fq = {p: _FastTrees(quality[p]) for p in PLANS}
    fl = {p: _FastTrees(latency[p]) for p in PLANS}
    row = tr.iloc[0][X].astype(float).tolist()
    t0 = time.perf_counter()
    for _ in range(2000):
        for plan in PLANS:
            fq[plan](row[:len(QUERY_FEATURES)])
            fl[plan](row)
    report["planner_overhead_ms_per_decision"] = (time.perf_counter() - t0) * 1e3 / 2000

    with open(cfg["dir"] / "planner.pkl", "wb") as fh:
        pickle.dump({"quality": quality, "latency": latency, "mean_quality": mean_quality,
                     "features": {"query": QUERY_FEATURES, "load": LOAD_FEATURES}}, fh)
    out = ROOT / "results" / "planner" / a.config
    out.mkdir(parents=True, exist_ok=True)
    (out / "training_report.json").write_text(json.dumps(report, indent=2))
    manifest.write(out / "manifest.json", config=a.config, model="sklearn HistGradientBoostingRegressor",
                   quality_target="unloaded NDCG@10 on train queries", latency_target="p95 service ms from traces")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

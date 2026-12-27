"""Milestone 3/4 experiment: identical open-loop arrival traces replayed against fixed, heuristic and
learned policies under one CPU budget (fixed worker count).

Phases (all derived from --base-rate, set from calibration):
  primary   steady 15s @1x -> ramp 15s 1x->3x -> burst 8s @10x -> recovery 15s @1x
  sweep     steady 15s at 0.5x,1x,2x,4x           (deadline-aware NDCG vs offered QPS)
  workloads steady 15s @2x: identifier / discovery / repeated-popular / unique
  faults    20s @1x, fault on for the first 10s: slow reranker, dense down, CPU saturation
The fixed reference is chosen on VALIDATION queries before any test replay.

  python experiments/replay.py --config full calibrate
  python experiments/replay.py --config full select-reference
  python experiments/replay.py --config full test [--runs 3]
"""
import argparse
import json
import os
import random
import threading
import time

import numpy as np
import pandas as pd

from common import PLANS, ROOT, make_policy, quality_lookup
from atlas import config, manifest
from atlas.planner.runtime import Server, arrivals, run_open_loop, summarize
from atlas.retrieval.engine import Engine, Faults
from atlas.retrieval.lexical import identifiers


def out_dir(cfg_name):
    d = ROOT / "results" / "replay" / cfg_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def calibrate(eng, qs, workers, seconds=20.0):
    """Closed-loop capacity and p95 service per plan with `workers` concurrent requests."""
    res = {}
    for plan in PLANS:
        for q in qs[:8]:  # warm caches/allocators so the window measures steady state
            eng.execute(plan, q, time.perf_counter() + 60)
        lat, stop, lock = [], time.perf_counter() + seconds, threading.Lock()

        def work(seed):
            r = random.Random(seed)
            while time.perf_counter() < stop:
                q = qs[r.randrange(len(qs))]
                t = time.perf_counter()
                eng.execute(plan, q, t + 60)
                with lock:
                    lat.append((time.perf_counter() - t) * 1e3)
        ts = [threading.Thread(target=work, args=(i,)) for i in range(workers)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        res[plan] = {"capacity_qps": len(lat) / seconds, "p50_ms": float(np.percentile(lat, 50)),
                     "p95_ms": float(np.percentile(lat, 95)), "n": len(lat)}
        print(f"{plan:14s} capacity {res[plan]['capacity_qps']:7.1f} qps  p50 {res[plan]['p50_ms']:6.1f}  "
              f"p95 {res[plan]['p95_ms']:6.1f} ms", flush=True)
    return res


def wait_for_quiet_machine(max_load, max_wait_s=1800):
    """Other tenants on this laptop can swamp the CPU; start a timed run only once the 1-min load average
    has settled. Gives up after max_wait_s (the run's lag check still decides validity)."""
    t0 = time.time()
    while os.getloadavg()[0] > max_load and time.time() - t0 < max_wait_s:
        time.sleep(10)


def primary_phases(base):
    return [(15, base, base), (15, base, 3 * base), (8, 10 * base, 10 * base), (15, base, base)]


def workload(qs_df, kind, n, seed):
    rng = np.random.default_rng(seed)
    pool = qs_df[["qid", "query"]].to_numpy()
    if kind == "identifier":
        pool = pool[[bool(identifiers(q)) for q in pool[:, 1]]]
    elif kind == "discovery":
        pool = pool[[not identifiers(q) for q in pool[:, 1]]]
    if kind == "unique":
        idx = np.resize(rng.permutation(len(pool)), n)
    elif kind == "repeated":  # Zipf-like popularity over a random ranking of queries
        w = 1.0 / np.arange(1, len(pool) + 1) ** 1.1
        idx = rng.choice(len(pool), n, p=w / w.sum())[rng.permutation(n)]
    else:
        idx = rng.integers(0, len(pool), n)
    return [tuple(pool[i]) for i in idx]


def one_run(eng, policy_name, cfg, cfg_name, phases, queries_df, kind, seed, priors, workers, deadline_ms,
            faults=None, fault_window=None, saturate=None):
    times = arrivals(phases, seed)
    qlist = workload(queries_df, kind, len(times), seed + 1)
    pol = make_policy(policy_name, cfg, cfg_name)
    f = Faults()
    srv = Server(eng, pol, priors, workers=workers, queue_cap=64, faults=f)
    timers = []
    if faults and fault_window:  # toggle the fault on for [0, window) seconds
        for k, v in faults.items():
            setattr(f, k, v)
        timers.append(threading.Timer(0.2 + fault_window, lambda: [setattr(f, k, type(v)()) for k, v in faults.items()]))
    hogs, hog_stop = [], threading.Event()
    if saturate:
        def hog():  # CPU saturation: numpy matmuls release the GIL and occupy cores
            a = np.random.rand(256, 256).astype(np.float32)
            end = time.perf_counter() + saturate["seconds"] + 0.2
            while time.perf_counter() < end and not hog_stop.is_set():
                a @ a
        hogs = [threading.Thread(target=hog, daemon=True) for _ in range(saturate["threads"])]
    for t in timers + hogs:
        t.start()
    recs, info = run_open_loop(srv, times, qlist, deadline_ms)
    hog_stop.set()
    srv.close()
    return recs, info


def slim(recs, run_meta):
    rows = []
    for r in recs:
        d = r.get("decision") or {}
        rows.append({**run_meta, "rid": r["rid"], "qid": r["qid"], "t_rel": r["t_rel"], "status": r["status"],
                     "reason": r.get("reason"), "plan": r.get("plan"), "latency_ms": r["latency_ms"],
                     "queue_ms": r.get("queue_ms"), "service_ms": r.get("service_ms"), "planning_ms": r.get("planning_ms"),
                     "fallback": r.get("fallback"), "top": json.dumps(r.get("top") or []),
                     "stage_ms": json.dumps(r.get("stage_ms") or {}), "features": json.dumps(r.get("features") or {}),
                     "decision_reason": d.get("reason"), "predictions": json.dumps(d.get("predictions") or {}, default=lambda o: o.item())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    ap.add_argument("phase", choices=["calibrate", "select-reference", "test", "extras"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--deadline-ms", type=float, default=100.0)
    ap.add_argument("--retention", type=float, default=0.95)
    ap.add_argument("--max-miss", type=float, default=0.01, help="feasible = deadline miss rate <= this")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-lag-ms", type=float, default=10.0, help="run is valid if generator p99 lag <= this")
    ap.add_argument("--attempts", type=int, default=3, help="retries for an invalid run (all attempts are kept)")
    ap.add_argument("--max-load", type=float, default=8.0, help="wait for 1-min load avg below this before a run")
    a = ap.parse_args()
    cfg = config.load(a.config)
    d = out_dir(a.config)
    eng = Engine(cfg, branch_workers=a.workers)
    qs = pd.read_parquet(cfg["dir"] / "queries.parquet")
    val, test = qs[qs.split == "val"], qs[qs.split == "test"]
    quality = quality_lookup(cfg)

    if a.phase == "calibrate":
        cal = calibrate(eng, val["query"].tolist(), a.workers)
        base = round(0.7 * cal["hybrid_rerank"]["capacity_qps"], 1)
        (d / "calibration.json").write_text(json.dumps({"workers": a.workers, "plans": cal, "base_rate": base,
                                                        "rule": "base = 0.7 x hybrid_rerank closed-loop capacity"}, indent=2))
        print("base rate", base)
        return

    cal = json.loads((d / "calibration.json").read_text())
    base, priors = cal["base_rate"], {p: v["p95_ms"] for p, v in cal["plans"].items()}
    meta = dict(config=a.config, workers=a.workers, deadline_ms=a.deadline_ms, base_rate=base, calibration=cal)

    if a.phase == "select-reference":
        rows, summ = [], {}
        for plan in PLANS:
            recs, info = one_run(eng, f"fixed:{plan}", cfg, a.config, primary_phases(base), val, "mixed", 1000, priors,
                                 a.workers, a.deadline_ms)
            summ[plan] = summarize(recs, info, a.deadline_ms, quality)
            print(f"{plan:14s} miss {summ[plan]['deadline_miss_rate']:.3f} p99 {summ[plan]['p99_ms']:.0f}ms "
                  f"ndcg_aware {summ[plan]['ndcg_deadline_aware']:.4f} ndcg_completed {summ[plan]['ndcg_completed']:.4f}", flush=True)
        offline = json.loads((ROOT / "results" / "offline" / a.config / "summary.json").read_text())["val"]
        feasible = [p for p in PLANS if summ[p]["deadline_miss_rate"] <= a.max_miss]
        cost = {p: cfg["plans_cfg"]["plans"][p]["cost_rank"] for p in PLANS}
        if feasible:
            ref = max(feasible, key=lambda p: (offline[p]["ndcg10"], -cost[p]))
            why = f"highest validation NDCG among plans with miss rate <= {a.max_miss}"
        else:
            ref = min(PLANS, key=lambda p: (summ[p]["deadline_miss_rate"], -offline[p]["ndcg10"]))
            why = "no plan feasible; closest operating point = lowest miss rate"
        best_aware = max(PLANS, key=lambda p: summ[p]["ndcg_deadline_aware"])
        sel = {"reference": ref, "why": why, "feasible": feasible, "max_miss": a.max_miss,
               "best_deadline_aware_fixed_on_val": best_aware, "val_runs": summ,
               "unconstrained_best_offline_val": max(PLANS, key=lambda p: offline[p]["ndcg10"])}
        (d / "reference.json").write_text(json.dumps(sel, indent=2, default=str))
        manifest.write(d / "reference.manifest.json", **meta, split="val")
        print(json.dumps({k: v for k, v in sel.items() if k != "val_runs"}, indent=2))
        return

    ref = json.loads((d / "reference.json").read_text())
    run_id = time.strftime("%Y%m%d-%H%M%S")
    rd = d / run_id
    rd.mkdir()
    jobs = []
    if a.phase == "test":
        policies = [f"fixed:{p}" for p in PLANS] + ["heuristic", "learned"]
        for run in range(a.runs):
            for pol in policies:
                jobs.append(dict(exp="primary", policy=pol, run=run, phases=primary_phases(base), kind="mixed", seed=2000 + run))
    else:
        refp = f"fixed:{ref['reference']}"
        best = f"fixed:{ref['best_deadline_aware_fixed_on_val']}"
        cmp_pols = sorted({refp, best, "fixed:hybrid_rerank", "heuristic", "learned"})
        for mult in (0.5, 1, 2, 4):
            for pol in cmp_pols:
                jobs.append(dict(exp="sweep", policy=pol, run=0, phases=[(15, base * mult, base * mult)], kind="mixed",
                                 seed=3000, mult=mult))
        for kind in ("identifier", "discovery", "repeated", "unique"):
            for pol in (refp, "heuristic", "learned"):
                jobs.append(dict(exp=f"workload:{kind}", policy=pol, run=0, phases=[(15, 2 * base, 2 * base)], kind=kind, seed=4000))
        for fname, fk in (("slow_rerank", {"faults": {"slow_rerank_ms": 150.0}, "fault_window": 10}),
                          ("dense_down", {"faults": {"dense_unavailable": True}, "fault_window": 10}),
                          ("cpu_saturation", {"saturate": {"seconds": 10, "threads": 8}})):
            for pol in (refp, "heuristic", "learned"):
                jobs.append(dict(exp=f"fault:{fname}", policy=pol, run=0, phases=[(20, base, base)], kind="mixed", seed=5000, **fk))
        for pol in ("learned-noload", "learned-noquery"):
            jobs.append(dict(exp="primary", policy=pol, run=0, phases=primary_phases(base), kind="mixed", seed=2000))
    random.Random(42).shuffle(jobs)  # randomized order against thermal / drift bias
    summaries, all_rows, series = [], [], {}
    for i, j in enumerate(jobs):
        # warm-up: a few requests of each plan before each measured run
        for p in PLANS:
            eng.execute(p, "warm up query", time.perf_counter() + 5)
        kw = {k: j[k] for k in ("faults", "fault_window", "saturate") if k in j}
        tag = {k: j[k] for k in ("exp", "policy", "run", "kind", "seed")} | ({"mult": j["mult"]} if "mult" in j else {})
        for attempt in range(a.attempts):
            wait_for_quiet_machine(a.max_load)
            recs, info = one_run(eng, j["policy"], cfg, a.config, j["phases"], test, j["kind"], j["seed"], priors,
                                 a.workers, a.deadline_ms, **kw)
            s = summarize(recs, info, a.deadline_ms, quality)
            # Valid = the open-loop generator delivered the schedule. Invalid attempts are kept and reported.
            s |= {"attempt": attempt, "valid": s["sched_lag_ms_p99"] <= a.max_lag_ms, "load_avg_1m": os.getloadavg()[0]}
            summaries.append({**tag, **s})
            all_rows += slim(recs, {**tag, "attempt": attempt})
            series[f"{j['exp']}|{j['policy']}|{j['run']}|{attempt}"] = info["queue_depth_series"]
            print(f"[{i + 1}/{len(jobs)}] {j['exp']:22s} {j['policy']:22s} run{j['run']} try{attempt} "
                  f"{'VALID  ' if s['valid'] else 'INVALID'} miss {s['deadline_miss_rate']:.3f} "
                  f"p99 {s['p99_ms']:.0f}ms aware {s['ndcg_deadline_aware']:.4f} completed {s['ndcg_completed']:.4f} "
                  f"lag99 {s['sched_lag_ms_p99']:.1f}ms plans {s['plans']}", flush=True)
            if s["valid"]:
                break
    (rd / "summaries.json").write_text(json.dumps(summaries, indent=2, default=str))
    pd.DataFrame(all_rows).to_parquet(rd / "records.parquet", index=False)
    (rd / "queue_series.json").write_text(json.dumps(series))
    manifest.write(rd / "manifest.json", **meta, phase=a.phase, reference=ref["reference"], runs=a.runs,
                   jobs=[{k: v for k, v in j.items() if k != "phases"} | {"phases": j["phases"]} for j in jobs],
                   split="test", cache="disabled (no caches implemented)", objectives={
                       "deadline_ms": a.deadline_ms, "retention": a.retention, "max_miss": a.max_miss})
    print(rd)


if __name__ == "__main__":
    main()

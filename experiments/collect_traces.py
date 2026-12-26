"""Training traces for the learned planner: replay TRAIN queries through the real server with a
uniformly random plan at several offered loads, recording decision-time features and the
measured service time. Deadline is effectively infinite so service times are uncensored.

  python experiments/collect_traces.py --config full --rates 5 15 30 45 --seconds 40
"""
import argparse
import time

import numpy as np
import pandas as pd

from common import PLANS, ROOT  # noqa: F401
from atlas import config, manifest
from atlas.planner.policies import RandomPlan
from atlas.planner.runtime import Server, arrivals, run_open_loop
from atlas.retrieval.engine import Engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    ap.add_argument("--rates", type=float, nargs="+", default=[5, 15, 30, 45])
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = config.load(a.config)
    eng = Engine(cfg)
    qs = pd.read_parquet(cfg["dir"] / "queries.parquet")
    train = qs[qs.split == "train"][["qid", "query"]].to_numpy()
    rng = np.random.default_rng(7)
    rows = []
    for i, rate in enumerate(a.rates):
        srv = Server(eng, RandomPlan(PLANS, seed=i), priors={}, workers=a.workers, queue_cap=10_000,
                     reject_hopeless=False)
        times = arrivals([(a.seconds, rate, rate)], seed=100 + i)
        sample = [tuple(train[j]) for j in rng.integers(0, len(train), len(times))]
        recs, info = run_open_loop(srv, times, sample, deadline_ms=60_000)
        srv.close()
        for r in recs:
            if r["status"] in ("ok", "late"):
                rows.append({"qid": r["qid"], "plan": r["plan"], "rate": rate, "service_ms": r["service_ms"],
                             "queue_ms": r["queue_ms"], **r["features"],
                             **{f"stage_{k}": v for k, v in r["stage_ms"].items()}})
        print(f"rate {rate}: {len(recs)} requests, cpu {info['cpu_util_cores']:.2f} cores, "
              f"lag p99 {info['sched_lag_ms_p99']:.2f}ms", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "traces" / a.config
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "traces.parquet", index=False)
    manifest.write(out / "manifest.json", config=a.config, rates=a.rates, seconds=a.seconds, workers=a.workers,
                   split="train", n=len(df), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(df.groupby(["rate", "plan"]).service_ms.describe(percentiles=[0.5, 0.95])[["count", "50%", "95%"]])


if __name__ == "__main__":
    main()

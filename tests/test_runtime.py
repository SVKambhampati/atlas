import sys
import time
from pathlib import Path

import numpy as np
import pytest

from atlas.planner.policies import Fixed, Heuristic, Learned
from atlas.planner.runtime import RollingStats, Server, arrivals, run_open_loop, summarize
from atlas.retrieval.engine import Outcome

ROOT = Path(__file__).resolve().parents[1]
COST = {"exact_lexical": 0, "dense_fast": 1, "hybrid_light": 2, "hybrid_full": 3, "hybrid_rerank": 4}
SLEEP_MS = {"exact_lexical": 1, "dense_fast": 5, "hybrid_light": 8, "hybrid_full": 12, "hybrid_rerank": 40}


class StubEngine:
    """Fixture engine: deterministic sleeps instead of retrieval; no models or data."""
    plans = {p: {"cost_rank": c} for p, c in COST.items()}
    keys = [f"k{i}" for i in range(100)]
    df = {"drill": 50}
    brands = {"dewalt"}
    abandoned = {}

    def execute(self, plan, query, deadline, faults=None, rerank_estimate_ms=0.0):
        time.sleep(SLEEP_MS[plan] / 1e3)
        return Outcome(plan, list(range(10)), [{}] * 10, {"lexical": 0.1})


def feats(**kw):
    base = dict(n_tokens=2, n_chars=10, n_ident=0, n_digits=0, brand_match=0, min_log_df=1, mean_log_df=1,
                oov_rate=0, queue_depth=0, active=0, remaining_ms=100, roll_embed_ms=10, roll_rerank_ms=60,
                roll_service_ms=20)
    return base | kw


def heuristic():
    order = list(reversed(COST))
    return Heuristic(order, order, COST, hi=6, lo=1)


def test_open_loop_overload_records_every_request():
    srv = Server(StubEngine(), Fixed("hybrid_rerank"), priors={"exact_lexical": 1.0}, workers=2, queue_cap=8)
    times = arrivals([(1.0, 200, 200)], seed=1)  # ~200 offered vs ~50/s capacity
    recs, info = run_open_loop(srv, times, [("q", "dewalt drill")] * len(times), deadline_ms=100)
    srv.close()
    assert len(recs) == len(times)
    assert {r["status"] for r in recs} <= {"ok", "late", "rejected", "error"}
    s = summarize(recs, info, 100)
    assert s["rejected"] > 0 and s["errors"] == 0
    assert s["deadline_miss_rate"] == (s["late"] + s["rejected"]) / s["offered"]
    assert all(r["latency_ms"] >= 0 for r in recs)
    assert info["sched_lag_ms_p99"] < 20  # generator keeps up


def test_heuristic_respects_deadline_and_hysteresis():
    h, st = heuristic(), RollingStats({p: SLEEP_MS[p] * 1.2 for p in COST})
    assert h.choose(feats(), st).plan == "hybrid_rerank"
    assert h.choose(feats(remaining_ms=20), st).plan == "hybrid_full"  # rerank p95 48ms > 20ms
    assert h.choose(feats(remaining_ms=0.5), st).plan == "exact_lexical"  # nothing fits -> cheapest
    assert h.choose(feats(queue_depth=7), st).plan == "hybrid_light"  # enter overload, cap
    assert h.choose(feats(queue_depth=3), st).plan == "hybrid_light"  # still overloaded (hysteresis)
    assert h.choose(feats(queue_depth=1), st).plan == "hybrid_rerank"  # leave overload


def test_learned_falls_back_to_heuristic_without_model(tmp_path):
    lp = Learned(tmp_path / "missing.pkl", heuristic(), COST)
    d = lp.choose(feats(), RollingStats({}))
    assert "heuristic" in d.reason and d.plan == "hybrid_rerank"


def test_planner_reacts_to_load_not_wording():
    h, st = heuristic(), RollingStats({p: SLEEP_MS[p] * 1.2 for p in COST})
    calm = h.choose(feats(), st).plan
    h2 = heuristic()
    busy = h2.choose(feats(queue_depth=10, remaining_ms=15), st).plan
    assert calm != busy and COST[busy] < COST[calm]


@pytest.mark.skipif(not (ROOT / "artifacts" / "laptop" / "hnsw.idx").exists(), reason="needs `make data embed index`")
def test_served_dense_path_calls_custom_engine():
    import atlas
    from atlas import config
    from atlas.retrieval.engine import Engine
    eng = Engine(config.load("laptop"), load_reranker=False)
    before = atlas.native_query_count()
    out = eng.execute("dense_fast", "cordless drill", time.perf_counter() + 10)
    assert atlas.native_query_count() == before + 1
    assert isinstance(eng.dense.index, atlas.Index)
    assert "faiss" not in sys.modules
    assert len(out.rows) == 20 and np.all(np.array(out.rows) < len(eng.keys))

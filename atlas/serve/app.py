"""FastAPI service. Every request goes through the same bounded Server (queue, deadline, policy)
used in the experiments; nothing here runs alternative plans. Logs are structured JSON without
raw query text; metric labels are bounded (plan names x status).

  ATLAS_CONFIG=full uvicorn atlas.serve.app:app --port 8000
"""
import hashlib
import json
import logging
import os
import threading
import time
from collections import Counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from atlas import config
from atlas.planner.runtime import Request, Server

log = logging.getLogger("atlas")
logging.basicConfig(level=logging.INFO, format="%(message)s")
app = FastAPI(title="Atlas")
STATE: dict = {}
BUCKETS = (10, 25, 50, 100, 200, 500, 1000, float("inf"))
METRICS = {"requests": Counter(), "latency": Counter(), "lock": threading.Lock(), "sum_ms": 0.0}


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(10, ge=1, le=100)
    deadline_ms: float = Field(100.0, gt=0, le=10_000)


def load():
    import sys
    sys.path.insert(0, str(config.ROOT / "experiments"))
    from common import make_policy  # same policy construction as the experiments
    from atlas.retrieval.engine import Engine
    name = os.environ.get("ATLAS_CONFIG", "laptop")
    cfg = config.load(name)
    eng = Engine(cfg)
    cal = cfg["dir"].parent.parent / "results" / "replay" / name / "calibration.json"
    priors = {p: v["p95_ms"] for p, v in json.loads(cal.read_text())["plans"].items()} if cal.exists() else {}
    # Default = the policy that won the load replay (reports/RESULTS.md §4); ATLAS_POLICY=learned to compare.
    pol = make_policy(os.environ.get("ATLAS_POLICY", "heuristic"), cfg, name)
    srv = Server(eng, pol, priors, workers=int(os.environ.get("ATLAS_WORKERS", 4)), queue_cap=64)
    srv.keep_records = False
    for _ in range(3):  # warm every plan so /ready means "first request is not a cold start"
        for p in priors or ("exact_lexical",):
            eng.execute(p, "warm up query", time.perf_counter() + 5)
    STATE.update(cfg=cfg, engine=eng, server=srv, policy=pol, config=name)


@app.on_event("startup")
def startup():
    load()


def run(body: SearchIn):
    if "server" not in STATE:
        raise HTTPException(503, "not ready")
    done, box = threading.Event(), {}

    def cb(rec):
        box["rec"] = rec
        done.set()
    t = time.perf_counter()
    rid = int(t * 1e6)
    STATE["server"].submit(Request(rid, "live", body.query, t, t + body.deadline_ms / 1e3, on_done=cb))
    done.wait(timeout=body.deadline_ms / 1e3 + 30)
    rec = box.get("rec") or {"status": "error", "reason": "no response", "latency_ms": (time.perf_counter() - t) * 1e3}
    with METRICS["lock"]:
        METRICS["requests"][(rec.get("plan") or "none", rec["status"])] += 1
        METRICS["latency"][next(b for b in BUCKETS if rec["latency_ms"] <= b)] += 1
        METRICS["sum_ms"] += rec["latency_ms"]
    log.info(json.dumps({"rid": rid, "q_sha1": hashlib.sha1(body.query.encode()).hexdigest()[:8], "plan": rec.get("plan"),
                         "status": rec["status"], "latency_ms": round(rec["latency_ms"], 2), "fallback": rec.get("fallback")}))
    return rec


def results(rec, k):
    eng = STATE["engine"]
    idx = {key: i for i, key in enumerate(eng.keys)} if "key_idx" not in STATE else STATE["key_idx"]
    STATE["key_idx"] = idx
    return [{"rank": r + 1, "key": key, "title": eng.catalog.title.iat[idx[key]]} for r, key in enumerate((rec.get("top") or [])[:k])]


@app.post("/search")
def search(body: SearchIn):
    rec = run(body)
    return {"status": rec["status"], "plan": rec.get("plan"), "latency_ms": rec["latency_ms"],
            "fallback": rec.get("fallback"), "results": results(rec, body.k)}


@app.post("/explain")
def explain(body: SearchIn):
    """Runs the request normally, then re-executes the chosen plan offline (outside the timed path)
    to attach per-result score contributions."""
    rec = run(body)
    eng = STATE["engine"]
    contrib = []
    if rec.get("plan"):
        out = eng.execute(rec["plan"], body.query, time.perf_counter() + 30)
        contrib = eng.explain_rows(out, body.k)
    d = rec.get("decision") or {}
    return {"deadline_ms": body.deadline_ms, "status": rec["status"], "features": rec.get("features"),
            "policy": d.get("policy"), "chosen_plan": rec.get("plan"), "reason": d.get("reason"),
            "plans": d.get("predictions"), "stage_ms": rec.get("stage_ms"), "fallback": rec.get("fallback"),
            "queue_ms": rec.get("queue_ms"), "planning_ms": rec.get("planning_ms"), "elapsed_ms": rec["latency_ms"],
            "versions": eng.versions, "results": contrib}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if "server" not in STATE:
        raise HTTPException(503, "loading")
    pol = STATE["policy"]
    return {"ready": True, "config": STATE["config"], "policy": pol.name,
            "learned_model_loaded": getattr(pol, "quality", None) is not None}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    lines = ["# TYPE atlas_requests_total counter"]
    with METRICS["lock"]:
        for (plan, status), n in sorted(METRICS["requests"].items()):
            lines.append(f'atlas_requests_total{{plan="{plan}",status="{status}"}} {n}')
        lines.append("# TYPE atlas_latency_ms histogram")
        cum = 0
        for b in BUCKETS:
            cum += METRICS["latency"][b]
            lines.append(f'atlas_latency_ms_bucket{{le="{"+Inf" if b == float("inf") else b}"}} {cum}')
        lines += [f"atlas_latency_ms_sum {METRICS['sum_ms']}", f"atlas_latency_ms_count {cum}"]
    if "server" in STATE:
        lines.append(f"atlas_queue_depth {STATE['server'].q.qsize()}")
    import atlas
    lines.append(f"atlas_native_queries_total {atlas.native_query_count()}")
    return "\n".join(lines) + "\n"

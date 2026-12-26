"""Bounded serving runtime + open-loop load generator.

Server: fixed worker count (the CPU budget), bounded FIFO queue (full -> immediate rejection),
deadlines measured from the *scheduled* arrival so queue time counts. A request whose remaining
time cannot cover even the cheapest plan's p95 is rejected promptly instead of computed late.
Every offered request yields exactly one record (ok / late / rejected / error).
"""
import queue
import resource
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

import numpy as np

from atlas.planner.features import query_features
from atlas.planner.policies import CHEAPEST
from atlas.retrieval.engine import Faults

now = time.perf_counter


@dataclass
class Request:
    rid: int
    qid: str
    query: str
    arrival: float      # scheduled arrival (perf_counter seconds)
    deadline: float     # absolute
    on_done: object = None  # optional callback(record) used by the HTTP server


class RollingStats:
    """Recent per-plan service times and per-stage timings (historical state only)."""

    def __init__(self, priors: dict, window=50):
        self.lock = threading.Lock()
        self.service = defaultdict(lambda: deque(maxlen=window))
        self.stage = defaultdict(lambda: deque(maxlen=window))
        self.priors = priors  # plan -> p95 ms measured at calibration (used until data arrives)
        self.last = now()

    def observe(self, plan, service_ms, stages):
        with self.lock:
            self.service[plan].append(service_ms)
            for k, v in stages.items():
                self.stage[k].append(v)
            self.last = now()

    def p95(self, plan):
        with self.lock:
            s = list(self.service[plan])
        if len(s) < 5:
            return self.priors.get(plan, 50.0)
        return float(np.percentile(s, 95))

    def mean_stage(self, k, default=0.0):
        with self.lock:
            s = list(self.stage[k])
        return float(np.mean(s)) if s else default

    def mean_service(self):
        with self.lock:
            s = [x for d in self.service.values() for x in d]
        return float(np.mean(s)) if s else 0.0

    def age_s(self):
        return now() - self.last


class Server:
    def __init__(self, engine, policy, priors, workers=4, queue_cap=64, faults: Faults | None = None,
                 reject_hopeless=True):
        self.engine, self.policy, self.workers = engine, policy, workers
        self.q: queue.Queue = queue.Queue(maxsize=queue_cap)
        self.stats = RollingStats(priors)
        self.faults = faults or Faults()
        self.reject_hopeless = reject_hopeless
        self.records, self.rec_lock, self.keep_records = [], threading.Lock(), True
        self.active = 0
        self.policy_lock = threading.Lock()  # heuristic hysteresis state is shared
        self.threads = [threading.Thread(target=self._loop, daemon=True) for _ in range(workers)]
        for t in self.threads:
            t.start()

    def submit(self, req: Request) -> bool:
        try:
            self.q.put_nowait(req)
            return True
        except queue.Full:
            self._record(req, status="rejected", reason="queue_full", end=now())
            return False

    def _record(self, req, **kw):
        rec = {"rid": req.rid, "qid": req.qid, "arrival": req.arrival, "deadline": req.deadline, **kw}
        rec["latency_ms"] = (kw["end"] - req.arrival) * 1e3
        with self.rec_lock:
            if self.keep_records:
                self.records.append(rec)
        if req.on_done:
            req.on_done(rec)

    def features(self, req, t):
        f = query_features(self.engine, req.query)
        f.update(queue_depth=self.q.qsize(), active=self.active, remaining_ms=(req.deadline - t) * 1e3,
                 roll_embed_ms=self.stats.mean_stage("embed", 10.0), roll_rerank_ms=self.stats.mean_stage("rerank", 60.0),
                 roll_service_ms=self.stats.mean_service())
        return f

    def decide(self, req):
        t0 = now()
        f = self.features(req, t0)
        with self.policy_lock:
            d = self.policy.choose(f, self.stats)
        return f, d, (now() - t0) * 1e3

    def _loop(self):
        while True:
            req = self.q.get()
            if req is None:
                return
            start = now()
            with self.rec_lock:
                self.active += 1
            try:
                f, d, plan_ms = self.decide(req)
                if self.reject_hopeless and f["remaining_ms"] < self.stats.p95(CHEAPEST):
                    self._record(req, status="rejected", reason="deadline_unreachable", start=start, end=now(),
                                 queue_ms=(start - req.arrival) * 1e3, plan=None, features=f, planning_ms=plan_ms,
                                 decision=d.__dict__)
                    continue
                t = now()
                out = self.engine.execute(d.plan, req.query, req.deadline, self.faults,
                                          rerank_estimate_ms=self.stats.mean_stage("rerank", 60.0))
                end = now()
                service = (end - t) * 1e3
                self.stats.observe(d.plan, service, out.stage_ms)
                self._record(req, status="ok" if end <= req.deadline else "late", start=start, end=end,
                             queue_ms=(start - req.arrival) * 1e3, service_ms=service, planning_ms=plan_ms,
                             plan=d.plan, fallback=out.fallback, stage_ms=out.stage_ms,
                             top=[self.engine.keys[r] for r in out.rows[:10]], features=f, decision=d.__dict__)
            except Exception as e:  # never hide failures: they are records with status=error
                self._record(req, status="error", reason=repr(e), start=start, end=now())
            finally:
                with self.rec_lock:
                    self.active -= 1

    def drain(self, timeout=60):
        t = now()
        while (self.q.qsize() or self.active) and now() - t < timeout:
            time.sleep(0.01)

    def close(self):
        for _ in self.threads:
            self.q.put(None)


# ---------------------------------------------------------------------------- load generation
def arrivals(phases, seed):
    """phases: [(duration_s, rate_start_qps, rate_end_qps)]. Inhomogeneous Poisson via 50 ms bins."""
    rng = np.random.default_rng(seed)
    out, t0 = [], 0.0
    for dur, r0, r1 in phases:
        for b in np.arange(0, dur, 0.05):
            rate = r0 + (r1 - r0) * (b + 0.025) / dur
            n = rng.poisson(rate * 0.05)
            out.extend(sorted(t0 + b + rng.uniform(0, 0.05, n)))
        t0 += dur
    return np.array(out)


def run_open_loop(server, times, queries, deadline_ms, monitor_hz=20):
    """Schedules every arrival at its own time regardless of completions. Returns (records, info)."""
    lags, depth = [], []
    stop = threading.Event()
    t_start = now() + 0.2
    ru0 = resource.getrusage(resource.RUSAGE_SELF)

    def monitor():
        while not stop.is_set():
            depth.append((now() - t_start, server.q.qsize(), server.active))
            time.sleep(1 / monitor_hz)

    mt = threading.Thread(target=monitor, daemon=True)
    mt.start()
    for i, (t, (qid, text)) in enumerate(zip(times, queries)):
        target = t_start + t
        while (dt := target - now()) > 0:
            time.sleep(min(dt, 0.002))
        actual = now()
        lags.append((actual - target) * 1e3)
        server.submit(Request(i, qid, text, target, target + deadline_ms / 1e3))
    server.drain()
    stop.set()
    mt.join()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    wall = now() - t_start
    cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    recs = sorted(server.records, key=lambda r: r["rid"])
    for r in recs:
        r["t_rel"] = r["arrival"] - t_start
    info = {"wall_s": wall, "cpu_s": cpu, "cpu_util_cores": cpu / wall, "peak_rss_bytes": ru1.ru_maxrss,
            "sched_lag_ms_p50": float(np.percentile(lags, 50)), "sched_lag_ms_p99": float(np.percentile(lags, 99)),
            "sched_lag_ms_max": float(np.max(lags)), "queue_depth_series": depth,
            "abandoned": dict(server.engine.abandoned), "offered": len(times)}
    server.engine.abandoned.clear()
    return recs, info


def summarize(recs, info, deadline_ms, quality_of=None):
    """quality_of(qid, top_keys) -> NDCG@10 or None. Deadline-aware NDCG assigns 0 to rejected,
    failed and late requests; conventional NDCG averages completed requests only."""
    n = len(recs)
    dur = max(r["t_rel"] for r in recs) - min(r["t_rel"] for r in recs) if n > 1 else 1.0
    st = Counter(r["status"] for r in recs)
    done = [r for r in recs if r["status"] in ("ok", "late")]
    lat_all = [r["latency_ms"] for r in done]
    s = {"offered": n, "offered_qps": n / dur, "completed_qps": len(done) / dur, "goodput_qps": st["ok"] / dur,
         "ok": st["ok"], "late": st["late"], "rejected": st["rejected"], "errors": st["error"],
         "timeout_rate": st["late"] / n, "rejection_rate": st["rejected"] / n, "error_rate": st["error"] / n,
         "deadline_miss_rate": (n - st["ok"]) / n,
         "fallback_rate": sum(1 for r in done if r.get("fallback")) / max(len(done), 1),
         "plans": dict(Counter(r["plan"] for r in done)),
         "p50_ms": float(np.percentile(lat_all, 50)) if lat_all else None,
         "p95_ms": float(np.percentile(lat_all, 95)) if lat_all else None,
         "p99_ms": float(np.percentile(lat_all, 99)) if lat_all else None,
         "queue_ms_mean": float(np.mean([r["queue_ms"] for r in done])) if done else None,
         "planning_ms_mean": float(np.mean([r["planning_ms"] for r in done])) if done else None,
         "queue_depth_max": max((d for _, d, _ in info["queue_depth_series"]), default=0)}
    stages = defaultdict(list)
    for r in done:
        for k, v in r.get("stage_ms", {}).items():
            stages[k].append(v)
    s["stage_ms_mean"] = {k: float(np.mean(v)) for k, v in stages.items()}
    s.update({k: v for k, v in info.items() if k != "queue_depth_series"})
    if quality_of:
        conv, aware, per_q = [], [], defaultdict(list)
        for r in recs:
            q = quality_of(r["qid"], r.get("top") or [])
            if q is None:
                continue
            if r["status"] in ("ok", "late"):
                conv.append(q)
            a = q if r["status"] == "ok" else 0.0
            aware.append(a)
            per_q[r["qid"]].append(a)
        s["ndcg_completed"] = float(np.mean(conv)) if conv else None
        s["ndcg_deadline_aware"] = float(np.mean(aware)) if aware else None
        s["ndcg_deadline_aware_unique"] = float(np.mean([np.mean(v) for v in per_q.values()])) if per_q else None
    return s

"""Plan-selection policies behind one interface: choose(features, stats) -> Decision.

Rule shared by heuristic and learned: pick the plan with the highest predicted relevance among
those whose predicted p95 service time fits the remaining deadline (queue time already spent is
subtracted by the server), break near-ties by CPU cost; if nothing fits, use the cheapest plan.
"""
import pickle
import random
from dataclasses import dataclass, field

import numpy as np

from atlas.planner.features import LOAD_FEATURES, QUERY_FEATURES

CHEAPEST = "exact_lexical"


@dataclass
class Decision:
    plan: str
    reason: str
    policy: str
    predictions: dict = field(default_factory=dict)  # plan -> {quality, latency_p95_ms, eligible, why}


class Fixed:
    def __init__(self, plan):
        self.plan, self.name = plan, f"fixed:{plan}"

    def choose(self, f, stats):
        return Decision(self.plan, "fixed plan", self.name)


class RandomPlan:
    """Trace collection only: uniform over plans, seeded."""
    name = "random"

    def __init__(self, plans, seed=0):
        self.plans, self.rng = list(plans), random.Random(seed)

    def choose(self, f, stats):
        return Decision(self.rng.choice(self.plans), "trace collection", self.name)


class Heuristic:
    """Interpretable rules. Quality order per query type (identifier vs not) is measured on
    validation data; latency from the server's rolling p95 per plan; hysteresis on queue depth
    caps plan cost while overloaded (enter at >= hi, leave at <= lo) to prevent oscillation."""
    name = "heuristic"

    def __init__(self, order_ident, order_other, cost_rank, hi=6, lo=1, cap="hybrid_light", safety=1.0):
        self.order_ident, self.order_other, self.cost = order_ident, order_other, cost_rank
        self.hi, self.lo, self.cap, self.safety = hi, lo, cap, safety
        self.overloaded = False

    def choose(self, f, stats):
        if f["queue_depth"] >= self.hi:
            self.overloaded = True
        elif f["queue_depth"] <= self.lo:
            self.overloaded = False
        order = self.order_ident if f["n_ident"] > 0 else self.order_other
        preds, chosen = {}, None
        for rank, plan in enumerate(order):
            lat = stats.p95(plan)
            why = None
            if self.overloaded and self.cost[plan] > self.cost[self.cap]:
                why = "overload cap"
            elif lat * self.safety > f["remaining_ms"]:
                why = "predicted p95 exceeds remaining deadline"
            preds[plan] = {"quality_rank": rank, "latency_p95_ms": lat, "eligible": why is None, "why": why}
            if why is None and chosen is None:
                chosen = plan
        if chosen is None:
            return Decision(CHEAPEST, "no plan fits; cheapest fallback", self.name, preds)
        reason = f"best-ranked eligible plan for {'identifier' if f['n_ident'] else 'non-identifier'} query"
        return Decision(chosen, reason + (" (overloaded)" if self.overloaded else ""), self.name, preds)


class _FastTrees:
    """Single-row evaluation of a fitted numeric HistGradientBoostingRegressor (identity link).
    sklearn's predict() costs ~0.8 ms/call in input validation + OpenMP spin-up, which would make
    the planner itself a large slice of a 100 ms deadline; this walks the same trees in ~tens of us."""

    def __init__(self, model):
        self.base = float(np.ravel(model._baseline_prediction)[0])
        self.trees = [[tuple(n) for n in t[0].nodes[["value", "feature_idx", "num_threshold", "missing_go_to_left",
                                                     "left", "right", "is_leaf"]].tolist()]
                      for t in model._predictors]

    def __call__(self, x):
        out = self.base
        for nodes in self.trees:
            n = nodes[0]
            while not n[6]:
                v = x[n[1]]
                n = nodes[n[4] if (n[3] if v != v else v <= n[2]) else n[5]]
            out += n[0]
        return out


class Learned:
    """Per-plan relevance regressors on query features + per-plan p95 quantile service-time models on
    query+load features (HistGradientBoosting). Falls back to the heuristic when models are missing
    or load features are stale."""
    name = "learned"

    def __init__(self, path, heuristic, cost_rank, tie_eps=0.01, use_load=True, use_query=True, max_roll_age_s=5.0):
        self.heuristic, self.cost, self.tie_eps = heuristic, cost_rank, tie_eps
        self.use_load, self.use_query, self.max_age = use_load, use_query, max_roll_age_s
        try:
            with open(path, "rb") as fh:
                m = pickle.load(fh)
            self.quality, self.latency, self.mean_quality = m["quality"], m["latency"], m["mean_quality"]
            self.fq = {k: _FastTrees(v) for k, v in self.quality.items()}
            self.fl = {k: _FastTrees(v) for k, v in self.latency.items()}
        except (FileNotFoundError, KeyError, pickle.UnpicklingError):
            self.quality = None
        if not use_load and not use_query:
            raise ValueError("need at least one feature group")
        self.name = "learned" + ("" if use_load else "-noload") + ("" if use_query else "-noquery")

    def _x(self, f, load):
        q = [f[k] for k in QUERY_FEATURES] if self.use_query else [0.0] * len(QUERY_FEATURES)
        lo = [f[k] for k in LOAD_FEATURES] if (load and self.use_load) else [0.0] * len(LOAD_FEATURES)
        return np.array([q + lo], dtype=np.float64)

    def choose(self, f, stats):
        if self.quality is None:
            d = self.heuristic.choose(f, stats)
            d.reason, d.policy = "learned model unavailable -> heuristic: " + d.reason, self.name
            return d
        if stats.age_s() > self.max_age:
            d = self.heuristic.choose(f, stats)
            d.reason, d.policy = "stale load features -> heuristic: " + d.reason, self.name
            return d
        xl = self._x(f, True)[0].tolist()
        xq = xl[:len(QUERY_FEATURES)]
        preds = {}
        for plan in self.latency:
            qual = self.fq[plan](xq) if self.use_query else self.mean_quality[plan]
            lat = self.fl[plan](xl)
            if not self.use_load:  # ablation: no load features -> fall back to the rolling estimate
                lat = max(lat, stats.p95(plan))
            ok = bool(lat <= f["remaining_ms"])
            preds[plan] = {"quality": qual, "latency_p95_ms": lat, "eligible": ok,
                           "why": None if ok else "predicted p95 exceeds remaining deadline"}
        elig = [p for p in preds if preds[p]["eligible"]]
        if not elig:
            return Decision(CHEAPEST, "no plan fits; cheapest fallback", self.name, preds)
        best = max(preds[p]["quality"] for p in elig)
        near = [p for p in elig if preds[p]["quality"] >= best - self.tie_eps]
        plan = min(near, key=lambda p: self.cost[p])
        return Decision(plan, f"highest predicted NDCG among {len(elig)} feasible plans (ties within "
                              f"{self.tie_eps} -> cheapest)", self.name, preds)

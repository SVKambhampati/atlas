"""Shared setup for planner experiments: engine, plan costs, heuristic orders from validation data,
policy construction, quality lookup."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.eval.metrics import ndcg  # noqa: E402
from atlas.planner.policies import Fixed, Heuristic, Learned  # noqa: E402

PLANS = ["exact_lexical", "dense_fast", "hybrid_light", "hybrid_full", "hybrid_rerank"]


def cost_rank(cfg):
    return {p: v["cost_rank"] for p, v in cfg["plans_cfg"]["plans"].items()}


def heuristic_orders(config_name):
    """Quality order of plans per query type, measured on VALIDATION only."""
    s = json.loads((ROOT / "results" / "offline" / config_name / "summary.json").read_text())["val"]
    order = lambda key: sorted(s, key=lambda p: -(s[p][key] or 0))  # noqa: E731
    return order("ndcg10_ident"), order("ndcg10_non_ident")


def make_policy(name, cfg, config_name):
    cr = cost_rank(cfg)
    oi, oo = heuristic_orders(config_name)
    heur = Heuristic(oi, oo, cr)
    model = cfg["dir"] / "planner.pkl"
    if name == "heuristic":
        return heur
    if name == "learned":
        return Learned(model, heur, cr)
    if name == "learned-noload":
        return Learned(model, heur, cr, use_load=False)
    if name == "learned-noquery":
        return Learned(model, heur, cr, use_query=False)
    if name.startswith("fixed:"):
        return Fixed(name.split(":", 1)[1])
    raise ValueError(name)


def quality_lookup(cfg):
    qr = pd.read_parquet(cfg["dir"] / "qrels.parquet")
    qr = qr[qr.in_corpus]
    gains = {q: dict(zip(g.key, g.gain)) for q, g in qr.groupby("qid")}
    return lambda qid, top: ndcg(list(top), gains.get(qid, {}))

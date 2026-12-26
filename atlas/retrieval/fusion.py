"""Reciprocal rank fusion. Raw BM25 and cosine scores are never mixed: only 1-based ranks are.

  fused(d) = sum_b  w_b / (rrf_k + rank_b(d))
Deduplicated by catalog row (one row per product key). Ties: better best-rank, then lower row.
"""


def rrf(branches: dict[str, list[tuple[int, float]]], weights: dict[str, float], rrf_k: float = 60.0):
    """branches: name -> [(row, raw_score)] best first. Returns [(row, fused, trace)] best first."""
    acc: dict[int, dict] = {}
    for name, hits in branches.items():
        seen = set()
        rank = 0
        for row, raw in hits:
            if row in seen:
                continue
            seen.add(row)
            rank += 1
            t = acc.setdefault(row, {"fused": 0.0, "ranks": {}, "raw": {}, "contrib": {}})
            c = weights.get(name, 1.0) / (rrf_k + rank)
            t["ranks"][name], t["raw"][name], t["contrib"][name] = rank, raw, c
            t["fused"] += c
    order = sorted(acc.items(), key=lambda kv: (-kv[1]["fused"], min(kv[1]["ranks"].values()), kv[0]))
    return [(row, t["fused"], t) for row, t in order]

"""Decision-time features. Query features use only the query text and catalog statistics; load
features use only the server's current/historical state. Nothing here sees judgments, the
request's eventual runtime, or future load."""
import math
import re

from atlas.retrieval.lexical import identifiers, tokens

QUERY_FEATURES = ["n_tokens", "n_chars", "n_ident", "n_digits", "brand_match", "min_log_df", "mean_log_df", "oov_rate"]
LOAD_FEATURES = ["queue_depth", "active", "remaining_ms", "roll_embed_ms", "roll_rerank_ms", "roll_service_ms"]


def query_features(engine, q: str) -> dict:
    toks = tokens(q)
    dfs = [engine.df.get(t, 0) for t in toks] or [0]
    logs = [math.log1p(d) for d in dfs]
    return {
        "n_tokens": len(toks), "n_chars": len(q), "n_ident": len({re.sub(r"[-./]", "", t) for t in identifiers(q)}),
        "n_digits": sum(c.isdigit() for c in q), "brand_match": int(any(t in engine.brands for t in toks)),
        "min_log_df": min(logs), "mean_log_df": sum(logs) / len(logs),
        "oov_rate": sum(d == 0 for d in dfs) / len(dfs),
    }

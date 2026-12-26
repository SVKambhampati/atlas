"""Query execution engine: runs one named plan for one request, honoring an absolute deadline.

Stages: lexical | (embed -> ANN) run concurrently, then RRF fusion, then optional rerank.
Before each stage the engine checks the deadline; a stage that cannot start in time is skipped
and the best completed results are returned with a fallback reason. A branch still running at the
deadline is abandoned (native work cannot be interrupted) and accounted in `abandoned`.
"""
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pandas as pd

from atlas.retrieval.dense import Dense
from atlas.retrieval.fusion import rrf
from atlas.retrieval.lexical import Lexical, tokens

now = time.perf_counter


@dataclass
class Faults:
    """Benchmark-only fault injection (never enabled by the server)."""
    slow_rerank_ms: float = 0.0
    dense_unavailable: bool = False


@dataclass
class Outcome:
    plan: str
    rows: list
    traces: list
    stage_ms: dict = field(default_factory=dict)
    fallback: str | None = None
    completed_plan: bool = True


class Engine:
    def __init__(self, cfg, branch_workers: int = 4, load_reranker: bool = True):
        import torch
        torch.set_num_threads(1)  # one intra-op thread per worker: no nested-pool oversubscription
        from atlas.data.embed import encoder, load_models, product_text
        d = cfg["dir"]
        self.cfg = cfg
        self.catalog = pd.read_parquet(d / "catalog.parquet")
        self.keys = self.catalog.key.tolist()
        self.lexical = Lexical(d / "tantivy")
        self.dense = Dense(d / "hnsw.idx", len(self.keys))
        model, self.embed_rev = encoder(cfg, "cpu")
        self.dense.attach_encoder(model, cfg["embed"]["query_instruction"])
        self.plans = cfg["plans_cfg"]["plans"]
        self.fusion = cfg["plans_cfg"]["fusion"]
        self.rerank_rev = load_models(cfg)[cfg["rerank"]["model"]]
        self.reranker = None
        if load_reranker:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(cfg["rerank"]["model"], revision=self.rerank_rev, device="cpu",
                                         max_length=cfg["rerank"]["max_length"])
        self.rerank_text = [f"{r.title} | {r.brand}" if r.brand else r.title for r in self.catalog.itertuples()]
        self.product_text = product_text
        # Decision-time vocabulary statistics (from the catalog, not from any query or judgment).
        self.df = Counter(t for title in self.catalog.title for t in set(tokens(title)))
        self.brands = {t for b in self.catalog.brand for t in tokens(b)}
        self.branch_pool = ThreadPoolExecutor(branch_workers, thread_name_prefix="branch")
        self.branch_limit = branch_workers * 2
        self._inflight = 0
        self._lock = threading.Lock()
        self.abandoned = Counter()
        self.versions = {"index": self.dense.index.stats(), "embed_model": cfg["embed"]["model"],
                         "embed_revision": self.embed_rev, "rerank_model": cfg["rerank"]["model"],
                         "rerank_revision": self.rerank_rev}

    # ------------------------------------------------------------------ stages
    def _dense(self, query, k, ef, timings):
        t = now()
        v = self.dense.encode(query)
        timings["embed"] = (now() - t) * 1e3
        t = now()
        hits = self.dense.search(v, k, ef)
        timings["ann"] = (now() - t) * 1e3
        return hits

    def _submit_dense(self, *a):
        with self._lock:
            if self._inflight >= self.branch_limit:
                return None
            self._inflight += 1
        fut = self.branch_pool.submit(self._dense, *a)
        fut.add_done_callback(lambda _: self._release())
        return fut

    def _release(self):
        with self._lock:
            self._inflight -= 1

    def execute(self, plan_name: str, query: str, deadline: float, faults: Faults | None = None,
                rerank_estimate_ms: float = 0.0) -> Outcome:
        """deadline: absolute perf_counter() time by which a response must be returned."""
        faults = faults or Faults()
        p = self.plans[plan_name]
        out = Outcome(plan_name, [], [])
        st = out.stage_ms
        lex_k, dense_k = p.get("lexical_k", 0), p.get("dense_k", 0)
        dense_t: dict = {}
        fut = None
        if dense_k:
            if faults.dense_unavailable:
                out.fallback, out.completed_plan = "dense_unavailable", False
            else:
                fut = self._submit_dense(query, dense_k, p["ef_search"], dense_t)
                if fut is None:
                    out.fallback, out.completed_plan = "branch_pool_saturated", False
        lex_hits = []
        if lex_k or (dense_k and fut is None):  # lexical also serves as the dense fallback
            t = now()
            lex_hits = self.lexical.search(query, lex_k or dense_k)
            st["lexical"] = (now() - t) * 1e3
        dense_hits = []
        if fut is not None:
            remaining = deadline - now()
            try:
                dense_hits = fut.result(timeout=max(0.0, remaining))
                st.update(dense_t)
            except TimeoutError:
                self.abandoned["dense"] += 1
                out.fallback, out.completed_plan = "dense_missed_deadline", False
                if not lex_hits:
                    t = now()
                    lex_hits = self.lexical.search(query, dense_k)
                    st["lexical"] = (now() - t) * 1e3
        branches = {}
        if lex_hits:
            branches["lexical"] = lex_hits
        if dense_hits:
            branches["dense"] = dense_hits
        t = now()
        fused = rrf(branches, {"lexical": self.fusion["lexical_weight"], "dense": self.fusion["dense_weight"]},
                    self.fusion["rrf_k"])
        st["fusion"] = (now() - t) * 1e3
        rows = [r for r, _, _ in fused]
        traces = [tr for _, _, tr in fused]
        n = p.get("rerank_n", 0)
        if n and self.reranker is not None and rows:
            # Skip rerank if its recent cost would overrun the deadline; return fused results instead.
            if now() + rerank_estimate_ms / 1e3 > deadline:
                out.fallback, out.completed_plan = "rerank_skipped_deadline", False
            else:
                t = now()
                head = rows[:n]
                scores = self.reranker.predict([(query, self.rerank_text[r]) for r in head], batch_size=32,
                                               show_progress_bar=False)
                if faults.slow_rerank_ms:
                    time.sleep(faults.slow_rerank_ms / 1e3)
                order = sorted(range(len(head)), key=lambda i: (-float(scores[i]), i))
                for i in range(len(head)):
                    traces[i]["rerank"] = float(scores[i])
                rows = [head[i] for i in order] + rows[n:]
                traces = [traces[i] for i in order] + traces[n:]
                st["rerank"] = (now() - t) * 1e3
        out.rows, out.traces = rows, traces
        return out

    def explain_rows(self, outcome: Outcome, k=10):
        res = []
        for rank, (r, tr) in enumerate(zip(outcome.rows[:k], outcome.traces[:k]), 1):
            res.append({"rank": rank, "key": self.keys[r], "title": self.catalog.title.iat[r][:120],
                        "lexical_rank": tr["ranks"].get("lexical"), "dense_rank": tr["ranks"].get("dense"),
                        "bm25": tr["raw"].get("lexical"), "cosine": tr["raw"].get("dense"),
                        "rrf_contrib": tr["contrib"], "fused": tr["fused"], "rerank": tr.get("rerank")})
        return res

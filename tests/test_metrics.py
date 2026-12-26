import math

from atlas.eval.metrics import all_metrics, dcg, mrr, ndcg
from atlas.retrieval.fusion import rrf
from atlas.retrieval.lexical import identifiers, tokens


def test_ndcg_hand_computed():
    # ranked gains [3, 0, 2]; ideal [3, 2, 1]
    got = ndcg(["a", "x", "b"], {"a": 3, "b": 2, "c": 1}, k=3)
    want = (3 + 0 + 2 / 2) / (3 + 2 / math.log2(3) + 1 / 2)
    assert abs(got - want) < 1e-12
    assert ndcg(["a"], {"a": 0}) is None  # no positive -> undefined
    assert dcg([1, 1]) == 1 + 1 / math.log2(3)


def test_binary_metrics_and_unjudged():
    labels = {"a": "E", "b": "S", "c": "I", "d": "E"}
    m = all_metrics(["z", "a", "c", "b"], labels)  # z unjudged
    assert m["mrr10"] == 0.5
    assert m["p10"] == 0.1
    assert m["r10"] == 0.5
    assert m["judged10"] == 0.75
    assert m["irrelevant10"] == 0.1
    # condensed drops the unjudged z, so a moves to rank 1
    assert m["ndcg10_condensed"] > m["ndcg10"]
    assert mrr(["q"], {"a"}) == 0.0


def test_rrf_ranks_are_one_based_and_deduplicated():
    out = rrf({"lex": [(1, 9.0), (2, 5.0), (1, 4.0)], "dense": [(2, 0.9), (3, 0.8)]}, {"lex": 1, "dense": 1}, rrf_k=60)
    rows = [r for r, _, _ in out]
    assert rows == [2, 1, 3]
    t = dict((r, tr) for r, _, tr in out)
    assert t[1]["ranks"] == {"lex": 1}
    assert abs(t[2]["fused"] - (1 / 62 + 1 / 61)) < 1e-12
    assert abs(t[3]["contrib"]["dense"] - 1 / 62) < 1e-12


def test_identifiers_and_tokens():
    assert {"wd-40", "wd40"} <= identifiers("WD-40 spray")
    assert "rtx3080" in identifiers("nvidia rtx3080 card")
    assert "12345" in identifiers("part 12345")
    assert identifiers("size 10 shoes") == set()
    assert tokens("Café-Racer  café") == ["café", "racer"]

"""ESCI relevance metrics (predeclared in docs/EVALUATION.md).

Primary convention: graded gains E=3, S=2, C=1, I=0, linear DCG, log2(rank+1) discount; unjudged
results get gain 0 (counted, but reported separately via judged coverage). IDCG uses all judged
in-corpus products of the query. Binary metrics use Exact as the only positive.
Sensitivity variants: KDD-Cup gains (E=1, S=0.1, C=0.01) and "condensed" lists (unjudged removed).
"""
import math

KDD_GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg(ranked, judged_gain: dict, k=10):
    ideal = dcg(sorted(judged_gain.values(), reverse=True)[:k])
    if ideal <= 0:
        return None  # undefined: query has no positive in corpus (excluded, counted separately)
    return dcg([judged_gain.get(r, 0) for r in ranked[:k]]) / ideal


def mrr(ranked, positives: set, k=10):
    for i, r in enumerate(ranked[:k]):
        if r in positives:
            return 1.0 / (i + 1)
    return 0.0


def precision(ranked, positives: set, k=10):
    return sum(r in positives for r in ranked[:k]) / k


def recall(ranked, positives: set, k):
    return sum(r in positives for r in ranked[:k]) / len(positives) if positives else None


def judged_coverage(ranked, judged: dict, k=10):
    top = ranked[:k]
    return sum(r in judged for r in top) / len(top) if top else 0.0


def all_metrics(ranked, labels: dict):
    """ranked: product keys best first. labels: key -> 'E'|'S'|'C'|'I' for judged in-corpus products."""
    gain = {k: {"E": 3, "S": 2, "C": 1, "I": 0}[v] for k, v in labels.items()}
    exact = {k for k, v in labels.items() if v == "E"}
    condensed = [r for r in ranked if r in labels]
    return {
        "ndcg10": ndcg(ranked, gain), "mrr10": mrr(ranked, exact), "p10": precision(ranked, exact),
        "r10": recall(ranked, exact, 10), "r50": recall(ranked, exact, 50),
        "judged10": judged_coverage(ranked, labels),
        "irrelevant10": sum(labels.get(r) == "I" for r in ranked[:10]) / 10,
        "ndcg10_kdd": ndcg(ranked, {k: KDD_GAINS[v] for k, v in labels.items()}),
        "ndcg10_condensed": ndcg(condensed, gain),
    }

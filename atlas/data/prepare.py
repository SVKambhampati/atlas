"""ESCI (US, task-1 "small" version) -> catalog, queries, qrels, manifest.

Decisions (also in docs/EVALUATION.md):
* Official test split is never mixed with dev. Dev queries are split train/val grouped by
  normalized query text, so the same query string never lands in both.
* Query samples are drawn uniformly (seeded) from each pool, independent of labels/models.
* Corpus = every product judged for any sampled query (E/S/C/I, so hard negatives are in) +
  uniform random US filler up to catalog_size. Retrieval always runs over the whole corpus.
* Gains predeclared: Exact 3, Substitute 2, Complement 1, Irrelevant 0 (linear DCG).

Usage: python -m atlas.data.prepare --config laptop [--raw data/raw]
"""
import argparse
import hashlib
import html
import json
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from atlas import config

GAINS = {"E": 3, "S": 2, "C": 1, "I": 0}


def normalize_query(q: str) -> str:
    return re.sub(r"\s+", " ", q.lower()).strip()


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(text, limit):
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(text)))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def prepare(cfg, raw_dir):
    t0 = time.time()
    d, rng = cfg["data"], np.random.default_rng(cfg["seed"])
    ex_path, pr_path = raw_dir / "shopping_queries_dataset_examples.parquet", raw_dir / "shopping_queries_dataset_products.parquet"
    for p in (ex_path, pr_path):
        if not p.exists():
            raise SystemExit(f"missing {p}. Download from https://github.com/amazon-science/esci-data "
                             f"(shopping_queries_dataset/*.parquet) or pass --raw <dir with your copies>")
    ex = pd.read_parquet(ex_path, filters=[("product_locale", "==", "us"), ("small_version", "==", 1)])
    ex["nq"] = ex["query"].map(normalize_query)
    ex["gain"] = ex["esci_label"].map(GAINS)

    dev_q = np.array(sorted(ex.loc[ex.split == "train", "nq"].unique()))
    test_q = np.array(sorted(ex.loc[ex.split == "test", "nq"].unique()))
    overlap = sorted(set(dev_q) & set(test_q))
    # Grouped dev split by normalized text; queries also present in official test are kept out of
    # train/val so no tuning ever sees a test query string.
    dev_q = np.array([q for q in dev_q if q not in set(overlap)])
    perm = rng.permutation(len(dev_q))
    n_val_pool = int(len(dev_q) * d["val_fraction"])
    val_pool, train_pool = dev_q[perm[:n_val_pool]], dev_q[perm[n_val_pool:]]

    def pick(pool, n):
        return set(pool[rng.permutation(len(pool))[:n]])

    chosen = {"test": pick(test_q, d["n_test_queries"]), "val": pick(val_pool, d["n_val_queries"]),
              "train": pick(train_pool, d["n_train_queries"])}
    split_of = {q: s for s, qs in chosen.items() for q in qs}
    sel = ex[ex.nq.isin(split_of)].copy()
    sel["split"] = sel.nq.map(split_of)
    sel["key"] = "us:" + sel.product_id
    # One id per normalized query (several raw query_ids may share text).
    qtab = sel.groupby("nq").agg(query=("query", "first"), split=("split", "first")).reset_index()
    qtab["qid"] = ["q" + hashlib.sha1(q.encode()).hexdigest()[:10] for q in qtab.nq]
    sel = sel.merge(qtab[["nq", "qid"]], on="nq")
    qrels = sel.groupby(["qid", "key"]).agg(label=("esci_label", "first"), gain=("gain", "max")).reset_index()

    judged = sorted(qrels.key.unique())
    if len(judged) > d["catalog_size"]:
        raise SystemExit(f"{len(judged)} judged products exceed catalog_size={d['catalog_size']}; lower query counts")
    all_ids = pq.read_table(pr_path, columns=["product_id"], filters=[("product_locale", "=", "us")]).column(0).to_numpy(zero_copy_only=False)
    filler_pool = np.array(sorted({"us:" + p for p in all_ids} - set(judged)), dtype=object)
    filler = filler_pool[rng.permutation(len(filler_pool))[: d["catalog_size"] - len(judged)]]
    keys = set(judged) | set(filler)
    want = pa.array([k[3:] for k in keys])
    parts = []
    print(f"[{time.time()-t0:.0f}s] reading products", flush=True)
    for b in pq.ParquetFile(pr_path).iter_batches(batch_size=65536):  # streamed: bounded memory
        b = b.filter(pc.and_(pc.equal(b["product_locale"], "us"), pc.is_in(b["product_id"], value_set=want)))
        if b.num_rows:
            parts.append(b)
    tab = pa.Table.from_batches(parts)
    prod = tab.to_pandas().drop_duplicates("product_id")
    prod["key"] = "us:" + prod.product_id
    cat = pd.DataFrame({
        "key": prod.key,
        "title": prod.product_title.map(lambda x: clean(x, 300)),
        "brand": prod.product_brand.map(lambda x: clean(x, 80)),
        "color": prod.product_color.map(lambda x: clean(x, 60)),
        "bullets": prod.product_bullet_point.map(lambda x: clean(x, 1000)),
        "description": prod.product_description.map(lambda x: clean(x, 1000)),
    }).sort_values("key").reset_index(drop=True)
    missing = keys - set(cat.key)
    qrels["in_corpus"] = qrels.key.isin(set(cat.key))

    out = cfg["dir"]
    cat.to_parquet(out / "catalog.parquet", index=False)
    qtab[["qid", "query", "nq", "split"]].to_parquet(out / "queries.parquet", index=False)
    qrels.to_parquet(out / "qrels.parquet", index=False)

    per_q = qrels[qrels.in_corpus].groupby("qid").agg(n_exact=("label", lambda s: (s == "E").sum()), max_gain=("gain", "max"))
    qtab = qtab.merge(per_q, left_on="qid", right_index=True, how="left").fillna({"n_exact": 0, "max_gain": 0})
    manifest = {
        "dataset": "Amazon Shopping Queries Dataset (ESCI), github.com/amazon-science/esci-data, Apache-2.0",
        "subset": "product_locale=us, small_version=1 (task 1)",
        "raw_sha256": {p.name: sha256(p) for p in (ex_path, pr_path)},
        "seed": cfg["seed"], "config": cfg["name"], "gains": GAINS,
        "catalog_size": len(cat), "judged_products": len(judged), "filler_products": len(filler),
        "judged_fraction_of_corpus": round(len(judged) / len(cat), 4),
        "missing_from_products_file": len(missing),
        "queries": {s: int((qtab.split == s).sum()) for s in ("train", "val", "test")},
        "queries_without_exact": {s: int(((qtab.split == s) & (qtab.n_exact == 0)).sum()) for s in ("train", "val", "test")},
        "queries_without_any_positive": {s: int(((qtab.split == s) & (qtab.max_gain == 0)).sum()) for s in ("train", "val", "test")},
        "dev_test_duplicate_normalized_queries": len(overlap),
        "dev_test_duplicates_excluded_from_train_val": True,
        "test_qids_sha1": hashlib.sha1(",".join(sorted(qtab.qid[qtab.split == "test"])).encode()).hexdigest(),
        "outputs_sha256": {n: sha256(out / n) for n in ("catalog.parquet", "queries.parquet", "qrels.parquet")},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    ap.add_argument("--raw", default=str(config.ROOT / "data" / "raw"))
    a = ap.parse_args()
    from pathlib import Path
    prepare(config.load(a.config), Path(a.raw))

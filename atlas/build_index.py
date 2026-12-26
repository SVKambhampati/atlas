"""Build the serving indexes for a config: Tantivy BM25 + custom HNSW snapshot (resumable: skips
what already exists unless --force).   python -m atlas.build_index --config full"""
import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd

from atlas import config
from atlas.retrieval.dense import Dense
from atlas.retrieval.lexical import Lexical


def main(cfg, force):
    d = cfg["dir"]
    cat = pd.read_parquet(d / "catalog.parquet")
    info = {}
    if force or not (d / "tantivy").exists():
        shutil.rmtree(d / "tantivy", ignore_errors=True)
        t = time.time()
        Lexical.build(cat, d / "tantivy")
        info["tantivy_s"] = round(time.time() - t, 1)
    if force or not (d / "hnsw.idx").exists():
        X = np.load(d / "products.npy")
        t = time.time()
        idx = Dense.build(X, cat.key.tolist(), d / "hnsw.idx", cfg["hnsw"])
        info["hnsw_build_s"] = round(time.time() - t, 1)
        info["hnsw"] = idx.stats()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(config.load(a.config), a.force)

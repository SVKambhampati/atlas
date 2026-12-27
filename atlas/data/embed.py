"""Embed catalog + sampled queries with a pinned bge-small revision. Resumable: product embeddings
are checkpointed per 4096-row chunk. Every engine (custom, FAISS) reads the same products.npy.

Usage: python -m atlas.data.embed --config laptop
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from atlas import config

CHUNK = 4096


def product_text(r) -> str:
    # Template is part of the experiment definition; recorded in embed_manifest.json.
    parts = [r.title]
    if r.brand:
        parts.append(f"Brand: {r.brand}")
    if r.color:
        parts.append(f"Color: {r.color}")
    if r.bullets:
        parts.append(r.bullets[:500])
    return " | ".join(parts)


TEMPLATE = "{title} | Brand: {brand} | Color: {color} | {bullets[:500]}  (empty parts omitted)"


def resolve_revision(model_name: str, cache: dict) -> str:
    if model_name not in cache:
        from huggingface_hub import model_info
        cache[model_name] = model_info(model_name).sha
    return cache[model_name]


def load_models(cfg):
    """Pinned revisions, resolved once and stored in artifacts/model_revisions.json."""
    path = config.ROOT / "artifacts" / "model_revisions.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    revs = {m: resolve_revision(m, cache) for m in (cfg["embed"]["model"], cfg["rerank"]["model"])}
    path.write_text(json.dumps(cache, indent=2))
    return revs


def encoder(cfg, device="cpu"):
    from sentence_transformers import SentenceTransformer
    rev = load_models(cfg)[cfg["embed"]["model"]]
    m = SentenceTransformer(cfg["embed"]["model"], revision=rev, device=device)
    m.max_seq_length = cfg["embed"]["max_seq_length"]
    return m, rev


def main(cfg, device):
    from huggingface_hub import snapshot_download
    snapshot_download(cfg["rerank"]["model"], revision=load_models(cfg)[cfg["rerank"]["model"]])  # cache reranker too
    out = cfg["dir"]
    cat = pd.read_parquet(out / "catalog.parquet")
    queries = pd.read_parquet(out / "queries.parquet")
    model, rev = encoder(cfg, device)
    bs = cfg["embed"]["batch_size"]
    chunks = out / "emb_chunks"
    chunks.mkdir(exist_ok=True)
    texts = [product_text(r) for r in cat.itertuples()]
    t0 = time.time()
    for i in range(0, len(texts), CHUNK):
        f = chunks / f"{i // CHUNK:05d}.npy"
        if f.exists():
            continue
        e = model.encode(texts[i:i + CHUNK], batch_size=bs, normalize_embeddings=True, convert_to_numpy=True)
        np.save(f, e.astype(np.float32))
        print(f"  {min(i + CHUNK, len(texts))}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    emb = np.concatenate([np.load(chunks / f"{i // CHUNK:05d}.npy") for i in range(0, len(texts), CHUNK)])
    assert emb.shape[0] == len(cat) and np.isfinite(emb).all()
    np.save(out / "products.npy", emb)
    qi = cfg["embed"]["query_instruction"]
    qe = model.encode([qi + q for q in queries["query"]], batch_size=bs, normalize_embeddings=True, convert_to_numpy=True)
    np.save(out / "queries.npy", qe.astype(np.float32))
    manifest = {"model": cfg["embed"]["model"], "revision": rev, "template": TEMPLATE, "query_instruction": qi,
                "max_seq_length": cfg["embed"]["max_seq_length"], "batch_size": bs, "device": device,
                "normalized": True, "dim": int(emb.shape[1]), "products": int(emb.shape[0]),
                "queries": int(qe.shape[0]), "seconds": round(time.time() - t0, 1)}
    (out / "embed_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    main(config.load(a.config), a.device)

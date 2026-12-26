"""Custom engine vs FAISS on identical vectors: recall@10 / latency / QPS / build / memory / bytes.

Each (engine, M, efC) runs in its own subprocess so peak RSS is attributable. Vectors, insertion
order, queries (held-out query embeddings, never indexed product vectors), metric (inner product on
normalized vectors), k and thread budget are identical. Both engines are called from Python, so
per-query latency includes equal binding overhead; atlas_bench gives binding-free numbers.

  python experiments/bench_native.py --config full            # full sweep
  python experiments/bench_native.py --config laptop --pilot  # small pilot
FAISS is imported only here (comparison adapter), never by the atlas package.
"""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
K = 10


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def recall_ties(approx_scores, exact_scores, eps=1e-5):
    kth = exact_scores[:, K - 1:K]
    return np.minimum((approx_scores >= kth - eps).sum(1), K) / K


def child(a):
    from atlas.config import load
    cfg = load(a.config)
    X = np.load(cfg["dir"] / "products.npy")
    Q = np.load(cfg["dir"] / "queries.npy")
    import pandas as pd
    split = pd.read_parquet(cfg["dir"] / "queries.parquet")["split"].to_numpy()
    sets = {"val": Q[split == "val"], "test": Q[split == "test"]}
    ids = [str(i) for i in range(len(X))]
    gt = {s: np.load(cfg["dir"] / f"gt_{s}.npy") for s in sets}
    base_rss = rss()
    t0 = time.perf_counter()
    if a.engine.startswith("faiss"):
        import faiss
        faiss.omp_set_num_threads(a.build_threads)
        if a.kind == "flat":
            idx = faiss.IndexFlatIP(X.shape[1])
        else:
            idx = faiss.IndexHNSWFlat(X.shape[1], a.M, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = a.efc
        idx.add(X)
    else:
        import atlas
        idx = atlas.Index.build(a.kind, X, ids, metric="ip", M=a.M, ef_construction=a.efc)
    build_s = time.perf_counter() - t0
    build_rss = rss()
    path = cfg["dir"] / f"bench_{a.engine}_{a.kind}_{a.M}_{a.efc}.idx"
    if a.engine.startswith("faiss"):
        import faiss
        faiss.write_index(idx, str(path))
    else:
        idx.save(str(path))
    nbytes = path.stat().st_size
    path.unlink()

    def search_one(q, ef):
        if a.engine.startswith("faiss"):
            if a.kind == "hnsw":
                idx.hnsw.efSearch = max(ef, K)
            return idx.search(q[None, :], K)[1][0]
        return idx.search(q, k=K, ef_search=ef)[1]

    def search_batch(Qs, ef, threads):
        if a.engine.startswith("faiss"):
            import faiss
            faiss.omp_set_num_threads(threads)
            if a.kind == "hnsw":
                idx.hnsw.efSearch = max(ef, K)
            return idx.search(Qs, K)[0]
        return idx.search_batch(Qs, k=K, ef_search=ef, threads=threads)[1]

    efs = a.ef if a.kind == "hnsw" else [0]
    out = []
    for ef in efs:
        row = {"engine": a.engine, "kind": a.kind, "M": a.M, "efc": a.efc, "ef": ef, "build_s": build_s,
               "build_threads": a.build_threads, "index_rss_bytes": build_rss - base_rss,
               "bytes_per_vector": nbytes / len(X), "n": len(X), "dim": X.shape[1]}
        if a.engine.startswith("faiss"):
            import faiss
            faiss.omp_set_num_threads(1)
        for s, Qs in sets.items():
            scores = search_batch(Qs, ef, 1)
            row[f"recall_{s}"] = float(recall_ties(scores, gt[s]).mean())
        if a.engine.startswith("faiss"):
            import faiss
            faiss.omp_set_num_threads(1)
        Qt = sets["test"]
        for q in Qt[:50]:
            search_one(q, ef)  # warm-up
        lat = []
        for q in Qt:
            t = time.perf_counter_ns()
            search_one(q, ef)
            lat.append((time.perf_counter_ns() - t) / 1e3)
        row.update(p50_us=float(np.percentile(lat, 50)), p95_us=float(np.percentile(lat, 95)),
                   p99_us=float(np.percentile(lat, 99)), mean_us=float(np.mean(lat)), n_latency=len(lat))
        for th in a.threads:
            done, t = 0, time.perf_counter()
            while time.perf_counter() - t < 0.5:
                search_batch(Qt, ef, th)
                done += len(Qt)
            row[f"qps_t{th}"] = done / (time.perf_counter() - t)
        out.append(row)
    print(json.dumps(out))


def ground_truth(cfg):
    import pandas as pd
    X = np.load(cfg["dir"] / "products.npy")
    Q = np.load(cfg["dir"] / "queries.npy")
    split = pd.read_parquet(cfg["dir"] / "queries.parquet")["split"].to_numpy()
    for s in ("val", "test"):
        S = Q[split == s] @ X.T
        top = np.argsort(-S, axis=1, kind="stable")[:, :K]  # stable: ties by lower id
        np.save(cfg["dir"] / f"gt_{s}.npy", np.take_along_axis(S, top, 1).astype(np.float32))
        np.save(cfg["dir"] / f"gt_{s}_ids.npy", top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="laptop")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--engine", default="atlas")
    ap.add_argument("--kind", default="hnsw")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--ef", type=int, nargs="*", default=[16, 32, 64, 128, 256])
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 8])
    ap.add_argument("--build-threads", type=int, default=1)
    a = ap.parse_args()
    if a.child:
        return child(a)
    from atlas.config import load
    from atlas import manifest
    cfg = load(a.config)
    ground_truth(cfg)
    out_dir = ROOT / "results" / "native" / a.config
    run_id = time.strftime("%Y%m%d-%H%M%S")
    grid = [(8, 100), (16, 200)] if a.pilot else [(m, c) for m in (8, 16, 32) for c in (100, 200)]
    jobs = [("atlas", "flat", 16, 0, 1), ("faiss", "flat", 16, 0, 1)]
    jobs += [(e, "hnsw", m, c, 1) for m, c in grid for e in ("atlas", "faiss")]
    jobs += [("faiss_default", "hnsw", 32, 40, 1)]  # FAISS defaults: M=32, efConstruction=40, efSearch=16
    jobs += [("faiss_mt_build", "hnsw", 16, 200, 8)]  # multithreaded FAISS build, for reference
    rows = []
    for e, kind, m, c, bt in jobs:
        cmd = [sys.executable, __file__, "--child", "--config", a.config, "--engine", e, "--kind", kind, "--M", str(m),
               "--efc", str(c), "--build-threads", str(bt), "--threads", *map(str, a.threads), "--ef", *map(str, a.ef)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stderr, file=sys.stderr)
            raise SystemExit(f"child failed: {cmd}")
        got = json.loads(r.stdout.strip().splitlines()[-1])
        rows += got
        print(f"{e:15s} {kind} M={m:2d} efc={c:3d} build={got[0]['build_s']:.1f}s "
              + " ".join(f"ef{x['ef']}:{x['recall_test']:.3f}/{x['p50_us']:.0f}us" for x in got), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_id}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    manifest.write(out_dir / f"{run_id}.manifest.json", config=a.config, k=K, grid=grid, ef=a.ef, threads=a.threads,
                   dataset_manifest=json.loads((cfg["dir"] / "manifest.json").read_text()),
                   embed_manifest=json.loads((cfg["dir"] / "embed_manifest.json").read_text()),
                   cache="none", query_set="val for selection, test for reported numbers")
    print(out_dir / f"{run_id}.jsonl")


if __name__ == "__main__":
    main()

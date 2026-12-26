# Native engine — design, invariants, walkthrough

Code: [atlas.h](../cpp/include/atlas/atlas.h) (public API), [index.cpp](../cpp/src/index.cpp) (build + search),
[snapshot.cpp](../cpp/src/snapshot.cpp), [kernels.cpp](../cpp/src/kernels.cpp), [pool.cpp](../cpp/src/pool.cpp).
No ANN library is linked into `atlas_core`, `atlas_bench`, or `_atlas`; FAISS is imported only by
[experiments/bench_native.py](../experiments/bench_native.py).

## Conventions (shared with the NumPy and FAISS paths)

* Score = inner product. Higher is better. `Metric::Cosine` normalizes stored rows once at build and the
  query inside `Index::search` (a per-request scratch copy, so callers never pre-normalize and the caller's
  buffer is never written). Benchmarks pass already-normalized vectors with `metric="ip"` to both engines.
* Internally `dist = -dot`, so `score == -dist` exactly. Every ordering is `(dist asc, id asc)`: ties go to the
  lower internal id in exact search, HNSW results and the NumPy reference (stable argsort).
* Internal ids are insertion order (0..n-1) and stable across save/load; external ids (`"us:B07..."`) are persisted.
* `k > n` returns `n` results; an empty index returns none; `k == 0`, a wrong dimension, a non-finite or
  zero-norm (cosine) query, `ef_search > 2^20` are errors. Effective `ef = max(ef_search or default, k)`.
  Per-request `k`/`ef_search` never mutate the index.

## HNSW

**Levels.** `level = floor(-ln(U) / ln(M))`, `U` from raw `mt19937_64` bits (the engine's output is standardized
across standard libraries; `uniform_real_distribution` is not). All levels are drawn before insertion, so the
memory layout is allocated once.

**Layout (built = frozen).** Layer 0 is one flat `uint32` array of `n·(M0+1)` slots `[count, nbr…]`. Upper
layers for a node of level `L` are `L` blocks of `(M+1)` slots in a second pool, addressed by a per-node offset.
Fixed slots mean zero per-node allocations, neighbor lists sit next to each other, and the graph that was built
is exactly what is served and snapshotted. Base-layer degree bound `M0` (default `2M`), upper `M`.

**Insert (single writer, input order).** Greedy descent from the entry point through layers above the new
node's level (move to any strictly closer neighbor until none is closer). Then for each layer from
`min(L, maxLevel)` down to 0: best-first search with `efConstruction`, choose up to `M` neighbors with the
diversity heuristic, link both ways, and prune any neighbor list that exceeds its bound with the same heuristic.
The candidates of layer `l` seed layer `l-1`. A node above the current max level becomes the entry point.

**Diversity heuristic.** Walk candidates closest-first; keep `c` unless some already-kept `r` has
`dist(c, r) <= dist(c, base)`. With `<=`, an exact duplicate of a kept node is dominated, so a list holds at most
one copy of any vector. Build-time ties prefer the *newer* node, so duplicates chain (each links to the most
recent copy) instead of all pointing at the lowest id. Finding: with `<` and lowest-id ties, 61 identical
vectors among 560 left 8% of layer 0 unreachable (test `Hnsw.DuplicateVectorsWithDistinctIds`); the fix
changes nothing for continuous data.

**Search (best-first, one layer).** Two heaps over reusable scratch: the *frontier* (discovered but not yet
expanded, closest on top) and *retained* (best `ef` seen, worst on top). Pop the closest frontier node; **stop**
when it is farther than the worst retained node and retained is full — every unexpanded node is reachable only
through the frontier, so none can improve the result. Otherwise expand its neighbors, skipping visited ones; a
neighbor enters both heaps only if it beats the worst retained (or retained is not full).

**Visited set.** `uint16` generation tags per node: reset is `++gen`; on wrap to 0 the array is cleared and
`gen = 1` (test `VisitedSet.RolloverClearsTags`).

**Scratch.** Visited set, both heaps and the query copy live in a per-index pool of `Scratch` objects leased per
query (mutex-protected free list). Nothing is allocated in the search loop once warm. `set_scratch_reuse(false)`
allocates a fresh `Scratch` (O(n) visited array) per query — the ablation.

**Invariants (checked by tests and on every snapshot load).** Degree `<=` bound per layer; links in range; no
self links; no duplicate links in a list; a link at layer `l` points to a node with level `>= l`; entry point has
the max level; layer 0 reachable from the entry point (tested >= 99%; 100% on all fixtures).

**Complexity.** Build `O(n · efC · M · log n)` distance evaluations in expectation; query
`O(ef · M0 · log n)` distance evaluations; memory `n·d·4` bytes of vectors + `n·(M0+1)·4` + `~n/M·(M+1)·4`
bytes of links. 100K × 384, M=16: 147 MiB vectors + 13.6 MiB links.

## Snapshot

Little-endian, versioned: magic, version, kind, metric, n, dim, HNSW params, vectors, id offsets + blob, levels,
layer 0, upper offsets, upper pool, FNV-1a-64 over all preceding bytes. Load verifies the checksum first
(truncation/corruption), then every length (overflow-checked, against bytes remaining *before* allocating),
offset, id uniqueness, level, degree and link. Saves go to `path.tmp`, `fsync`, then `rename` (atomic replace).
Tests: round trip (identical results and adjacency), truncation at 4 cut points, a flipped byte, a resealed
wrong version, and a resealed out-of-range link.

## Concurrency

The index is immutable after build, so searches are lock-free except the scratch lease. `search_batch` runs on
one process-wide pool of `hardware_concurrency()-1` workers (+ the caller); concurrent callers share it, and a
call from inside a worker runs serially (no nested oversubscription). The Python module releases the GIL around
build/search/save/load; arrays must be float32 C-contiguous (validated, never silently copied) and the caller's
array object keeps the buffer alive. Tests: 8 threads × 256 queries match serial results bit-for-bit;
concurrent `search_batch` callers; a TSan run of the whole suite.

## Walkthrough: one query

1. `Index::search` validates `k`, `ef`, dimension; increments the process query counter (used by the test that
   proves the served dense path hits this engine).
2. Leases a `Scratch`, copies + normalizes the query.
3. `greedy()` from the entry point down to layer 1.
4. `search_layer()` on layer 0 with `ef`; prefetches the next neighbor's vector while scoring the current one.
5. Sorts retained by `(dist, id)`, returns the first `k` as `(id, -dist)` and optional counters.

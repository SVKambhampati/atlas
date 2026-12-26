# Profiling and ablations (native engine)

Machine: Apple M2 Pro (6P+4E), 16 GiB, Apple clang 21, `-O3`, NEON. Data: 100K ESCI products, bge-small (d=384),
held-out test query embeddings (1,000). Graph M=16, efC=100. All numbers are single-process native C++ (`atlas_bench`),
no Python.

## Hotspots (before batched expansion)

Reproduce (writes [results/profile/sample_m16_ef128.txt](../results/profile/sample_m16_ef128.txt)):

```bash
build/atlas_bench --base artifacts/full/products.f32 --queries artifacts/full/queries_test.f32 --dim 384 --M 16 --efc 100 --ef 128,128,128,128,128,128,128,128 --threads 1 &
sleep 50; sample $(pgrep -n atlas_bench) 8 -file results/profile/sample_m16_ef128.txt
```

| Function (top of stack, idle pool threads excluded) | Samples | Share |
|---|---|---|
| `atlas::dot` | 4145 | 69% |
| `search_layer` (self: heaps, visited, link reads) | 1789 | 30% |
| `closer`, `greedy`, sort, normalize | 62 | 1% |

`dot` dominates, but the kernel alone runs at 21 ns per 384-d vector in cache, so most of that time is waiting for
1.5 KB vector rows to arrive from memory: the original loop prefetched only the first 64-byte line of the *next* neighbor, one vector at a time.

**Change (profile-driven):** gather a node's unvisited neighbors first, prefetch whole vectors one batch ahead,
and score four at a time with `dot4` (four independent load streams, same per-vector arithmetic as `dot`, so
results are bit-identical — `Kernels.Dot4IsBitIdenticalToDot`, `Hnsw.BatchedExpansionGivesIdenticalResults`).

## Was the compiler already vectorizing?

Partly. `-Rpass=loop-vectorize` reports the scalar loop vectorized (width 4, interleave 4), but the disassembly of
`dot_scalar` shows the multiplies in vector registers and the **adds as a strict-order scalar `fadd` chain**: without
`-ffast-math` clang may not reassociate a float reduction. The NEON kernel's four independent accumulators break that
dependency chain.

```bash
clang++ -std=c++20 -O3 -Icpp/include -c cpp/src/kernels.cpp -o /dev/null -Rpass=loop-vectorize
clang++ -std=c++20 -O3 -Icpp/include -S cpp/src/kernels.cpp -o - | awk '/dot_scalar/,/cfi_endproc/' | grep fadd
```

## Kernel timing (Google Benchmark, `make bench-micro`, [results/microbench.json](../results/microbench.json))

| d | scalar | NEON | speed-up |
|---|---|---|---|
| 37 | 8.6 ns | 3.3 ns | 2.6× |
| 128 | 53.9 ns | 7.9 ns | 6.8× |
| 384 | 224 ns | 21.4 ns | 10.5× |
| 768 | 565 ns | 43.9 ns | 12.9× |

HNSW search, 20K synthetic clustered d=384, ef=64 (all in cache — understates memory effects):

| simd | batched | scratch reuse | µs/query |
|---|---|---|---|
| off | off | on | 201 |
| on | off | on | 81.5 |
| on | on | off | 56.3 |
| on | on | on | 54.8 |

## End-to-end ablations (100K real, one switch off at a time)

`experiments/ablate_native.sh` → [results/ablation/](../results/ablation/). Recall is identical in every row (the
switches do not change results).

| Config | Build | ef=64 p50 | ef=64 p99 | ef=64 QPS 1 thr | ef=64 QPS 8 thr | ef=128 p50 |
|---|---|---|---|---|---|---|
| **all on** | 14.9 s | **114 µs** | 240 µs | 9,284 | 52,881 | 197 µs |
| batched expansion off | 21.6 s | 188 µs (1.65×) | 316 µs | 5,177 | 27,238 | 330 µs |
| SIMD off | 51.5 s | 292 µs (2.6×) | 494 µs | 3,449 | 21,618 | 507 µs |
| scratch reuse off | 14.6 s | 126 µs (1.1×) | 211 µs | 8,125 | 51,012 | 220 µs |

Reading: the 10.5× kernel win becomes 2.6× end to end because search is memory-bound; batching (memory-level
parallelism) is worth 1.65× on top; scratch reuse matters little (a 200 KB visited array per query costs ~10%).

**Caveat:** an earlier ablation run was discarded because the laptop slept mid-run (build times of thousands of
seconds). These numbers come from the rerun with sleep disabled; each row is one run, not three.

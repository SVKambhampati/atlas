// Google Benchmark kernels: dot product (scalar vs SIMD) and HNSW search with/without scratch reuse.
#include <benchmark/benchmark.h>

#include "atlas/atlas.h"
#include "synthetic.h"

using namespace atlas;

static void BM_Dot(benchmark::State& st) {
  const size_t d = st.range(0);
  const bool simd = st.range(1);
  auto a = synth::random(1, d, 1), b = synth::random(1, d, 2);
  set_simd_enabled(simd);
  for (auto _ : st) benchmark::DoNotOptimize(dot(a.data(), b.data(), d));
  set_simd_enabled(true);
  st.SetLabel(simd ? simd_backend() : "scalar");
  st.SetBytesProcessed(int64_t(st.iterations()) * d * 8);
}
BENCHMARK(BM_Dot)->ArgsProduct({{37, 128, 384, 768}, {0, 1}});

static void BM_HnswSearch(benchmark::State& st) {
  static auto v = synth::clustered(20000, 384, 141, 0.35f, 5);
  static auto q = synth::clustered(256, 384, 141, 0.35f, 6);
  static auto h = Index::build(Kind::Hnsw, Metric::Cosine, v.data(), 20000, 384, synth::ids(20000), {.M = 16, .ef_construction = 100});
  set_simd_enabled(st.range(0));
  set_scratch_reuse(st.range(1));
  set_batched_expansion(st.range(2));
  size_t i = 0;
  for (auto _ : st) benchmark::DoNotOptimize(h->search(&q[(i++ % 256) * 384], 384, {.k = 10, .ef_search = 64}));
  set_simd_enabled(true);
  set_scratch_reuse(true);
  set_batched_expansion(true);
}
BENCHMARK(BM_HnswSearch)->ArgsProduct({{0, 1}, {0, 1}, {0, 1}})->ArgNames({"simd", "reuse", "batched"})->Unit(benchmark::kMicrosecond);

BENCHMARK_MAIN();

#include <gtest/gtest.h>

#include <deque>
#include <set>

#include "synthetic.h"

using namespace atlas;

namespace {
std::unique_ptr<Index> hnsw(const std::vector<float>& v, size_t dim, HnswParams p = {}) {
  return Index::build(Kind::Hnsw, Metric::Cosine, v.data(), v.size() / dim, dim, synth::ids(v.size() / dim), p);
}

double mean_recall(const Index& h, const Index& f, const std::vector<float>& q, size_t dim, uint32_t ef,
                   uint32_t k = 10) {
  size_t nq = q.size() / dim;
  double s = 0;
  for (size_t i = 0; i < nq; ++i)
    s += synth::recall(h.search(&q[i * dim], dim, {.k = k, .ef_search = ef}), f.search(&q[i * dim], dim, {.k = k}));
  return s / nq;
}

void check_invariants(const Index& h) {
  const auto p = h.hnsw_params();
  size_t n = h.size();
  ASSERT_GE(h.max_level(), 0);
  EXPECT_EQ(h.level(h.entry_point()), h.max_level());
  for (uint32_t i = 0; i < n; ++i) {
    for (int l = 0; l <= h.level(i); ++l) {
      auto nb = h.neighbors(i, l);
      EXPECT_LE(nb.size(), l == 0 ? p.M0 : p.M);
      std::set<uint32_t> uniq(nb.begin(), nb.end());
      EXPECT_EQ(uniq.size(), nb.size()) << "duplicate link at node " << i;
      for (uint32_t j : nb) {
        ASSERT_LT(j, n);
        EXPECT_NE(j, i) << "self link";
        EXPECT_GE(h.level(j), l) << "link to node absent from layer";
      }
    }
  }
  // Layer 0 reachability from the entry point.
  std::vector<char> seen(n, 0);
  std::deque<uint32_t> bfs{h.entry_point()};
  seen[h.entry_point()] = 1;
  size_t reached = 1;
  while (!bfs.empty()) {
    uint32_t u = bfs.front();
    bfs.pop_front();
    for (uint32_t v : h.neighbors(u, 0))
      if (!seen[v]) seen[v] = 1, ++reached, bfs.push_back(v);
  }
  EXPECT_GE(double(reached) / n, 0.99);
}
}  // namespace

TEST(Hnsw, TinyGraphsAreHandCheckable) {
  std::vector<float> one = {1, 0};
  auto h1 = hnsw(one, 2);
  auto r = h1->search(one.data(), 2, {.k = 3});
  EXPECT_EQ(r.ids, std::vector<uint32_t>{0});

  // Three points: every node must link to both others (degree bound 32 > 2).
  std::vector<float> three = {1, 0, 0, 1, -1, 0};
  auto h3 = hnsw(three, 2, {.M = 4});
  for (uint32_t i = 0; i < 3; ++i) EXPECT_GE(h3->neighbors(i, 0).size(), 1u);
  float q[2] = {0.9f, 0.1f};
  r = h3->search(q, 2, {.k = 3});
  EXPECT_EQ(r.ids, (std::vector<uint32_t>{0, 1, 2}));
  check_invariants(*h3);
}

TEST(Hnsw, RandomVectorsInvariantsAndRecall) {
  const size_t dim = 32;
  auto v = synth::random(3000, dim, 11), q = synth::random(100, dim, 12);
  auto h = hnsw(v, dim, {.M = 16, .ef_construction = 200});
  auto f = Index::build(Kind::Flat, Metric::Cosine, v.data(), 3000, dim, synth::ids(3000));
  check_invariants(*h);
  double r16 = mean_recall(*h, *f, q, dim, 16), r128 = mean_recall(*h, *f, q, dim, 128);
  EXPECT_GE(r128, 0.95);
  EXPECT_GE(r128, r16);
}

TEST(Hnsw, ClusteredVectorsRecall) {
  const size_t dim = 48;
  auto v = synth::clustered(4000, dim, 40, 0.3f, 21), q = synth::clustered(100, dim, 40, 0.3f, 22);
  auto h = hnsw(v, dim);
  auto f = Index::build(Kind::Flat, Metric::Cosine, v.data(), 4000, dim, synth::ids(4000));
  check_invariants(*h);
  EXPECT_GE(mean_recall(*h, *f, q, dim, 128), 0.95);
}

TEST(Hnsw, DuplicateVectorsWithDistinctIds) {
  const size_t dim = 16;
  auto v = synth::random(500, dim, 31);
  std::vector<float> dup(v.begin(), v.begin() + dim);
  for (int c = 0; c < 60; ++c) v.insert(v.end(), dup.begin(), dup.end());
  auto h = hnsw(v, dim, {.M = 8});
  check_invariants(*h);
  auto r = h->search(dup.data(), dim, {.k = 10, .ef_search = 64});
  ASSERT_EQ(r.ids.size(), 10u);
  for (float s : r.scores) EXPECT_NEAR(s, 1.f, 1e-5);
}

TEST(Hnsw, HighDimensional) {
  const size_t dim = 1536;
  auto v = synth::random(800, dim, 41), q = synth::random(30, dim, 42);
  auto h = hnsw(v, dim, {.M = 16, .ef_construction = 100});
  auto f = Index::build(Kind::Flat, Metric::Cosine, v.data(), 800, dim, synth::ids(800));
  EXPECT_GE(mean_recall(*h, *f, q, dim, 200), 0.95);
}

TEST(Hnsw, DeterministicForSeed) {
  auto v = synth::random(1500, 24, 51);
  auto a = hnsw(v, 24, {.seed = 7}), b = hnsw(v, 24, {.seed = 7}), c = hnsw(v, 24, {.seed = 8});
  bool differs = false;
  for (uint32_t i = 0; i < 1500; ++i) {
    ASSERT_EQ(a->level(i), b->level(i));
    ASSERT_EQ(a->neighbors(i, 0), b->neighbors(i, 0));
    differs |= a->level(i) != c->level(i);
  }
  EXPECT_TRUE(differs);
}

TEST(Hnsw, PerRequestEfDoesNotMutateIndex) {
  auto v = synth::random(2000, 16, 61), q = synth::random(1, 16, 62);
  auto h = hnsw(v, 16, {.ef_search = 64});
  auto before = h->search(q.data(), 16, {.k = 10});
  h->search(q.data(), 16, {.k = 10, .ef_search = 4});
  h->search(q.data(), 16, {.k = 10, .ef_search = 500});
  EXPECT_EQ(h->search(q.data(), 16, {.k = 10}).ids, before.ids);
  EXPECT_EQ(h->hnsw_params().ef_search, 64u);
  auto st = h->search(q.data(), 16, {.k = 10, .collect_stats = true}).stats;
  EXPECT_GT(st.distance_evals, 0u);
  EXPECT_GT(st.nodes_visited, 0u);
  EXPECT_EQ(before.stats.distance_evals, 0u);  // counters off unless requested
}

TEST(Hnsw, ScratchReuseOffGivesIdenticalResults) {
  auto v = synth::random(1000, 20, 71), q = synth::random(5, 20, 72);
  auto h = hnsw(v, 20);
  std::vector<SearchResult> a;
  for (int i = 0; i < 5; ++i) a.push_back(h->search(&q[i * 20], 20, {.k = 10}));
  set_scratch_reuse(false);
  for (int i = 0; i < 5; ++i) EXPECT_EQ(h->search(&q[i * 20], 20, {.k = 10}).ids, a[i].ids);
  set_scratch_reuse(true);
}

TEST(Hnsw, BatchedExpansionGivesIdenticalResults) {
  auto v = synth::random(3000, 37, 81), q = synth::random(50, 37, 82);
  set_batched_expansion(true);
  auto a = hnsw(v, 37);
  set_batched_expansion(false);
  auto b = hnsw(v, 37);  // build path also identical
  for (uint32_t i = 0; i < 3000; ++i) ASSERT_EQ(a->neighbors(i, 0), b->neighbors(i, 0));
  std::vector<SearchResult> off;
  for (int i = 0; i < 50; ++i) off.push_back(a->search(&q[i * 37], 37, {.k = 10, .ef_search = 64, .collect_stats = true}));
  set_batched_expansion(true);
  for (int i = 0; i < 50; ++i) {
    auto on = a->search(&q[i * 37], 37, {.k = 10, .ef_search = 64, .collect_stats = true});
    EXPECT_EQ(on.ids, off[i].ids);
    EXPECT_EQ(on.scores, off[i].scores);
    EXPECT_EQ(on.stats.distance_evals, off[i].stats.distance_evals);
  }
}

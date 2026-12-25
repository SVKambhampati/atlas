#include <gtest/gtest.h>

#include <thread>

#include "synthetic.h"

using namespace atlas;

TEST(Concurrency, ParallelReadersMatchSerialResults) {
  const size_t n = 3000, dim = 32, nq = 64;
  auto v = synth::random(n, dim, 101), q = synth::random(nq, dim, 102);
  for (Kind kind : {Kind::Flat, Kind::Hnsw}) {
    auto idx = Index::build(kind, Metric::Cosine, v.data(), n, dim, synth::ids(n));
    std::vector<SearchResult> serial;
    for (size_t i = 0; i < nq; ++i) serial.push_back(idx->search(&q[i * dim], dim, {.k = 10}));

    std::vector<std::thread> ts;
    std::atomic<int> mismatches{0};
    for (int t = 0; t < 8; ++t) {
      ts.emplace_back([&, t] {
        for (int rep = 0; rep < 4; ++rep)
          for (size_t i = 0; i < nq; ++i) {
            size_t j = (i + t * 7) % nq;
            auto r = idx->search(&q[j * dim], dim, {.k = 10, .ef_search = uint32_t(rep % 2 ? 64 : 0)});
            if (r.ids != serial[j].ids || r.scores != serial[j].scores) mismatches++;
          }
      });
    }
    for (auto& t : ts) t.join();
    EXPECT_EQ(mismatches.load(), 0);

    auto batch = idx->search_batch(q.data(), nq, dim, {.k = 10}, 0);
    for (size_t i = 0; i < nq; ++i) EXPECT_EQ(batch[i].ids, serial[i].ids);
    // Concurrent batch callers share the one pool without deadlock.
    std::thread t1([&] { idx->search_batch(q.data(), nq, dim, {.k = 10}, 4); });
    std::thread t2([&] { idx->search_batch(q.data(), nq, dim, {.k = 10}, 4); });
    t1.join();
    t2.join();
  }
}

TEST(Concurrency, BatchReportsBadQuery) {
  auto v = synth::random(100, 4, 103);
  auto idx = Index::build(Kind::Flat, Metric::Cosine, v.data(), 100, 4, synth::ids(100));
  std::vector<float> q = {1, 0, 0, 0, 0, 0, 0, 0};  // second query has zero norm
  EXPECT_THROW(idx->search_batch(q.data(), 2, 4, {.k = 3}, 2), Error);
}

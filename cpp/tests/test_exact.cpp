#include <gtest/gtest.h>

#include <cmath>
#include <numeric>

#include "../src/impl.h"
#include "synthetic.h"

using namespace atlas;

namespace {
std::unique_ptr<Index> flat(const std::vector<float>& v, size_t dim, Metric m = Metric::Cosine) {
  return Index::build(Kind::Flat, m, v.data(), v.size() / dim, dim, synth::ids(v.size() / dim));
}
}  // namespace

TEST(Exact, HandCheckedTinyIndex) {
  // 2-D vectors at known angles from the x axis: 0, 45, 90, 180 degrees.
  std::vector<float> v = {2, 0, 1, 1, 0, 3, -1, 0};
  auto idx = flat(v, 2);
  float q[2] = {5, 0};  // query normalized internally
  auto r = idx->search(q, 2, {.k = 4});
  ASSERT_EQ(r.ids, (std::vector<uint32_t>{0, 1, 2, 3}));
  EXPECT_FLOAT_EQ(r.scores[0], 1.f);
  EXPECT_NEAR(r.scores[1], std::sqrt(0.5f), 1e-6);
  EXPECT_NEAR(r.scores[2], 0.f, 1e-6);
  EXPECT_FLOAT_EQ(r.scores[3], -1.f);
  EXPECT_EQ(idx->external_id(2), "p2");
}

TEST(Exact, InnerProductKeepsMagnitude) {
  std::vector<float> v = {1, 0, 3, 0};
  auto idx = flat(v, 2, Metric::InnerProduct);
  float q[2] = {1, 0};
  auto r = idx->search(q, 2, {.k = 2});
  EXPECT_EQ(r.ids[0], 1u);
  EXPECT_FLOAT_EQ(r.scores[0], 3.f);
}

TEST(Exact, TiesBreakByLowerId) {
  std::vector<float> v = {1, 0, 0, 1, 1, 0, 1, 0};  // ids 0, 2, 3 identical
  auto r = flat(v, 2)->search(std::vector<float>{1, 0}.data(), 2, {.k = 3});
  EXPECT_EQ(r.ids, (std::vector<uint32_t>{0, 2, 3}));
}

TEST(Exact, KLargerThanCatalogAndEmptyIndex) {
  std::vector<float> v = {1, 0, 0, 1};
  auto r = flat(v, 2)->search(v.data(), 2, {.k = 50});
  EXPECT_EQ(r.ids.size(), 2u);
  auto empty = Index::build(Kind::Flat, Metric::Cosine, nullptr, 0, 8, {});
  EXPECT_TRUE(empty->search(v.data(), 2, {.k = 5}).ids.empty());
  auto empty_h = Index::build(Kind::Hnsw, Metric::Cosine, nullptr, 0, 8, {});
  EXPECT_TRUE(empty_h->search(v.data(), 2, {.k = 5}).ids.empty());
}

TEST(Exact, RejectsInvalidInput) {
  std::vector<float> ok = {1, 0, 0, 1};
  std::vector<float> nan = {1, NAN, 0, 1};
  std::vector<float> inf = {1, INFINITY, 0, 1};
  std::vector<float> zero = {0, 0, 0, 1};
  EXPECT_THROW(flat(nan, 2), Error);
  EXPECT_THROW(flat(inf, 2), Error);
  EXPECT_THROW(flat(zero, 2), Error);
  EXPECT_NO_THROW(flat(zero, 2, Metric::InnerProduct));  // zero norm is legal for raw IP
  EXPECT_THROW(Index::build(Kind::Flat, Metric::Cosine, ok.data(), 2, 2, {"a", "a"}), Error);
  EXPECT_THROW(Index::build(Kind::Flat, Metric::Cosine, ok.data(), 2, 2, {"a"}), Error);
  EXPECT_THROW(Index::build(Kind::Flat, Metric::Cosine, ok.data(), 2, 2, {"a", ""}), Error);
  EXPECT_THROW(Index::build(Kind::Hnsw, Metric::Cosine, ok.data(), 2, 2, {"a", "b"}, {.M = 1}), Error);
  auto idx = flat(ok, 2);
  float q3[3] = {1, 0, 0}, qz[2] = {0, 0}, qn[2] = {NAN, 1};
  EXPECT_THROW(idx->search(q3, 3, {}), Error);
  EXPECT_THROW(idx->search(qz, 2, {}), Error);
  EXPECT_THROW(idx->search(qn, 2, {}), Error);
  EXPECT_THROW(idx->search(ok.data(), 2, {.k = 0}), Error);
}

TEST(Exact, MatchesDoublePrecisionReference) {
  const size_t n = 600, dim = 37;  // 37: not a multiple of any SIMD width
  auto v = synth::random(n, dim, 7);
  auto q = synth::random(20, dim, 8);
  auto idx = flat(v, dim);
  for (size_t qi = 0; qi < 20; ++qi) {
    std::vector<std::pair<double, uint32_t>> ref;
    const float* qq = &q[qi * dim];
    double qn = 0;
    for (size_t j = 0; j < dim; ++j) qn += double(qq[j]) * qq[j];
    for (uint32_t i = 0; i < n; ++i) {
      double s = 0, vn = 0;
      for (size_t j = 0; j < dim; ++j) s += double(v[i * dim + j]) * qq[j], vn += double(v[i * dim + j]) * v[i * dim + j];
      ref.push_back({s / std::sqrt(qn * vn), i});
    }
    std::sort(ref.begin(), ref.end(), [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    auto r = idx->search(qq, dim, {.k = 10});
    for (size_t j = 0; j < 10; ++j) {
      EXPECT_NEAR(r.scores[j], ref[j].first, 1e-5);
      if (std::abs(ref[j].first - ref[j + 1].first) > 1e-5 && (j == 0 || std::abs(ref[j].first - ref[j - 1].first) > 1e-5))
        EXPECT_EQ(r.ids[j], ref[j].second);
    }
  }
}

TEST(Kernels, SimdMatchesScalarAllTailLengths) {
  auto a = synth::random(1, 1100, 1), b = synth::random(1, 1100, 2);
  for (size_t d : {1, 3, 4, 5, 15, 16, 17, 31, 33, 384, 385, 768, 1025}) {
    float s = dot_scalar(a.data(), b.data(), d), f = dot(a.data(), b.data(), d);
    EXPECT_NEAR(s, f, 1e-4f * std::max(1.f, std::abs(s))) << "d=" << d;
  }
}

TEST(Kernels, Dot4IsBitIdenticalToDot) {
  auto q = synth::random(1, 1100, 5), v = synth::random(4, 1100, 6);
  for (size_t d : {1, 7, 16, 37, 384, 385, 1025}) {
    const float* p[4] = {&v[0], &v[1100], &v[2200], &v[3300]};
    float out[4];
    dot4(q.data(), p, d, out);
    for (int t = 0; t < 4; ++t) EXPECT_EQ(out[t], dot(q.data(), p[t], d)) << "d=" << d;
  }
}

TEST(Kernels, ScalarSwitchGivesSameRanking) {
  auto v = synth::random(300, 64, 3);
  auto idx = flat(v, 64);
  auto q = synth::random(1, 64, 4);
  auto a = idx->search(q.data(), 64, {.k = 10});
  set_simd_enabled(false);
  auto b = idx->search(q.data(), 64, {.k = 10});
  set_simd_enabled(true);
  EXPECT_EQ(a.ids, b.ids);
  for (int i = 0; i < 10; ++i) EXPECT_NEAR(a.scores[i], b.scores[i], 1e-5);
}

TEST(VisitedSet, RolloverClearsTags) {
  detail::VisitedSet vs;
  vs.resize(4);
  vs.next();
  EXPECT_FALSE(vs.visit(1));
  EXPECT_TRUE(vs.visit(1));
  for (int i = 0; i < 65535; ++i) vs.next();  // wraps 65535 -> 0 -> cleared, generation 1
  EXPECT_EQ(vs.generation(), 1);
  EXPECT_FALSE(vs.visit(1));  // stale tag from generation 1 must have been cleared
  EXPECT_FALSE(vs.visit(2));
}

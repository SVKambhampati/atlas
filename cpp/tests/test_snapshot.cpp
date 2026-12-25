#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "synthetic.h"

using namespace atlas;
namespace fs = std::filesystem;

namespace {
std::vector<uint8_t> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}
void spit(const std::string& p, const std::vector<uint8_t>& b) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(b.data()), b.size());
}
uint64_t fnv1a(const uint8_t* p, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
  return h;
}
void reseal(std::vector<uint8_t>& b) {  // recompute trailing checksum after a crafted edit
  uint64_t h = fnv1a(b.data(), b.size() - 8);
  std::memcpy(b.data() + b.size() - 8, &h, 8);
}
std::string tmp(const std::string& name) { return (fs::temp_directory_path() / ("atlas_test_" + name)).string(); }
}  // namespace

class Snapshot : public ::testing::TestWithParam<Kind> {};

TEST_P(Snapshot, RoundTripIsEquivalent) {
  const size_t n = 1200, dim = 24;
  auto v = synth::random(n, dim, 81), q = synth::random(20, dim, 82);
  auto a = Index::build(GetParam(), Metric::Cosine, v.data(), n, dim, synth::ids(n, "us:B0"), {.M = 8});
  std::string p = tmp("rt.idx");
  a->save(p);
  EXPECT_FALSE(fs::exists(p + ".tmp"));
  auto b = Index::load(p);
  ASSERT_EQ(b->size(), n);
  ASSERT_EQ(b->kind(), GetParam());
  EXPECT_EQ(b->external_id(17), "us:B017");
  EXPECT_EQ(a->stats_json(), b->stats_json());
  for (size_t i = 0; i < 20; ++i) {
    auto ra = a->search(&q[i * dim], dim, {.k = 10}), rb = b->search(&q[i * dim], dim, {.k = 10});
    EXPECT_EQ(ra.ids, rb.ids);
    EXPECT_EQ(ra.scores, rb.scores);
  }
  if (GetParam() == Kind::Hnsw)
    for (uint32_t i = 0; i < n; ++i) ASSERT_EQ(a->neighbors(i, 0), b->neighbors(i, 0));
  fs::remove(p);
}
INSTANTIATE_TEST_SUITE_P(Kinds, Snapshot, ::testing::Values(Kind::Flat, Kind::Hnsw));

TEST(SnapshotErrors, RejectsTruncatedCorruptAndIncompatibleFiles) {
  auto v = synth::random(300, 8, 91);
  auto a = Index::build(Kind::Hnsw, Metric::Cosine, v.data(), 300, 8, synth::ids(300), {.M = 4});
  std::string p = tmp("bad.idx"), q = tmp("bad2.idx");
  a->save(p);
  auto good = slurp(p);

  for (size_t cut : {size_t(0), size_t(10), good.size() / 2, good.size() - 1}) {
    spit(q, std::vector<uint8_t>(good.begin(), good.begin() + cut));
    EXPECT_THROW(Index::load(q), Error) << "cut=" << cut;
  }
  auto flipped = good;
  flipped[good.size() / 2] ^= 0x40;
  spit(q, flipped);
  EXPECT_THROW(Index::load(q), Error);

  auto version = good;
  version[8] = 99;  // u32 version right after the magic
  reseal(version);
  spit(q, version);
  try {
    Index::load(q);
    FAIL();
  } catch (const Error& e) {
    EXPECT_NE(std::string(e.what()).find("version"), std::string::npos);
  }

  // Crafted: valid checksum but a layer-0 link pointing past n must still be rejected.
  // Layout: header(8+4+4+4+8+8) + hnsw(4*4+8+4+4+8) + vectors + id_off + ids + levels, then base.
  size_t off = 36 + 40 + 300 * 8 * 4 + 301 * 8;
  for (int i = 0; i < 300; ++i) off += ("p" + std::to_string(i)).size();
  off += 300;  // levels
  auto crafted = good;
  uint32_t count = 1, bogus = 100000;
  std::memcpy(&crafted[off], &count, 4);
  std::memcpy(&crafted[off + 4], &bogus, 4);
  reseal(crafted);
  spit(q, crafted);
  EXPECT_THROW(Index::load(q), Error);

  EXPECT_THROW(Index::load(tmp("does_not_exist.idx")), Error);
  fs::remove(p);
  fs::remove(q);
}

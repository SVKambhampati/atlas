// Internal data layout shared by index.cpp (build/search) and snapshot.cpp (persistence).
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "atlas/atlas.h"

namespace atlas {

namespace detail {

// Candidate ordered by (dist asc, id asc): deterministic tie breaking everywhere.
struct Cand {
  float dist;
  uint32_t id;
};
inline bool closer(const Cand& a, const Cand& b) {
  return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
}

// Generation-tagged visited set: O(1) reset per query; full clear only on 16-bit rollover.
class VisitedSet {
 public:
  void resize(size_t n) { tags_.assign(n, 0); gen_ = 0; }
  void next() {
    if (++gen_ == 0) {
      std::fill(tags_.begin(), tags_.end(), 0);
      gen_ = 1;
    }
  }
  // Returns true if already visited in this generation; marks it otherwise.
  bool visit(uint32_t i) {
    if (tags_[i] == gen_) return true;
    tags_[i] = gen_;
    return false;
  }
  uint16_t generation() const { return gen_; }

 private:
  std::vector<uint16_t> tags_;
  uint16_t gen_ = 0;
};

struct Scratch {
  VisitedSet visited;
  std::vector<Cand> frontier;  // min-heap by closeness: candidates still to expand
  std::vector<Cand> retained;  // max-heap (worst on top), at most ef: best found so far
  std::vector<Cand> tmp;
  std::vector<float> query;    // normalized query copy
  std::vector<uint32_t> nbuf;  // unvisited neighbors of the node being expanded (batched mode)
};

}  // namespace detail

struct Index::Impl {
  Kind kind = Kind::Flat;
  Metric metric = Metric::Cosine;
  size_t n = 0, dim = 0;
  std::vector<float> vectors;            // n*dim, contiguous
  std::vector<std::string> ids;          // internal id -> external id
  // HNSW graph. Layer-0 adjacency is a flat n*(M0+1) array: [count, nbr...]. Upper layers for a
  // node of level L live at upper[upper_off[i] + (l-1)*(M+1)] for l in 1..L. Fixed slots mean no
  // per-node allocation and the frozen graph is the same memory that was built.
  HnswParams hp;
  int max_level = -1;
  uint32_t entry = 0;
  std::vector<uint8_t> levels;
  std::vector<uint32_t> base;
  std::vector<uint64_t> upper_off;
  std::vector<uint32_t> upper;

  mutable std::mutex scratch_mu;
  mutable std::vector<std::unique_ptr<detail::Scratch>> scratch_free;

  const float* vec(uint32_t i) const { return vectors.data() + size_t(i) * dim; }
  uint32_t* links(uint32_t i, int l) {
    return l == 0 ? base.data() + size_t(i) * (hp.M0 + 1)
                  : upper.data() + upper_off[i] + size_t(l - 1) * (hp.M + 1);
  }
  const uint32_t* links(uint32_t i, int l) const { return const_cast<Impl*>(this)->links(i, l); }
  uint32_t cap(int l) const { return l == 0 ? hp.M0 : hp.M; }
};

// Shared validation for build and load.
void validate_and_normalize(Metric metric, float* data, size_t n, size_t dim);

}  // namespace atlas

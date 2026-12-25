// Seeded synthetic data shared by tests and atlas_bench. Gaussian samples come from raw
// mt19937_64 bits via Box-Muller (std::normal_distribution differs across standard libraries).
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "atlas/atlas.h"

namespace synth {

struct Gauss {
  std::mt19937_64 rng;
  explicit Gauss(uint64_t seed) : rng(seed) {}
  double uniform() { return double((rng() >> 11) + 1) * 0x1p-53; }
  float operator()() {
    return float(std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
  }
};

inline std::vector<float> random(size_t n, size_t dim, uint64_t seed) {
  Gauss g(seed);
  std::vector<float> v(n * dim);
  for (auto& x : v) x = g();
  return v;
}

// n points around `clusters` Gaussian centers with per-coordinate spread `sigma`.
inline std::vector<float> clustered(size_t n, size_t dim, size_t clusters, float sigma, uint64_t seed) {
  Gauss g(seed);
  std::vector<float> c(clusters * dim), v(n * dim);
  for (auto& x : c) x = g();
  for (size_t i = 0; i < n; ++i) {
    size_t k = g.rng() % clusters;
    for (size_t j = 0; j < dim; ++j) v[i * dim + j] = c[k * dim + j] + sigma * g();
  }
  return v;
}

inline std::vector<std::string> ids(size_t n, const std::string& prefix = "p") {
  std::vector<std::string> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = prefix + std::to_string(i);
  return out;
}

// Recall@k with tie handling: a returned item counts if its exact score is >= the k-th exact
// score minus eps, so equally good neighbors (duplicates) are not penalized.
inline double recall(const atlas::SearchResult& approx, const atlas::SearchResult& exact, float eps = 1e-5f) {
  if (exact.ids.empty()) return 1.0;
  float kth = exact.scores.back();
  size_t hit = 0;
  for (float s : approx.scores) hit += s >= kth - eps;
  return double(std::min(hit, exact.ids.size())) / exact.ids.size();
}

}  // namespace synth

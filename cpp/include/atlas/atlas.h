// Atlas native retrieval engine: exact and HNSW top-k over float32 embeddings.
//
// Conventions shared by every implementation (custom, NumPy reference, FAISS adapter):
//  * Score = inner product of stored and query vectors. Higher is better.
//  * Metric::Cosine normalizes stored vectors once at build time and normalizes the query
//    inside search() (Index::search, on a per-request scratch copy). Callers never need to
//    pre-normalize. Metric::InnerProduct stores and scores vectors as given.
//  * Ties are broken by lower internal id. Internal ids are 0..n-1 in insertion order and are
//    stable across save/load; external ids (strings, e.g. "us:B07XYZ") are persisted beside them.
//  * Results are sorted by (score desc, id asc) and contain min(k, size()) entries.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace atlas {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class Metric : uint32_t { Cosine = 0, InnerProduct = 1 };
enum class Kind : uint32_t { Flat = 0, Hnsw = 1 };

struct HnswParams {
  uint32_t M = 16;                // max degree on upper layers; also #neighbors chosen per insert
  uint32_t M0 = 0;                // max degree on layer 0; 0 means 2*M
  uint32_t ef_construction = 200; // candidate list size while inserting
  uint32_t ef_search = 64;        // default query-time list size (overridable per request)
  uint64_t seed = 42;             // level assignment RNG seed
};

struct SearchParams {
  uint32_t k = 10;
  uint32_t ef_search = 0;     // 0 = index default; effective ef is max(ef_search, k). Ignored by Flat.
  bool collect_stats = false;
};

struct SearchStats {
  uint64_t nodes_visited = 0;   // nodes whose adjacency list was expanded
  uint64_t distance_evals = 0;
  uint64_t heap_ops = 0;        // pushes + pops on frontier/result heaps
};

struct SearchResult {
  std::vector<uint32_t> ids;
  std::vector<float> scores;
  SearchStats stats;
};

// ---- global switches used by ablations (process-wide, thread-safe) ----
void set_simd_enabled(bool on);
bool simd_enabled();
const char* simd_backend();          // "neon", "avx2" or "scalar"
void set_scratch_reuse(bool on);     // false: allocate fresh visited set + heaps per query
bool scratch_reuse();
uint64_t native_query_count();       // total queries served by any Index in this process
void set_batched_expansion(bool on); // true: gather unvisited neighbors, prefetch, score 4 at a time
bool batched_expansion();

float dot(const float* a, const float* b, size_t d);         // dispatching kernel
float dot_scalar(const float* a, const float* b, size_t d);  // reference kernel
// out[t] = dot(q, v[t], d) for t < 4, bit-identical to calling dot() four times.
void dot4(const float* q, const float* const v[4], size_t d, float out[4]);

class Index {
 public:
  // data: row-major [n x dim]. ids: n unique non-empty strings. Throws atlas::Error on
  // non-finite values, zero-norm rows (Cosine), dim == 0 with n > 0, or duplicate ids.
  // n == 0 builds an empty index whose searches return no results.
  static std::unique_ptr<Index> build(Kind kind, Metric metric, const float* data, size_t n,
                                      size_t dim, const std::vector<std::string>& ids,
                                      const HnswParams& params = {});
  static std::unique_ptr<Index> load(const std::string& path);
  ~Index();

  // Writes path + ".tmp", fsyncs, then renames over path (atomic replace on POSIX).
  void save(const std::string& path) const;

  SearchResult search(const float* query, size_t dim, const SearchParams& params) const;
  // Queries row-major [nq x dim]; runs on the shared bounded worker pool with at most
  // `threads` workers (0 = all). Called from inside a pool worker it runs serially.
  std::vector<SearchResult> search_batch(const float* queries, size_t nq, size_t dim,
                                         const SearchParams& params, size_t threads) const;

  Kind kind() const;
  Metric metric() const;
  size_t size() const;
  size_t dim() const;
  const std::string& external_id(uint32_t id) const;
  const float* vector(uint32_t id) const;  // stored (normalized if Cosine) vector
  HnswParams hnsw_params() const;
  std::string stats_json() const;

  // Graph introspection (HNSW only; used by invariant tests).
  int max_level() const;
  uint32_t entry_point() const;
  int level(uint32_t id) const;
  std::vector<uint32_t> neighbors(uint32_t id, int layer) const;

  struct Impl;

 private:
  explicit Index(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace atlas

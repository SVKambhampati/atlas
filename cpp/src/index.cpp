// Exact and HNSW search. See docs/ENGINE.md for the algorithm, invariants and complexity.
//
// Internally "dist" is the negated inner product, so smaller is closer and score == -dist
// exactly (no 1-x rounding). All orderings use detail::closer => (dist asc, id asc).
#include <atomic>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <unordered_set>

#include "impl.h"
#include "pool.h"

namespace atlas {

using detail::Cand;
using detail::closer;
using detail::Scratch;

namespace {
std::atomic<bool> g_reuse{true};
std::atomic<bool> g_batched{true};
std::atomic<uint64_t> g_queries{0};

// Heap comparators. std heaps put the "largest" element on top.
inline bool frontier_cmp(const Cand& a, const Cand& b) { return closer(b, a); }  // top = closest
inline bool retained_cmp(const Cand& a, const Cand& b) { return closer(a, b); }  // top = worst

constexpr uint32_t kMaxEf = 1u << 20;
constexpr int kMaxLevel = 30;
}  // namespace

void set_scratch_reuse(bool on) { g_reuse.store(on); }
void set_batched_expansion(bool on) { g_batched.store(on); }
bool batched_expansion() { return g_batched.load(); }
bool scratch_reuse() { return g_reuse.load(); }
uint64_t native_query_count() { return g_queries.load(); }

void validate_and_normalize(Metric metric, float* data, size_t n, size_t dim) {
  for (size_t i = 0; i < n; ++i) {
    float* v = data + i * dim;
    double ss = 0;
    for (size_t j = 0; j < dim; ++j) {
      if (!std::isfinite(v[j])) throw Error("row " + std::to_string(i) + " has a non-finite value");
      ss += double(v[j]) * v[j];
    }
    if (metric == Metric::Cosine) {
      if (ss == 0 || !std::isfinite(ss)) throw Error("row " + std::to_string(i) + " has zero norm");
      float inv = float(1.0 / std::sqrt(ss));
      for (size_t j = 0; j < dim; ++j) v[j] *= inv;
    }
  }
}

// ---------------------------------------------------------------- scratch leasing
namespace {
struct Lease {
  const Index::Impl& im;
  std::unique_ptr<Scratch> s;
  explicit Lease(const Index::Impl& g) : im(g) {
    if (g_reuse.load(std::memory_order_relaxed)) {
      std::lock_guard<std::mutex> l(im.scratch_mu);
      if (!im.scratch_free.empty()) {
        s = std::move(im.scratch_free.back());
        im.scratch_free.pop_back();
        return;
      }
    }
    s = std::make_unique<Scratch>();
    s->visited.resize(im.n);
    if (g_reuse.load(std::memory_order_relaxed)) {
      s->frontier.reserve(1024);
      s->retained.reserve(1024);
    }
  }
  ~Lease() {
    if (!g_reuse.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> l(im.scratch_mu);
    im.scratch_free.push_back(std::move(s));
  }
};

inline float dist(const Index::Impl& g, const float* q, uint32_t i) { return -dot(q, g.vec(i), g.dim); }

inline void prefetch_vec(const Index::Impl& g, uint32_t i) {
  const char* p = reinterpret_cast<const char*>(g.vec(i));
  for (size_t off = 0; off < g.dim * sizeof(float); off += 64) __builtin_prefetch(p + off);
}

// Greedy descent: on each layer in (to, from], move to any closer neighbor until none is closer.
uint32_t greedy(const Index::Impl& g, const float* q, uint32_t ep, int from, int to, SearchStats& st) {
  Cand cur{dist(g, q, ep), ep};
  ++st.distance_evals;
  for (int l = from; l > to; --l) {
    for (bool changed = true; changed;) {
      changed = false;
      const uint32_t* L = g.links(cur.id, l);
      ++st.nodes_visited;
      for (uint32_t j = 1; j <= L[0]; ++j) {
        Cand c{dist(g, q, L[j]), L[j]};
        ++st.distance_evals;
        if (closer(c, cur)) {
          cur = c;
          changed = true;
        }
      }
    }
  }
  return cur.id;
}

// Best-first search on one layer. `frontier` holds discovered-but-unexpanded nodes (closest
// first); `retained` holds the best `ef` nodes seen (worst on top). We stop when the closest
// unexpanded node is farther than the worst retained one and retained is full: no unexpanded
// node can improve the result, because expanding only reaches nodes via that frontier.
// Result is left in s.retained (heap order).
void search_layer(const Index::Impl& g, const float* q, const uint32_t* eps, size_t neps, size_t ef,
                  int layer, Scratch& s, SearchStats& st) {
  const bool batched = g_batched.load(std::memory_order_relaxed);
  s.visited.next();
  s.frontier.clear();
  s.retained.clear();
  for (size_t i = 0; i < neps; ++i) {
    if (s.visited.visit(eps[i])) continue;
    Cand c{dist(g, q, eps[i]), eps[i]};
    ++st.distance_evals;
    s.frontier.push_back(c);
    std::push_heap(s.frontier.begin(), s.frontier.end(), frontier_cmp);
    s.retained.push_back(c);
    std::push_heap(s.retained.begin(), s.retained.end(), retained_cmp);
    st.heap_ops += 2;
    if (s.retained.size() > ef) {
      std::pop_heap(s.retained.begin(), s.retained.end(), retained_cmp);
      s.retained.pop_back();
      ++st.heap_ops;
    }
  }
  while (!s.frontier.empty()) {
    Cand c = s.frontier.front();
    if (s.retained.size() >= ef && closer(s.retained.front(), c)) break;
    std::pop_heap(s.frontier.begin(), s.frontier.end(), frontier_cmp);
    s.frontier.pop_back();
    ++st.heap_ops;
    ++st.nodes_visited;
    const uint32_t* L = g.links(c.id, layer);
    const uint32_t cnt = L[0];
    auto consider = [&](Cand d) {
      if (s.retained.size() < ef || closer(d, s.retained.front())) {
        s.frontier.push_back(d);
        std::push_heap(s.frontier.begin(), s.frontier.end(), frontier_cmp);
        s.retained.push_back(d);
        std::push_heap(s.retained.begin(), s.retained.end(), retained_cmp);
        st.heap_ops += 2;
        if (s.retained.size() > ef) {
          std::pop_heap(s.retained.begin(), s.retained.end(), retained_cmp);
          s.retained.pop_back();
          ++st.heap_ops;
        }
      }
    };
    if (batched) {
      // Gather unvisited neighbors first (same order, same visited marking), prefetch whole
      // vectors a batch ahead, then score four at a time. Identical results to the simple loop.
      s.nbuf.clear();
      for (uint32_t j = 1; j <= cnt; ++j)
        if (!s.visited.visit(L[j])) s.nbuf.push_back(L[j]);
      const size_t m = s.nbuf.size();
      for (size_t t = 0; t < std::min<size_t>(m, 4); ++t) prefetch_vec(g, s.nbuf[t]);
      size_t i = 0;
      float dd[4];
      for (; i + 4 <= m; i += 4) {
        for (size_t t = i + 4; t < std::min(m, i + 8); ++t) prefetch_vec(g, s.nbuf[t]);
        const float* v[4] = {g.vec(s.nbuf[i]), g.vec(s.nbuf[i + 1]), g.vec(s.nbuf[i + 2]), g.vec(s.nbuf[i + 3])};
        dot4(q, v, g.dim, dd);
        st.distance_evals += 4;
        for (int t = 0; t < 4; ++t) consider({-dd[t], s.nbuf[i + t]});
      }
      for (; i < m; ++i) {
        ++st.distance_evals;
        consider({dist(g, q, s.nbuf[i]), s.nbuf[i]});
      }
      continue;
    }
    for (uint32_t j = 1; j <= cnt; ++j) {
      const uint32_t nb = L[j];
      if (j + 1 <= cnt) __builtin_prefetch(g.vec(L[j + 1]));
      if (s.visited.visit(nb)) continue;
      ++st.distance_evals;
      consider({dist(g, q, nb), nb});
    }
  }
}

// Build-time order: ties go to the NEWER node. Combined with the `<=` domination test below this
// makes exact duplicates form a chain (each links to the most recent copy) instead of all
// pointing at the lowest id and starving later copies of in-edges (see DuplicateVectors test).
inline bool closer_newest(const Cand& a, const Cand& b) {
  return a.dist < b.dist || (a.dist == b.dist && a.id > b.id);
}

// Diversity heuristic (Malkov & Yashunin, Alg. 4 without extend/keep-pruned): walk candidates
// closest-first and keep c only if it is strictly closer to the base than to every kept node.
// `<=` (not `<`) means an exact duplicate of a kept node is dominated, so a list holds at most
// one copy of any vector; for continuous data the two tests are identical.
void select_neighbors(const Index::Impl& g, uint32_t self, const std::vector<Cand>& sorted, size_t m,
                      std::vector<uint32_t>& out) {
  out.clear();
  for (const Cand& c : sorted) {
    if (out.size() >= m) break;
    if (c.id == self) continue;
    bool good = true;
    for (uint32_t r : out) {
      if (-dot(g.vec(c.id), g.vec(r), g.dim) <= c.dist) {
        good = false;
        break;
      }
    }
    if (good) out.push_back(c.id);
  }
}

struct Builder {
  Index::Impl& g;
  Scratch s;
  std::vector<Cand> w, prune;
  std::vector<uint32_t> sel, sel2, eps;
  SearchStats st;

  explicit Builder(Index::Impl& im) : g(im) { s.visited.resize(im.n); }

  void add_link(uint32_t e, uint32_t i, int l) {
    uint32_t* L = g.links(e, l);
    const uint32_t cap = g.cap(l);
    if (L[0] < cap) {
      L[1 + L[0]++] = i;
      return;
    }
    prune.clear();
    const float* ev = g.vec(e);
    for (uint32_t j = 1; j <= L[0]; ++j) prune.push_back({-dot(ev, g.vec(L[j]), g.dim), L[j]});
    prune.push_back({-dot(ev, g.vec(i), g.dim), i});
    std::sort(prune.begin(), prune.end(), closer_newest);
    select_neighbors(g, e, prune, cap, sel2);
    L[0] = uint32_t(sel2.size());
    std::copy(sel2.begin(), sel2.end(), L + 1);
  }

  void insert(uint32_t i) {
    const int L = g.levels[i];
    const float* q = g.vec(i);
    if (g.max_level < 0) {
      g.entry = i;
      g.max_level = L;
      return;
    }
    uint32_t ep = g.entry;
    if (L < g.max_level) ep = greedy(g, q, ep, g.max_level, L, st);
    eps.assign(1, ep);
    for (int l = std::min(L, g.max_level); l >= 0; --l) {
      search_layer(g, q, eps.data(), eps.size(), g.hp.ef_construction, l, s, st);
      w.assign(s.retained.begin(), s.retained.end());
      std::sort(w.begin(), w.end(), closer_newest);
      select_neighbors(g, i, w, g.hp.M, sel);
      uint32_t* Li = g.links(i, l);
      Li[0] = uint32_t(sel.size());
      std::copy(sel.begin(), sel.end(), Li + 1);
      for (uint32_t e : sel) add_link(e, i, l);
      eps.clear();
      for (const Cand& c : w) eps.push_back(c.id);
    }
    if (L > g.max_level) {
      g.max_level = L;
      g.entry = i;
    }
  }
};

void build_graph(Index::Impl& g) {
  const HnswParams& p = g.hp;
  // Level ~ floor(-ln(U) * mL), mL = 1/ln(M). U is derived from raw mt19937_64 bits (the engine's
  // output is standardized, unlike std::uniform_real_distribution), so levels are reproducible.
  std::mt19937_64 rng(p.seed);
  const double mult = 1.0 / std::log(double(p.M));
  g.levels.resize(g.n);
  g.upper_off.assign(g.n, 0);
  uint64_t off = 0;
  for (size_t i = 0; i < g.n; ++i) {
    double u = double((rng() >> 11) + 1) * 0x1p-53;  // (0, 1]
    int lvl = std::min(int(-std::log(u) * mult), kMaxLevel);
    g.levels[i] = uint8_t(lvl);
    g.upper_off[i] = off;
    off += uint64_t(lvl) * (p.M + 1);
  }
  g.base.assign(g.n * (p.M0 + 1), 0);
  g.upper.assign(off, 0);
  Builder b(g);
  for (uint32_t i = 0; i < g.n; ++i) b.insert(i);
}

}  // namespace

// ---------------------------------------------------------------- public API
Index::Index(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Index::~Index() = default;

std::unique_ptr<Index> Index::build(Kind kind, Metric metric, const float* data, size_t n, size_t dim,
                                    const std::vector<std::string>& ids, const HnswParams& params) {
  if (ids.size() != n) throw Error("ids.size() must equal the number of vectors");
  if (n > 0 && dim == 0) throw Error("dim must be > 0");
  if (dim > 65536) throw Error("dim must be <= 65536");
  if (n >= std::numeric_limits<uint32_t>::max()) throw Error("too many vectors for 32-bit ids");
  if (kind != Kind::Flat && kind != Kind::Hnsw) throw Error("unknown index kind");
  if (metric != Metric::Cosine && metric != Metric::InnerProduct) throw Error("unknown metric");
  auto im = std::make_unique<Impl>();
  im->kind = kind;
  im->metric = metric;
  im->n = n;
  im->dim = dim;
  im->hp = params;
  if (kind == Kind::Hnsw) {
    if (im->hp.M0 == 0) im->hp.M0 = 2 * im->hp.M;
    const auto& p = im->hp;
    if (p.M < 2 || p.M > 1024) throw Error("M must be in [2, 1024]");
    if (p.M0 < p.M || p.M0 > 2048) throw Error("M0 must be in [M, 2048]");
    if (p.ef_construction < 1 || p.ef_construction > kMaxEf) throw Error("ef_construction out of range");
    if (p.ef_search < 1 || p.ef_search > kMaxEf) throw Error("ef_search out of range");
  }
  im->vectors.assign(data, data + n * dim);
  validate_and_normalize(metric, im->vectors.data(), n, dim);
  std::unordered_set<std::string> seen;
  seen.reserve(n);
  for (const auto& id : ids) {
    if (id.empty()) throw Error("empty external id");
    if (!seen.insert(id).second) throw Error("duplicate external id: " + id);
  }
  im->ids = ids;
  if (kind == Kind::Hnsw) build_graph(*im);
  return std::unique_ptr<Index>(new Index(std::move(im)));
}

SearchResult Index::search(const float* query, size_t dim, const SearchParams& p) const {
  const Impl& g = *impl_;
  if (dim != g.dim && g.n > 0) throw Error("query dim " + std::to_string(dim) + " != index dim " + std::to_string(g.dim));
  if (p.k == 0) throw Error("k must be >= 1");
  if (p.ef_search > kMaxEf) throw Error("ef_search out of range");
  g_queries.fetch_add(1, std::memory_order_relaxed);
  SearchResult r;
  if (g.n == 0) return r;
  Lease lease(g);
  Scratch& s = *lease.s;
  s.query.assign(query, query + dim);
  validate_and_normalize(g.metric, s.query.data(), 1, dim);
  const float* q = s.query.data();
  SearchStats& st = r.stats;
  const size_t k = std::min<size_t>(p.k, g.n);

  if (g.kind == Kind::Flat) {
    s.retained.clear();
    for (uint32_t i = 0; i < g.n; ++i) {
      Cand c{dist(g, q, i), i};
      if (s.retained.size() < k) {
        s.retained.push_back(c);
        std::push_heap(s.retained.begin(), s.retained.end(), retained_cmp);
        ++st.heap_ops;
      } else if (closer(c, s.retained.front())) {
        std::pop_heap(s.retained.begin(), s.retained.end(), retained_cmp);
        s.retained.back() = c;
        std::push_heap(s.retained.begin(), s.retained.end(), retained_cmp);
        st.heap_ops += 2;
      }
    }
    st.distance_evals = g.n;
    st.nodes_visited = g.n;
  } else {
    const size_t ef = std::max<size_t>(k, p.ef_search ? p.ef_search : g.hp.ef_search);
    uint32_t ep = greedy(g, q, g.entry, g.max_level, 0, st);
    search_layer(g, q, &ep, 1, ef, 0, s, st);
  }
  std::sort(s.retained.begin(), s.retained.end(), closer);
  const size_t m = std::min(k, s.retained.size());
  r.ids.resize(m);
  r.scores.resize(m);
  for (size_t i = 0; i < m; ++i) {
    r.ids[i] = s.retained[i].id;
    r.scores[i] = -s.retained[i].dist;
  }
  if (!p.collect_stats) r.stats = {};
  return r;
}

std::vector<SearchResult> Index::search_batch(const float* queries, size_t nq, size_t dim,
                                              const SearchParams& p, size_t threads) const {
  if (dim != impl_->dim && impl_->n > 0) throw Error("query dim mismatch");
  if (p.k == 0) throw Error("k must be >= 1");
  std::vector<SearchResult> out(nq);
  std::vector<std::string> errors(nq);
  detail::WorkerPool::instance().parallel_for(nq, threads, [&](size_t i) {
    try {
      out[i] = search(queries + i * dim, dim, p);
    } catch (const std::exception& e) {
      errors[i] = e.what();
    }
  });
  for (size_t i = 0; i < nq; ++i)
    if (!errors[i].empty()) throw Error("query " + std::to_string(i) + ": " + errors[i]);
  return out;
}

Kind Index::kind() const { return impl_->kind; }
Metric Index::metric() const { return impl_->metric; }
size_t Index::size() const { return impl_->n; }
size_t Index::dim() const { return impl_->dim; }
HnswParams Index::hnsw_params() const { return impl_->hp; }
const std::string& Index::external_id(uint32_t id) const {
  if (id >= impl_->n) throw Error("id out of range");
  return impl_->ids[id];
}
const float* Index::vector(uint32_t id) const {
  if (id >= impl_->n) throw Error("id out of range");
  return impl_->vec(id);
}
int Index::max_level() const { return impl_->max_level; }
uint32_t Index::entry_point() const { return impl_->entry; }
int Index::level(uint32_t id) const {
  if (impl_->kind != Kind::Hnsw || id >= impl_->n) throw Error("not an HNSW node");
  return impl_->levels[id];
}
std::vector<uint32_t> Index::neighbors(uint32_t id, int layer) const {
  if (impl_->kind != Kind::Hnsw || id >= impl_->n || layer < 0 || layer > impl_->levels[id])
    throw Error("no such node/layer");
  const uint32_t* L = impl_->links(id, layer);
  return std::vector<uint32_t>(L + 1, L + 1 + L[0]);
}

std::string Index::stats_json() const {
  const Impl& g = *impl_;
  std::ostringstream o;
  o << "{\"kind\":\"" << (g.kind == Kind::Hnsw ? "hnsw" : "flat") << "\",\"metric\":\""
    << (g.metric == Metric::Cosine ? "cosine" : "ip") << "\",\"n\":" << g.n << ",\"dim\":" << g.dim
    << ",\"simd\":\"" << simd_backend() << "\",\"vector_bytes\":" << g.vectors.size() * sizeof(float);
  if (g.kind == Kind::Hnsw) {
    uint64_t deg = 0;
    std::vector<uint64_t> hist(g.max_level + 1, 0);
    for (uint32_t i = 0; i < g.n; ++i) {
      deg += g.links(i, 0)[0];
      hist[g.levels[i]]++;
    }
    o << ",\"M\":" << g.hp.M << ",\"M0\":" << g.hp.M0 << ",\"ef_construction\":" << g.hp.ef_construction
      << ",\"ef_search\":" << g.hp.ef_search << ",\"seed\":" << g.hp.seed << ",\"max_level\":" << g.max_level
      << ",\"entry\":" << g.entry << ",\"link_bytes\":"
      << (g.base.size() + g.upper.size()) * sizeof(uint32_t) + g.upper_off.size() * 8 + g.levels.size()
      << ",\"mean_degree_l0\":" << (g.n ? double(deg) / g.n : 0.0) << ",\"level_histogram\":[";
    for (size_t l = 0; l < hist.size(); ++l) o << (l ? "," : "") << hist[l];
    o << "]";
  }
  o << "}";
  return o.str();
}

}  // namespace atlas

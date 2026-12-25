// Versioned binary snapshot (little-endian):
//   "ATLASIDX" u32 version u32 kind u32 metric u64 n u64 dim
//   [hnsw] u32 M u32 M0 u32 efC u32 efS u64 seed i32 max_level u32 entry u64 upper_len
//   f32 vectors[n*dim] | u64 id_off[n+1] | u8 id_blob[id_off[n]]
//   [hnsw] u8 levels[n] | u32 base[n*(M0+1)] | u64 upper_off[n] | u32 upper[upper_len]
//   u64 fnv1a64(all preceding bytes)
// Load verifies the checksum first (truncation/corruption), then bounds-checks every length,
// offset, id and link before using it.
#include <cstdio>
#include <cstring>
#include <limits>
#include <unistd.h>
#include <unordered_set>

#include "impl.h"

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "snapshot format assumes little-endian");

namespace atlas {
namespace {

constexpr char kMagic[8] = {'A', 'T', 'L', 'A', 'S', 'I', 'D', 'X'};
constexpr uint32_t kVersion = 1;

uint64_t fnv1a(const uint8_t* p, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
  return h;
}

struct Writer {
  std::vector<uint8_t> b;
  void bytes(const void* p, size_t n) {
    auto c = static_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n);
  }
  template <class T> void put(T v) { bytes(&v, sizeof v); }
  template <class T> void vec(const std::vector<T>& v) { bytes(v.data(), v.size() * sizeof(T)); }
};

struct Reader {
  const uint8_t* p;
  size_t n, off = 0;
  void need(size_t k) const {
    if (k > n - off) throw Error("corrupt snapshot: section exceeds file length");
  }
  template <class T> T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p + off, sizeof v);
    off += sizeof v;
    return v;
  }
  template <class T> void vec(std::vector<T>& v, size_t count) {
    if (count > (n - off) / sizeof(T)) throw Error("corrupt snapshot: section exceeds file length");
    v.resize(count);
    std::memcpy(v.data(), p + off, count * sizeof(T));
    off += count * sizeof(T);
  }
};

void check(bool ok, const char* what) {
  if (!ok) throw Error(std::string("corrupt snapshot: ") + what);
}

}  // namespace

void Index::save(const std::string& path) const {
  const Impl& g = *impl_;
  Writer w;
  w.bytes(kMagic, 8);
  w.put(kVersion);
  w.put(uint32_t(g.kind));
  w.put(uint32_t(g.metric));
  w.put(uint64_t(g.n));
  w.put(uint64_t(g.dim));
  if (g.kind == Kind::Hnsw) {
    w.put(g.hp.M);
    w.put(g.hp.M0);
    w.put(g.hp.ef_construction);
    w.put(g.hp.ef_search);
    w.put(g.hp.seed);
    w.put(int32_t(g.max_level));
    w.put(g.entry);
    w.put(uint64_t(g.upper.size()));
  }
  w.vec(g.vectors);
  uint64_t off = 0;
  w.put(off);
  for (const auto& id : g.ids) w.put(off += id.size());
  for (const auto& id : g.ids) w.bytes(id.data(), id.size());
  if (g.kind == Kind::Hnsw) {
    w.vec(g.levels);
    w.vec(g.base);
    w.vec(g.upper_off);
    w.vec(g.upper);
  }
  w.put(fnv1a(w.b.data(), w.b.size()));

  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) throw Error("cannot open " + tmp + " for writing");
  bool ok = std::fwrite(w.b.data(), 1, w.b.size(), f) == w.b.size() && std::fflush(f) == 0 &&
            ::fsync(fileno(f)) == 0;
  ok = (std::fclose(f) == 0) && ok;
  if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    throw Error("failed to write snapshot " + path);
  }
}

std::unique_ptr<Index> Index::load(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw Error("cannot open snapshot " + path);
  std::vector<uint8_t> buf;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz < 0) {
    std::fclose(f);
    throw Error("cannot stat snapshot " + path);
  }
  buf.resize(size_t(sz));
  size_t got = std::fread(buf.data(), 1, buf.size(), f);
  std::fclose(f);
  if (got != buf.size()) throw Error("short read on snapshot " + path);
  if (buf.size() < 8 + 4 + 8) throw Error("corrupt snapshot: file too small");
  if (std::memcmp(buf.data(), kMagic, 8) != 0) throw Error("not an Atlas snapshot (bad magic)");
  uint64_t want;
  std::memcpy(&want, buf.data() + buf.size() - 8, 8);
  if (fnv1a(buf.data(), buf.size() - 8) != want) throw Error("corrupt snapshot: checksum mismatch (truncated or modified)");

  Reader r{buf.data(), buf.size() - 8};
  r.off = 8;
  uint32_t version = r.get<uint32_t>();
  if (version != kVersion) throw Error("incompatible snapshot version " + std::to_string(version));
  auto im = std::make_unique<Impl>();
  uint32_t kind = r.get<uint32_t>(), metric = r.get<uint32_t>();
  check(kind <= 1, "unknown kind");
  check(metric <= 1, "unknown metric");
  im->kind = Kind(kind);
  im->metric = Metric(metric);
  uint64_t n = r.get<uint64_t>(), dim = r.get<uint64_t>();
  check(n < std::numeric_limits<uint32_t>::max(), "n too large");
  check(dim <= 65536 && (n == 0 || dim > 0), "bad dim");
  im->n = n;
  im->dim = dim;
  uint64_t upper_len = 0;
  if (im->kind == Kind::Hnsw) {
    auto& hp = im->hp;
    hp.M = r.get<uint32_t>();
    hp.M0 = r.get<uint32_t>();
    hp.ef_construction = r.get<uint32_t>();
    hp.ef_search = r.get<uint32_t>();
    hp.seed = r.get<uint64_t>();
    im->max_level = r.get<int32_t>();
    im->entry = r.get<uint32_t>();
    upper_len = r.get<uint64_t>();
    check(hp.M >= 2 && hp.M <= 1024 && hp.M0 >= hp.M && hp.M0 <= 2048, "bad degree bounds");
    check(hp.ef_search >= 1 && hp.ef_construction >= 1, "bad ef");
    check(im->max_level >= -1 && im->max_level <= 30, "bad max level");
    check((n == 0) == (im->max_level == -1), "max level inconsistent with n");
  }
  check(dim == 0 || n <= (r.n - r.off) / (dim * sizeof(float)), "vector section exceeds file length");
  r.vec(im->vectors, n * dim);
  for (float v : im->vectors) check(std::isfinite(v), "non-finite vector value");

  std::vector<uint64_t> id_off;
  r.vec(id_off, n + 1);
  check(id_off[0] == 0, "id offsets");
  for (size_t i = 0; i < n; ++i) check(id_off[i] < id_off[i + 1], "id offsets not increasing");
  r.need(id_off[n]);
  im->ids.reserve(n);
  std::unordered_set<std::string> seen;
  for (size_t i = 0; i < n; ++i) {
    im->ids.emplace_back(reinterpret_cast<const char*>(r.p + r.off + id_off[i]), id_off[i + 1] - id_off[i]);
    check(seen.insert(im->ids.back()).second, "duplicate external id");
  }
  r.off += id_off[n];

  if (im->kind == Kind::Hnsw) {
    const auto& hp = im->hp;
    r.vec(im->levels, n);
    check(n <= (r.n - r.off) / ((hp.M0 + 1) * sizeof(uint32_t)), "base layer exceeds file length");
    r.vec(im->base, n * (hp.M0 + 1));
    r.vec(im->upper_off, n);
    r.vec(im->upper, upper_len);
    uint64_t off = 0;
    for (size_t i = 0; i < n; ++i) {
      check(int(im->levels[i]) <= im->max_level, "node level above max level");
      check(im->upper_off[i] == off, "upper offsets");
      off += uint64_t(im->levels[i]) * (hp.M + 1);
    }
    check(off == upper_len, "upper layer length");
    if (n) check(im->entry < n && im->levels[im->entry] == im->max_level, "bad entry point");
    for (uint32_t i = 0; i < n; ++i) {
      for (int l = 0; l <= im->levels[i]; ++l) {
        const uint32_t* L = im->links(i, l);
        check(L[0] <= im->cap(l), "degree above bound");
        for (uint32_t j = 1; j <= L[0]; ++j) {
          check(L[j] < n, "link out of range");
          check(L[j] != i, "self link");
          check(im->levels[L[j]] >= l, "link to node absent from layer");
        }
      }
    }
  }
  check(r.off == r.n, "trailing bytes");
  return std::unique_ptr<Index>(new Index(std::move(im)));
}

}  // namespace atlas

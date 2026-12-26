// Offline native benchmark on seeded synthetic vectors (or .f32 files) — no downloads, no Python.
//   atlas_bench --n 10000 --dim 128 --data clustered --ef 16,32,64,128 --threads 1,8 --out r.json
// Prints one JSON document: build time, recall@k vs exact, single-query latency percentiles,
// batched QPS per thread count, snapshot size/time, peak RSS.
#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include "atlas/atlas.h"
#include "synthetic.h"

using namespace atlas;
using clk = std::chrono::steady_clock;

namespace {
std::map<std::string, std::string> parse(int argc, char** argv) {
  std::map<std::string, std::string> a = {
      {"n", "1000"},      {"dim", "128"},  {"nq", "200"},       {"data", "clustered"}, {"M", "16"},
      {"efc", "200"},     {"ef", "16,32,64,128,256"}, {"k", "10"}, {"seed", "42"},     {"threads", "1"},
      {"simd", "on"},     {"reuse", "on"}, {"batched", "on"}, {"snapshot", ""},     {"out", ""},          {"base", ""},
      {"queries", ""}};
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0 || !a.count(k.substr(2))) throw Error("unknown flag " + k);
    a[k.substr(2)] = argv[i + 1];
  }
  return a;
}
std::vector<uint32_t> ints(const std::string& s) {
  std::vector<uint32_t> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stoul(t));
  return v;
}
std::vector<float> read_f32(const std::string& path, size_t dim) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw Error("cannot open " + path);
  std::vector<float> out;
  size_t bytes = f.tellg();
  if (bytes % (dim * 4)) throw Error(path + " size is not a multiple of dim*4");
  out.resize(bytes / 4);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.data()), bytes);
  return out;
}
double pct(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(p * (v.size() - 1) + 0.5))];
}
double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
long peak_rss_bytes() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
  return u.ru_maxrss;  // bytes on macOS
#else
  return u.ru_maxrss * 1024L;
#endif
}
}  // namespace

int main(int argc, char** argv) try {
  auto a = parse(argc, argv);
  const size_t dim = std::stoul(a["dim"]), k = std::stoul(a["k"]);
  const uint64_t seed = std::stoull(a["seed"]);
  set_simd_enabled(a["simd"] == "on");
  set_scratch_reuse(a["reuse"] == "on");
  set_batched_expansion(a["batched"] == "on");

  std::vector<float> base, queries;
  if (!a["base"].empty()) {
    base = read_f32(a["base"], dim);
    queries = read_f32(a["queries"], dim);
  } else {
    size_t n = std::stoul(a["n"]), nq = std::stoul(a["nq"]);
    size_t clusters = std::max<size_t>(8, size_t(std::sqrt(double(n))));
    if (a["data"] == "random") {
      base = synth::random(n, dim, seed);
      queries = synth::random(nq, dim, seed + 1);
    } else {
      // Same centers for base and queries (same center seed), held-out points.
      auto all = synth::clustered(n + nq, dim, clusters, 0.35f, seed);
      base.assign(all.begin(), all.begin() + n * dim);
      queries.assign(all.begin() + n * dim, all.end());
    }
  }
  const size_t n = base.size() / dim, nq = queries.size() / dim;
  auto ids = synth::ids(n);

  auto t0 = clk::now();
  auto flat = Index::build(Kind::Flat, Metric::Cosine, base.data(), n, dim, ids);
  double flat_build = secs(t0);
  t0 = clk::now();
  auto truth = flat->search_batch(queries.data(), nq, dim, {.k = uint32_t(k)}, 0);
  double truth_s = secs(t0);
  std::vector<double> flat_lat;
  for (size_t i = 0; i < std::min<size_t>(nq, 100); ++i) {
    auto s = clk::now();
    flat->search(&queries[i * dim], dim, {.k = uint32_t(k)});
    flat_lat.push_back(secs(s) * 1e6);
  }

  HnswParams hp{.M = uint32_t(std::stoul(a["M"])), .ef_construction = uint32_t(std::stoul(a["efc"])), .seed = seed};
  t0 = clk::now();
  auto h = Index::build(Kind::Hnsw, Metric::Cosine, base.data(), n, dim, ids, hp);
  double build_s = secs(t0);

  std::ostringstream o;
  o << "{\"engine\":\"atlas\",\"simd\":\"" << simd_backend() << "\",\"scratch_reuse\":" << scratch_reuse() << ",\"batched\":" << batched_expansion()
    << ",\"n\":" << n << ",\"dim\":" << dim << ",\"nq\":" << nq << ",\"k\":" << k << ",\"data\":\""
    << (a["base"].empty() ? a["data"] : a["base"]) << "\",\"seed\":" << seed << ",\"M\":" << hp.M
    << ",\"ef_construction\":" << hp.ef_construction << ",\"flat_build_s\":" << flat_build
    << ",\"flat_batch_all_threads_s\":" << truth_s << ",\"flat_p50_us\":" << pct(flat_lat, 0.5)
    << ",\"build_s\":" << build_s << ",\"index\":" << h->stats_json() << ",\"sweep\":[";
  auto threads = ints(a["threads"]);
  bool first = true;
  for (uint32_t ef : ints(a["ef"])) {
    SearchParams sp{.k = uint32_t(k), .ef_search = ef, .collect_stats = true};
    std::vector<double> lat;
    double rec = 0, evals = 0;
    for (size_t i = 0; i < nq; ++i) h->search(&queries[i * dim], dim, sp);  // warm-up pass
    for (size_t i = 0; i < nq; ++i) {
      auto s = clk::now();
      auto r = h->search(&queries[i * dim], dim, sp);
      lat.push_back(secs(s) * 1e6);
      rec += synth::recall(r, truth[i]);
      evals += r.stats.distance_evals;
    }
    o << (first ? "" : ",") << "{\"ef\":" << ef << ",\"recall\":" << rec / nq << ",\"mean_dist_evals\":" << evals / nq
      << ",\"p50_us\":" << pct(lat, 0.5) << ",\"p95_us\":" << pct(lat, 0.95) << ",\"p99_us\":" << pct(lat, 0.99)
      << ",\"qps\":{";
    first = false;
    for (size_t ti = 0; ti < threads.size(); ++ti) {
      size_t done = 0;
      auto s = clk::now();
      do {
        h->search_batch(queries.data(), nq, dim, {.k = uint32_t(k), .ef_search = ef}, threads[ti]);
        done += nq;
      } while (secs(s) < 0.3);
      o << (ti ? "," : "") << "\"" << threads[ti] << "\":" << done / secs(s);
    }
    o << "}}";
  }
  o << "]";
  std::string snap = a["snapshot"].empty() ? std::string("/tmp/atlas_bench.idx") : a["snapshot"];
  t0 = clk::now();
  h->save(snap);
  double save_s = secs(t0);
  t0 = clk::now();
  auto h2 = Index::load(snap);
  double load_s = secs(t0);
  bool same = true;
  for (size_t i = 0; i < nq; ++i)
    same &= h2->search(&queries[i * dim], dim, {.k = uint32_t(k)}).ids == h->search(&queries[i * dim], dim, {.k = uint32_t(k)}).ids;
  std::ifstream sf(snap, std::ios::binary | std::ios::ate);
  long bytes = long(sf.tellg());
  o << ",\"snapshot\":{\"bytes\":" << bytes << ",\"bytes_per_vector\":" << double(bytes) / std::max<size_t>(n, 1)
    << ",\"save_s\":" << save_s << ",\"load_s\":" << load_s << ",\"reload_identical\":" << (same ? "true" : "false")
    << "},\"peak_rss_bytes\":" << peak_rss_bytes() << "}";
  if (a["snapshot"].empty()) std::remove(snap.c_str());
  std::cout << o.str() << std::endl;
  if (!a["out"].empty()) std::ofstream(a["out"]) << o.str() << "\n";
  return same ? 0 : 2;
} catch (const std::exception& e) {
  std::cerr << "atlas_bench: " << e.what() << "\n";
  return 1;
}

// pybind11 module `atlas._atlas`: thin wrapper over the same atlas_core library the C++ CLI uses.
// Arrays must be float32, C-contiguous (validated, never silently copied). The GIL is released
// around native work; the caller's array object keeps its buffer alive for the whole call.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>

#include "atlas/atlas.h"

namespace py = pybind11;
using namespace atlas;

namespace {

const float* f32(const py::array& a, int ndim, size_t& rows, size_t& cols) {
  if (!a.dtype().is(py::dtype::of<float>())) throw py::type_error("expected a float32 array");
  if (!(a.flags() & py::array::c_style)) throw py::value_error("expected a C-contiguous array");
  if (a.ndim() != ndim) throw py::value_error("expected a " + std::to_string(ndim) + "-D array");
  rows = ndim == 2 ? a.shape(0) : 1;
  cols = a.shape(ndim - 1);
  return static_cast<const float*>(a.data());
}

py::dict stats_dict(const SearchStats& s) {
  py::dict d;
  d["nodes_visited"] = s.nodes_visited;
  d["distance_evals"] = s.distance_evals;
  d["heap_ops"] = s.heap_ops;
  return d;
}

struct PyIndex {
  std::unique_ptr<Index> idx;

  static PyIndex build(const std::string& kind, const py::array& vectors, const std::vector<std::string>& ids,
                       const std::string& metric, uint32_t M, uint32_t M0, uint32_t ef_construction,
                       uint32_t ef_search, uint64_t seed) {
    if (kind != "flat" && kind != "hnsw") throw py::value_error("kind must be 'flat' or 'hnsw'");
    if (metric != "cosine" && metric != "ip") throw py::value_error("metric must be 'cosine' or 'ip'");
    size_t n, d;
    const float* p = f32(vectors, 2, n, d);
    HnswParams hp{M, M0, ef_construction, ef_search, seed};
    py::gil_scoped_release nogil;
    return {Index::build(kind == "hnsw" ? Kind::Hnsw : Kind::Flat,
                         metric == "cosine" ? Metric::Cosine : Metric::InnerProduct, p, n, d, ids, hp)};
  }

  py::tuple search(const py::array& q, uint32_t k, uint32_t ef_search, bool stats) const {
    size_t r, d;
    const float* p = f32(q, 1, r, d);
    SearchResult res;
    {
      py::gil_scoped_release nogil;
      res = idx->search(p, d, {k, ef_search, stats});
    }
    py::array_t<int64_t> ids(res.ids.size());
    py::array_t<float> scores(res.scores.size());
    for (size_t i = 0; i < res.ids.size(); ++i) ids.mutable_at(i) = res.ids[i], scores.mutable_at(i) = res.scores[i];
    return py::make_tuple(ids, scores, stats ? py::object(stats_dict(res.stats)) : py::none());
  }

  // Returns (ids[nq,k] int64 padded with -1, scores[nq,k] float32 padded with -inf).
  py::tuple search_batch(const py::array& q, uint32_t k, uint32_t ef_search, size_t threads) const {
    size_t nq, d;
    const float* p = f32(q, 2, nq, d);
    std::vector<SearchResult> res;
    {
      py::gil_scoped_release nogil;
      res = idx->search_batch(p, nq, d, {k, ef_search, false}, threads);
    }
    py::array_t<int64_t> ids({nq, size_t(k)});
    py::array_t<float> scores({nq, size_t(k)});
    auto I = ids.mutable_unchecked<2>();
    auto S = scores.mutable_unchecked<2>();
    for (size_t i = 0; i < nq; ++i)
      for (size_t j = 0; j < k; ++j) {
        bool ok = j < res[i].ids.size();
        I(i, j) = ok ? int64_t(res[i].ids[j]) : -1;
        S(i, j) = ok ? res[i].scores[j] : -std::numeric_limits<float>::infinity();
      }
    return py::make_tuple(ids, scores);
  }
};

}  // namespace

PYBIND11_MODULE(_atlas, m) {
  m.doc() = "Atlas native retrieval engine (custom exact + HNSW; no ANN library linked)";
  py::register_exception<Error>(m, "AtlasError", PyExc_ValueError);
  m.def("set_simd_enabled", &set_simd_enabled);
  m.def("simd_backend", &simd_backend);
  m.def("set_scratch_reuse", &set_scratch_reuse);
  m.def("set_batched_expansion", &set_batched_expansion);
  m.def("native_query_count", &native_query_count);

  py::class_<PyIndex>(m, "Index")
      .def_static("build", &PyIndex::build, py::arg("kind"), py::arg("vectors"), py::arg("ids"),
                  py::arg("metric") = "cosine", py::arg("M") = 16, py::arg("M0") = 0,
                  py::arg("ef_construction") = 200, py::arg("ef_search") = 64, py::arg("seed") = 42)
      .def_static("load", [](const std::string& path) {
        py::gil_scoped_release nogil;
        return PyIndex{Index::load(path)};
      })
      .def("save", [](const PyIndex& s, const std::string& path) {
        py::gil_scoped_release nogil;
        s.idx->save(path);
      })
      .def("search", &PyIndex::search, py::arg("query"), py::arg("k") = 10, py::arg("ef_search") = 0,
           py::arg("stats") = false)
      .def("search_batch", &PyIndex::search_batch, py::arg("queries"), py::arg("k") = 10,
           py::arg("ef_search") = 0, py::arg("threads") = 0)
      .def("external_id", [](const PyIndex& s, uint32_t i) { return s.idx->external_id(i); })
      .def("stats", [](const PyIndex& s) { return py::module_::import("json").attr("loads")(s.idx->stats_json()); })
      .def_property_readonly("size", [](const PyIndex& s) { return s.idx->size(); })
      .def_property_readonly("dim", [](const PyIndex& s) { return s.idx->dim(); })
      .def("__len__", [](const PyIndex& s) { return s.idx->size(); });
}

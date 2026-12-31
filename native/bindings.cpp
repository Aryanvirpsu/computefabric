#include <torch/extension.h>

#include "engine.hpp"

namespace py = pybind11;
using namespace cf;

PYBIND11_MODULE(_core, m) {
  py::register_exception<EngineError>(m, "EngineError", PyExc_ValueError);

  py::class_<Expr, std::shared_ptr<Expr>>(m, "Expr")
      .def_property_readonly("shape", [](const Expr& e) { return py::make_tuple(e.rows, e.cols); })
      .def_property_readonly("is_leaf", &Expr::is_leaf)
      .def("signature", &Expr::signature);

  py::class_<Plan>(m, "Plan")
      .def_readonly("kind", &Plan::kind)
      .def_readonly("predicted_s", &Plan::predicted_s)
      .def_readonly("native_s", &Plan::native_s)
      .def_readonly("plan_s", &Plan::plan_s)
      .def_readonly("error_estimate", &Plan::error_estimate)
      .def_readonly("steps", &Plan::steps)
      .def_readonly("rejected", &Plan::rejected);

  auto as_expr = [](const ExprPtr& e) { return std::const_pointer_cast<Expr>(e); };  // Expr has no mutators
  py::class_<Engine>(m, "Engine")
      .def(py::init([](double tolerance, double max_slowdown, double min_gain, std::size_t budget_bytes, int max_candidates,
                       bool copy_inputs, bool copy_outputs, double min_work) {
             return std::make_unique<Engine>(Config{tolerance, max_slowdown, min_gain, budget_bytes, max_candidates, copy_inputs, min_work, copy_outputs});
           }),
           py::kw_only(), py::arg("tolerance"), py::arg("max_slowdown"), py::arg("min_gain"), py::arg("budget_bytes"),
           py::arg("max_candidates"), py::arg("copy_inputs"), py::arg("copy_outputs"), py::arg("min_work"))
      .def("leaf", [=](Engine& e, const at::Tensor& t) { return as_expr(e.leaf(t)); })
      .def("low_rank", [=](Engine& e, std::shared_ptr<Expr> b, std::shared_ptr<Expr> u, std::shared_ptr<Expr> v, double s) {
        return as_expr(e.low_rank(b, u, v, s)); })
      .def("combine", [=](Engine& e, const std::vector<std::pair<double, std::shared_ptr<Expr>>>& t) {
        return as_expr(e.combine({t.begin(), t.end()})); })
      .def("append", [=](Engine& e, std::shared_ptr<Expr> b, std::shared_ptr<Expr> r) { return as_expr(e.append(b, r)); })
      .def("matmul", [](Engine& e, std::shared_ptr<Expr> a, std::shared_ptr<Expr> b, bool t, bool store) {
        return e.matmul(a, b, t, store); })
      .def("explain", [](Engine& e, std::shared_ptr<Expr> a, std::shared_ptr<Expr> b, bool t) { return e.explain(a, b, t); })
      .def("set_cost", [](Engine& e, const std::string& key, const py::dict& d) {
        DeviceCost c;
        auto get = [&](const char* k) { return d[k].cast<double>(); };
        c.mm_fixed = get("mm_fixed"); c.mm_per_flop = get("mm_per_flop"); c.mm_per_byte = get("mm_per_byte");
        c.axpy_fixed = get("axpy_fixed"); c.axpy_per_byte = get("axpy_per_byte"); c.check = get("check");
        e.set_cost(key, c); })
      .def("auto_matmul", &Engine::auto_matmul)
      .def("describe", [=](Engine& e, const at::Tensor& t) { return as_expr(e.describe(t)); })
      .def("touch", &Engine::touch)
      .def("distrust", &Engine::distrust)
      .def("note_copy", [](Engine& e, const at::Tensor& o, std::shared_ptr<Expr> a) { e.note_copy(o, a); })
      .def("note_combine", [](Engine& e, const at::Tensor& o, std::shared_ptr<Expr> a, double ca, std::shared_ptr<Expr> b, double cb) {
        e.note_combine(o, a, ca, b, cb); })
      .def("note_product", &Engine::note_product)
      .def("note_affine", [](Engine& e, const at::Tensor& o, std::shared_ptr<Expr> a, std::optional<at::Tensor> scale, std::optional<at::Tensor> shift) {
        e.note_affine(o, a, scale.value_or(at::Tensor()), shift.value_or(at::Tensor())); })
      .def("note_select", [](Engine& e, const at::Tensor& o, std::shared_ptr<Expr> a, const at::Tensor& i) { e.note_select(o, a, i); })
      .def("note_cat", [](Engine& e, const at::Tensor& o, const std::vector<std::shared_ptr<Expr>>& in) { e.note_cat(o, {in.begin(), in.end()}); })
      .def("note_moved", [](Engine& e, const at::Tensor& o, std::shared_ptr<Expr> a) { e.note_moved(o, a); })
      .def("attach", [](Engine& e, const std::string& dir, std::size_t budget, bool keep_rows, const std::string& made_on, const py::dict& io) {
        IoCost c;
        c.hash = io["hash"].cast<double>(); c.read = io["read"].cast<double>(); c.write = io["write"].cast<double>(); c.transfer = io["transfer"].cast<double>(); c.open = io["open"].cast<double>();
        e.attach(dir, budget, keep_rows, made_on, c); })
      .def("forget", &Engine::forget)
      .def("clear_store", [](Engine& e) { e.clear(); if (e.store()) e.store()->clear(); })
      .def_property_readonly("store_stats", [](const Engine& e) {
        py::dict d;
        if (auto* s = e.store()) {
          auto& x = s->stats();
          d["reads"] = x.reads; d["writes"] = x.writes; d["damaged"] = x.damaged; d["store_evicted"] = x.evicted;
          d["read_bytes"] = x.read_bytes; d["written_bytes"] = x.written_bytes; d["read_s"] = x.read_s; d["write_s"] = x.write_s; d["scan_s"] = x.scan_s;
          d["disk_bytes"] = s->used_bytes(); d["disk_results"] = s->results().size();
        }
        return d; })
      .def("clear", &Engine::clear)
      .def_property_readonly("last_plan", &Engine::last_plan, py::return_value_policy::copy)
      .def_property_readonly("stored_bytes", &Engine::stored_bytes)
      .def_property_readonly("stored_count", &Engine::stored_count)
      .def_property_readonly("stats", [](const Engine& e) {
        auto& s = e.stats();
        return py::dict(py::arg("requests") = s.requests, py::arg("native") = s.native, py::arg("exact") = s.exact,
                        py::arg("append") = s.append, py::arg("synthesis") = s.synthesis,
                        py::arg("numerical_rejections") = s.numerical_rejections, py::arg("invalidated") = s.invalidated,
                        py::arg("evicted") = s.evicted, py::arg("rows") = s.rows, py::arg("declined") = s.declined,
                        py::arg("unprofitable") = s.unprofitable, py::arg("readbacks") = s.readbacks,
                        py::arg("index_transfers") = s.index_transfers, py::arg("snapshots") = s.snapshots,
                        py::arg("snapshot_bytes") = s.snapshot_bytes, py::arg("verified_bytes") = s.verified_bytes,
                        py::arg("flops_native") = s.flops_native, py::arg("flops_done") = s.flops_done,
                        py::arg("discovery_s") = s.discovery_s, py::arg("recalled") = s.recalled, py::arg("fetched") = s.fetched,
                        py::arg("remembered") = s.remembered, py::arg("not_kept") = s.not_kept, py::arg("hashed_bytes") = s.hashed_bytes,
                        py::arg("hash_s") = s.hash_s, py::arg("recall_s") = s.recall_s, py::arg("remember_s") = s.remember_s); });

  // Content ids for baselines and tests; the engine does not need Python for them.
  m.def("content_id", [](const at::Tensor& t) { return py::bytes(bytes_id(t.detach().to(at::kCPU).contiguous()).hex()); });
  m.def("sha256", [](const std::string& s, bool allow_fast) { auto d = sha256(s.data(), s.size(), allow_fast);
    return py::bytes(reinterpret_cast<const char*>(d.data()), d.size()); }, py::arg("data"), py::arg("allow_fast") = true);
}

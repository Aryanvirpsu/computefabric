// ComputeFabric minimal synthesis runtime (EXP-02).
//
// Request:  C = op(A) @ B, op = identity or transpose.
// B may be  sum_i c_i B_i + sum_j d_j U_j V_j^T, and A / B may be row-appended tensors.
// The planner picks the cheapest admissible way to get C from tensors and stored results.
#pragma once

#include <ATen/ATen.h>

#include <compare>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace cf {

using LeafId = std::uint64_t;

struct EngineError : std::runtime_error { using std::runtime_error::runtime_error; };

// ---- typed IR ---------------------------------------------------------------
// Immutable. A Leaf is one tensor at one version; identity never needs its contents.

struct Leaf {
  LeafId id;
  at::Tensor tensor;       // keeps the storage alive, so its address cannot be recycled
  std::uint32_t version;   // PyTorch's in-place counter at registration
  mutable double norm = -1;  // Frobenius norm, computed on first use
  bool intact() const { return tensor.unsafeGetTensorImpl()->version_counter().current_version() == version; }
};
using LeafPtr = std::shared_ptr<const Leaf>;

struct LowRankTerm { double coeff; LeafPtr u, v; };  // coeff * u @ v.T

// Normal form of a "sum" matrix. Terms are keyed by leaf, so equal expressions compare equal
// whatever order they were written in.
struct SumExpr {
  std::map<LeafId, std::pair<double, LeafPtr>> dense;
  std::map<std::pair<LeafId, LeafId>, LowRankTerm> low_rank;
};
struct AppendExpr { std::vector<LeafPtr> blocks; };  // rows stacked in order

struct Expr {
  std::int64_t rows, cols;
  at::ScalarType dtype;
  at::Device device;
  std::variant<SumExpr, AppendExpr> node;

  bool is_leaf() const;
  LeafPtr leaf() const;  // only when is_leaf()
  std::vector<LeafPtr> leaves() const;
  std::string signature() const;  // canonical text, exact coefficients
};
using ExprPtr = std::shared_ptr<const Expr>;

struct Request { ExprPtr a, b; bool trans_a; };

// ---- cost model ---------------------------------------------------------------
// seconds = fixed + flops * per_flop + bytes * per_byte, fitted per device and dtype by calibrate.py.

struct DeviceCost {
  double mm_fixed = 2e-6, mm_per_flop = 5e-12, mm_per_byte = 1e-10;
  double axpy_fixed = 2e-6, axpy_per_byte = 1e-10;
  double check = 0;  // fixed cost of planning plus the accuracy check, measured on the engine itself
};

struct Config {
  double tolerance = 1e-5;       // largest accepted relative Frobenius error estimate
  double max_slowdown = 0.10;    // extra time allowed on a miss to leave a reusable base result behind
  double min_gain = 0.05;        // reuse must be predicted at least this much faster than native
  std::size_t budget_bytes = std::size_t{2} << 30;
  int max_candidates = 8;
  bool copy_inputs = false;      // private copies: immune to every form of aliasing, costs memory
};

// ---- registry -------------------------------------------------------------------

struct Entry {
  std::uint64_t id;
  std::string key;        // full request signature
  std::string left_key;   // signature of op(A); synthesis only combines entries sharing it
  Request request;
  at::Tensor result;
  std::uint32_t version;
  double abs_error;       // estimated Frobenius error carried by this result
  std::size_t bytes;
  bool intact() const;
};
using EntryPtr = std::shared_ptr<Entry>;

struct Plan {
  std::string kind = "native";  // native | exact | append | synthesis
  double predicted_s = 0, native_s = 0, plan_s = 0;
  double error_estimate = 0;    // relative
  std::vector<std::string> steps, rejected;
};

struct Stats {
  std::uint64_t requests = 0, native = 0, exact = 0, append = 0, synthesis = 0;
  std::uint64_t numerical_rejections = 0, invalidated = 0, evicted = 0;
};

class Engine {
 public:
  explicit Engine(Config c) : cfg_(c) {}

  ExprPtr leaf(const at::Tensor& t);
  ExprPtr low_rank(const ExprPtr& base, const ExprPtr& u, const ExprPtr& v, double scale);
  ExprPtr combine(const std::vector<std::pair<double, ExprPtr>>& terms);
  ExprPtr append(const ExprPtr& base, const ExprPtr& rows);

  at::Tensor matmul(const ExprPtr& a, const ExprPtr& b, bool trans_a, bool store);
  Plan explain(const ExprPtr& a, const ExprPtr& b, bool trans_a);
  void set_cost(const std::string& device_and_dtype, DeviceCost c) { cost_[device_and_dtype] = c; }
  void clear();

  const Plan& last_plan() const { return last_; }
  const Stats& stats() const { return stats_; }
  std::size_t stored_bytes() const { return bytes_; }
  std::size_t stored_count() const { return lru_.size(); }

 private:
  struct Weighted { EntryPtr entry; double w; };
  struct Synthesis {
    std::vector<Weighted> sources;                            // stored results
    std::vector<std::pair<double, LeafPtr>> fresh;            // op(A) @ leaf still to compute
    std::vector<LowRankTerm> low_rank;                        // (op(A) @ u) @ v.T
    double cost = 0;
  };

  Request checked(const ExprPtr& a, const ExprPtr& b, bool trans_a) const;
  DeviceCost cost_for(const Request&) const;
  double mm_cost(const DeviceCost&, double m, double n, double p) const;
  double axpy_cost(const DeviceCost&, double rows, double cols, int inputs) const;
  double native_cost(const Request&) const;
  double synthesis_cost(const Request&, const Synthesis&) const;

  std::optional<Synthesis> best_synthesis(const Request&, const std::string& left_key);
  std::vector<EntryPtr> entries_for(const std::string& left_key);
  EntryPtr find(const std::string& key);
  EntryPtr put(const Request&, const std::string& key, const at::Tensor&, double abs_error);
  void erase(const EntryPtr&);

  std::pair<at::Tensor, double> compute(const Request&, bool store, Plan&);
  std::pair<at::Tensor, double> run_native(const Request&);
  std::optional<std::pair<at::Tensor, double>> run_synthesis(const Request&, const Synthesis&, const std::string& left_key, Plan&);
  void warm_norms(const std::vector<LeafPtr>&) const;
  at::Tensor materialize(const Expr&) const;
  double norm(const LeafPtr&) const;
  double norm_bound(const Expr&) const;
  double inner(const EntryPtr&, const EntryPtr&);

  Config cfg_;
  std::map<std::string, DeviceCost> cost_;  // "cpu:float32", "cuda:float32", ...
  struct TensorKey {
    const void* impl; std::int64_t offset; std::vector<std::int64_t> shape, strides; std::uint32_t version;
    auto operator<=>(const TensorKey&) const = default;
  };
  std::map<TensorKey, std::weak_ptr<const Leaf>> leaves_;
  std::list<EntryPtr> lru_;  // front = most recent
  std::map<std::string, std::list<EntryPtr>::iterator> by_key_;
  std::map<std::pair<std::uint64_t, std::uint64_t>, double> inner_;  // <C_i, C_j> of stored results
  std::set<std::string> seen_;  // synthesized requests, stored on their second appearance
  std::size_t bytes_ = 0;
  std::uint64_t next_ = 1;
  Plan last_;
  Stats stats_;
};

}  // namespace cf

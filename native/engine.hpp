// ComputeFabric synthesis runtime (EXP-02), with ownership rules and automatic discovery (EXP-03).
//
// Request:  C = op(A) @ B, op = identity or transpose.
// B may be  sum_i c_i B_i + sum_j d_j U_j V_j^T, and A / B may be row-appended tensors.
// Discovery (discover.cpp) additionally describes A and B as selections of rows of observed tensors.
// The planner picks the cheapest admissible way to get C from tensors and stored results.
#pragma once

#include "store.hpp"

#include <ATen/ATen.h>
#include <c10/core/TensorImpl.h>

#include <compare>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace cf {

using LeafId = std::uint64_t;
using WeakStorage = c10::weak_intrusive_ptr<c10::StorageImpl>;  // while one exists, the storage's address is not reused

struct EngineError : std::runtime_error { using std::runtime_error::runtime_error; };

// ---- typed IR ---------------------------------------------------------------
// Immutable. A Leaf is one tensor at one version; identity never needs its contents.

// What a leaf contains, whichever process or device holds it. Filled on demand, because it costs a hash of every byte.
struct Leaf;
struct Content {
  std::vector<Id> rows;
  Id id;
  mutable std::weak_ptr<const Leaf> origin;  // the CPU tensor this was moved from, cheaper to hash
};

// Declared leaves (Fabric.matrix) own a reference to their tensor. Observed leaves only watch the storage,
// so observing a program does not keep its temporaries alive; get() is undefined once the data is gone.
struct Leaf {
  LeafId id;
  mutable at::Tensor tensor;
  std::uint32_t version;     // PyTorch's in-place counter at registration
  mutable double norm = -1;  // Frobenius norm, computed on first use
  bool owned = false;        // a private copy nobody else can reach
  std::int64_t rows = 0, cols = 0, offset = 0, row_base = 0;  // row_base numbers rows across all leaves
  std::vector<std::int64_t> strides;
  at::ScalarType dtype = at::kFloat;
  c10::VariableVersion counter{c10::VariableVersion::DISABLED};
  WeakStorage storage{c10::intrusive_ptr<c10::StorageImpl>()};
  mutable std::shared_ptr<const Leaf> twin;  // the same data transposed
  mutable std::shared_ptr<Content> content;
  bool ghost = false;  // known only from the persistent history; data, if any, comes from fetch (all rows, or some)
  std::function<at::Tensor(const std::vector<std::int64_t>*)> fetch;
  mutable bool revoked = false;  // an alias that bypasses the counter was handed out

  bool intact() const;
  at::Tensor get() const;  // the registered contents, or undefined if they no longer exist
  void pin() const { if (!tensor.defined()) tensor = get(); }
};
// False once NumPy has seen the storage: PyTorch then marks it as not resizable, and writes stop being counted.
bool counted(const at::Tensor& t);
using LeafPtr = std::shared_ptr<const Leaf>;

struct LowRankTerm { double coeff; LeafPtr u, v; };  // coeff * u @ v.T

// Normal form of a "sum" matrix. Terms are keyed by leaf, so equal expressions compare equal
// whatever order they were written in.
struct SumExpr {
  std::map<LeafId, std::pair<double, LeafPtr>> dense;
  std::map<std::pair<LeafId, LeafId>, LowRankTerm> low_rank;
};
struct AppendExpr { std::vector<LeafPtr> blocks; };  // rows stacked in order

// Rows selected from observed tensors, in order, with an optional column-wise affine map:
//   row k = source_row(ids[k]) * scale + shift
struct RowsExpr {
  std::vector<LeafPtr> srcs;  // ascending row_base
  std::shared_ptr<const std::vector<std::int64_t>> ids;
  std::uint64_t h1 = 0, h2 = 0;  // 128-bit digest of ids, for keys
  at::Tensor scale, shift;       // undefined means 1 and 0
  std::uint64_t affine = 0;      // identity of (scale, shift); 0 means none
};

struct Expr {
  std::int64_t rows, cols;
  at::ScalarType dtype;
  at::Device device;
  std::variant<SumExpr, AppendExpr, RowsExpr> node;

  bool is_leaf() const;
  LeafPtr leaf() const;  // only when is_leaf()
  std::vector<LeafPtr> leaves() const;
  std::string signature() const;  // canonical text, exact coefficients
};
using ExprPtr = std::shared_ptr<const Expr>;

struct Request {
  ExprPtr a, b;
  bool trans_a;
  at::Tensor av, bv;  // the operands themselves, when the caller already has them (never kept in the registry)
};

// ---- cost model ---------------------------------------------------------------
// seconds = fixed + flops * per_flop + bytes * per_byte, fitted per device and dtype by calibrate.py.

struct DeviceCost {
  double mm_fixed = 2e-6, mm_per_flop = 5e-12, mm_per_byte = 1e-10;
  double axpy_fixed = 2e-6, axpy_per_byte = 1e-10;
  double check = 0;  // fixed cost of planning plus the accuracy check, measured on the engine itself
};

struct IoCost {  // seconds per byte, and per file
  double hash = 5e-11, read = 4e-10, write = 1e-9, transfer = 1.5e-10, open = 1e-3;
};

struct Config {
  double tolerance = 1e-5;       // largest accepted relative Frobenius error estimate
  double max_slowdown = 0.10;    // extra time allowed on a miss to leave a reusable base result behind
  double min_gain = 0.05;        // reuse must be predicted at least this much faster than native
  std::size_t budget_bytes = std::size_t{2} << 30;
  int max_candidates = 8;
  bool copy_inputs = false;      // isolated ownership: private copies of inputs, costs memory
  double min_work = 2e-5;        // discovery ignores products predicted to take less than this many seconds
  bool copy_outputs = false;     // never hand out a tensor that the registry also holds
};

// How often each source row takes part in  sum_k x_k y_k^T. Lets sums over different rows be added and subtracted.
struct RowPairs {
  struct Part { LeafPtr x, y; std::vector<std::int16_t> n; };
  std::map<std::pair<LeafId, LeafId>, Part> parts;
  std::int64_t total = 0;
};

// Products of centred data are stored relative to a provisional mean shared by related selections. Their true
// means differ from it only slightly, so correcting for that cancels almost nothing.
struct Center { std::uint64_t id; at::Tensor a, b; };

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
  std::shared_ptr<const RowPairs> pairs = nullptr;
  std::shared_ptr<const Center> center = nullptr;  // set: result is (A - 1 a^T)^T (B - 1 b^T), not A^T B
  at::Tensor lazy = {};   // values from which abs_error is computed on first use, so storing never stalls a GPU
  StoredPtr stored = nullptr;  // from the persistent history; result stays undefined until needed
  bool direct = false;    // came straight from a native product, so every row is as accurate as a native one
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
  std::uint64_t rows = 0, declined = 0, unprofitable = 0, readbacks = 0, index_transfers = 0;
  std::uint64_t snapshots = 0, snapshot_bytes = 0, verified_bytes = 0;
  double flops_native = 0, flops_done = 0;  // products requested through discovery, and those actually executed
  double discovery_s = 0;
  // persistent history
  std::uint64_t recalled = 0, fetched = 0, remembered = 0, not_kept = 0, hashed_bytes = 0;
  double hash_s = 0, recall_s = 0, remember_s = 0;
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

  // Discovery. note_* record how an already computed tensor relates to others; they never change results.
  // auto_matmul returns nothing when the caller should simply run the product itself.
  std::optional<at::Tensor> auto_matmul(const at::Tensor& a, const at::Tensor& b);
  void note_copy(const at::Tensor& out, const ExprPtr& in);
  void note_combine(const at::Tensor& out, const ExprPtr& a, double ca, const ExprPtr& b, double cb);
  void note_product(const at::Tensor& out, const at::Tensor& a, const at::Tensor& b);
  void note_affine(const at::Tensor& out, const ExprPtr& in, const at::Tensor& scale, const at::Tensor& shift);
  void note_select(const at::Tensor& out, const ExprPtr& in, const at::Tensor& index);
  void note_cat(const at::Tensor& out, const std::vector<ExprPtr>& in);
  void touch(const at::Tensor& t);
  ExprPtr describe(const at::Tensor& t);  // what is known about a tensor's contents
  void distrust(const at::Tensor& t);     // a hidden alias exists: rely on copies from now on

  // Persistent history (history.cpp).
  void attach(const std::string& dir, std::size_t budget, bool keep_rows, std::string made_on, IoCost io);
  void note_moved(const at::Tensor& out, const ExprPtr& in);
  std::size_t forget(const at::Tensor& t);
  Store* store() const { return store_.get(); }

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

  struct Record {
    std::int64_t offset; std::vector<std::int64_t> shape, strides; std::uint32_t version;
    ExprPtr expr; LeafPtr leaf; at::Tensor copy;  // leaf: this tensor as an opaque input; copy: contents to compare against when the counter cannot be trusted
  };
  struct Slot { WeakStorage storage{c10::intrusive_ptr<c10::StorageImpl>()}; std::vector<Record> records; bool distrusted = false; };
  struct Oriented { ExprPtr expr; bool trans; };

  Record* lookup(const at::Tensor& t);
  Record* record(const at::Tensor& t, ExprPtr e, LeafPtr l);
  LeafPtr observe(const at::Tensor& t);
  ExprPtr known(const at::Tensor& t);  // recorded expression, or rows of a recorded tensor that t is a view of
  ExprPtr transposed(const ExprPtr& e);
  Oriented resolve(const at::Tensor& t);
  ExprPtr rows_expr(RowsExpr r, std::int64_t cols, at::ScalarType dtype, at::Device device);
  std::optional<RowsExpr> as_rows(const ExprPtr& e);
  std::optional<at::Tensor> run_gram(const Request&, const RowsExpr&, const RowsExpr&, const std::string& key, bool keep, Plan&);
  std::optional<at::Tensor> run_covered(const Request&, const std::string& key, bool keep, Plan&);
  const Content* content(const LeafPtr& l);
  double hash_cost(const std::vector<LeafPtr>&) const;
  std::optional<Operand> portable(const ExprPtr& e, bool as_matrix);
  LeafPtr ghost(std::int64_t rows, std::int64_t cols, at::ScalarType dtype);
  void recall(const Request&, double native_s);
  bool fetch(const EntryPtr&);
  double fetch_cost(const EntryPtr&) const;
  void remember(const Plan&);
  void keep_matrix(const LeafPtr& l);
  bool admit(const Request&);
  void hit() { credit_ = std::min(16, credit_ + 4); lefts_[left_now_] = 0; }
  void settle(const EntryPtr&);
  void sweep();
  double item(const at::Tensor& t) const { ++stats_.readbacks; return t.item<double>(); }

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
  double left_norm(const Request&) const;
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
  std::unordered_map<const void*, Slot> slots_;
  std::unordered_map<std::string, int> lefts_;  // left operands met before, and how often storing for them was in vain
  std::string left_now_;
  int credit_ = 16;
  std::uint64_t since_sweep_ = 0;
  std::int64_t next_row_ = 0;
  std::unique_ptr<Store> store_;
  bool keep_rows_ = true;
  std::string made_on_;
  IoCost io_;
  int lookups_ = 8;  // hashing operands that match nothing on disk is wasted; stop after a few in a row
  std::set<std::string> recalled_;  // operands already looked up in the store
  std::vector<EntryPtr> fresh_;     // stored in memory during this request
  std::map<std::pair<Id, Id>, std::shared_ptr<const Center>> centers_;
  Plan last_;
  mutable Stats stats_;
};

}  // namespace cf

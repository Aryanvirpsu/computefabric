#include "internal.hpp"

#include <c10/core/GradMode.h>
#include <c10/core/InferenceMode.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>

namespace cf {
namespace {

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::string coeff_text(double c) { return std::format("{:x}", std::bit_cast<std::uint64_t>(c)); }

// Solves min |M w - t| for a handful of columns by normal equations with pivoting.
// Returns nothing if the columns are nearly dependent, which would mean huge, cancelling weights.
std::optional<std::vector<double>> small_lstsq(const std::vector<std::vector<double>>& cols, const std::vector<double>& t) {
  const int k = static_cast<int>(cols.size());
  std::vector<std::vector<double>> g(k, std::vector<double>(k + 1));
  auto dot = [](const auto& x, const auto& y) { double s = 0; for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * y[i]; return s; };
  double scale = 0;
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) g[i][j] = dot(cols[i], cols[j]);
    g[i][k] = dot(cols[i], t);
    scale = std::max(scale, g[i][i]);
  }
  for (int c = 0; c < k; ++c) {
    int piv = c;
    for (int r = c + 1; r < k; ++r) if (std::abs(g[r][c]) > std::abs(g[piv][c])) piv = r;
    if (std::abs(g[piv][c]) <= 1e-9 * scale) return std::nullopt;
    std::swap(g[c], g[piv]);
    for (int r = 0; r < k; ++r) {
      if (r == c) continue;
      const double f = g[r][c] / g[c][c];
      for (int j = c; j <= k; ++j) g[r][j] -= f * g[c][j];
    }
  }
  std::vector<double> w(k);
  for (int i = 0; i < k; ++i) w[i] = g[i][k] / g[i][i];
  return w;
}

at::Tensor apply_left(const at::Tensor& a, const at::Tensor& b, bool trans_a) { return at::mm(trans_a ? a.t() : a, b); }

}  // namespace

bool counted(const at::Tensor& t) { return !t.is_inference() && t.storage().unsafeGetStorageImpl()->resizable(); }

bool Leaf::intact() const {
  if (ghost) return static_cast<bool>(fetch);
  if (owned) return true;
  if (revoked) return false;
  if (tensor.defined()) return tensor.unsafeGetTensorImpl()->version_counter().current_version() == version && counted(tensor);
  auto s = storage.lock();
  return s && s->resizable() && counter.current_version() == version;
}

at::Tensor Leaf::get() const {
  if (!intact()) return {};
  if (ghost) return tensor.defined() ? tensor : fetch(nullptr);
  if (tensor.defined()) return tensor;
  c10::Storage s(storage.lock());
  at::Tensor t = at::empty({0}, at::TensorOptions(dtype).device(s.device()));
  t.set_(s, offset, {rows, cols}, strides);
  t.unsafeGetTensorImpl()->set_version_counter(counter);
  return t;
}

ExprPtr leaf_expr(const LeafPtr& l, const at::Device& d) {
  SumExpr s;
  s.dense.emplace(l->id, std::pair{1.0, l});
  return std::make_shared<Expr>(Expr{l->rows, l->cols, l->dtype, d, std::move(s)});
}

LeafPtr make_leaf(LeafId id, const at::Tensor& t, bool owned) {
  auto l = std::make_shared<Leaf>();
  l->id = id;
  l->tensor = t;
  l->version = t.unsafeGetTensorImpl()->version_counter().current_version();
  l->owned = owned;
  l->rows = t.size(0); l->cols = t.size(1); l->offset = t.storage_offset();
  l->strides = t.strides().vec();
  l->dtype = t.scalar_type();
  return l;
}

std::string left_signature(const Request& r) { return (r.trans_a ? "T|" : "N|") + r.a->signature(); }

// ---- IR ---------------------------------------------------------------------------

bool Expr::is_leaf() const {
  if (auto* s = std::get_if<SumExpr>(&node))
    return s->low_rank.empty() && s->dense.size() == 1 && s->dense.begin()->second.first == 1.0;
  return false;
}
LeafPtr Expr::leaf() const { return std::get<SumExpr>(node).dense.begin()->second.second; }

std::vector<LeafPtr> Expr::leaves() const {
  std::vector<LeafPtr> out;
  if (auto* s = std::get_if<SumExpr>(&node)) {
    for (auto& [_, t] : s->dense) out.push_back(t.second);
    for (auto& [_, t] : s->low_rank) { out.push_back(t.u); out.push_back(t.v); }
  } else if (auto* a = std::get_if<AppendExpr>(&node)) {
    out = a->blocks;
  } else {
    out = std::get<RowsExpr>(node).srcs;
  }
  return out;
}

std::string Expr::signature() const {
  std::string s;
  if (auto* sum = std::get_if<SumExpr>(&node)) {
    s = "S";
    for (auto& [id, t] : sum->dense) s += std::format("+{}*{}", coeff_text(t.first), id);
    for (auto& [ids, t] : sum->low_rank) s += std::format("+{}*{}.{}", coeff_text(t.coeff), ids.first, ids.second);
  } else if (auto* r = std::get_if<RowsExpr>(&node)) {
    s = std::format("W{:x}.{:x}.{}.{}", r->h1, r->h2, r->ids->size(), r->affine);
  } else {
    s = "R";
    for (auto& b : std::get<AppendExpr>(node).blocks) s += std::format("/{}", b->id);
  }
  return s;
}

bool Entry::intact() const {
  if (!result.defined()) return stored != nullptr;
  if (!result.storage().unsafeGetStorageImpl()->resizable()) return false;  // exported to NumPy
  return result.unsafeGetTensorImpl()->version_counter().current_version() == version;
}

ExprPtr Engine::leaf(const at::Tensor& input) {
  c10::InferenceMode normal(false);
  at::Tensor t = input.detach();  // shares storage and version counter; drops autograd history
  if (t.dim() != 2) throw EngineError("only 2-D tensors are supported");
  if (t.scalar_type() != at::kFloat && t.scalar_type() != at::kDouble) throw EngineError("only float32 and float64 are supported");
  if (t.layout() != at::kStrided) throw EngineError("only dense tensors are supported");
  // NumPy can write to this storage unseen, so the only safe thing to keep is a copy.
  const bool copy = cfg_.copy_inputs || (!t.is_inference() && !counted(t));
  if (t.is_inference() && !copy)
    throw EngineError("inference tensors have no version counter; use copy_inputs=True");
  const auto ver = t.is_inference() ? 0u : t.unsafeGetTensorImpl()->version_counter().current_version();
  TensorKey key{t.storage().unsafeGetStorageImpl(), t.storage_offset(), t.sizes().vec(), t.strides().vec(), ver};
  if (!copy) {
    if (auto it = leaves_.find(key); it != leaves_.end()) {
      // An alias made with .data has its own counter, so also ask the original whether it changed.
      // Writes made only through such an alias stay invisible: see docs/LIMITATIONS.md.
      if (auto l = it->second.lock(); l && l->intact()) return leaf_expr(l, t.device());
    }
  } else {
    t = t.clone();
    ++stats_.snapshots;
    stats_.snapshot_bytes += t.nbytes();
  }
  auto l = make_leaf(next_++, t, copy);
  if (!copy) {
    if (leaves_.size() > 4096) std::erase_if(leaves_, [](auto& kv) { return kv.second.expired(); });
    leaves_[key] = l;
  }
  return leaf_expr(l, t.device());
}

ExprPtr Engine::combine(const std::vector<std::pair<double, ExprPtr>>& terms) {
  if (terms.empty()) throw EngineError("combine needs at least one term");
  const Expr& first = *terms[0].second;
  SumExpr out;
  for (auto& [c, e] : terms) {
    if (!std::isfinite(c)) throw EngineError("coefficients must be finite");
    if (e->rows != first.rows || e->cols != first.cols) throw EngineError("combine: shapes differ");
    if (e->dtype != first.dtype || e->device != first.device) throw EngineError("combine: dtypes or devices differ");
    auto* s = std::get_if<SumExpr>(&e->node);
    if (!s) throw EngineError("combine: appended tensors are not supported");
    for (auto& [id, t] : s->dense) {
      auto [it, fresh] = out.dense.try_emplace(id, 0.0, t.second);
      it->second.first += c * t.first;
    }
    for (auto& [id, t] : s->low_rank) {
      auto [it, fresh] = out.low_rank.try_emplace(id, LowRankTerm{0.0, t.u, t.v});
      it->second.coeff += c * t.coeff;
    }
  }
  std::erase_if(out.dense, [](auto& kv) { return kv.second.first == 0.0; });
  std::erase_if(out.low_rank, [](auto& kv) { return kv.second.coeff == 0.0; });
  if (out.dense.empty() && out.low_rank.empty()) throw EngineError("combine: expression cancels to zero");
  return std::make_shared<Expr>(Expr{first.rows, first.cols, first.dtype, first.device, std::move(out)});
}

ExprPtr Engine::low_rank(const ExprPtr& base, const ExprPtr& u, const ExprPtr& v, double scale) {
  if (!u->is_leaf() || !v->is_leaf()) throw EngineError("low_rank: U and V must be plain tensors");
  if (u->rows != base->rows || v->rows != base->cols || u->cols != v->cols) throw EngineError("low_rank: shapes differ");
  if (u->dtype != base->dtype || v->dtype != base->dtype || u->device != base->device || v->device != base->device)
    throw EngineError("low_rank: dtypes or devices differ");
  if (scale == 0.0) return base;
  SumExpr delta;
  auto ul = u->leaf(), vl = v->leaf();
  ul->pin(); vl->pin();  // small, and needed to correct later requests
  delta.low_rank.emplace(std::pair{ul->id, vl->id}, LowRankTerm{scale, ul, vl});
  auto d = std::make_shared<Expr>(Expr{base->rows, base->cols, base->dtype, base->device, std::move(delta)});
  return combine({{1.0, base}, {1.0, d}});
}

ExprPtr Engine::append(const ExprPtr& base, const ExprPtr& rows) {
  if (!rows->is_leaf()) throw EngineError("append: new rows must be a plain tensor");
  if (base->cols != rows->cols || base->dtype != rows->dtype || base->device != rows->device)
    throw EngineError("append: columns, dtypes or devices differ");
  AppendExpr out;
  if (auto* a = std::get_if<AppendExpr>(&base->node)) out = *a;
  else if (base->is_leaf()) out.blocks = {base->leaf()};
  else throw EngineError("append: base must be a plain or appended tensor");
  out.blocks.push_back(rows->leaf());
  return std::make_shared<Expr>(Expr{base->rows + rows->rows, base->cols, base->dtype, base->device, std::move(out)});
}

at::Tensor Engine::materialize(const Expr& e) const {
  if (e.is_leaf()) return e.leaf()->get();
  if (std::holds_alternative<RowsExpr>(e.node)) throw EngineError("internal: selected rows have no stored form");
  if (auto* a = std::get_if<AppendExpr>(&e.node)) {
    std::vector<at::Tensor> ts;
    for (auto& b : a->blocks) ts.push_back(b->tensor);
    return at::cat(ts, 0);
  }
  auto& s = std::get<SumExpr>(e.node);
  at::Tensor out;
  for (auto& [_, t] : s.dense) out = out.defined() ? out.add_(t.second->tensor, t.first) : t.second->tensor * t.first;
  for (auto& [_, t] : s.low_rank)
    out = out.defined() ? out.addmm_(t.u->tensor, t.v->tensor.t(), 1, t.coeff) : at::mm(t.u->tensor, t.v->tensor.t()).mul_(t.coeff);
  return out;
}

// ---- costs -------------------------------------------------------------------------

DeviceCost Engine::cost_for(const Request& r) const {
  const std::string dev = r.a->device.is_cuda() ? "cuda" : "cpu";
  const bool wide = r.a->dtype == at::kDouble;
  if (auto it = cost_.find(dev + (wide ? ":float64" : ":float32")); it != cost_.end()) return it->second;
  DeviceCost c;
  if (auto it = cost_.find(dev + ":float32"); it != cost_.end()) c = it->second;
  if (wide) { c.mm_per_flop *= 2; c.mm_per_byte *= 2; c.axpy_per_byte *= 2; }
  return c;
}
double Engine::mm_cost(const DeviceCost& c, double m, double n, double p) const {
  return c.mm_fixed + 2 * m * n * p * c.mm_per_flop + 4 * (m * n + n * p + m * p) * c.mm_per_byte;
}
double Engine::axpy_cost(const DeviceCost& c, double rows, double cols, int inputs) const {
  return c.axpy_fixed + 4 * rows * cols * (inputs + 1) * c.axpy_per_byte;
}

double Engine::native_cost(const Request& r) const {
  const auto c = cost_for(r);
  const double n = r.trans_a ? r.a->rows : r.a->cols, m = r.trans_a ? r.a->cols : r.a->rows;
  double t = mm_cost(c, m, n, r.b->cols);
  if (r.av.defined()) return t;  // operands already formed
  auto form = [&](const Expr& e) {
    if (e.is_leaf()) return 0.0;
    if (std::holds_alternative<AppendExpr>(e.node)) return axpy_cost(c, e.rows, e.cols, 1);
    auto& s = std::get<SumExpr>(e.node);
    double x = axpy_cost(c, e.rows, e.cols, 1) * s.dense.size();
    for (auto& [_, l] : s.low_rank) x += mm_cost(c, e.rows, l.u->tensor.size(1), e.cols);
    return x;
  };
  return t + form(*r.a) + (r.b == r.a ? 0.0 : form(*r.b));
}

double Engine::synthesis_cost(const Request& r, const Synthesis& s) const {
  const auto c = cost_for(r);
  const double n = r.trans_a ? r.a->rows : r.a->cols, m = r.trans_a ? r.a->cols : r.a->rows, p = r.b->cols;
  double t = c.check;
  for (auto& f : s.fresh) if (!f.second->intact()) return std::numeric_limits<double>::infinity();
  for (auto& l : s.low_rank) if (!l.u->intact() || !l.v->intact()) return std::numeric_limits<double>::infinity();
  t += s.sources.size() * axpy_cost(c, m, p, 1);
  for (auto& x : s.sources) t += fetch_cost(x.entry);
  for (auto& f : s.fresh) { (void)f; t += mm_cost(c, m, n, p) + axpy_cost(c, m, p, 1); }
  for (auto& l : s.low_rank) {
    const double k = static_cast<double>(l.u->cols);
    t += mm_cost(c, m, n, k) + mm_cost(c, m, k, p);
  }
  return t;
}

// ---- registry ----------------------------------------------------------------------

EntryPtr Engine::find(const std::string& key) {
  auto it = by_key_.find(key);
  if (it == by_key_.end()) return nullptr;
  EntryPtr e = *it->second;
  if (!e->intact()) {  // someone wrote into a tensor we handed out
    ++stats_.invalidated;
    erase(e);
    return nullptr;
  }
  lru_.splice(lru_.begin(), lru_, it->second);
  return e;
}

void Engine::erase(const EntryPtr& e) {
  auto it = by_key_.find(e->key);
  if (it == by_key_.end()) return;
  bytes_ -= e->bytes;
  lru_.erase(it->second);
  by_key_.erase(it);
  std::erase_if(inner_, [&](auto& kv) { return kv.first.first == e->id || kv.first.second == e->id; });
}

void Engine::clear() { lru_.clear(); by_key_.clear(); inner_.clear(); leaves_.clear(); seen_.clear(); slots_.clear(); lefts_.clear(); recalled_.clear(); centers_.clear(); fresh_.clear(); credit_ = 16; bytes_ = 0; }

EntryPtr Engine::put(const Request& r, const std::string& key, const at::Tensor& t, double abs_error) {
  const std::size_t bytes = t.nbytes();
  ++since_sweep_;
  if (bytes > cfg_.budget_bytes) return nullptr;
  if (auto old = find(key)) return old;
  while (bytes_ + bytes > cfg_.budget_bytes) { ++stats_.evicted; erase(EntryPtr(lru_.back())); }
  auto e = std::make_shared<Entry>(Entry{next_++, key, left_signature(r), Request{r.a, r.b, r.trans_a, {}, {}}, t,
      t.unsafeGetTensorImpl()->version_counter().current_version(), abs_error, bytes});
  lru_.push_front(e);
  by_key_[key] = lru_.begin();
  bytes_ += bytes;
  if (store_) fresh_.push_back(e);
  return e;
}

std::vector<EntryPtr> Engine::entries_for(const std::string& left_key) {
  std::vector<EntryPtr> out, stale;
  for (auto& e : lru_)
    if (e->left_key == left_key) (e->intact() ? out : stale).push_back(e);
  for (auto& e : stale) { ++stats_.invalidated; erase(e); }
  return out;
}

double Engine::norm(const LeafPtr& l) const {
  if (l->norm < 0) l->norm = item(at::norm(l->get()));
  return l->norm;
}

double Engine::norm_bound(const Expr& e) const {
  double s = 0;
  if (auto* a = std::get_if<AppendExpr>(&e.node)) {
    for (auto& b : a->blocks) s += norm(b) * norm(b);
    return std::sqrt(s);
  }
  auto& sum = std::get<SumExpr>(e.node);
  for (auto& [_, t] : sum.dense) s += std::abs(t.first) * norm(t.second);
  for (auto& [_, t] : sum.low_rank) s += std::abs(t.coeff) * norm(t.u) * norm(t.v);
  return s;
}

double Engine::left_norm(const Request& r) const {
  if (!r.av.defined()) return norm_bound(*r.a);
  if (!r.a->is_leaf()) return item(at::norm(r.av));
  auto l = r.a->leaf();
  if (l->norm < 0) l->norm = item(at::norm(r.av));
  return l->norm;
}

double Engine::inner(const EntryPtr& x, const EntryPtr& y) {
  auto key = std::minmax(x->id, y->id);
  auto it = inner_.find(key);
  if (it != inner_.end()) return it->second;
  double v;
  if (x == y) { v = item(at::norm(x->result)); v *= v; }
  else v = item(at::sum(x->result * y->result));
  return inner_[key] = v;
}

// ---- planning ----------------------------------------------------------------------

// Every stored result with the same left factor is op(A) @ (known combination of leaves). Treat each
// as a coordinate vector over the dense leaves and look for the cheapest way to reach the target:
// stored results, plus fresh products for leaves not reached, plus low-rank corrections.
std::optional<Engine::Synthesis> Engine::best_synthesis(const Request& r, const std::string& left_key) {
  auto* target = std::get_if<SumExpr>(&r.b->node);
  if (!target) return std::nullopt;

  // Collect stored results connected to the target through shared leaves, nearest first: from
  // A(W1+W2) and A W2 one can reach A W1 even though A W2 does not mention W1.
  std::vector<EntryPtr> pool, rest = entries_for(left_key);
  std::map<LeafId, bool> reached;
  for (auto& [id, _] : target->dense) reached[id] = true;
  auto terms = [](const EntryPtr& e) {
    auto& s = std::get<SumExpr>(e->request.b->node);
    return s.dense.size() + s.low_rank.size();
  };
  std::erase_if(rest, [](const EntryPtr& e) { return !std::holds_alternative<SumExpr>(e->request.b->node); });
  for (bool grew = true; grew && !rest.empty();) {
    auto touches = [&](const EntryPtr& e) {
      return std::ranges::any_of(std::get<SumExpr>(e->request.b->node).dense, [&](auto& kv) { return reached.contains(kv.first); });
    };
    auto far = std::stable_partition(rest.begin(), rest.end(), touches);
    std::vector<EntryPtr> near(rest.begin(), far);
    rest.erase(rest.begin(), far);
    grew = !near.empty();
    std::ranges::stable_sort(near, {}, terms);
    for (auto& e : near) {
      for (auto& [id, _] : std::get<SumExpr>(e->request.b->node).dense) reached[id] = true;
      pool.push_back(e);
    }
  }

  auto finish = [&](std::vector<Weighted> src) {
    Synthesis out;
    std::map<LeafId, std::pair<double, LeafPtr>> dense = target->dense;
    std::map<std::pair<LeafId, LeafId>, LowRankTerm> low = target->low_rank;
    double scale = 0;
    for (auto& [_, t] : dense) scale = std::max(scale, std::abs(t.first));
    for (auto& [e, w] : src) {
      auto& s = std::get<SumExpr>(e->request.b->node);
      for (auto& [id, t] : s.dense) dense.try_emplace(id, 0.0, t.second).first->second.first -= w * t.first;
      for (auto& [id, t] : s.low_rank) low.try_emplace(id, LowRankTerm{0.0, t.u, t.v}).first->second.coeff -= w * t.coeff;
    }
    // Coefficients are doubles while tensors are float32 at best, so 1e-12 leftovers are rounding in the solve.
    for (auto& [_, t] : dense) if (std::abs(t.first) > 1e-12 * scale) out.fresh.push_back(t);
    for (auto& [_, t] : low) if (std::abs(t.coeff) > 1e-12 * std::max(scale, 1.0)) out.low_rank.push_back(t);
    out.sources = std::move(src);
    out.cost = synthesis_cost(r, out);
    return out;
  };

  // Plan 1: split the product over the sum. Usable results are looked up, the rest computed.
  std::vector<Weighted> pure;
  for (auto& e : pool) {
    if (!e->request.b->is_leaf()) continue;
    auto it = target->dense.find(e->request.b->leaf()->id);
    if (it != target->dense.end()) pure.push_back({e, it->second.first});
  }
  Synthesis best = finish(pure);

  // Nothing left to compute and at most two copies to add: a search could not recover its own cost.
  if (best.fresh.empty() && best.sources.size() <= 2) return best;

  // Plan 2: subsets of up to three stored results, solved for weights.
  if (static_cast<int>(pool.size()) > cfg_.max_candidates) pool.resize(cfg_.max_candidates);
  auto consider = [&](std::vector<EntryPtr> pick) {
    std::map<LeafId, std::size_t> row;
    for (auto& [id, _] : target->dense) row.try_emplace(id, row.size());
    for (auto& e : pick) for (auto& [id, _] : std::get<SumExpr>(e->request.b->node).dense) row.try_emplace(id, row.size());
    std::vector<double> t(row.size());
    for (auto& [id, v] : target->dense) t[row[id]] = v.first;
    std::vector<std::vector<double>> cols;
    for (auto& e : pick) {
      auto& c = cols.emplace_back(row.size());
      for (auto& [id, v] : std::get<SumExpr>(e->request.b->node).dense) c[row[id]] = v.first;
    }
    auto w = small_lstsq(cols, t);
    if (!w) return;
    std::vector<Weighted> src;
    for (std::size_t i = 0; i < pick.size(); ++i) if (std::abs((*w)[i]) > 1e-12) src.push_back({pick[i], (*w)[i]});
    if (auto s = finish(std::move(src)); s.cost < best.cost) best = std::move(s);
  };
  const int n = static_cast<int>(pool.size());
  for (int i = 0; i < n; ++i) {
    consider({pool[i]});
    for (int j = i + 1; j < n; ++j) {
      consider({pool[i], pool[j]});
      for (int k = j + 1; k < n; ++k) consider({pool[i], pool[j], pool[k]});
    }
  }
  return best;
}

// ---- execution ---------------------------------------------------------------------

std::pair<at::Tensor, double> Engine::run_native(const Request& r) {
  const at::Tensor a = materialize(*r.a);
  const at::Tensor b = r.b == r.a ? a : materialize(*r.b);
  return {apply_left(a, b, r.trans_a), -1.0};  // error filled in lazily: it needs input norms
}

// Reading a scalar off the GPU stalls it, so fetch all missing norms in one transfer.
void Engine::warm_norms(const std::vector<LeafPtr>& ls) const {
  std::vector<LeafPtr> need;
  std::vector<at::Tensor> ns;
  for (auto& l : ls)
    if (l->norm < 0) { need.push_back(l); ns.push_back(at::norm(l->get())); }
  if (need.empty()) return;
  ++stats_.readbacks;
  const at::Tensor v = at::stack(ns).to(at::kCPU, at::kDouble);
  for (std::size_t i = 0; i < need.size(); ++i) need[i]->norm = v[i].item<double>();
}

std::optional<std::pair<at::Tensor, double>> Engine::run_synthesis(const Request& r, const Synthesis& s,
                                                                    const std::string& left_key, Plan& plan) {
  for (auto& x : s.sources) if (!fetch(x.entry)) { plan.rejected.push_back("synthesis: stored data is gone or damaged"); return std::nullopt; }
  for (auto& t : s.low_rank)
    for (auto& l : {t.u, t.v}) if (l->pin(); !l->tensor.defined()) { plan.rejected.push_back("synthesis: a stored factor is gone or damaged"); return std::nullopt; }
  std::vector<LeafPtr> used;
  if (!r.av.defined()) used = r.a->leaves();
  for (auto& f : s.fresh) used.push_back(f.second);
  for (auto& x : s.sources)
    if (settle(x.entry); x.entry->abs_error < 0) for (auto& l : x.entry->request.b->leaves()) used.push_back(l);
  warm_norms(used);

  const double u = unit_roundoff(r.a->dtype), na = left_norm(r);
  const Rounding k{u, r.a->device.is_cuda()};
  const double inner_dim = static_cast<double>(r.b->rows);
  auto too_inaccurate = [&](double err, double size, const char* when) {
    if (err <= cfg_.tolerance * size) return false;  // written so that NaN counts as inaccurate
    ++stats_.numerical_rejections;
    plan.rejected.push_back(std::format("synthesis: error estimate {:.2g} exceeds tolerance {}", err / std::max(size, 1e-300), when));
    return true;
  };

  // Stored part: its size follows from cached inner products, whatever the weights.
  double err = 0, stored2 = 0;
  for (auto& x : s.sources) {
    if (x.entry->abs_error < 0)
      x.entry->abs_error = product_error(k, std::sqrt(inner(x.entry, x.entry)), na, norm_bound(*x.entry->request.b), inner_dim);
    err += std::abs(x.w) * (x.entry->abs_error + kAdd * u * std::sqrt(inner(x.entry, x.entry)));
    for (auto& y : s.sources) stored2 += x.w * y.w * inner(x.entry, y.entry);
  }
  double size = std::sqrt(std::max(0.0, stored2));
  if (s.fresh.empty() && s.low_rank.empty() && too_inaccurate(err, size, "before execution")) return std::nullopt;

  const at::Tensor a = r.av.defined() ? r.av : materialize(*r.a);
  const at::Tensor left = r.trans_a ? a.t() : a;
  std::vector<at::Tensor> measured;  // tensors whose norms the check needs, read back in one transfer
  std::vector<std::pair<at::Tensor, double>> parts;
  for (auto& x : s.sources) parts.emplace_back(x.entry->result, x.w);
  std::vector<EntryPtr> added;
  const double outer = static_cast<double>(left.size(0));
  for (auto& [c, l] : s.fresh) {
    parts.emplace_back(at::mm(left, l->get()), c);
    measured.push_back(parts.back().first);
    stats_.flops_done += 2 * outer * inner_dim * static_cast<double>(l->cols);
    const Request sub{r.a, leaf_expr(l, r.a->device), r.trans_a};
    added.push_back(put(sub, left_key + "@" + sub.b->signature(), parts.back().first, -1.0));
    plan.steps.push_back(std::format("compute and store op(A) @ leaf {}", l->id));
  }
  std::vector<at::Tensor> au;
  for (auto& t : s.low_rank) {
    stats_.flops_done += 2 * static_cast<double>(t.u->cols) * outer * (inner_dim + static_cast<double>(r.b->cols));
    au.push_back(at::mm(left, t.u->tensor));
    measured.push_back(au.back());
    measured.push_back(t.u->tensor);
    measured.push_back(t.v->tensor);
  }

  // Parts are, or have just become, stored results: never write into them.
  at::Tensor out;
  std::size_t next = 0;
  if (parts.size() == 1 && !au.empty()) {  // common case: one pass over the output
    out = at::addmm(parts[0].first, au[0], s.low_rank[0].v->tensor.t(), parts[0].second, s.low_rank[0].coeff);
    next = 1;
  } else if (!parts.empty()) {
    out = parts[0].first * parts[0].second;
    for (std::size_t i = 1; i < parts.size(); ++i) out.add_(parts[i].first, parts[i].second);
  }
  for (; next < au.size(); ++next) {
    const auto& t = s.low_rank[next];
    out = out.defined() ? out.addmm_(au[next], t.v->tensor.t(), 1, t.coeff) : at::mm(au[next], t.v->tensor.t()).mul_(t.coeff);
  }

  double others = 0;
  if (!measured.empty()) {
    ++stats_.readbacks;
    const at::Tensor vals = at::stack(at::_foreach_norm(measured)).to(at::kCPU, at::kDouble);
    const double* v = vals.const_data_ptr<double>();
    for (std::size_t i = 0; i < s.fresh.size(); ++i) {
      auto& [c, l] = s.fresh[i];
      const double part = *v++, e = product_error(k, part, na, norm(l), inner_dim);
      if (added[i] && added[i]->abs_error < 0) added[i]->abs_error = e;
      err += std::abs(c) * (e + kAdd * u * part);
      others += std::abs(c) * part;
    }
    for (auto& t : s.low_rank) {
      const double nau = v[0], nu = v[1], nv = v[2], rank = static_cast<double>(t.u->tensor.size(1));
      v += 3;
      t.u->norm = nu;
      t.v->norm = nv;
      const double part = nau * nv / std::sqrt(rank);  // typical size of (A U) V^T; nau * nv is the hard limit
      // Rounding made in A U is carried through V^T, then the second product and the addition round again.
      err += std::abs(t.coeff) * (product_error(k, nau, na, nu, inner_dim) * nv / std::sqrt(rank) + (kMatmul + kAdd) * u * part);
      others += std::abs(t.coeff) * nau * nv;
    }
  }
  // Corrections may cancel the stored part. If the triangle inequality cannot rule that out, measure.
  size -= others;
  if (!(size > 0) || !(err <= cfg_.tolerance * size)) size = item(at::norm(out));
  if (too_inaccurate(err, size, "after execution")) return std::nullopt;
  plan.error_estimate = err / size;
  for (auto& x : s.sources) plan.steps.push_back(std::format("{:.6g} * stored result {}", x.w, x.entry->id));
  for (auto& l : s.low_rank) plan.steps.push_back(std::format("{:.6g} * rank-{} correction", l.coeff, l.u->tensor.size(1)));
  return std::pair{out, err};
}

std::pair<at::Tensor, double> Engine::compute(const Request& r, bool store, Plan& plan) {
  const auto t0 = Clock::now();
  const std::string left_key = left_signature(r), key = left_key + "@" + r.b->signature();
  plan.native_s = native_cost(r);
  if (auto hit = find(key)) {
    plan.kind = "exact";
    plan.steps.push_back(std::format("stored result {}", hit->id));
    plan.plan_s += since(t0);
    return {hit->result, hit->abs_error};
  }

  // Appended rows. op = identity: stack the new rows' product. op = transpose: add it.
  auto* aa = std::get_if<AppendExpr>(&r.a->node);
  auto* bb = std::get_if<AppendExpr>(&r.b->node);
  if (aa && (!r.trans_a || bb)) {
    auto prefix = [](const AppendExpr& e, std::size_t n) -> ExprPtr {
      if (n == 1) return leaf_expr(e.blocks[0], e.blocks[0]->tensor.device());
      AppendExpr p{{e.blocks.begin(), e.blocks.begin() + n}};
      std::int64_t rows = 0;
      for (auto& b : p.blocks) rows += b->tensor.size(0);
      auto& t = p.blocks[0]->tensor;
      return std::make_shared<Expr>(Expr{rows, t.size(1), t.scalar_type(), t.device(), std::move(p)});
    };
    bool aligned = !r.trans_a || bb->blocks.size() == aa->blocks.size();
    if (r.trans_a && aligned)
      for (std::size_t i = 0; i < aa->blocks.size(); ++i)
        aligned &= aa->blocks[i]->tensor.size(0) == bb->blocks[i]->tensor.size(0);
    const auto c = cost_for(r);
    for (std::size_t n = aa->blocks.size() - 1; aligned && n >= 1; --n) {
      Request old{prefix(*aa, n), r.trans_a ? (r.b == r.a ? nullptr : prefix(*bb, n)) : r.b, r.trans_a};
      if (!old.b) old.b = old.a;
      auto hit = find(left_signature(old) + "@" + old.b->signature());
      if (!hit) continue;
      double cost = c.check + axpy_cost(c, hit->result.size(0), hit->result.size(1), 1);
      for (std::size_t i = n; i < aa->blocks.size(); ++i) {
        auto& x = aa->blocks[i]->tensor;
        cost += r.trans_a ? mm_cost(c, x.size(1), x.size(0), r.b->cols) + axpy_cost(c, x.size(1), r.b->cols, 1)
                          : mm_cost(c, x.size(0), x.size(1), r.b->cols);
      }
      if (cost > (1 - cfg_.min_gain) * plan.native_s) {
        plan.rejected.push_back("append: not predicted to be faster");
        break;
      }
      plan.plan_s += since(t0);
      std::vector<at::Tensor> parts{hit->result};
      const at::Tensor right = r.trans_a ? at::Tensor() : materialize(*r.b);
      at::Tensor out;
      for (std::size_t i = n; i < aa->blocks.size(); ++i) {
        const at::Tensor x = aa->blocks[i]->tensor;
        if (!r.trans_a) { parts.push_back(at::mm(x, right)); continue; }
        const at::Tensor y = bb->blocks[i]->tensor;
        out = out.defined() ? out.addmm_(x.t(), y) : at::addmm(hit->result, x.t(), y);
      }
      if (!r.trans_a) out = at::cat(parts, 0);
      double size2 = 0;  // stacked rows: the stored part's norm is already known
      if (r.trans_a) size2 = std::pow(at::norm(out).item<double>(), 2);
      else {
        size2 = inner(hit, hit);
        for (std::size_t i = 1; i < parts.size(); ++i) size2 += std::pow(at::norm(parts[i]).item<double>(), 2);
      }
      const double size = std::sqrt(size2), u = unit_roundoff(r.a->dtype);
      const Rounding k{u, r.a->device.is_cuda()};
      if (hit->abs_error < 0)
        hit->abs_error = product_error(k, std::sqrt(inner(hit, hit)), norm_bound(*old.a), norm_bound(*old.b), static_cast<double>(old.b->rows));
      // Each append rounds independently, so errors along a chain add in quadrature.
      double err2 = std::pow(hit->abs_error, 2) + (r.trans_a ? std::pow(kAdd * u * size, 2) : 0.0);
      for (std::size_t i = n; i < aa->blocks.size(); ++i) {
        const double rows = static_cast<double>(aa->blocks[i]->tensor.size(0));
        const double inner_dim = r.trans_a ? rows : static_cast<double>(r.b->rows);
        const double nb = r.trans_a ? norm(bb->blocks[i]) : norm_bound(*r.b);
        err2 += std::pow(product_error(k, size * rows / static_cast<double>(r.a->rows), norm(aa->blocks[i]), nb, inner_dim), 2);
      }
      const double err = std::sqrt(err2);
      if (!(err <= cfg_.tolerance * size)) {
        ++stats_.numerical_rejections;
        plan.rejected.push_back("append: error estimate exceeds tolerance");
        break;
      }
      plan.kind = "append";
      plan.predicted_s = cost;
      plan.error_estimate = err / size;
      plan.steps.push_back(std::format("stored result {} plus {} appended block(s)", hit->id, aa->blocks.size() - n));
      if (store)
        if (auto e = put(r, key, out, err)) inner_[{e->id, e->id}] = size2;
      return {out, err};
    }
  }

  if (!bb) {
    auto s = best_synthesis(r, left_key);
    // For a plain B, synthesis with nothing stored is just native execution with extra copying.
    if (s && !(r.b->is_leaf() && s->sources.empty())) {
      // A miss may cost slightly more than native if it leaves behind a base result later requests can use.
      const bool invests = !s->fresh.empty() && s->sources.empty() && store;
      const double limit = plan.native_s * (invests ? 1 + cfg_.max_slowdown : 1 - cfg_.min_gain);
      if (s->cost <= limit) {
        plan.plan_s += since(t0);
        if (auto done = run_synthesis(r, *s, left_key, plan)) {
          plan.kind = "synthesis";
          plan.predicted_s = s->cost;
          // Cheap to rebuild, so keep it only once it has been asked for twice.
          if (seen_.size() > 4096) seen_.clear();
          if (store && !seen_.insert(key).second) put(r, key, done->first, done->second);
          return *done;
        }
      } else {
        plan.rejected.push_back(std::format("synthesis: predicted {:.3g} ms against {:.3g} ms native", s->cost * 1e3, plan.native_s * 1e3));
      }
    }
  }
  plan.kind = "native";
  plan.predicted_s = plan.native_s;
  if (plan.plan_s == 0) plan.plan_s = since(t0);
  auto res = run_native(r);
  if (store) put(r, key, res.first, res.second);
  return res;
}

Request Engine::checked(const ExprPtr& a, const ExprPtr& b, bool trans_a) const {
  if (!a || !b) throw EngineError("missing operand");
  if ((trans_a ? a->rows : a->cols) != b->rows) throw EngineError("matmul: inner dimensions differ");
  if (a->dtype != b->dtype || a->device != b->device) throw EngineError("matmul: dtypes or devices differ");
  for (auto* e : {a.get(), b.get()})
    for (auto& l : e->leaves())
      if (!l->intact()) throw EngineError("an input tensor was modified in place after it was registered; register it again");
  if (auto* s = std::get_if<SumExpr>(&a->node); s && !a->is_leaf())
    throw EngineError("matmul: the left operand must be a plain or appended tensor");
  return {a, b, trans_a};
}

at::Tensor Engine::matmul(const ExprPtr& a, const ExprPtr& b, bool trans_a, bool store) {
  c10::InferenceMode normal(false);  // stored results need version counters
  c10::AutoGradMode no_grad(false);
  Request r = checked(a, b, trans_a);
  if (a->signature() == b->signature()) r.b = r.a;
  Plan p;
  auto out = compute(r, store, p);
  if (cfg_.copy_outputs && store) out.first = out.first.clone();
  ++stats_.requests;
  if (p.kind == "native") ++stats_.native;
  else if (p.kind == "exact") ++stats_.exact;
  else if (p.kind == "append") ++stats_.append;
  else ++stats_.synthesis;
  last_ = std::move(p);
  return out.first;
}

Plan Engine::explain(const ExprPtr& a, const ExprPtr& b, bool trans_a) {
  Request r = checked(a, b, trans_a);
  const auto t0 = Clock::now();
  const std::string left_key = left_signature(r);
  Plan p;
  p.native_s = native_cost(r);
  if (find(left_key + "@" + r.b->signature())) p.kind = "exact";
  else if (std::holds_alternative<SumExpr>(r.b->node)) {
    auto s = best_synthesis(r, left_key);
    p.predicted_s = s->cost;
    p.kind = s->cost <= p.native_s * (1 - cfg_.min_gain) ? "synthesis" : "native";
    p.steps.push_back(std::format("{} stored, {} fresh, {} low-rank", s->sources.size(), s->fresh.size(), s->low_rank.size()));
  }
  p.plan_s = since(t0);
  return p;
}

}  // namespace cf

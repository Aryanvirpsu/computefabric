// Automatic discovery (EXP-03): what observed tensors have to do with each other, and products planned from that.
//
// Relations come from operations that were actually watched, never from comparing tensor contents.
// A tensor is recognised by storage, layout and PyTorch's change counter. Where the counter cannot be
// trusted, a private copy is compared before every use.
#include "internal.hpp"

#include <c10/core/GradMode.h>
#include <c10/core/InferenceMode.h>

#include <chrono>
#include <format>
#include <limits>

namespace cf {
namespace {

constexpr std::size_t kMaxTerms = 12, kMaxRecords = 64;

bool row_major(const at::Tensor& t) { return t.stride(0) >= t.stride(1); }

std::uint64_t mix(std::uint64_t x) {  // splitmix64
  x += 0x9e3779b97f4a7c15; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9; x = (x ^ (x >> 27)) * 0x94d049bb133111eb;
  return x ^ (x >> 31);
}

}  // namespace

bool usable(const at::Tensor& t) {
  return t.defined() && t.dim() == 2 && t.layout() == at::kStrided && (t.scalar_type() == at::kFloat || t.scalar_type() == at::kDouble) &&
         (t.is_cpu() || t.is_cuda()) && t.numel() > 0 && !t.is_neg();
}
const LeafPtr& source_of(const RowsExpr& r, std::int64_t id) {  // srcs ascend by row_base
  auto it = std::upper_bound(r.srcs.begin(), r.srcs.end(), id, [](std::int64_t v, const LeafPtr& l) { return v < l->row_base; });
  return *(it - 1);
}

at::Tensor take_rows(const at::Tensor& t, const std::vector<std::int64_t>& pos) {
  bool run = !pos.empty();
  for (std::size_t i = 1; run && i < pos.size(); ++i) run = pos[i] == pos[0] + static_cast<std::int64_t>(i);
  if (run) return t.narrow(0, pos[0], static_cast<std::int64_t>(pos.size()));
  return t.index_select(0, at::tensor(pos, at::kLong).to(t.device()));
}

// Row counts per source pair. Needs row k of A and of B to come from the same row number of their sources,
// which holds whenever a program applies one selection to both.
std::shared_ptr<const RowPairs> pair_up(const RowsExpr& a, const RowsExpr& b) {
  if (a.ids->size() != b.ids->size()) return nullptr;
  auto out = std::make_shared<RowPairs>();
  RowPairs::Part* part = nullptr;
  const Leaf *x = nullptr, *y = nullptr;
  auto in = [](const Leaf* l, std::int64_t id) { return l && id >= l->row_base && id < l->row_base + l->rows; };
  for (std::size_t k = 0; k < a.ids->size(); ++k) {
    const std::int64_t i = (*a.ids)[k], j = (*b.ids)[k];
    if (!in(x, i) || !in(y, j)) {
      auto &lx = source_of(a, i), &ly = source_of(b, j);
      if (lx->rows != ly->rows) return nullptr;
      x = lx.get(); y = ly.get();
      part = &out->parts[{lx->id, ly->id}];
      if (part->n.empty()) *part = {lx, ly, std::vector<std::int16_t>(static_cast<std::size_t>(lx->rows))};
    }
    if (i - x->row_base != j - y->row_base) return nullptr;
    if (++part->n[static_cast<std::size_t>(i - x->row_base)] > 1000) return nullptr;
  }
  out->total = static_cast<std::int64_t>(a.ids->size());
  return out;
}

// ---- identity ------------------------------------------------------------------------

Engine::Record* Engine::lookup(const at::Tensor& t) {
  auto it = slots_.find(t.storage().unsafeGetStorageImpl());
  if (it == slots_.end()) return nullptr;
  auto& slot = it->second;
  const bool trust = !cfg_.copy_inputs && !slot.distrusted && counted(t);
  const auto ver = t.is_inference() ? 0u : t.unsafeGetTensorImpl()->version_counter().current_version();
  for (auto r = slot.records.begin(); r != slot.records.end(); ++r) {
    if (r->offset != t.storage_offset() || t.sizes() != r->shape || t.strides() != r->strides) continue;
    if (r->copy.defined()) {
      stats_.verified_bytes += t.nbytes();
      if (t.is_cuda()) ++stats_.readbacks;
      if (at::equal(t, r->copy)) return &*r;
    } else if (trust && r->version == ver) {
      return &*r;
    }
    slot.records.erase(r);
    return nullptr;
  }
  return nullptr;
}

Engine::Record* Engine::record(const at::Tensor& t, ExprPtr e, LeafPtr l) {
  if (t.is_inference() && !cfg_.copy_inputs) return nullptr;
  auto& slot = slots_[t.storage().unsafeGetStorageImpl()];
  if (slot.records.empty()) slot.storage = t.storage().getWeakStorageImpl();
  const bool trust = !cfg_.copy_inputs && !slot.distrusted && counted(t);
  Record r{t.storage_offset(), t.sizes().vec(), t.strides().vec(),
           t.is_inference() ? 0u : t.unsafeGetTensorImpl()->version_counter().current_version(), std::move(e), std::move(l), {}};
  std::erase_if(slot.records, [&](const Record& o) {
    return (o.offset == r.offset && o.shape == r.shape && o.strides == r.strides) || (trust && o.version != r.version);
  });
  if (slot.records.size() >= kMaxRecords) slot.records.erase(slot.records.begin() + 1);
  if (!trust) {
    if (r.leaf && r.leaf->owned) r.copy = r.leaf->tensor;
    else { r.copy = t.clone(); ++stats_.snapshots; stats_.snapshot_bytes += t.nbytes(); }
  }
  slot.records.push_back(std::move(r));
  return &slot.records.back();
}

LeafPtr Engine::observe(const at::Tensor& input) {
  Record* rec = lookup(input);
  if (rec && rec->leaf) return rec->leaf;
  const at::Tensor t = input.detach();
  auto slot = slots_.find(t.storage().unsafeGetStorageImpl());
  const bool copy = cfg_.copy_inputs || !counted(t) || (slot != slots_.end() && slot->second.distrusted);
  if (copy) { ++stats_.snapshots; stats_.snapshot_bytes += t.nbytes(); }
  auto l = std::const_pointer_cast<Leaf>(make_leaf(next_++, copy ? t.clone() : t, copy));
  l->row_base = next_row_;
  next_row_ += l->rows;
  if (!copy) {
    l->storage = t.storage().getWeakStorageImpl();
    l->counter = t.unsafeGetTensorImpl()->version_counter();
    l->tensor.reset();
  }
  if (rec) rec->leaf = l;
  else record(t, leaf_expr(l, t.device()), l);
  return l;
}

ExprPtr Engine::known(const at::Tensor& t) {
  if (auto* r = lookup(t)) return r->expr;
  // A view selects rows of any recorded tensor in the same storage with the same row layout.
  auto it = slots_.find(t.storage().unsafeGetStorageImpl());
  if (it == slots_.end() || t.is_inference()) return nullptr;
  auto& slot = it->second;
  const auto ver = t.unsafeGetTensorImpl()->version_counter().current_version();
  for (auto& r : slot.records) {
    if (r.shape[1] != t.size(1) || r.strides != t.strides() || r.strides[0] <= 0 || r.strides[0] < r.strides[1] * r.shape[1]) continue;
    const std::int64_t delta = t.storage_offset() - r.offset, first = delta / r.strides[0];
    if (delta < 0 || delta % r.strides[0] != 0 || first + t.size(0) > r.shape[0]) continue;
    if (r.copy.defined()) {
      stats_.verified_bytes += t.nbytes();
      if (t.is_cuda()) ++stats_.readbacks;
      if (!at::equal(t, r.copy.narrow(0, first, t.size(0)))) continue;
    } else if (cfg_.copy_inputs || slot.distrusted || !counted(t) || r.version != ver) {
      continue;
    }
    auto rows = as_rows(r.expr);
    if (!rows) continue;
    rows->ids = std::make_shared<std::vector<std::int64_t>>(rows->ids->begin() + first, rows->ids->begin() + first + t.size(0));
    auto e = rows_expr(std::move(*rows), t.size(1), t.scalar_type(), t.device());
    record(t, e, nullptr);
    return e;
  }
  return nullptr;
}

ExprPtr Engine::transposed(const ExprPtr& e) {
  auto* s = std::get_if<SumExpr>(&e->node);
  if (!s) return nullptr;
  auto flip = [&](const LeafPtr& l) {
    if (!l->twin) {
      auto n = std::make_shared<Leaf>(*l);
      n->id = next_++;
      std::swap(n->rows, n->cols);
      std::swap(n->strides[0], n->strides[1]);
      if (n->tensor.defined()) n->tensor = n->tensor.t();
      n->twin.reset();
      n->content.reset();  // its rows are the other one's columns
      n->row_base = next_row_;
      next_row_ += n->rows;
      l->twin = n;
    }
    return l->twin;
  };
  SumExpr out;
  for (auto& [_, t] : s->dense) { auto l = flip(t.second); out.dense.emplace(l->id, std::pair{t.first, l}); }
  for (auto& [id, t] : s->low_rank) out.low_rank.emplace(std::pair{id.second, id.first}, LowRankTerm{t.coeff, t.v, t.u});
  return std::make_shared<Expr>(Expr{e->cols, e->rows, e->dtype, e->device, std::move(out)});
}

Engine::Oriented Engine::resolve(const at::Tensor& t) {
  if (auto e = known(t)) return {e, false};
  const at::Tensor f = t.t();
  if (auto e = known(f)) return {e, true};
  if (row_major(t)) return {leaf_expr(observe(t), t.device()), false};
  return {leaf_expr(observe(f), t.device()), true};
}

ExprPtr Engine::describe(const at::Tensor& t) {
  Timer timer{stats_.discovery_s};
  c10::InferenceMode normal(false);
  if (!usable(t) || (t.is_inference() && !cfg_.copy_inputs)) return nullptr;
  auto [e, trans] = resolve(t);
  if (trans) if (auto f = transposed(e)) return f;
  return trans ? leaf_expr(observe(t), t.device()) : e;
}

void Engine::touch(const at::Tensor& t) {
  if (usable(t) && !(t.is_inference() && !cfg_.copy_inputs)) describe(t);
}

void Engine::distrust(const at::Tensor& t) {
  if (!t.defined() || t.layout() != at::kStrided || !t.has_storage()) return;
  auto& slot = slots_[t.storage().unsafeGetStorageImpl()];
  if (slot.records.empty()) slot.storage = t.storage().getWeakStorageImpl();
  slot.distrusted = true;
  for (auto& r : slot.records)
    if (r.leaf) { r.leaf->revoked = true; if (r.leaf->twin) r.leaf->twin->revoked = true; }
  slot.records.clear();
}

// ---- rows ----------------------------------------------------------------------------

ExprPtr Engine::rows_expr(RowsExpr r, std::int64_t cols, at::ScalarType dtype, at::Device device) {
  // All rows of one source in order is just that source.
  if (!r.affine && r.srcs.size() == 1 && static_cast<std::int64_t>(r.ids->size()) == r.srcs[0]->rows) {
    bool all = true;
    for (std::size_t i = 0; all && i < r.ids->size(); ++i) all = (*r.ids)[i] == r.srcs[0]->row_base + static_cast<std::int64_t>(i);
    if (all) return leaf_expr(r.srcs[0], device);
  }
  r.h1 = r.h2 = 1;
  for (std::int64_t i : *r.ids) {
    r.h1 = mix(r.h1 ^ static_cast<std::uint64_t>(i));
    r.h2 = (r.h2 + static_cast<std::uint64_t>(i) + 1) * 0x9ddfea08eb382d69 ^ (r.h2 >> 29);
  }
  const auto rows = static_cast<std::int64_t>(r.ids->size());
  return std::make_shared<Expr>(Expr{rows, cols, dtype, device, std::move(r)});
}

std::optional<RowsExpr> Engine::as_rows(const ExprPtr& e) {
  if (auto* r = std::get_if<RowsExpr>(&e->node)) return *r;
  if (!e->is_leaf()) return std::nullopt;
  auto l = e->leaf();
  auto ids = std::make_shared<std::vector<std::int64_t>>(static_cast<std::size_t>(l->rows));
  for (std::size_t i = 0; i < ids->size(); ++i) (*ids)[i] = l->row_base + static_cast<std::int64_t>(i);
  RowsExpr out;
  out.srcs = {l};
  out.ids = ids;
  return out;
}

// ---- observations ----------------------------------------------------------------------

void Engine::note_copy(const at::Tensor& out, const ExprPtr& in) {
  Timer timer{stats_.discovery_s};
  if (in && usable(out) && out.size(0) == in->rows && out.size(1) == in->cols && out.scalar_type() == in->dtype && out.device() == in->device)
    record(out, in, in->is_leaf() ? in->leaf() : nullptr);
}

void Engine::note_combine(const at::Tensor& out, const ExprPtr& a, double ca, const ExprPtr& b, double cb) {
  if (a && !b && std::holds_alternative<RowsExpr>(a->node) && std::isfinite(ca) && ca != 0)
    return note_affine(out, a, at::full({a->cols}, ca, at::TensorOptions(a->dtype).device(a->device)), {});
  Timer timer{stats_.discovery_s};
  if (!usable(out) || !a || out.size(0) != a->rows || out.size(1) != a->cols || a->dtype != out.scalar_type()) return;
  auto* sa = std::get_if<SumExpr>(&a->node);
  if (!sa || !std::isfinite(ca) || !std::isfinite(cb) || (ca == 0 && (!b || cb == 0))) return;
  std::vector<std::pair<double, ExprPtr>> terms{{ca, a}};
  std::size_t n = sa->dense.size() + sa->low_rank.size();
  if (b) {
    auto* sb = std::get_if<SumExpr>(&b->node);
    if (!sb || b->rows != a->rows || b->cols != a->cols || b->dtype != a->dtype || b->device != a->device) return;
    n += sb->dense.size() + sb->low_rank.size();
    terms.emplace_back(cb, b);
  }
  if (n > kMaxTerms) return;  // from here on it is an input like any other
  try { record(out, combine(terms), nullptr); } catch (const EngineError&) {}  // cancels to zero
}

void Engine::note_product(const at::Tensor& out, const at::Tensor& a, const at::Tensor& b) {
  Timer timer{stats_.discovery_s};
  c10::InferenceMode normal(false);
  if (!usable(out) || !usable(a) || !usable(b) || a.size(1) * 4 > std::min(out.size(0), out.size(1))) return;
  if ((a.is_inference() || b.is_inference()) && !cfg_.copy_inputs) return;
  auto u = observe(a), v = observe(b.t());
  u->pin(); v->pin();
  SumExpr s;
  s.low_rank.emplace(std::pair{u->id, v->id}, LowRankTerm{1.0, u, v});
  record(out, std::make_shared<Expr>(Expr{out.size(0), out.size(1), out.scalar_type(), out.device(), std::move(s)}), nullptr);
}

void Engine::note_affine(const at::Tensor& out, const ExprPtr& in, const at::Tensor& scale, const at::Tensor& shift) {
  Timer timer{stats_.discovery_s};
  c10::InferenceMode normal(false);
  if (!in || !usable(out) || out.size(0) != in->rows || out.size(1) != in->cols || out.scalar_type() != in->dtype) return;
  for (auto& v : {scale, shift})
    if (v.defined() && (v.dim() != 1 || v.size(0) != in->cols || v.scalar_type() != in->dtype || v.device() != in->device)) return;
  auto r = as_rows(in);
  if (!r) return;
  if (scale.defined()) {
    r->scale = r->scale.defined() ? r->scale * scale : scale.detach().clone();
    if (r->shift.defined()) r->shift = r->shift * scale;
  }
  if (shift.defined()) r->shift = r->shift.defined() ? r->shift + shift : shift.detach().clone();
  r->affine = next_++;
  record(out, rows_expr(std::move(*r), in->cols, in->dtype, in->device), nullptr);
}

void Engine::note_select(const at::Tensor& out, const ExprPtr& in, const at::Tensor& index) {
  Timer timer{stats_.discovery_s};
  c10::InferenceMode normal(false);
  if (!in || !usable(out) || out.size(1) != in->cols || index.dim() != 1) return;
  auto r = as_rows(in);
  if (!r) return;
  if (index.is_cuda()) ++stats_.index_transfers;
  at::Tensor idx = index.to(at::kCPU);
  if (idx.scalar_type() == at::kBool) {
    if (idx.size(0) != in->rows) return;
    idx = idx.nonzero().squeeze(1);
  }
  idx = idx.to(at::kLong).contiguous();
  if (idx.size(0) != out.size(0)) return;
  auto ids = std::make_shared<std::vector<std::int64_t>>(static_cast<std::size_t>(idx.size(0)));
  const std::int64_t* p = idx.const_data_ptr<std::int64_t>();
  for (std::size_t i = 0; i < ids->size(); ++i) {
    const std::int64_t k = p[i] < 0 ? p[i] + in->rows : p[i];
    if (k < 0 || k >= in->rows) return;
    (*ids)[i] = (*r->ids)[static_cast<std::size_t>(k)];
  }
  r->ids = ids;
  record(out, rows_expr(std::move(*r), in->cols, in->dtype, in->device), nullptr);
}

void Engine::note_cat(const at::Tensor& out, const std::vector<ExprPtr>& in) {
  Timer timer{stats_.discovery_s};
  if (in.empty() || !usable(out)) return;
  RowsExpr all;
  auto ids = std::make_shared<std::vector<std::int64_t>>();
  std::map<std::int64_t, LeafPtr> srcs;
  for (auto& e : in) {
    if (!e || e->cols != out.size(1) || e->dtype != out.scalar_type() || e->device != out.device()) return;
    auto r = as_rows(e);
    if (!r || r->affine) return;
    ids->insert(ids->end(), r->ids->begin(), r->ids->end());
    for (auto& l : r->srcs) srcs.emplace(l->row_base, l);
  }
  if (static_cast<std::int64_t>(ids->size()) != out.size(0) || srcs.size() > 512) return;
  for (auto& [_, l] : srcs) all.srcs.push_back(l);
  all.ids = ids;
  record(out, rows_expr(std::move(all), out.size(1), out.scalar_type(), out.device()), nullptr);
}

// ---- registry upkeep ---------------------------------------------------------------------

// Fill in the error of a result that was stored without waiting for the device.
void Engine::settle(const EntryPtr& e) {
  if (e->abs_error >= 0 || !e->lazy.defined()) return;
  ++stats_.readbacks;
  const at::Tensor v = e->lazy.to(at::kCPU, at::kDouble);
  const double* x = v.const_data_ptr<double>();
  const double u = unit_roundoff(e->request.a->dtype), n = static_cast<double>(e->request.b->rows);
  const Rounding k{u, e->request.a->device.is_cuda()};
  double err = e->pairs ? gram_error(k, x[2], x[0], x[1], n) : product_error(k, x[2], x[0], x[1], n), size = x[2];
  if (v.numel() > 3) {  // recovered from a centred or scaled product: x[3..] = moved, scale factor, raw size
    err = (err + kAdd * u * (x[2] + x[3])) * x[4];
    size = x[5];
  }
  e->abs_error = err;
  inner_[{e->id, e->id}] = size * size;
  e->lazy.reset();
}

// Copying results nobody comes back for is the main cost of watching an unrelated program. Keep a small
// credit of speculative copies, refilled by hits; without credit, keep only operands met before, and not
// those either once eight stored products in a row went unused.
bool Engine::admit(const Request& r) {
  std::string key = r.trans_a ? "T" : "N";
  if (auto* w = std::get_if<RowsExpr>(&r.a->node)) for (auto& l : w->srcs) key += std::format("/{}", l->id);
  else key += r.a->signature();
  if (lefts_.size() > 65536) lefts_.clear();
  left_now_ = std::move(key);
  auto [it, unmet] = lefts_.try_emplace(left_now_, 0);
  if (credit_ > 0) { --credit_; ++it->second; return true; }
  return !unmet && it->second++ < 8;
}

// Forget tensors that no longer exist, then results no future request could refer to.
void Engine::sweep() {
  since_sweep_ = 0;
  std::set<LeafId> live;
  for (auto it = slots_.begin(); it != slots_.end();) {
    if (it->second.storage.expired()) { it = slots_.erase(it); continue; }
    for (auto& r : it->second.records) {
      auto ls = r.expr->leaves();
      if (r.leaf) ls.push_back(r.leaf);
      for (auto& l : ls) { live.insert(l->id); if (l->twin) live.insert(l->twin->id); }
    }
    ++it;
  }
  std::vector<EntryPtr> dead;
  // Results from the persistent history may lack one operand here: that is what makes them worth having.
  auto reachable = [&](const ExprPtr& e) { return std::ranges::any_of(e->leaves(), [&](auto& l) { return live.contains(l->id); }); };
  for (auto& e : lru_) if (const bool a = reachable(e->request.a), b = reachable(e->request.b); e->stored ? !a && !b : !a || !b) dead.push_back(e);
  for (auto& e : dead) erase(e);
}

// ---- products over rows --------------------------------------------------------------------

// A^T B where A and B hold the same selection of rows. With A = R D + 1 b^T (R raw rows, D diagonal):
//   A^T B = Da (Ra^T Rb) Db + sa bb^T + ba sb^T - n ba bb^T,   sa, sb = column sums of A, B.
// If the data was shifted, R is taken relative to a provisional mean (see Center) and b changes to match.
// Raw products over different selections add and subtract, so the raw part is assembled from stored ones
// plus products over the rows left over.
std::optional<at::Tensor> Engine::run_gram(const Request& r, const RowsExpr& ra, const RowsExpr& rb, const std::string& key,
                                           bool keep, Plan& plan) {
  const auto t0 = Clock::now();
  auto target = pair_up(ra, rb);
  const auto c = cost_for(r);
  const double m = static_cast<double>(r.a->rows), p = static_cast<double>(r.a->cols), q = static_cast<double>(r.b->cols);
  const double add = axpy_cost(c, p, q, 1);
  const bool affine = ra.affine || rb.affine, same = r.a == r.b;
  const double u = unit_roundoff(r.a->dtype);
  const Rounding k{u, r.a->device.is_cuda()};
  const auto opts = r.av.options();

  auto ones = [&](std::int64_t n) { return at::ones({n}, opts); };
  auto zeros = [&](std::int64_t n) { return at::zeros({n}, opts); };
  const bool scaled = ra.scale.defined() || rb.scale.defined(), shifted = ra.shift.defined() || rb.shift.defined();
  std::shared_ptr<const Center> center;
  at::Tensor da, db, ba, bb, sa, sb, spread;
  auto prepare = [&] {
    if (da.defined()) return;
    da = ra.scale.defined() ? ra.scale : ones(r.a->cols); ba = ra.shift.defined() ? ra.shift : zeros(r.a->cols);
    db = same ? da : rb.scale.defined() ? rb.scale : ones(r.b->cols); bb = same ? ba : rb.shift.defined() ? rb.shift : zeros(r.b->cols);
    if (shifted) {
      if (!center) {
        at::Tensor ca = ba.neg().div_(da);
        center = std::make_shared<Center>(Center{next_++, ca, same ? ca : bb.neg().div_(db)});
      }
      ba = ba + center->a * da; bb = same ? ba : bb + center->b * db;
    }
    sa = r.av.sum(0); sb = same ? sa : r.bv.sum(0);
    // Rounding in entry (i, j) of a product scales with the norms of columns i and j. Hence the ratio of
    // ||Ra Da|| ||Rb Db|| to ||Ra|| ||Rb|| tells how scaling moves the error; its largest factor would be far too gloomy.
    spread = at::ones({}, opts);
    if (scaled) {
      auto columns = [&](const at::Tensor& t, const at::Tensor& sum, const at::Tensor& shift) {
        return (t.square().sum(0) - 2 * shift * sum + m * shift.square()).clamp_min_(0);
      };
      const at::Tensor xa = columns(r.av, sa, ba), xb = same ? xa : columns(r.bv, sb, bb);
      spread = (xa.sum() * xb.sum() / (xa / da.square()).sum() / (xb / db.square()).sum()).sqrt();
    }
  };
  auto moved = [&] { return at::norm(sa) * at::norm(bb) + at::norm(ba) * at::norm(sb) + m * at::norm(ba) * at::norm(bb); };
  auto keep_entry = [&](const EntryPtr& e, const std::shared_ptr<const RowPairs>& pairs) {
    e->pairs = pairs;
    e->center = center;
    if (center) e->left_key.clear();  // not a plain product: invisible to every other planner
  };
  auto name = [&](const std::string& key) { return center ? std::format("C{}|{}", center->id, key) : key; };
  // The registry holds raw products under the key of the raw rows.
  auto raw_of = [&](RowsExpr w, const ExprPtr& e) {
    if (!w.affine) return e;
    w.affine = 0; w.scale = w.shift = at::Tensor();
    return rows_expr(std::move(w), e->cols, e->dtype, e->device);
  };
  Request raw{raw_of(ra, r.a), nullptr, true, {}, {}};
  raw.b = same ? raw.a : raw_of(rb, r.b);
  const std::string raw_key = affine ? left_signature(raw) + "@" + raw.b->signature() : key;

  auto native = [&]() -> std::optional<at::Tensor> {
    if (!keep) return std::nullopt;
    at::Tensor out = gram_mm(r.av, same ? r.av : r.bv);
    stats_.flops_done += 2 * m * p * q;
    plan.kind = "native";
    at::Tensor stored;
    std::vector<at::Tensor> v;
    if (same) { v.push_back(out.diagonal().sum().clamp_min(0).sqrt()); v.push_back(v[0]); }
    else { v.push_back(at::norm(r.av)); v.push_back(at::norm(r.bv)); }
    v.push_back(at::norm(out));
    if (affine) {
      prepare();
      stored = out.clone().addr_(sa, bb, 1, -1).addr_(ba, sb, 1, -1).addr_(ba, bb, 1, m);
      stored.div_(da.unsqueeze(1)).div_(db.unsqueeze(0));
      for (auto& t : {moved(), spread.reciprocal(), at::norm(stored)}) v.push_back(t);
    } else {
      stored = out.clone();
    }
    if (auto e = put(raw, name(raw_key), stored, -1.0); e && !e->lazy.defined() && e->abs_error < 0) {
      keep_entry(e, target);
      e->lazy = at::stack(v);
      e->direct = !affine;
    }
    return out;
  };
  if (!target) return native();

  // Greedy choice of stored results: each step takes the one that leaves the fewest rows to process.
  std::map<std::pair<LeafId, LeafId>, std::vector<std::int32_t>> rest;
  std::map<std::pair<LeafId, LeafId>, std::pair<LeafPtr, LeafPtr>> who;
  for (auto& [id, part] : target->parts) { rest[id].assign(part.n.begin(), part.n.end()); who[id] = {part.x, part.y}; }
  auto left_over = [&](const RowPairs& s, int sign) {
    std::int64_t total = 0;
    for (auto& [id, v] : rest) {
      auto it = s.parts.find(id);
      std::int64_t part = 0;
      if (it == s.parts.end()) for (std::int32_t x : v) part += std::abs(x);
      else { const std::int16_t* n = it->second.n.data(); for (std::size_t i = 0; i < v.size(); ++i) part += std::abs(v[i] - sign * n[i]); }
      total += part;
    }
    for (auto& [id, part] : s.parts) if (!rest.contains(id)) for (std::int16_t x : part.n) total += x;
    return total;
  };
  std::vector<EntryPtr> pool;
  for (auto& e : lru_) {
    if (!e->pairs || e->request.a->cols != r.a->cols || e->request.b->cols != r.b->cols || e->request.a->dtype != r.a->dtype ||
        e->request.a->device != r.a->device) continue;
    if (!std::ranges::any_of(e->pairs->parts, [&](auto& kv) { return rest.contains(kv.first); })) continue;
    if (shifted ? !e->center : static_cast<bool>(e->center)) continue;
    // With A = B both sides must have been moved by the same mean; stored cross products may use two.
    if (shifted && same && !e->center->a.is_same(e->center->b)) continue;
    if (shifted && !center) center = e->center;
    if (e->center != center) continue;
    if (e->intact()) pool.push_back(e);
    if (pool.size() >= 32) break;
  }
  std::vector<Weighted> use;
  std::int64_t rows_left = target->total;
  while (rows_left > 0 && use.size() < 8) {
    std::int64_t best = rows_left; EntryPtr pick; int sign = 1;
    for (auto& e : pool)
      for (int s : {1, -1}) if (auto n = left_over(*e->pairs, s); n < best) { best = n; pick = e; sign = s; }
    if (!pick || static_cast<double>(rows_left - best) * 2 * p * q * c.mm_per_flop < add + fetch_cost(pick)) break;
    for (auto& [id, part] : pick->pairs->parts) {
      auto& v = rest[id];
      if (v.empty()) { v.assign(part.n.size(), 0); who[id] = {part.x, part.y}; }
      for (std::size_t i = 0; i < v.size(); ++i) v[i] -= sign * part.n[i];
    }
    use.push_back({pick, static_cast<double>(sign)});
    rows_left = best;
  }
  if (use.empty()) return native();

  // Rows to add can be read from their sources or, if every one of them is in the operands, from there.
  // Rows to take away only exist in their sources.
  std::int64_t plus = 0, minus = 0;
  double far = 0;  // values to read from the persistent history
  bool available = true, plus_alive = true, plus_in_operands = true;
  for (auto& [id, v] : rest) {
    auto t = target->parts.find(id);
    const bool alive = who[id].first->intact() && who[id].second->intact();
    std::int64_t pos = 0, neg = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (v[i] > 0) { pos += v[i]; plus_in_operands &= t != target->parts.end() && v[i] <= t->second.n[i]; }
      else neg -= v[i];
    }
    plus += pos;
    minus += neg;
    if (who[id].first->ghost) far += static_cast<double>(pos + neg) * (same ? p : p + q);
    plus_alive &= alive || !pos;
    available &= alive || !neg;
  }
  available &= plus_alive || plus_in_operands;
  const bool blocked = k.cuda && r.a->dtype == at::kFloat;
  double cost = c.check + add * static_cast<double>(use.size() + (affine ? 3 : 0));
  for (double n : {static_cast<double>(plus), static_cast<double>(minus)})
    if (n > 0) cost += mm_cost(c, p, n, q) + axpy_cost(c, n, same ? p : p + q, 1) + (2 + (blocked ? n / kBlock : 0)) * add;
  if (affine) cost += axpy_cost(c, m, same ? p : p + q, 1);
  for (auto& w : use) cost += fetch_cost(w.entry);
  if (far > 0) cost += far * at::elementSize(r.a->dtype) * (io_.read + (k.cuda ? io_.transfer : 0)) + io_.open;
  if (!available || cost > (1 - cfg_.min_gain) * plan.native_s) {
    ++stats_.unprofitable;
    plan.rejected.push_back(available ? std::format("blocks: predicted {:.3g} ms against {:.3g} ms native", cost * 1e3, plan.native_s * 1e3)
                                      : "blocks: rows needed no longer exist");
    return native();
  }
  plan.plan_s = std::chrono::duration<double>(Clock::now() - t0).count();

  for (auto& w : use) if (!fetch(w.entry)) { plan.rejected.push_back("blocks: stored data is gone or damaged"); return native(); }
  if (use.size() == 1 && use[0].w == 1 && !plus && !minus && !affine) {
    plan.kind = "exact";
    plan.predicted_s = cost;
    return use[0].entry->result.clone();
  }

  struct Piece { at::Tensor g; double sign, rows; std::shared_ptr<RowPairs> pairs; Request req; };
  std::vector<Piece> pieces;
  std::vector<at::Tensor> measured;
  auto multiply = [&](const at::Tensor& x, const at::Tensor& y, double sign, std::shared_ptr<RowPairs> pairs, Request req) {
    pieces.push_back({gram_mm(x, y), sign, static_cast<double>(x.size(0)), std::move(pairs), std::move(req)});
    stats_.flops_done += 2 * static_cast<double>(x.size(0)) * p * q;
    measured.push_back(at::norm(pieces.back().g));
    measured.push_back(at::norm(x));
    measured.push_back(x.is_same(y) ? measured.back() : at::norm(y));
  };
  for (int sign : {1, -1}) {
    if (!(sign > 0 ? plus : minus)) continue;
    auto pairs = std::make_shared<RowPairs>();
    RowsExpr xa, xb;
    auto ia = std::make_shared<std::vector<std::int64_t>>(), ib = std::make_shared<std::vector<std::int64_t>>();
    std::map<std::int64_t, LeafPtr> sx, sy;
    std::vector<at::Tensor> gx, gy;
    bool from_source = true, mirror = same;  // mirror: these rows, too, are the same on both sides
    for (auto& [id, v] : rest) if (std::ranges::any_of(v, [&](auto x) { return sign * x > 0; }))
    {
      from_source &= who[id].first->intact() && who[id].second->intact();
      mirror &= id.first == id.second;
    }
    for (auto& [id, v] : rest) {
      std::vector<std::int64_t> pos;
      std::vector<std::int16_t> n(v.size());
      for (std::size_t i = 0; i < v.size(); ++i)
        for (std::int32_t j = 0; j < sign * v[i]; ++j) { pos.push_back(static_cast<std::int64_t>(i)); ++n[i]; }
      if (pos.empty()) continue;
      auto& [lx, ly] = who[id];
      for (auto i : pos) { ia->push_back(lx->row_base + i); ib->push_back(ly->row_base + i); }
      sx.emplace(lx->row_base, lx); sy.emplace(ly->row_base, ly);
      pairs->parts[id] = {lx, ly, std::move(n)};
      pairs->total += static_cast<std::int64_t>(pos.size());
      if (from_source) { 
        gx.push_back(rows_of(*lx, pos));
        if (!mirror) gy.push_back(rows_of(*ly, pos));
        if (!gx.back().defined() || (!mirror && !gy.back().defined())) { plan.rejected.push_back("blocks: stored rows are gone or damaged"); return native(); }
      }
    }
    at::Tensor x, y;
    if (from_source) {
      x = gx.size() == 1 ? gx[0] : at::cat(gx, 0);
      if (!mirror) y = gy.size() == 1 ? gy[0] : at::cat(gy, 0);
      if (center) { x = x - center->a; if (!mirror) y = y - center->b; }
    } else {  // sources are gone, but the operands hold these rows, possibly shifted and scaled
      std::map<std::int64_t, int> want;
      for (auto i : *ia) ++want[i];
      std::vector<std::int64_t> pos;
      for (std::size_t i = 0; i < ra.ids->size(); ++i)
        if (auto it = want.find((*ra.ids)[i]); it != want.end() && it->second > 0) { --it->second; pos.push_back(static_cast<std::int64_t>(i)); }
      if (pos.size() != ia->size()) throw EngineError("internal: rows to add are missing from the operands");
      if (affine) prepare();
      x = take_rows(r.av, pos);
      if (ra.affine || center) x = (x - ba) / da;
      if (!same) { y = take_rows(r.bv, pos); if (rb.affine || center) y = (y - bb) / db; }
    }
    if (mirror || !y.defined()) y = x;
    for (auto& [_, l] : sx) xa.srcs.push_back(l);
    for (auto& [_, l] : sy) xb.srcs.push_back(l);
    xa.ids = ia; xb.ids = ib;
    Request req{rows_expr(xa, r.a->cols, r.a->dtype, r.a->device), nullptr, true, {}, {}};
    req.b = mirror ? req.a : rows_expr(xb, r.b->cols, r.b->dtype, r.b->device);
    multiply(x, y, sign, pairs, std::move(req));
  }

  at::Tensor g = use[0].w == 1 ? use[0].entry->result.clone() : use[0].entry->result.neg();
  for (std::size_t i = 1; i < use.size(); ++i) g.add_(use[i].entry->result, use[i].w);
  for (auto& x : pieces) g.add_(x.g, x.sign);
  measured.push_back(at::norm(g));
  at::Tensor out;
  if (affine) {
    prepare();
    out = g * da.unsqueeze(1);
    out.mul_(db.unsqueeze(0)).addr_(sa, bb).addr_(ba, sb).addr_(ba, bb, 1, -m);
    for (auto& t : {at::norm(out), moved(), spread}) measured.push_back(t);
  }
  ++stats_.readbacks;
  const at::Tensor vals = at::stack(measured).to(at::kCPU, at::kDouble);
  const double* v = vals.const_data_ptr<double>();
  double err = 0;
  for (auto& w : use) {
    settle(w.entry);
    if (w.entry->abs_error < 0) w.entry->abs_error = std::numeric_limits<double>::infinity();  // no basis for an estimate
    err += w.entry->abs_error + kAdd * u * std::sqrt(inner(w.entry, w.entry));
  }
  std::vector<double> piece_err;
  for (auto& x : pieces) {
    piece_err.push_back(gram_error(k, v[0], v[1], v[2], x.rows));
    err += piece_err.back() + kAdd * u * v[0];
    v += 3;
  }
  const double raw_size = *v++;
  const double raw_err = err;
  double size = raw_size;
  if (affine) {
    size = v[0];
    err = err * v[2] + kAdd * u * (size + 2 * v[1]);
  }
  // Pieces are ordinary products over real rows: keep them whatever happens to this answer.
  if (keep)
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      auto& x = pieces[i];
      if (auto e = put(x.req, name(left_signature(x.req) + "@" + x.req.b->signature()), x.g, piece_err[i])) keep_entry(e, x.pairs);
    }
  if (!(err <= cfg_.tolerance * size)) {
    ++stats_.numerical_rejections;
    plan.rejected.push_back(std::format("blocks: error estimate {:.2g} exceeds tolerance", err / std::max(size, 1e-300)));
    return native();
  }
  if (keep && raw_err <= cfg_.tolerance * raw_size)
    if (auto e = put(raw, name(raw_key), affine ? g : g.clone(), raw_err)) { keep_entry(e, target); inner_[{e->id, e->id}] = raw_size * raw_size; }
  plan.kind = "blocks";
  plan.predicted_s = cost;
  plan.error_estimate = err / size;
  plan.steps.push_back(std::format("{} stored result(s), {} rows added, {} rows removed{}", use.size(), plus, minus, affine ? ", recentred" : ""));
  return affine ? out : g;
}

// Rows of A B depend only on rows of A, so rows computed before can be copied. Only native results are used
// as sources, which makes every row exactly as accurate as a native one.
std::optional<at::Tensor> Engine::run_covered(const Request& r, const std::string& key, bool keep, Plan& plan) {
  auto want = as_rows(r.a);
  if (!want || want->affine) return std::nullopt;
  const std::string sb = r.b->signature();
  const auto m = static_cast<std::int64_t>(want->ids->size());
  EntryPtr best;
  std::vector<std::int64_t> from, to, fresh;
  int seen = 0;
  for (auto& e : lru_) {
    if (e->request.trans_a || !e->direct || e->pairs || !e->intact()) continue;
    if (!std::ranges::any_of(want->srcs, [&](auto& l) { return std::ranges::any_of(e->request.a->leaves(), [&](auto& x) { return x->id == l->id; }); })) continue;
    if (e->request.b->signature() != sb) continue;
    auto have = as_rows(e->request.a);
    if (!have || have->affine) continue;
    if (++seen > 8) break;
    std::map<LeafId, std::vector<std::int32_t>> where;
    for (auto& l : have->srcs) where[l->id].assign(static_cast<std::size_t>(l->rows), -1);
    for (std::size_t i = 0; i < have->ids->size(); ++i) {
      auto& l = source_of(*have, (*have->ids)[i]);
      where[l->id][static_cast<std::size_t>((*have->ids)[i] - l->row_base)] = static_cast<std::int32_t>(i);
    }
    std::vector<std::int64_t> f, t, n;
    for (std::int64_t i = 0; i < m; ++i) {
      const auto id = (*want->ids)[static_cast<std::size_t>(i)];
      auto& l = source_of(*want, id);
      auto it = where.find(l->id);
      const int at = it == where.end() ? -1 : it->second[static_cast<std::size_t>(id - l->row_base)];
      if (at >= 0) { f.push_back(at); t.push_back(i); } else n.push_back(i);
    }
    if (f.size() > from.size()) { best = e; from.swap(f); to.swap(t); fresh.swap(n); }
  }
  if (!best) return std::nullopt;
  const auto c = cost_for(r);
  const double n = static_cast<double>(r.b->rows), p = static_cast<double>(r.b->cols);
  double cost = 2 * axpy_cost(c, static_cast<double>(m), p, 1);
  if (!fresh.empty()) cost += mm_cost(c, static_cast<double>(fresh.size()), n, p) + axpy_cost(c, static_cast<double>(fresh.size()), n, 1);
  cost += fetch_cost(best);
  if (cost > (1 - cfg_.min_gain) * plan.native_s) { ++stats_.unprofitable; plan.rejected.push_back("rows: not predicted to be faster"); return std::nullopt; }
  if (!fetch(best)) { plan.rejected.push_back("rows: stored data is gone or damaged"); return std::nullopt; }
  at::Tensor out;
  if (fresh.empty()) {
    out = take_rows(best->result, from);
    if (out.is_alias_of(best->result)) out = out.clone();
  } else {
    out = at::empty({m, r.b->cols}, r.av.options());
    auto put_rows = [&](const std::vector<std::int64_t>& pos, const at::Tensor& x) {
      bool run = true;
      for (std::size_t i = 1; run && i < pos.size(); ++i) run = pos[i] == pos[0] + static_cast<std::int64_t>(i);
      if (run) out.narrow(0, pos[0], static_cast<std::int64_t>(pos.size())).copy_(x);
      else out.index_copy_(0, at::tensor(pos, at::kLong).to(out.device()), x);
    };
    put_rows(to, take_rows(best->result, from));
    put_rows(fresh, at::mm(take_rows(r.av, fresh), r.bv));
    stats_.flops_done += 2 * static_cast<double>(fresh.size()) * n * p;
    if (keep) if (auto e = put(r, key, out.clone(), -1.0); e && !e->lazy.defined() && e->abs_error < 0) {
      e->direct = true;
      e->lazy = at::stack({at::norm(r.av), at::norm(r.bv), at::norm(out)});
    }
  }
  plan.kind = "rows";
  plan.predicted_s = cost;
  plan.steps.push_back(std::format("{} rows copied, {} computed", from.size(), fresh.size()));
  return out;
}

// ---- entry point ------------------------------------------------------------------------------

std::optional<at::Tensor> Engine::auto_matmul(const at::Tensor& a, const at::Tensor& b) {
  c10::InferenceMode normal(false);
  c10::AutoGradMode no_grad(false);
  if (!usable(a) || !usable(b) || a.size(1) != b.size(0) || a.scalar_type() != b.scalar_type() || a.device() != b.device()) return std::nullopt;
  if ((a.is_inference() || b.is_inference()) && !cfg_.copy_inputs) { ++stats_.declined; return std::nullopt; }
  const auto t0 = Clock::now();
  const double m = static_cast<double>(a.size(0)), n = static_cast<double>(a.size(1)), q = static_cast<double>(b.size(1));
  Request r{nullptr, nullptr, false, a, b};
  r.a = std::make_shared<Expr>(Expr{a.size(0), a.size(1), a.scalar_type(), a.device(), SumExpr{}});
  Plan plan;
  plan.native_s = mm_cost(cost_for(r), m, n, q);
  if (plan.native_s < cfg_.min_work) { ++stats_.declined; return std::nullopt; }
  if (since_sweep_ >= 32) sweep();
  ++stats_.requests;
  stats_.flops_native += 2 * m * n * q;

  auto nonleaf_sum = [](const ExprPtr& e) { return std::holds_alternative<SumExpr>(e->node) && !e->is_leaf(); };
  Oriented x = resolve(a), y = resolve(b);
  // The planner takes sums on the right only: (W + D) Z = (Z^T (W + D)^T)^T.
  bool flipped = false;
  at::Tensor left = a, right = b;
  if (nonleaf_sum(x.expr) && !nonleaf_sum(y.expr)) {
    std::swap(x, y);
    x.trans = !x.trans; y.trans = !y.trans;
    left = b.t(); right = a.t();
    flipped = true;
  } else if (nonleaf_sum(x.expr)) {
    x = {leaf_expr(observe(x.trans ? a.t() : a), a.device()), x.trans};
  }
  r.a = x.expr; r.trans_a = x.trans; r.av = x.trans ? left.t() : left;
  r.b = y.trans ? transposed(y.expr) : y.expr; r.bv = right;
  if (!r.b) r.b = leaf_expr(observe(right), right.device());
  if (r.trans_a && r.a->signature() == r.b->signature()) r.b = r.a;
  const bool keep = admit(r);
  const std::string left_key = left_signature(r), key = left_key + "@" + r.b->signature();
  const double m_left = static_cast<double>(r.a->rows), n_left = static_cast<double>(r.a->cols);

  std::optional<at::Tensor> out;
  auto* rows = std::get_if<RowsExpr>(&r.a->node);
  recall(r, plan.native_s);
  EntryPtr found = find(key);
  if (found && axpy_cost(cost_for(r), r.trans_a ? n_left : m_left, static_cast<double>(r.b->cols), 1) + fetch_cost(found) < plan.native_s && fetch(found)) {
    out = found->result.clone();
    plan.kind = "exact";
    plan.steps.push_back(std::format("stored result {}", found->id));
  }
  if (!out && r.trans_a) {
    auto ra = as_rows(r.a), rb = r.a == r.b ? ra : as_rows(r.b);
    if (ra && rb) {
      out = run_gram(r, *ra, *rb, key, keep, plan);
      if (!out) { remember(plan); ++stats_.declined; stats_.flops_done += 2 * m * n * q; last_ = std::move(plan); return std::nullopt; }
    }
  } else if (!out) {
    out = run_covered(r, key, keep, plan);
  }
  if (!out && !(rows && rows->affine)) {
    if (auto s = best_synthesis(r, left_key); s && !(r.b->is_leaf() && s->sources.empty())) {
      const bool invests = !s->fresh.empty() && s->sources.empty();
      if (s->cost <= plan.native_s * (invests ? 1 + cfg_.max_slowdown : 1 - cfg_.min_gain) && (keep || !invests)) {
        if (auto done = run_synthesis(r, *s, left_key, plan)) {
          plan.kind = "synthesis";
          plan.predicted_s = s->cost;
          if (seen_.size() > 4096) seen_.clear();
          if (!seen_.insert(key).second) put(r, key, done->first.clone(), done->second);
          out = done->first;
        }
      } else {
        ++stats_.unprofitable;
        plan.rejected.push_back(std::format("synthesis: predicted {:.3g} ms against {:.3g} ms native", s->cost * 1e3, plan.native_s * 1e3));
      }
    }
  }
  if (!out) {
    stats_.flops_done += 2 * m * n * q;
    if (!keep) { remember(plan); ++stats_.declined; last_ = std::move(plan); return std::nullopt; }
    out = at::mm(r.trans_a ? r.av.t() : r.av, r.bv);
    if (auto e = put(r, key, out->clone(), -1.0); e && !e->lazy.defined() && e->abs_error < 0) {
      e->direct = true;
      e->lazy = at::stack({at::norm(r.av), at::norm(r.bv), at::norm(*out)});
    }
  }
  if (store_ && !fresh_.empty()) remember(plan);
  if (plan.plan_s == 0) plan.plan_s = std::chrono::duration<double>(Clock::now() - t0).count();
  if (plan.kind == "native") ++stats_.native;
  else {
    hit();
    if (plan.kind == "exact") ++stats_.exact;
    else if (plan.kind == "synthesis") ++stats_.synthesis;
    else ++stats_.rows;
  }
  last_ = std::move(plan);
  if (flipped) return out->t().contiguous();
  return out;
}

}  // namespace cf

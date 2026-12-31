// Persistent history in the planner (EXP-04A). See store.hpp for the files.
//
// recall()   before a request is planned: stored results that share content with its operands become registry entries
//            whose data is still on disk. The planner then treats them like results of this process, plus reading time.
// remember() after a request: results worth more than their storage are written, with the rows they came from.
//
// The link between processes is content: rows are matched by SHA-256, never by file, name or position.
#include "internal.hpp"

#include <algorithm>
#include <cstring>
#include <format>

namespace cf {
namespace {

struct PairHash { std::size_t operator()(const std::pair<Id, Id>& p) const { return static_cast<std::size_t>(p.first.a ^ (p.second.a * 0x9e3779b97f4a7c15)); } };
using Place = std::pair<const RowPairs::Part*, std::int64_t>;  // one row of a pair of sources

std::vector<double> to_vector(const at::Tensor& t) {
  const at::Tensor c = t.to(at::kCPU, at::kDouble).contiguous();
  return {c.const_data_ptr<double>(), c.const_data_ptr<double>() + c.numel()};
}

}  // namespace

void Engine::attach(const std::string& dir, std::size_t budget, bool keep_rows, std::string made_on, IoCost io) {
  store_ = std::make_unique<Store>(std::filesystem::path(std::u8string(dir.begin(), dir.end())), budget);
  keep_rows_ = keep_rows;
  made_on_ = std::move(made_on);
  io_ = io;
}

// A tensor moved to another device keeps its contents, and hashing the CPU copy avoids a transfer back.
void Engine::note_moved(const at::Tensor& out, const ExprPtr& in) {
  c10::InferenceMode normal(false);
  if (!store_ || !in || !in->is_leaf() || !usable(out) || out.size(0) != in->rows || out.size(1) != in->cols || out.scalar_type() != in->dtype ||
      (out.is_inference() && !cfg_.copy_inputs)) return;
  auto l = in->leaf();
  if (!l->content) l->content = std::make_shared<Content>();
  if (l->content->rows.empty() && l->content->origin.expired()) l->content->origin = l;
  observe(out)->content = l->content;
}

const Content* Engine::content(const LeafPtr& l) {
  if (!l->content) l->content = std::make_shared<Content>();
  auto& c = *l->content;
  if (!c.rows.empty()) return &c;
  if (l->ghost) return nullptr;
  Timer timer{stats_.hash_s};
  const auto origin = c.origin.lock();
  at::Tensor t = origin ? origin->get() : at::Tensor();
  if (!t.defined()) t = l->get();
  if (!t.defined()) return nullptr;
  if (t.is_cuda()) ++stats_.readbacks;
  t = t.to(at::kCPU).contiguous();
  c.rows = row_ids(t);
  c.id = matrix_id(c.rows, l->dtype, l->cols);
  c.origin.reset();
  stats_.hashed_bytes += t.nbytes();
  return &c;
}

double Engine::hash_cost(const std::vector<LeafPtr>& ls) const {
  double s = 0;
  std::set<const Content*> met;
  for (auto& l : ls) {
    if (l->ghost || (l->content && (!l->content->rows.empty() || !met.insert(l->content.get()).second))) continue;
    const double n = static_cast<double>(l->rows * l->cols) * at::elementSize(l->dtype);
    const bool far = l->storage.lock() ? c10::Storage(l->storage.lock()).device().is_cuda() : l->tensor.defined() && l->tensor.is_cuda();
    const auto origin = l->content ? l->content->origin.lock() : nullptr;
    s += n * (io_.hash + (far && !(origin && origin->intact()) ? io_.transfer : 0));
  }
  return s;
}

std::optional<Operand> Engine::portable(const ExprPtr& e, bool as_matrix) {
  Operand o;
  o.cols = e->cols;
  if (auto* s = std::get_if<SumExpr>(&e->node); s && !(e->is_leaf() && !as_matrix)) {
    o.is_rows = false;
    for (auto& [_, t] : s->dense) { auto* c = content(t.second); if (!c) return std::nullopt; o.dense.emplace_back(t.first, c->id); }
    for (auto& [_, t] : s->low_rank) {
      auto *u = content(t.u), *v = content(t.v);
      if (!u || !v) return std::nullopt;
      o.low_rank.emplace_back(t.coeff, u->id, v->id);
    }
    std::ranges::sort(o.dense, {}, [](auto& x) { return x.second; });
    std::ranges::sort(o.low_rank, {}, [](auto& x) { return std::pair{std::get<1>(x), std::get<2>(x)}; });
    return o;
  }
  auto r = as_rows(e);
  if (!r || r->affine) return std::nullopt;
  std::vector<const Content*> cs;
  for (auto& l : r->srcs) { cs.push_back(content(l)); if (!cs.back()) return std::nullopt; }
  o.rows.reserve(r->ids->size());
  std::size_t k = 0;
  for (auto i : *r->ids) {
    if (i < r->srcs[k]->row_base || i >= r->srcs[k]->row_base + r->srcs[k]->rows)
      for (k = 0; i >= r->srcs[k]->row_base + r->srcs[k]->rows; ) ++k;
    o.rows.push_back(cs[k]->rows[static_cast<std::size_t>(i - r->srcs[k]->row_base)]);
  }
  if (as_matrix) { o.is_rows = false; o.dense.emplace_back(1.0, matrix_id(o.rows, e->dtype, e->cols)); o.rows.clear(); }
  return o;
}

LeafPtr Engine::ghost(std::int64_t rows, std::int64_t cols, at::ScalarType dtype) {
  auto l = std::make_shared<Leaf>();
  l->id = next_++;
  l->rows = rows; l->cols = cols; l->dtype = dtype;
  l->ghost = true;
  l->row_base = next_row_;
  next_row_ += rows;
  l->content = std::make_shared<Content>();
  return l;
}

void Engine::recall(const Request& r, double native_s) {
  if (!store_) return;
  auto leaves = r.a->leaves();
  if (r.b != r.a) for (auto& l : r.b->leaves()) leaves.push_back(l);
  std::string memo = r.trans_a ? "T" : "N";
  std::set<LeafId> ids;
  for (auto& l : leaves) ids.insert(l->id);
  for (auto i : ids) memo += std::format("/{}", i);
  const bool shifted = [&] { auto *x = std::get_if<RowsExpr>(&r.a->node), *y = std::get_if<RowsExpr>(&r.b->node);
                             return (x && x->shift.defined()) || (y && y->shift.defined()); }();
  if (shifted) memo += "/c";
  if (recalled_.contains(memo)) return;
  const double hashing = hash_cost(leaves);
  if (hashing > 0.5 * native_s) return;  // not even identifying the operands would pay
  if (hashing > 0 && lookups_ <= 0) return;
  recalled_.insert(memo);
  store_->refresh();
  if (std::ranges::none_of(store_->results(), [&](auto& kv) {
        auto& s = *kv.second;
        return s.trans == r.trans_a && s.dtype == r.a->dtype && s.a.cols == r.a->cols && s.b.cols == r.b->cols && s.center_a.empty() != shifted; })) return;
  Timer timer{stats_.recall_s};
  if (hashing > 0) --lookups_;

  const auto dtype = r.a->dtype;
  const auto device = r.a->device;
  std::map<Id, LeafPtr> by_id;  // whole matrices this request is made of
  for (auto& l : leaves) { auto* c = content(l); if (!c) return; by_id.try_emplace(c->id, l); }

  // Where each pair of rows (or row of A, for products that keep rows of A) can be found in this process.
  // Rows of the request come first, so that duplicates resolve to the copy the request uses.
  auto raw = [&](const ExprPtr& e) -> std::optional<RowsExpr> { auto x = as_rows(e); if (x && x->affine) { x->affine = 0; x->scale = x->shift = at::Tensor(); } return x; };
  auto ra = raw(r.a);
  auto rb = r.b == r.a ? ra : raw(r.b);
  const bool gram = r.trans_a && ra && rb;
  auto target = !ra ? nullptr : pair_up(*ra, gram ? *rb : *ra);
  std::unordered_map<std::pair<Id, Id>, std::vector<Place>, PairHash> places;
  if (target)
    for (bool wanted : {true, false})
      for (auto& [_, p] : target->parts) {
        auto *x = content(p.x), *y = content(p.y);
        if (!x || !y) return;
        for (std::size_t i = 0; i < p.n.size(); ++i) if ((p.n[i] > 0) == wanted) places[{x->rows[i], y->rows[i]}].emplace_back(&p, static_cast<std::int64_t>(i));
      }

  std::vector<std::pair<std::size_t, StoredPtr>> found;  // rows in common, result
  std::unordered_set<std::pair<Id, Id>, PairHash> linked;
  auto overlap = [&](const StoredResult& s) {
    const auto& y = s.trans && s.b.is_rows ? s.b.rows : s.a.rows;
    std::size_t n = 0;
    for (std::size_t i = 0; i < y.size(); ++i) { std::pair<Id, Id> k{s.a.rows[i], y[i]}; n += places.contains(k) || linked.contains(k); }
    return n;
  };
  const Id left = r.a->is_leaf() ? content(r.a->leaf())->id : Id{};
  std::set<Id> taken;
  for (int round = 0; round < 2; ++round)  // second round: results that only overlap with something found in the first
    for (auto& [id, s] : store_->results()) {
      if (taken.contains(id) || s->trans != r.trans_a || s->dtype != dtype || s->a.cols != r.a->cols || s->b.cols != r.b->cols) continue;
      if (s->center_a.empty() == shifted) continue;
      // Made to a looser tolerance than this session's. (A native product is as good as computing it here.)
      if (!shifted && !s->direct && s->abs_error > cfg_.tolerance * s->norm) continue;
      const bool whole = r.a->is_leaf() && static_cast<std::int64_t>(s->a.rows.size()) == r.a->rows && matrix_id(s->a.rows, dtype, s->a.cols) == left;
      std::size_t n = 0;
      if (gram && s->b.is_rows) {
        if (shifted && r.a == r.b && !s->same) continue;
        n = overlap(*s);
      } else if (whole) {
        n = s->a.rows.size();
      } else if (!r.trans_a && target && !s->b.is_rows) {
        n = overlap(*s);
      }
      if (!n) continue;
      taken.insert(id);
      found.emplace_back(n, s);
      if (gram) for (std::size_t i = 0; i < s->a.rows.size(); ++i) linked.insert({s->a.rows[i], s->b.is_rows ? s->b.rows[i] : s->a.rows[i]});
    }
  std::ranges::stable_sort(found, std::greater{}, [](auto& x) { return x.first; });
  if (found.size() > 32) found.resize(32);
  if (!found.empty()) lookups_ = 8;

  // Rows that no operand has. The store may have kept them; they are needed to take them out of a result.
  std::unordered_map<std::pair<Id, Id>, Place, PairHash> foreign;
  std::vector<std::pair<Id, Id>> kept, lost;
  for (auto& [_, s] : found) {
    const auto& y = s->trans && s->b.is_rows ? s->b.rows : s->a.rows;
    for (std::size_t i = 0; i < y.size(); ++i) {
      std::pair<Id, Id> k{s->a.rows[i], y[i]};
      if (places.contains(k) || !foreign.try_emplace(k).second) continue;
      (store_->has_row(k.first) && store_->has_row(k.second) ? kept : lost).push_back(k);
    }
  }
  std::vector<RowPairs::Part> extra(2);
  for (int j = 0; j < 2; ++j) {
    auto& rows = j ? lost : kept;
    if (rows.empty()) continue;
    const auto n = static_cast<std::int64_t>(rows.size());
    auto make = [&](std::int64_t cols, bool second) {
      auto l = std::const_pointer_cast<Leaf>(ghost(n, cols, dtype));
      for (auto& k : rows) l->content->rows.push_back(second ? k.second : k.first);
      l->content->id = matrix_id(l->content->rows, dtype, cols);
      if (!j) l->fetch = [this, c = l->content.get(), cols, dtype, device](const std::vector<std::int64_t>* pos) -> at::Tensor {
        std::vector<Id> want;
        if (pos) for (auto i : *pos) want.push_back(c->rows[static_cast<std::size_t>(i)]);
        auto t = store_->load_rows(pos ? want : c->rows, dtype, cols);
        return t ? t->to(device) : at::Tensor();
      };
      return LeafPtr(l);
    };
    extra[j].x = make(r.a->cols, false);
    // Even A^T A may be reached from a stored A^T C where C differs from A in a few rows.
    const bool two = r.a != r.b || std::ranges::any_of(rows, [](auto& k) { return k.first != k.second; });
    extra[j].y = gram && two ? make(r.b->cols, true) : extra[j].x;
    for (std::int64_t i = 0; i < n; ++i) foreign[rows[static_cast<std::size_t>(i)]] = {&extra[j], i};
  }

  auto matrix = [&](const Id& id, std::int64_t rows, std::int64_t cols) -> LeafPtr {
    auto& l = by_id[id];
    if (!l || l->rows != rows || l->cols != cols) {
      auto g = std::const_pointer_cast<Leaf>(ghost(rows, cols, dtype));
      g->content->id = id;
      l = g;
    }
    return l;
  };
  auto factor = [&](const Id& id, std::int64_t rows) -> LeafPtr {  // U or V of a low-rank term; rank unknown until found
    if (auto it = by_id.find(id); it != by_id.end() && it->second->rows == rows) return it->second;
    auto m = store_->find_matrix(id);
    auto g = std::const_pointer_cast<Leaf>(ghost(rows, m ? m->second : 1, dtype));
    g->content->id = id;
    if (m && static_cast<std::int64_t>(m->first.size()) == rows) {
      g->content->rows = m->first;
      g->fetch = [this, ids = m->first, cols = m->second, dtype, device](const std::vector<std::int64_t>*) -> at::Tensor {
        auto t = store_->load_rows(ids, dtype, cols);
        return t ? t->to(device) : at::Tensor();
      };
    }
    return by_id[id] = g;
  };

  for (auto& [_, s] : found) {
    Request q{nullptr, nullptr, s->trans, {}, {}};
    const bool pairs = gram && s->b.is_rows;
    std::map<std::pair<Id, Id>, std::size_t> used;
    RowsExpr x, y;
    std::map<std::int64_t, LeafPtr> sx, sy;
    auto ix = std::make_shared<std::vector<std::int64_t>>(), iy = std::make_shared<std::vector<std::int64_t>>();
    const auto& second = s->trans && s->b.is_rows ? s->b.rows : s->a.rows;
    const bool whole = !pairs && r.a->is_leaf() && matrix_id(s->a.rows, dtype, s->a.cols) == left;
    if (whole) {
      q.a = r.a;
    } else {
      std::unordered_map<std::pair<Id, Id>, std::size_t, PairHash> nth;
      for (std::size_t i = 0; i < second.size(); ++i) {
        std::pair<Id, Id> k{s->a.rows[i], second[i]};
        Place at;
        if (auto it = places.find(k); it != places.end()) at = it->second[it->second.size() == 1 ? 0 : nth[k]++ % it->second.size()];
        else at = foreign.at(k);
        ix->push_back(at.first->x->row_base + at.second);
        iy->push_back(at.first->y->row_base + at.second);
        sx.emplace(at.first->x->row_base, at.first->x);
        sy.emplace(at.first->y->row_base, at.first->y);
      }
      for (auto& [_, l] : sx) x.srcs.push_back(l);
      x.ids = ix;
      q.a = rows_expr(std::move(x), s->a.cols, dtype, device);
    }
    if (pairs) {
      if (s->same) q.b = q.a;
      else {
        for (auto& [_, l] : sy) y.srcs.push_back(l);
        y.ids = iy;
        q.b = rows_expr(std::move(y), s->b.cols, dtype, device);
      }
    } else {
      const std::int64_t inner = s->trans ? static_cast<std::int64_t>(s->a.rows.size()) : s->a.cols;
      SumExpr sum;
      const auto id = s->b.is_rows ? matrix_id(s->b.rows, dtype, s->b.cols) : Id{};
      if (s->b.is_rows) { auto l = matrix(id, inner, s->b.cols); sum.dense.emplace(l->id, std::pair{1.0, l}); }
      for (auto& [c, i] : s->b.dense) { auto l = matrix(i, inner, s->b.cols); sum.dense.emplace(l->id, std::pair{c, l}); }
      for (auto& [c, u, v] : s->b.low_rank) {
        auto lu = factor(u, inner), lv = factor(v, s->b.cols);
        sum.low_rank.emplace(std::pair{lu->id, lv->id}, LowRankTerm{c, lu, lv});
      }
      q.b = std::make_shared<Expr>(Expr{inner, s->b.cols, dtype, device, std::move(sum)});
      // If B is one matrix that the request holds as a selection of rows, use the request's own description.
      if (!std::holds_alternative<SumExpr>(r.b->node) && !s->b.is_rows)
        if (auto o = portable(r.b, true); o && o->dense == s->b.dense && s->b.low_rank.empty()) q.b = r.b;
    }

    std::shared_ptr<const Center> center;
    if (!s->center_a.empty()) {
      const Id ca = sha(s->center_a.data(), s->center_a.size() * 8), cb = sha(s->center_b.data(), s->center_b.size() * 8);
      auto& c = centers_[{ca, cb}];
      if (!c) {
        auto vec = [&](const std::vector<double>& v) { return at::tensor(v, at::kDouble).to(device, dtype); };
        const at::Tensor t = vec(s->center_a);
        c = std::make_shared<Center>(Center{next_++, t, s->same ? t : vec(s->center_b)});
      }
      center = c;
    }
    std::string key = left_signature(q) + "@" + q.b->signature();
    if (center) key = std::format("C{}|{}", center->id, key);
    if (by_key_.contains(key)) continue;
    auto e = std::make_shared<Entry>(Entry{next_++, key, center ? "" : left_signature(q), q, {}, 0, s->abs_error, 0});
    e->stored = s;
    e->center = center;
    e->direct = s->direct;
    if (pairs) {
      auto a = as_rows(q.a), b = q.a == q.b ? a : as_rows(q.b);
      e->pairs = a && b ? pair_up(*a, *b) : nullptr;
      if (!e->pairs) continue;
    }
    lru_.push_back(e);  // behind everything this process computed itself
    by_key_[key] = std::prev(lru_.end());
    ++stats_.recalled;
  }
}

// Bring the data of a recalled entry into memory. False if it is gone or damaged, and the entry with it.
bool Engine::fetch(const EntryPtr& e) {
  if (e->result.defined()) return true;
  auto t = store_->load(*e->stored);
  if (!t) { ++stats_.invalidated; erase(e); return false; }
  e->result = t->to(e->request.a->device);
  e->version = e->result.unsafeGetTensorImpl()->version_counter().current_version();
  e->bytes = e->result.nbytes();
  bytes_ += e->bytes;
  while (bytes_ > cfg_.budget_bytes && lru_.back() != e) { ++stats_.evicted; erase(EntryPtr(lru_.back())); }
  ++stats_.fetched;
  return true;
}

double Engine::fetch_cost(const EntryPtr& e) const {
  if (e->result.defined()) return 0;
  return static_cast<double>(e->stored->bytes()) * (io_.read + (e->request.a->device.is_cuda() ? io_.transfer : 0)) + io_.open;
}

void Engine::remember(const Plan& plan) {
  auto todo = std::move(fresh_);
  fresh_.clear();
  if (!store_) return;
  Timer timer{stats_.remember_s};
  for (auto& e : todo) {
    if (!by_key_.contains(e->key) || !e->intact()) continue;
    const auto& r = e->request;
    const double n = static_cast<double>(r.trans_a ? r.a->rows : r.a->cols), m = static_cast<double>(r.trans_a ? r.a->cols : r.a->rows);
    const double native = mm_cost(cost_for(r), m, n, static_cast<double>(r.b->cols));
    // Worth writing only if getting it again, by whatever way got it now, would take longer than writing it (so that
    // one use pays for it), and computing it natively clearly longer than reading it back.
    const double bytes = static_cast<double>(e->result.nbytes());
    auto leaves = r.a->leaves();
    if (r.b != r.a) for (auto& l : r.b->leaves()) leaves.push_back(l);
    double writing = bytes;
    if (keep_rows_)
      for (auto& l : leaves) if (!l->ghost) if (auto* c = l->content.get(); !c || c->rows.empty() || !std::ranges::all_of(c->rows, [&](auto& i) { return store_->has_row(i); }))
        writing += static_cast<double>(l->rows * l->cols) * at::elementSize(l->dtype) * (r.trans_a && e->pairs ? 1 : 0);
    const double again = plan.kind == "native" || plan.kind.empty() ? native : std::min(native, plan.predicted_s);
    if (again < writing * io_.write || native < 2 * (bytes * (io_.read + (r.a->device.is_cuda() ? io_.transfer : 0)) + io_.open) + 2 * hash_cost(leaves)) { ++stats_.not_kept; continue; }
    const bool pairs = r.trans_a && e->pairs;
    StoredResult s;
    s.trans = r.trans_a; s.same = r.a == r.b && pairs; s.direct = e->direct; s.dtype = r.a->dtype;
    auto a = portable(r.a, false);
    auto b = s.same ? a : portable(r.b, !pairs);
    if (!a || !a->is_rows || !b || (pairs && !b->is_rows)) { ++stats_.not_kept; continue; }
    settle(e);
    if (!(e->abs_error >= 0) || !std::isfinite(e->abs_error)) { ++stats_.not_kept; continue; }
    s.a = std::move(*a); s.b = std::move(*b);
    if (e->center) { s.center_a = to_vector(e->center->a); s.center_b = to_vector(e->center->b); }
    const at::Tensor t = e->result.to(at::kCPU).contiguous();
    s.rows = t.size(0); s.cols = t.size(1); s.abs_error = e->abs_error; s.norm = item(at::norm(t)); s.seconds = native; s.made_on = made_on_;
    if (keep_rows_) {
      auto keep = [&](const LeafPtr& l, const std::vector<std::int64_t>* pos) {
        auto* c = content(l);
        if (!c || l->ghost) return;
        std::vector<std::int64_t> want;
        std::vector<Id> id;
        for (std::int64_t i = 0, k = pos ? static_cast<std::int64_t>(pos->size()) : l->rows; i < k; ++i) {
          const auto j = pos ? (*pos)[static_cast<std::size_t>(i)] : i;
          if (!store_->has_row(c->rows[static_cast<std::size_t>(j)])) { want.push_back(j); id.push_back(c->rows[static_cast<std::size_t>(j)]); }
        }
        const at::Tensor all = want.empty() ? at::Tensor() : l->get();
        if (all.defined()) store_->put_rows(take_rows(all, want).to(at::kCPU).contiguous(), id);
      };
      if (pairs)
        for (auto& [_, p] : e->pairs->parts) {
          std::vector<std::int64_t> pos;
          for (std::size_t i = 0; i < p.n.size(); ++i) if (p.n[i] > 0) pos.push_back(static_cast<std::int64_t>(i));
          keep(p.x, &pos);
          if (p.y != p.x) keep(p.y, &pos);
        }
      else if (auto* sum = std::get_if<SumExpr>(&r.b->node))
        for (auto& [_, l] : sum->low_rank) { keep_matrix(l.u); keep_matrix(l.v); }
    }
    if (store_->put(std::move(s), t)) ++stats_.remembered;
  }
}

void Engine::keep_matrix(const LeafPtr& l) {
  auto* c = content(l);
  const at::Tensor t = l->get();
  if (c && t.defined()) store_->put_matrix(t.to(at::kCPU).contiguous(), c->rows);
}

std::size_t Engine::forget(const at::Tensor& t) {
  if (!store_) return 0;
  const at::Tensor c = t.detach().to(at::kCPU).contiguous();
  auto rows = row_ids(c);
  std::unordered_set<Id, IdHash> ids(rows.begin(), rows.end());
  ids.insert(matrix_id(rows, c.scalar_type(), c.size(1)));
  clear();
  return store_->forget(ids);
}

}  // namespace cf

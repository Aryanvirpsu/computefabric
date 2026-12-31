#include "store.hpp"

#include <ATen/Parallel.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <random>
#include <thread>
#include <type_traits>

namespace fs = std::filesystem;

namespace cf {
namespace {

using Clock = std::chrono::steady_clock;
struct Timer { double& t; Clock::time_point t0 = Clock::now(); ~Timer() { t += std::chrono::duration<double>(Clock::now() - t0).count(); } };

// File: magic | length of meta | digest of meta | meta | padding to 64 | payload.
// The magic also fixes the format version and, being read as an integer, the byte order.
constexpr std::uint64_t kMagic = 0x3130'4146'5349'4843;  // "CHISFA01" read little-endian
constexpr std::size_t kHead = 32, kPiece = std::size_t{1} << 20;
constexpr std::uint64_t kMaxMeta = std::uint64_t{1} << 30;
constexpr std::uint64_t kMaxDim = std::uint64_t{1} << 40;

struct Writer {
  std::string s;
  template <class T> void put(const T& v) { static_assert(std::is_trivially_copyable_v<T>); s.append(reinterpret_cast<const char*>(&v), sizeof v); }
  template <class T> void list(const std::vector<T>& v) { put<std::uint64_t>(v.size()); s.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T)); }
  void text(const std::string& t) { put<std::uint64_t>(t.size()); s += t; }
  void operand(const Operand& o) {
    put<std::uint8_t>(o.is_rows); put(o.cols); list(o.rows);
    put<std::uint64_t>(o.dense.size());
    for (auto& [c, i] : o.dense) { put(c); put(i); }
    put<std::uint64_t>(o.low_rank.size());
    for (auto& [c, u, v] : o.low_rank) { put(c); put(u); put(v); }
  }
};

struct BadFile {};

struct Reader {  // refuses to run past the end, whatever the lengths in the file say
  const char* p; std::size_t left;
  void raw(void* out, std::size_t n) { if (n > left) throw BadFile{}; if (n) std::memcpy(out, p, n); p += n; left -= n; }
  template <class T> T get() { T v; raw(&v, sizeof v); return v; }
  bool flag() { const auto v = get<std::uint8_t>(); if (v > 1) throw BadFile{}; return v; }
  std::int64_t dim() { const auto v = get<std::int64_t>(); if (v < 1 || static_cast<std::uint64_t>(v) > kMaxDim) throw BadFile{}; return v; }
  double number() { const auto v = get<double>(); if (!std::isfinite(v)) throw BadFile{}; return v; }
  std::size_t count(std::size_t each) { const auto n = get<std::uint64_t>(); if (n > left / each) throw BadFile{}; return static_cast<std::size_t>(n); }
  template <class T> std::vector<T> list() { std::vector<T> v(count(sizeof(T))); raw(v.data(), v.size() * sizeof(T)); return v; }
  std::string text() { std::string s(count(1), '\0'); raw(s.data(), s.size()); return s; }
  at::ScalarType dtype() { const auto v = get<std::uint8_t>(); if (v > 1) throw BadFile{}; return v ? at::kDouble : at::kFloat; }
  Operand operand() {
    Operand o;
    o.is_rows = flag(); o.cols = dim(); o.rows = list<Id>();
    o.dense.resize(count(24));
    for (auto& [c, i] : o.dense) { c = number(); i = get<Id>(); }
    o.low_rank.resize(count(40));
    for (auto& [c, u, v] : o.low_rank) { c = number(); u = get<Id>(); v = get<Id>(); }
    if (o.is_rows ? o.rows.empty() || !o.dense.empty() || !o.low_rank.empty() : !o.rows.empty() || (o.dense.empty() && o.low_rank.empty())) throw BadFile{};
    return o;
  }
};

std::uint64_t payload_offset(std::uint64_t meta) { return (kHead + meta + 63) / 64 * 64; }

// at::parallel_for only runs in parallel in code compiled with the OpenMP that PyTorch uses, so split by hand.
// f(begin, end) over [0, n); `bytes` is the total work, and small work stays on this thread.
template <class F> void spread(std::size_t n, std::size_t bytes, const F& f) {
  const std::size_t k = std::min<std::size_t>({static_cast<std::size_t>(std::max(1, at::get_num_threads())), n, bytes / (std::size_t{1} << 19) + 1});
  std::vector<std::thread> ts;
  std::size_t done = 0;
  try {
    for (std::size_t i = 1; i < k; ++i) { ts.emplace_back([&f, i, n, k] { f(n * (i - 1) / k, n * i / k); }); done = i; }
  } catch (const std::system_error&) {}  // no more threads to be had: do the rest here
  f(n * done / k, n);
  for (auto& t : ts) t.join();
}

bool regular(const fs::path& p) {  // a link could point anywhere
  std::error_code ec;
  return fs::is_regular_file(fs::symlink_status(p, ec)) && !ec;
}

void touch(const fs::path& p) { std::error_code ec; fs::last_write_time(p, fs::file_time_type::clock::now(), ec); }

}  // namespace

std::string Id::hex() const {
  std::string s;
  for (auto v : {a, b}) for (int i = 0; i < 8; ++i) s += std::format("{:02x}", static_cast<unsigned>(v >> (8 * i) & 0xff));
  return s;
}

std::vector<Id> row_ids(const at::Tensor& t) {
  std::vector<Id> out(static_cast<std::size_t>(t.size(0)));
  const char* p = static_cast<const char*>(t.const_data_ptr());
  const std::size_t n = static_cast<std::size_t>(t.size(1)) * t.element_size();
  spread(out.size(), t.nbytes(), [&](std::size_t b, std::size_t e) { for (auto i = b; i < e; ++i) out[i] = sha(p + i * n, n); });
  return out;
}

Id matrix_id(const std::vector<Id>& rows, at::ScalarType dtype, std::int64_t cols) {
  Writer w;
  w.text("matrix"); w.put<std::uint8_t>(dtype == at::kDouble); w.put(cols); w.list(rows);
  return sha(w.s.data(), w.s.size());
}

namespace {
// Digest of n bytes at p; fill(offset, count), if given, first puts them there, from several threads.
template <class F> std::optional<Id> pieces_id(const char* p, std::size_t n, const F& fill) {
  const std::size_t k = (n + kPiece - 1) / kPiece;
  std::vector<Id> parts(k);
  std::atomic<bool> ok{true};
  spread(k, n, [&](std::size_t b, std::size_t e) {
    if (!fill(b * kPiece, std::min(n, e * kPiece) - b * kPiece, [&](std::size_t at, std::size_t size) { parts[at / kPiece] = sha(p + at, size); })) ok = false;
  });
  if (!ok) return std::nullopt;
  Writer w;
  w.text("bytes"); w.put<std::uint64_t>(n); w.list(parts);
  return sha(w.s.data(), w.s.size());
}
}  // namespace

Id bytes_id(const at::Tensor& t) {
  const std::size_t n = t.nbytes();
  return *pieces_id(static_cast<const char*>(t.const_data_ptr()), n, [](std::size_t from, std::size_t size, const auto& done) {
    for (std::size_t at = from; at < from + size; at += kPiece) done(at, std::min(kPiece, from + size - at));
    return true;
  });
}

Store::Store(fs::path dir, std::size_t budget) : dir_(std::move(dir)), budget_(budget) {
  fs::create_directories(dir_);
  std::error_code ec;
  // Left behind by writers that died. Live writers finish within the hour.
  for (auto& f : fs::directory_iterator(dir_, ec))
    if (f.path().extension() == ".tmp" && regular(f.path()) && fs::file_time_type::clock::now() - f.last_write_time(ec) > std::chrono::hours(1)) fs::remove(f.path(), ec);
  refresh();
}

void Store::drop(const fs::path& p) {
  std::erase_if(results_, [&](auto& kv) { return kv.second->path == p; });
  if (auto it = blocks_.find(p); it != blocks_.end()) {
    std::erase_if(row_at_, [&](auto& kv) { return kv.second.first == it->second; });
    blocks_.erase(it);
  }
  seen_.erase(p);
}

void Store::refresh() {
  Timer timer{stats_.scan_s};
  std::set<fs::path> now;
  std::error_code ec;
  for (auto& f : fs::directory_iterator(dir_, ec)) if (f.path().extension() == ".cf") now.insert(f.path());
  std::vector<fs::path> gone;
  for (auto& p : seen_) if (!now.contains(p)) gone.push_back(p);
  for (auto& p : gone) drop(p);
  for (auto& p : now)
    if (!seen_.contains(p)) { seen_.insert(p); if (!open(p)) ++stats_.damaged; }
}

// Read and check everything except the payload.
bool Store::open(const fs::path& p) try {
  if (!regular(p)) return false;
  std::ifstream f(p, std::ios::binary);
  std::uint64_t head[2]; Id digest;
  if (!f.read(reinterpret_cast<char*>(head), 16) || !f.read(reinterpret_cast<char*>(&digest), 16)) return false;
  std::error_code ec;
  const std::uint64_t size = fs::file_size(p, ec);
  if (ec || head[0] != kMagic || head[1] > kMaxMeta || head[1] + kHead > size) return false;
  std::string meta(static_cast<std::size_t>(head[1]), '\0');
  if (!f.read(meta.data(), static_cast<std::streamsize>(meta.size())) || sha(meta.data(), meta.size()) != digest) return false;
  Reader r{meta.data(), meta.size()};
  const std::uint64_t offset = payload_offset(head[1]);
  if (r.flag()) {  // a result
    auto e = std::make_shared<StoredResult>();
    e->trans = r.flag(); e->same = r.flag(); e->direct = r.flag(); e->dtype = r.dtype();
    e->a = r.operand();
    e->b = e->same ? e->a : r.operand();
    e->center_a = r.list<double>(); e->center_b = r.list<double>();
    e->rows = r.dim(); e->cols = r.dim();
    e->abs_error = r.number(); e->norm = r.number(); e->seconds = r.number(); e->made_on = r.text(); e->id = r.get<Id>(); e->payload = r.get<Id>();
    const auto n = [](const std::vector<double>& v) { return static_cast<std::int64_t>(v.size()); };
    if (r.left || !e->a.is_rows || e->abs_error < 0 || e->cols != e->b.cols || (e->trans && e->rows != e->a.cols) ||
        (!e->trans && e->rows != static_cast<std::int64_t>(e->a.rows.size())) || (n(e->center_a) && (!e->trans || n(e->center_a) != e->rows)) ||
        (n(e->center_b) && n(e->center_b) != e->cols) || (e->center_a.empty() != e->center_b.empty()) ||
        (e->trans && e->b.is_rows && e->a.rows.size() != e->b.rows.size()) || e->rows > static_cast<std::int64_t>(kMaxDim) / e->cols ||
        offset + e->bytes() != size) return false;
    e->path = p; e->offset = offset;
    results_[e->id] = e;
  } else {  // a block of rows
    auto b = std::make_shared<Block>();
    b->dtype = r.dtype(); b->cols = r.dim(); b->rows = r.list<Id>();
    if (r.left || b->rows.empty() || b->cols > static_cast<std::int64_t>(kMaxDim) / static_cast<std::int64_t>(b->rows.size()) ||
        offset + b->rows.size() * static_cast<std::uint64_t>(b->cols) * at::elementSize(b->dtype) != size) return false;
    b->path = p; b->offset = offset;
    blocks_[p] = b;
    for (std::size_t i = 0; i < b->rows.size(); ++i) row_at_.try_emplace(b->rows[i], b, static_cast<std::int64_t>(i));
  }
  return true;
} catch (const BadFile&) { return false; } catch (const std::exception&) { return false; }

bool Store::write(const std::string& name, const std::string& meta, const void* data, std::size_t bytes) {
  Timer timer{stats_.write_s};
  const std::uint64_t start = payload_offset(meta.size()), total = start + bytes;
  if (total > budget_) return false;
  make_room(total);
  static std::atomic<unsigned> serial{0};
  static const unsigned long long self = (static_cast<unsigned long long>(std::random_device{}()) << 32) | std::random_device{}();
  const fs::path tmp = dir_ / std::format("{}.{:x}-{}.tmp", name, self, serial++), final = dir_ / (name + ".cf");
  std::error_code ec;
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    const std::uint64_t head[2] = {kMagic, meta.size()};
    const Id digest = sha(meta.data(), meta.size());
    const char pad[64] = {};
    f.write(reinterpret_cast<const char*>(head), 16);
    f.write(reinterpret_cast<const char*>(&digest), 16);
    f.write(meta.data(), static_cast<std::streamsize>(meta.size()));
    f.write(pad, static_cast<std::streamsize>(start - kHead - meta.size()));
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    f.close();
    if (!f) { fs::remove(tmp, ec); return false; }
  }
  fs::rename(tmp, final, ec);  // atomic: readers see the old file, no file, or the whole new one
  if (ec) { fs::remove(tmp, ec); return false; }
  drop(final);
  seen_.insert(final);
  ++stats_.writes;
  stats_.written_bytes += total;
  return open(final);
}

bool Store::put(StoredResult r, const at::Tensor& t) {
  Writer key;  // what was computed, not how or where
  key.put<std::uint8_t>(r.trans); key.put<std::uint8_t>(r.dtype == at::kDouble); key.operand(r.a); key.operand(r.b); key.list(r.center_a); key.list(r.center_b);
  r.id = sha(key.s.data(), key.s.size());
  if (results_.contains(r.id)) return true;
  r.payload = bytes_id(t);
  Writer w;
  for (bool b : {true, r.trans, r.same, r.direct, r.dtype == at::kDouble}) w.put<std::uint8_t>(b);
  w.operand(r.a);
  if (!r.same) w.operand(r.b);
  w.list(r.center_a); w.list(r.center_b); w.put(r.rows); w.put(r.cols); w.put(r.abs_error); w.put(r.norm); w.put(r.seconds); w.text(r.made_on); w.put(r.id); w.put(r.payload);
  return write("r-" + r.id.hex(), w.s, t.const_data_ptr(), t.nbytes());
}

std::optional<at::Tensor> Store::load(const StoredResult& r) {
  Timer timer{stats_.read_s};
  at::Tensor t = at::empty({r.rows, r.cols}, r.dtype);
  char* data = static_cast<char*>(t.mutable_data_ptr());
  const auto got = pieces_id(data, t.nbytes(), [&](std::size_t from, std::size_t size, const auto& done) {
    std::ifstream f;
    f.rdbuf()->pubsetbuf(nullptr, 0);
    f.open(r.path, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(r.offset + from));
    for (std::size_t at = from; f && at < from + size; at += kPiece) {
      const std::size_t some = std::min(kPiece, from + size - at);
      if (f.read(data + at, static_cast<std::streamsize>(some))) done(at, some);
    }
    return static_cast<bool>(f);
  });
  if (got != r.payload) {
    const fs::path p = r.path;  // r may die with its entry
    const Id id = r.id, payload = r.payload;
    drop(p);
    // Evicted, or evicted and written again with other roundings, is not damaged.
    if (fs::exists(p)) {
      seen_.insert(p);
      const bool ok = open(p);
      if (!ok || !results_.contains(id) || results_.at(id)->payload == payload) { ++stats_.damaged; drop(p); seen_.insert(p); }
    }
    return std::nullopt;
  }
  touch(r.path);
  ++stats_.reads;
  stats_.read_bytes += t.nbytes();
  return t;
}

bool Store::put_rows(const at::Tensor& t, const std::vector<Id>& ids) {
  std::vector<std::int64_t> pos;
  std::vector<Id> keep;
  std::unordered_set<Id, IdHash> mine;
  for (std::size_t i = 0; i < ids.size(); ++i)
    if (!has_row(ids[i]) && mine.insert(ids[i]).second) { pos.push_back(static_cast<std::int64_t>(i)); keep.push_back(ids[i]); }
  if (pos.empty()) return true;
  const at::Tensor rows = pos.size() == ids.size() ? t : t.index_select(0, at::tensor(pos, at::kLong));
  return write_block(rows, keep);
}

bool Store::write_block(const at::Tensor& rows, const std::vector<Id>& ids) {
  Writer w;
  w.put<std::uint8_t>(0); w.put<std::uint8_t>(rows.scalar_type() == at::kDouble); w.put(rows.size(1)); w.list(ids);
  return write("b-" + sha(w.s.data(), w.s.size()).hex(), w.s, rows.const_data_ptr(), rows.nbytes());
}

bool Store::put_matrix(const at::Tensor& t, const std::vector<Id>& ids) {
  return find_matrix(matrix_id(ids, t.scalar_type(), t.size(1))) || write_block(t, ids);
}

std::optional<std::pair<std::vector<Id>, std::int64_t>> Store::find_matrix(const Id& id) const {
  for (auto& [_, b] : blocks_) if (matrix_id(b->rows, b->dtype, b->cols) == id) return std::pair{b->rows, b->cols};
  return std::nullopt;
}

std::optional<at::Tensor> Store::load_rows(const std::vector<Id>& ids, at::ScalarType dtype, std::int64_t cols) {
  Timer timer{stats_.read_s};
  at::Tensor out = at::empty({static_cast<std::int64_t>(ids.size()), cols}, dtype);
  const std::size_t n = static_cast<std::size_t>(cols) * at::elementSize(dtype);
  std::map<fs::path, std::vector<std::pair<std::int64_t, std::size_t>>> plan;  // file -> (row there, row here)
  for (std::size_t i = 0; i < ids.size(); ++i) {
    auto it = row_at_.find(ids[i]);
    if (it == row_at_.end() || it->second.first->dtype != dtype || it->second.first->cols != cols) return std::nullopt;
    plan[it->second.first->path].emplace_back(it->second.second, i);
  }
  char* p = static_cast<char*>(out.mutable_data_ptr());
  for (auto& [path, rows] : plan) {
    std::ranges::sort(rows);
    const auto offset = blocks_.at(path)->offset;
    std::ifstream f(path, std::ios::binary);
    std::vector<char> run;
    for (std::size_t i = 0; f && i < rows.size();) {
      std::size_t j = i + 1;
      while (j < rows.size() && rows[j].first == rows[j - 1].first + 1) ++j;
      run.resize((j - i) * n);
      f.seekg(static_cast<std::streamoff>(offset + static_cast<std::uint64_t>(rows[i].first) * n));
      if (!f.read(run.data(), static_cast<std::streamsize>(run.size()))) break;
      for (std::size_t k = i; k < j; ++k) std::memcpy(p + rows[k].second * n, run.data() + (k - i) * n, n);
      i = j;
    }
    if (!f) { f.close(); stats_.damaged += fs::exists(path); drop(fs::path(path)); return std::nullopt; }
    f.close();
    touch(path);
  }
  const auto got = row_ids(out);  // a row is its own checksum
  for (std::size_t i = 0; i < ids.size(); ++i)
    if (got[i] != ids[i]) { ++stats_.damaged; drop(fs::path(row_at_.at(ids[i]).first->path)); return std::nullopt; }
  ++stats_.reads;
  stats_.read_bytes += out.nbytes();
  return out;
}

bool Store::remove(const fs::path& p) {
  std::error_code ec;
  fs::remove(p, ec);  // fails on Windows while another process reads it
  if (fs::exists(p, ec)) return false;
  drop(p);
  return true;
}

// Least recently used first. Budgets of concurrent writers can overshoot until the next write.
void Store::make_room(std::size_t bytes) {
  std::vector<std::tuple<fs::file_time_type, std::uint64_t, fs::path>> files;
  std::uint64_t used = 0;
  std::error_code ec;
  for (auto& f : fs::directory_iterator(dir_, ec)) {
    if (f.path().extension() != ".cf") continue;
    const auto size = f.file_size(ec);
    if (ec) continue;
    files.emplace_back(f.last_write_time(ec), size, f.path());
    used += size;
  }
  std::ranges::sort(files);
  for (auto& [_, size, path] : files) {
    if (used + bytes <= budget_) break;
    if (remove(path)) { used -= size; ++stats_.evicted; }
  }
}

std::size_t Store::used_bytes() const {
  std::size_t n = 0;
  std::error_code ec;
  for (auto& f : fs::directory_iterator(dir_, ec)) if (f.path().extension() == ".cf") n += static_cast<std::size_t>(f.file_size(ec));
  return n;
}

std::size_t Store::forget(const std::unordered_set<Id, IdHash>& ids) {
  refresh();
  std::vector<fs::path> hit;
  auto uses = [&](const Operand& o, at::ScalarType t) {
    if (o.is_rows) return ids.contains(matrix_id(o.rows, t, o.cols)) || std::ranges::any_of(o.rows, [&](auto& i) { return ids.contains(i); });
    return std::ranges::any_of(o.dense, [&](auto& x) { return ids.contains(x.second); }) ||
           std::ranges::any_of(o.low_rank, [&](auto& x) { return ids.contains(std::get<1>(x)) || ids.contains(std::get<2>(x)); });
  };
  for (auto& [_, r] : results_) if (uses(r->a, r->dtype) || uses(r->b, r->dtype)) hit.push_back(r->path);
  for (auto& [p, b] : blocks_) if (std::ranges::any_of(b->rows, [&](auto& i) { return ids.contains(i); })) hit.push_back(p);
  std::size_t left = 0;
  for (auto& p : hit) left += !remove(p);
  if (left) throw std::runtime_error(std::format("{} file(s) are in use by another process and were not deleted", left));
  return hit.size();
}

void Store::clear() {
  refresh();
  for (auto p : std::vector<fs::path>(seen_.begin(), seen_.end())) remove(p);
}

}  // namespace cf

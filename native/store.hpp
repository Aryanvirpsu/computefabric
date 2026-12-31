// Persistent history (EXP-04A): results and source rows on disk, identified by content.
//
// One directory, one user. Files are written once under a name derived from their contents and never changed, so
// processes can share the directory without locks. Everything read back is checked against its digest. Digests catch
// accidents; they do not authenticate, because whoever can write to the directory can also write matching digests.
#pragma once

#include <ATen/ATen.h>

#include <array>
#include <compare>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cf {

struct Id {  // SHA-256 cut to 128 bits
  std::uint64_t a = 0, b = 0;
  auto operator<=>(const Id&) const = default;
  std::string hex() const;
};
struct IdHash { std::size_t operator()(const Id& i) const { return static_cast<std::size_t>(i.a); } };

std::array<unsigned char, 32> sha256(const void* p, std::size_t n, bool allow_fast);  // allow_fast: use CPU instructions for it
Id sha(const void* p, std::size_t n);
std::vector<Id> row_ids(const at::Tensor& t);  // t: contiguous 2-D CPU tensor; equal bytes, equal id
Id matrix_id(const std::vector<Id>& rows, at::ScalarType dtype, std::int64_t cols);
Id bytes_id(const at::Tensor& t);  // of a contiguous CPU tensor, hashed in parallel

// An operand by content: a list of rows, or a sum  sum c_i M_i + sum d_j U_j V_j^T  of whole matrices.
struct Operand {
  bool is_rows = true;
  std::int64_t cols = 0;
  std::vector<Id> rows;
  std::vector<std::pair<double, Id>> dense;
  std::vector<std::tuple<double, Id, Id>> low_rank;
};

struct StoredResult {  // op(A) B, or (A - 1 a^T)^T (B - 1 b^T) if a centre is given
  bool trans = false, same = false, direct = false;
  at::ScalarType dtype = at::kFloat;
  Operand a, b;
  std::vector<double> center_a, center_b;  // empty: none
  std::int64_t rows = 0, cols = 0;
  double abs_error = 0, norm = 0, seconds = 0;  // seconds: predicted cost of computing it natively where it was made
  std::string made_on;                // device, library version
  // set by the store
  Id id;
  Id payload;
  std::filesystem::path path;
  std::uint64_t offset = 0;
  std::size_t bytes() const { return static_cast<std::size_t>(rows * cols) * at::elementSize(dtype); }
};
using StoredPtr = std::shared_ptr<const StoredResult>;

class Store {
 public:
  Store(std::filesystem::path dir, std::size_t budget_bytes);

  void refresh();  // notice files added or removed by other processes
  const std::map<Id, StoredPtr>& results() const { return results_; }
  std::optional<at::Tensor> load(const StoredResult& r);  // nothing if missing or damaged
  bool put(StoredResult r, const at::Tensor& t);

  bool has_row(const Id& id) const { return row_at_.contains(id); }
  bool put_rows(const at::Tensor& t, const std::vector<Id>& ids);  // t: contiguous CPU, one id per row
  // A whole matrix, rows in order. Kept in one block so that its id can be found again.
  bool put_matrix(const at::Tensor& t, const std::vector<Id>& ids);
  std::optional<std::pair<std::vector<Id>, std::int64_t>> find_matrix(const Id& id) const;  // row ids, columns
  std::optional<at::Tensor> load_rows(const std::vector<Id>& ids, at::ScalarType dtype, std::int64_t cols);

  std::size_t forget(const std::unordered_set<Id, IdHash>& ids);  // delete everything derived from these rows or matrices
  void clear();
  std::size_t used_bytes() const;

  struct Stats {
    std::uint64_t reads = 0, writes = 0, damaged = 0, evicted = 0, read_bytes = 0, written_bytes = 0;
    double read_s = 0, write_s = 0, scan_s = 0;
  };
  const Stats& stats() const { return stats_; }

 private:
  struct Block { at::ScalarType dtype; std::int64_t cols; std::vector<Id> rows; std::filesystem::path path; std::uint64_t offset; };
  using BlockPtr = std::shared_ptr<const Block>;

  bool write(const std::string& name, const std::string& meta, const void* data, std::size_t bytes);
  bool write_block(const at::Tensor& rows, const std::vector<Id>& ids);
  void make_room(std::size_t bytes);
  bool open(const std::filesystem::path& p);
  void drop(const std::filesystem::path& p);
  bool remove(const std::filesystem::path& p);

  std::filesystem::path dir_;
  std::size_t budget_;
  std::set<std::filesystem::path> seen_;
  std::map<Id, StoredPtr> results_;
  std::map<std::filesystem::path, BlockPtr> blocks_;
  std::unordered_map<Id, std::pair<BlockPtr, std::int64_t>, IdHash> row_at_;
  Stats stats_;
};

}  // namespace cf

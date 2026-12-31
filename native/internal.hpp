// Shared by engine.cpp and discover.cpp only.
#pragma once

#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace cf {

using Clock = std::chrono::steady_clock;
struct Timer {  // adds its lifetime to a counter
  double& total;
  Clock::time_point t0 = Clock::now();
  ~Timer() { total += std::chrono::duration<double>(Clock::now() - t0).count(); }
};

inline double unit_roundoff(at::ScalarType t) { return t == at::kDouble ? 0x1p-53 : 0x1p-24; }

// Error constants. These give statistical estimates, not worst-case bounds: rounding errors in long
// sums mostly cancel, and worst-case bounds would reject nearly everything. tests/test_engine.py
// checks measured error against the estimate over many shapes and scales.
inline constexpr double kMatmul = 8, kAdd = 4;

// Error of a computed product P = X Y with inner dimension n. The first term covers data of one sign,
// where P is large; the second covers mixed signs, where terms partly cancel and P is about sqrt(n)
// smaller than ||X|| ||Y||.
// Error also grows with sqrt(n). MKL sums in blocks, which hides it until n is in the thousands; CUDA
// kernels show it from a few hundred. The divisors are fitted to measurements (docs/EXPERIMENTS.md).
struct Rounding { double u; bool cuda; };
inline double product_error(Rounding k, double size, double nx, double ny, double n) {
  const double growth = std::max(1.0, std::sqrt(n) / (k.cuda ? 16 : 48));
  return kMatmul * k.u * growth * (size + nx * ny / std::sqrt(n));
}

// Single-precision CUDA kernels lose accuracy with the number of rows: 3.6e-5 relative error for X^T X with
// 7188 rows of real image features. Alone that is mostly harmless, because the error leaves X^T X nearly
// positive semidefinite; differences of such results lose that property and can make a ridge system singular.
// Products that will be added and subtracted are therefore summed in short blocks (docs/EXPERIMENTS.md).
inline constexpr std::int64_t kBlock = 256;
inline bool in_blocks(const at::Tensor& x) { return x.is_cuda() && x.scalar_type() == at::kFloat && x.size(0) > kBlock; }
inline at::Tensor gram_mm(const at::Tensor& x, const at::Tensor& y) {  // x^T y
  if (!in_blocks(x)) return at::mm(x.t(), y);
  at::Tensor g = at::zeros({x.size(1), y.size(1)}, x.options());
  for (std::int64_t i = 0; i < x.size(0); i += kBlock) {
    const auto n = std::min(kBlock, x.size(0) - i);
    g.addmm_(x.narrow(0, i, n).t(), y.narrow(0, i, n));
  }
  return g;
}
inline double gram_error(Rounding k, double size, double nx, double ny, double n) {
  if (!k.cuda || k.u < 1e-10) return product_error(k, size, nx, ny, n);
  return 4 * kMatmul * k.u * (size + nx * ny / std::sqrt(n));  // fitted with a margin, one-signed data included
}

ExprPtr leaf_expr(const LeafPtr& l, const at::Device& d);
LeafPtr make_leaf(LeafId id, const at::Tensor& t, bool owned);
std::string left_signature(const Request& r);
bool usable(const at::Tensor& t);
const LeafPtr& source_of(const RowsExpr& r, std::int64_t id);
at::Tensor take_rows(const at::Tensor& t, const std::vector<std::int64_t>& pos);
std::shared_ptr<const RowPairs> pair_up(const RowsExpr& a, const RowsExpr& b);
// Some rows of a source, read from the persistent history if that is where they are. Undefined if they are gone.
inline at::Tensor rows_of(const Leaf& l, const std::vector<std::int64_t>& pos) { return l.ghost ? l.fetch(&pos) : take_rows(l.get(), pos); }

}  // namespace cf

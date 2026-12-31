# EXP-01 feasibility report

**Decision: PIVOT.** The arithmetic savings are real, but a general synthesis engine is not justified. A narrower,
lineage-only tool for Gram-type statistics and frozen-activation sweeps might be.

Setup: Core Ultra 7 255H, 8 threads, PyTorch 2.16.0 CPU (MKL), float32, on battery. Speedups are ratios of medians.
See [LIMITATIONS](../../docs/LIMITATIONS.md) before quoting any number.

> **Correction from EXP-02:** these runs were on battery, which slowed native products more than reuse. On AC power the
> 25.5x result at n = 2048, rank 16 is about 14x. The conclusion does not change.
>
> **Added at closure (31 December 2026).** The same applies to section 2. On AC power, combining 2, 4 and 8 results ran about 21x, 12x
> and 7.5x faster, and 11x, 7x and 5x with the rank-16 term (`exp02/synthesis_rerun_exp02.json`).

## 1. The earlier 26x result reproduces, but overhead removes most of it

A low-rank change to B, reusing a stored A·B, compared with recomputing:

| n | Rank | Hand-written kernel | + lineage lookup | + integrity hash of history | Relationship found from values |
|---|---|---|---|---|---|
| 128 | 4 | 1.0x | 0.9x | 0.4x | 0.1x |
| 512 | 16 | 8.6x | 6.3x | 1.3x | 0.9x |
| 2048 | 16 | 25.5x | 25.2x | 4.2x | 4.0x |
| 2048 | 256 | 3.2x | 3.2x | 2.1x | 0.9x |
| 2048 | 1024 | 1.0x | 1.0x | 0.9x | 0.3x |
| 4096 | 16 | 31.4x | 31.5x | 7.6x | 6.8x |

- Lineage is nearly free on large matrices. Hashing or searching tensor contents is not.
- Gains vanish for small matrices and once rank approaches n/2.
- Discovery here compares against one known candidate. Searching a whole history costs more.

## 2. Combining several past results works

At n = 2048, combining 2, 4 and 8 stored results ran 31x, 17x and 9x faster than recomputing. With an extra rank-16 term it
was 15x, 11x and 7x. Finding the coefficients from values reduced the first three to 6x, 4x and 2.5x.

## 3. Negative controls behave as they should

| Case | Result of trying |
|---|---|
| Unrelated dense matrix, n = 512 / 1024 / 2048 | 0.35x / 0.62x / 0.79x |
| ReLU of a sum, same sizes | 0.37x / 0.66x / 0.77x |
| Scattered 0.1% change, n = 2048 | 0.83x by search; 5.8x with a sparse kernel (conversion cost excluded) |
| Thin output (16 columns) | 1.0x |

## 4. AI workloads

Real AlexNet weights and digit images; adapters trained here.

| Workload | Baseline | Gain |
|---|---|---|
| Validate a LoRA adapter on the first dense layer | Cached features | 2.8-3.0x; 1.7-1.8x if found from values |
| Same, including 30 training steps | Cached features | 1.34x (25% less time) |
| 11-point interpolation between two checkpoints | Cached features | 3.1x; 2.3x including building the history |
| 5-fold, 10-penalty ridge cross-validation | Exact-match Gram cache | 1.43x (30% less time) |
| Mean and Gram refreshed over 21 data batches | Recompute each time | 11.1x |

Reuse changed no predictions in the adapter and interpolation tests, and cross-validation accuracies were identical.

Three caveats matter more than the gains:

1. **Exact caching takes most of the win first.** Caching frozen features cut adapter validation from 7,483 ms to about
   465 ms. Synthesis then saved about another 310 ms. In cross-validation, exact caching gave 4.7x before synthesis added 1.43x.
2. **These gains equal a hand-written version.** The timed code *is* the hand-written version, without a planner. An
   engine can sell automation, not extra speed. Running LoRA unmerged with a plain cache gives the same saving, and
   SystemDS already has the append rule behind the Gram results.
3. **Nonlinearities stop reuse.** If one AlexNet layer changes, synthesis can save at most that layer's own time: 10-23%
   of the model for a convolution and 0.6-5% for a dense layer. Everything after it must be recomputed.

## 5. Ordinary training does not produce reusable changes

Rank of the weight change in a 1024 x 2304 layer, at a 1e-5 tolerance:

| Optimizer | 1 step | 4 steps | 16 steps | 100 steps |
|---|---|---|---|---|
| SGD | 32 | 127 | 503 | 1024 (full) |
| SGD + momentum + decay | 32 | 127 | 967 | 1024 |
| Adam | 1024 | 1024 | 1024 | 1024 |

Trying reuse on the high-rank cases ran at 0.83-0.95x of direct speed.

## 6. Numerical safety

- No float32 low-rank result was bitwise identical to direct execution. Typical relative error was 2.9e-7, against 2.6e-7
  for direct.
- 2,000 chained updates raised error to 1.2e-6, about 5x direct.
- **Cancellation is dangerous.** Subtracting results whose inputs differ by 1e-4 gave 0.3% error; at 1e-6 it gave 31%.
  The formula is still mathematically exact, so an engine must check for this.

## 7. Storage

A 2048 x 2048 result takes 16 MB. Recomputing took 62 ms, loading from warm disk cache 11 ms, and loading plus hashing 18 ms.
At n = 512, loading plus hashing was slower than recomputing.

## 8. Against the success criteria

| Target | Status |
|---|---|
| No incorrect reuse | None seen within tolerance in the workloads; cancellation shows it can happen |
| Synthesis from several results | Shown with hand-written plans |
| Automatic reconstruction, cost-aware fallback | Not built |
| 10-20% end-to-end saving on a realistic workload | Met on two small workloads (25%, 30%), before planner cost |
| Clear difference from exact caching | Partial: distributive rewriting plus an exact cache gives the same result |

## 9. Why PIVOT

- **Not GO:** gains need large matrices, declared relationships and a linear path to the output. Training breaks this, and
  prior systems cover much of the rest.
- **Not STOP:** two realistic workflows saved 25-30% beyond exact caching.

Proposed direction: a small PyTorch library where users declare variants (adapters, checkpoint blends, folds, appended data)
and it plans reuse from lineage alone. The main risk is demand: experts can write each case by hand in a few lines.

Before building much, find one outside workload where this matters and compare with SystemDS. The kill test is in the
[roadmap](../../docs/ROADMAP.md).

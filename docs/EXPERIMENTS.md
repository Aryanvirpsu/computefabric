# Experiments

## EXP-02 Minimal synthesis runtime — PIVOT

[Report](../reports/exp02/REPORT.md). Raw data: `reports/exp02/*.json`.

Error-estimate constants: relative error on CUDA grew from 3.3e-7 at n = 1,024 to 1.1e-6 at 4,096 and 2.0e-6 for sums of
16,384 terms, close to sqrt(n). MKL stayed near 2.6e-7 to n = 4,096 and reached 5.7e-7 at 8,985. Hence the divisors 16 and 48 in
`native/engine.cpp`.

Failed or negative results, kept on purpose:
- LoRA on every layer: no gain over exact caching.
- No single GPU operation came within 10% of hand-written code.
- Reuse was wrongly chosen for a 16-column output on CPU and for n = 1024, rank 64 on GPU.
- The first error estimate rejected all reuse; the second was too optimistic on GPU.
- EXP-01's 25x figure falls to 14x on AC power.

## EXP-01 Baseline and feasibility — PIVOT

[Report](../reports/exp01/REPORT.md). Raw data: `reports/exp01/*.json`.

Method:
- Baseline is the fastest native setup found by sweeping threads across PyTorch/MKL and NumPy/OpenBLAS.
- Strategies are warmed up, then timed in a reshuffled order each round.
- Algebra is tested exactly on integer matrices. Float error is measured against an independent float64 run.
- Each file records seed, versions, power state and background load.

Failed or negative results, kept on purpose:
- Reuse after ordinary training steps: Adam changes are full rank after one step.
- Value-based discovery on unrelated inputs: always a net loss except at n=512 with sparse changes (1.04x).
- Low-rank update on a thin 16-column output: no gain.
- The eigendecomposition variant of cross-validation, expected to be the best expert baseline, lost to plain Cholesky.
- PyTorch's default of 16 threads was tens of times slower than 8 for large products.

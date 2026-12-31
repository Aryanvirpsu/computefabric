# Experiments

## EXP-04A Persistent and transferable computation — STOP

[Report](../reports/exp04a/REPORT.md). Raw data: `reports/exp04a/*.json`.

Failed or negative results, kept on purpose:
- The three-program demonstration skipped 78% of the arithmetic and saved no time.
- All GPU workloads were 48-68% slower than plain PyTorch. The control with nothing to reuse was 49% slower on the CPU.
- Caching fixed blocks of rows, meant as the strongest baseline, was the slowest method everywhere.
- A first run with 9,216 features was discarded because Windows was swapping. A later one ran on battery and was replaced.
- Random programs found a wrong-row bug that hand-written tests missed.

## EXP-03 Automatic computational discovery — PIVOT

[Report](../reports/exp03/REPORT.md). Raw data: `reports/exp03/*.json`.

GPU accuracy of `XᵀX` in float32 (7,188 x 2,304 real features), relative to float64. This is why `kBlock` is 256. No raw file or script
was kept for this table:

| Rows per block | Time | Error, real data | Error, constant data |
|---|---|---|---|
| All at once | 8.1 ms | 3.6e-5 | 1.3e-5 |
| 2048 | 9.0 | 7.5e-6 | 1.2e-5 |
| 1024 | 9.4 | 3.7e-6 | 1.0e-5 |
| 512 | 10.7 | 1.7e-6 | 7.3e-6 |
| 256 | 13.1 | 8.4e-7 | 1.2e-6 |

Failed or negative results, kept on purpose:
- Held-out discovery reached 67% (CPU) and 69% (GPU) against a target of 80%.
- Every scikit-learn search on the GPU was slower than the best conventional baseline.
- Differences of plain GPU products wrecked a weakly regularised ridge before products were summed in blocks.
- Random programs found four bugs that hand-written tests missed.
- An early GPU run of the block suite was discarded: isolated-mode snapshots overflowed GPU memory and slowed whatever was timed
  next. Isolated mode is now timed alone.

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

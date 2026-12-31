# Decisions

1. **CPU-only PyTorch for now.** EXP-01 asks for CPU benchmarks; CUDA belongs to EXP-06.
2. **Python 3.13 in a project environment,** leaving system Python alone.
3. **8 threads.** Calibration chose it. The 16-thread default would have inflated every speedup.
4. **Reuse kernels live in `benchmarks/`,** not `src/`, so EXP-01 does not quietly become the engine.
5. **Models and data already on disk.** Nothing beyond Python packages was downloaded.
6. **Recommend PIVOT after EXP-01.** Reasons are in its report.

## EXP-02

7. **Link the C++ engine to PyTorch's own libraries.** All methods then use the same kernels, CUDA needs no toolkit, and
   PyTorch's change counter gives versioning without hashing.
8. **Keep synthesized results only when asked for twice.** They are cheap to rebuild and carry extra error.
9. **Check accuracy before returning,** even though the GPU stall costs more than planning. Returning unverified results would
   break the correctness contract.
10. **Allow a first request to run up to 10% slower** if that stores a reusable base result.
11. **No tensor searching.** EXP-01 showed it loses.
12. **Recommend PIVOT after EXP-02.** Reasons are in its report.

## EXP-03

13. **Watch operators, do not capture graphs.** Reuse here is between runs and across library code, where FX fails and Dynamo
    breaks the program into pieces.
14. **Only matrix products may be replaced.** Everything else runs as written, so a gap in the engine costs time, not
    correctness.
15. **Describe rows as multisets** instead of adding a rule each for append, delete, window and fold.
16. **Drop a relation when in doubt.** A mutated or exposed tensor becomes a new, unrelated one.
17. **Sum stored CUDA products in short blocks.** Slower per product, but differences of plain float32 products broke a ridge
    solve on real data.
18. **Freeze before the held-out suite, and keep its first result,** although it missed the target.
19. **scikit-learn as the outside workload.** It runs unmodified on PyTorch tensors and is not ours.
20. **Recommend PIVOT after EXP-03.** Reasons are in its report.

## EXP-04A

21. **Identify data by content, row by row.** Whole-file hashes miss every partial change.
22. **SHA-256, not a faster weak hash.** With the CPU's instructions and 8 threads it was not the bottleneck.
23. **One file per result, no database, no locks.** Write once, rename into place, check on reading.
24. **No pickle, no code in records.**
25. **Feed stored results to the existing planner** instead of writing a second one.
26. **No network code.** Its break-even speed was calculated instead.
27. **Recommend STOP after EXP-04A.** Reasons are in its report.

## Closure

28. **End development.** Reasons are in the [final report](../FINAL_REPORT.md).
29. **Correct published reports with dated notes at the top,** leaving the original text and raw data unchanged.
30. **Do not build a knowledge-transfer platform.** The idea is sound but lives inside specialist tools.

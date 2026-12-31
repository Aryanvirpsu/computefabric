# EXP-02: minimal computational synthesis runtime

> **Correction (EXP-03, December 2026).** The claim below that no result fell outside the documented tolerance is wrong as a
> general statement. If a low-rank factor belonging to an *older* stored result was changed in place, a later, unrelated request
> could silently use the changed factor; a small test was off by 9,000. The tests and benchmarks here never did that, so their
> numbers stand and are left as published. Fixed in EXP-03, with a regression test (`test_old_low_rank_factor_mutated`).
> EXP-03 also found that the GPU error estimate can be too low on real, one-signed data; see its report.
>
> **Added at closure (31 December 2026).** "11 of 17 on CPU" leaves out two operations at n = 256 where hand-written reuse was 1.3x and
> 2.0x faster than native and the engine was slower than native. Counting them, it is 11 of 19.

**Recommendation: PIVOT.** The runtime works and met its end-to-end targets. But for its best LoRA case, writing the
program one line differently and using an ordinary cache gives the same saving. Do not widen the engine (EXP-03 as planned)
until it can do something a user could not get that cheaply.

Setup: Core Ultra 7 255H (8 threads), RTX 5050 Laptop 8 GB, PyTorch 2.16.0+cu132, float32, on AC power. Medians.

## 1. Against the success criteria

| Target | Result | Verdict |
|---|---|---|
| 15% saved over native **and** exact caching on a meaningful workload | 28-31% scoring LoRA adapters on a transformer's last feed-forward layer; 16-41% refitting probes on growing data | **Met, with a large caveat** (section 3) |
| Within 10% of hand-written reuse, where reuse pays | Every end-to-end workload: -1% to +8%. Single operations: 11 of 17 on CPU, **0 of 17 on GPU** | **Met end to end, missed for single GPU operations** |
| Falls back when reuse is slower or unsafe | All unsafe test cases rejected. Two small operations misjudged, losing 0.05 and 0.14 ms | **Mostly met** |
| No results outside documented tolerance | None in 80 engine tests or any benchmark. One documented blind spot (section 5) | **Met** |

## 2. End-to-end workloads

Real pretrained models: wav2vec 2.0 speech transformer (12 layers) and AlexNet. "Exact" keeps every unchanged intermediate.

| Workload | Native | Exact cache | Hand | Auto | Auto vs exact |
|---|---|---|---|---|---|
| LoRA on last feed-forward layer, rank 4 | 2259 ms | 76.7 | 52.9 | 52.6 | **31% less** |
| Same, rank 8 | 2318 ms | 78.2 | 55.9 | 56.4 | **28% less** |
| Same, rank 16 | 2411 ms | 83.1 | 57.3 | 58.0 | **30% less** |
| LoRA on last layer's attention (q, v) | 2446 ms | 125.1 | 113.0 | 114.9 | 8% less |
| **LoRA on every layer (the usual recipe)** | 2489 ms | 1562 | 1555 | 1562 | **0%** |
| 11 strengths of one adapter, cold start included | not run | 924 | 648 | 653 | **29% less** |
| Ridge probes, 10 arrivals of speech features | 433 ms | same as native | 248 | 256 | **41% less** |
| Same, including feature extraction | 2180 ms | same as native | 1992 | 2051 | 6% less |
| Ridge probes on AlexNet features, GPU | 209 ms | same as native | 169 | 175 | **16% less** |
| Same, CPU | 1671 ms | same as native | 977 | 1057 | **37% less** |

Transcripts scored identically under all methods. Probe accuracy moved by at most 0.002 on the GPU, for hand-written reuse
as well: weakly regularised solves amplify differences that are within tolerance.

Scoring (transcribing and grading) is included. Adapter training and first-time feature extraction are not, except where
stated.

## 3. The caveat: a one-line rewrite does the same for LoRA

The exact cache above runs the merged program, `X @ (W + UVᵀ)`. Written as `X @ W + (X @ U)Vᵀ`, which is how LoRA is usually
run unmerged, an ordinary cache hits `X @ W`, and the arithmetic becomes the hand-written version. In the
microbenchmarks that split form with a plain cache matched hand-written speed.

- **PyTorch already removes this within one graph.** Its common-subexpression pass cut eight base products to one for split
  code, and left all eight for merged code. It does not act across separate calls.
- **S-LoRA and Punica** already share one base computation across adapters when serving.

What the runtime adds beyond an exact cache:

1. **Reuse without the base result.** From one stored variant it derives another: 6.5-11x faster than native on CPU and
   2.9-4.7x on GPU, where split code plus a cache gained nothing.
2. **Appended data without restructuring the program.**
3. **Automatic refusal** when reuse would be slow or inaccurate.

## 4. Single operations

| Case (speedup over native) | CPU hand | CPU auto | GPU hand | GPU auto |
|---|---|---|---|---|
| Low rank 8, n = 1024 | 10.2x | 6.6x | 3.6x | 1.0x |
| Low rank 8, n = 2048 | 8.5x | 11.8x | 8.4x | 3.9x |
| Low rank 8, n = 4096 | 16.0x | 16.2x | 11.1x | 8.6x |
| Two stored results plus rank 16, n = 4096 | 10.7x | 9.9x | 8.0x | 5.6x |
| Gram matrix, 1% more rows | 60.5x | 59.6x | 37.6x | 22.1x |

CPU differences under about 1 ms are noise, which is why auto sometimes beats hand.

- **Planning is cheap:** 3-37 µs.
- **The accuracy check is not, on a GPU.** Reading its result back stalls the pipeline for roughly 0.15-0.3 ms. That decides
  small operations and disappears in larger workloads.
- **Cold start:** at n = 2048 and 4096 the engine is ahead from the second related request on both devices. At n = 1024 on
  the GPU it never got ahead in 12.
- **Calibration:** 0.4-0.8 s once per device.
- **Controls:** unrelated inputs ran natively with 0-2% overhead at n = 2048.

**EXP-01 correction.** EXP-01 ran on battery, which slowed native products (71 ms) far more than memory-bound reuse. On AC
power, native takes 29 ms and the same rank-16 kernel gains **14x, not 25x**. Allocating a fresh output per request, as here,
lowers it further.

## 5. Correctness

- Largest error of any reused result: 3.0e-7 on CPU and 1.9e-6 on GPU, against a tolerance of 1e-5. No measured error
  exceeded 39% of the engine's own estimate.
- The estimate is statistical, not a proven bound.
- **Two faults were found and fixed here.** The first estimate was so cautious that nothing was ever reused. Its replacement
  was too optimistic for long GPU sums (real 2.0e-6, estimate 0.7e-6), though still inside tolerance. Both now have tests.
- **Known blind spot:** writes through `tensor.data`, or NumPy views, bypass PyTorch's change counter and can yield stale
  results. `copy_inputs=True` prevents it at a memory cost. A test documents the gap.

## 6. Memory and storage

- History for the feed-forward case is 550 MB on an 8 GB card: large for a 23 ms saving per adapter.
- Peak memory within a request was about the same for native, hand and auto.
- Stored results live in memory only. Nothing survives a restart, and disk storage was not built.

## 7. What is new, what is not

| | LINVIEW | HADAD | SystemDS / LIMA | ComputeFabric |
|---|---|---|---|---|
| When it acts | Compile time, fixed program | Rewrites a query | Runtime | Runtime |
| Low-rank updates | **Yes** | Not seen | No | Yes |
| Several stored results with weights | Not seen | Probably derivable | No | Yes |
| Appended rows | Not checked | Not seen | **Yes** | Yes |
| Finds reuse without annotations | No | Yes, from the query | **Yes** | **No** |
| Accuracy guard | Not seen | Not seen | Not seen | Yes |
| GPU | Not checked | Not seen | In MEMPHIS (not read) | Yes |

"Not seen" means absent from the parts read; see [RESEARCH](../../docs/RESEARCH.md).

- **Not new:** every algebraic rule, lineage keys, low-rank deltas, rewriting over stored results.
- **Possibly new:** solving for a result from a runtime history of mixed variants, with an accuracy guard and a
  calibrated cost model, on a GPU. This is a combination of known parts.
- **They are ahead on:** automatic capture (SystemDS), breadth of operators, iterative programs and inverses (LINVIEW), and
  completeness guarantees (HADAD). None was benchmarked here.

## 8. Recommendation

- **Not GO:** the usual LoRA setup gains nothing. The best LoRA case has a one-line substitute, and users must declare
  structure by hand, at which point they could write that line.
- **Not STOP:** the planner, guard and versioning work, and growing-data statistics gained 16-41% once features exist.

Two narrow steps before any EXP-03, in order:

1. **Data-block statistics.** Apply the existing solver to blocks of rows, so folds, deletions, and sliding windows come from
   stored pieces. EXP-01's cross-validation gain needs this and the current engine cannot do it.
2. **Automatic capture of ordinary PyTorch code.** Without it there is little reason to prefer this to a cache.

The general synthesis engine stays as the long-term direction. **Stop** if no outside user has a workload where step 1 saves
at least 15%.

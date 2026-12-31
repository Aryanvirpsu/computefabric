# EXP-03: Automatic computational discovery

> **Correction (closure, 31 December 2026).** In section 5, the raw data gives GPU overheads of 1.5% for fresh products and 0.5% for MLP
> inference, not 2% and 1%. The block-size measurements behind the GPU accuracy fix have no raw file or script. No conclusion changes.

December 2026. **Recommendation: PIVOT.** Do not build EXP-04 as a general engine.

Discovery works: ordinary PyTorch code, and unmodified scikit-learn, reuse earlier matrix products with nothing declared. But it
missed the discovery target, it helped only one of six outside searches on CPU and none on GPU, and hand-written code
stayed ahead nearly everywhere. The closest prior system, LIMA, already reuses products automatically.

## 1. Against the targets

| Target | Result | Verdict |
|---|---|---|
| Find 80% of profitable opportunities in a held-out suite | 22 of 33 on CPU (67%), 25 of 36 on GPU (69%) | **Missed** |
| Save 15% over strong conventional baselines on one outside workload | CPU: 41% on one of six scikit-learn searches, 11% or less on the rest. GPU: none, 4-43% slower | **Met once, on CPU only** |
| No declarations in application code | `with computefabric.auto():` around the program | **Met** |
| Automatic fallback | Unsupported, unsafe and unprofitable cases ran natively. It is not free (section 5) | **Met** |
| Correct within tolerance | Products: yes in all final tests. Later steps can amplify the difference (section 6) | **Met for products only** |
| An advantage beyond caching and hand-written rules | Beats caching on changing data. Loses to hand-written rules | **Partly** |

## 2. How it watches a program

Matrix products seen, out of those executed:

| Program | Function mode (chosen) | Dispatch mode | FX | Dynamo |
|---|---|---|---|---|
| Straight-line | 2 of 2 | 2 of 2 | 2 of 2 | 2 of 2, after a 2.1 s first call |
| Branch on data | 2 of 2 | 2 of 2 | Fails | 2 of 2, in two graphs |
| Loop to convergence | 101 of 101 | 101 of 101 | Fails | 0 |
| Write through `.data` | 2 of 2, **write visible** | 2 of 2, write invisible | 2 of 2 | 2 of 2 |
| scikit-learn Ridge | 5 of 5 | 5 of 5 | Fails | Fails |

An empty function mode adds about 2 microseconds per call, an empty dispatch mode 6-7. ComputeFabric adds 1-11, most on calls it
has to describe. Raw data: `observers.json`.

## 3. Outside workload: scikit-learn 1.10, unmodified

`GridSearchCV` on PyTorch tensors. "Digits" is 8,985 x 2,304 image features. The software is independent; we chose the searches.
Times are medians in ms. "Saved" compares with the faster of native and an exact cache.

| Search | CPU native | exact | auto | hand | **Saved** | GPU native | exact | auto | hand | **Saved** |
|---|---|---|---|---|---|---|---|---|---|---|
| Digits, ridge, 1 penalty, 10 folds* | 2607 | 2761 | 1536 | 717 | **41%** | 292 | 327 | 303 | 115 | **-4%** |
| Digits, ridge, 5 penalties, 5 folds | 4506 | 2356 | 2093 | 763 | **11%** | 689 | 584 | 667 | 242 | **-14%** |
| Digits, scaler + ridge, 5 penalties | 7569 | 5831 | 5972 | 778 | **-2%** | 937 | 812 | 970 | 241 | **-19%** |
| Digits, PCA + ridge, 3 sizes | 4697 | 3752 | 3466 | - | **8%** | 1418 | 1349 | 1448 | - | **-7%** |
| 60,000 x 1,000 synthetic, 5 penalties | 6956 | 4462 | 4442 | 637 | **0%** | 706 | 556 | 797 | 131 | **-43%** |
| 60,000 x 1,000 synthetic, 1 penalty | 1330 | 1519 | 1323 | 564 | **1%** | 145 | 166 | 194 | 55 | **-33%** |

*CPU figures from 11 repetitions; a first run of 3 gave 39%. Other CPU rows have 3 repetitions, GPU rows 5.

**Avoided arithmetic is not avoided time.** The engine skipped 54-91% of matrix-product arithmetic here. On the GPU, products are a
minority of the run: selecting rows, centring and solving still happen in full, and discovery alone cost 14-91 ms. The
hand-written version wins by never forming the folds. An engine that only replaces products cannot do that.

`torch.compile` fails on scikit-learn's Ridge (`InternalTorchDynamoError`).

## 4. Data blocks and changing weights

Programs written by us, so evidence of ability, not of demand. "Saved" is against the fastest of native, exact cache, PyTorch CSE and
`torch.compile`. "Specialist" is the standard incremental algorithm.

| Program | CPU auto | CPU specialist | GPU auto | GPU specialist | Arithmetic avoided |
|---|---|---|---|---|---|
| Ridge, data appended | 80% | 84% | 63% | 76% | 88% |
| Ridge, sliding window | 59% | 65% | 38% | 60% | 73% |
| Covariance of 8 overlapping samples | 50% | 82% | 63% | 82% | 82% |
| Ridge over 5 folds | 32% | 73% | 20% | 67% | 55% |
| 8 rank-8 variants of one matrix | 47% | 61% | 57% | 68% | 85-87% |
| 5 merges of 3 weight matrices | 30% | 37% | 35% | 41% | 62% |

- The specialist won every row. The engine's value is that nobody had to write it.
- Exact caching and CSE saved nothing: no product repeats exactly.
- `torch.compile` ran on three of the six programs, without Inductor's code generation, and matched native. Inductor could not run
  on this machine: no Triton for the GPU, and a compiler error on the CPU.
- This suite is **not** held out. It exposed a gap in recognising low-rank updates, which was fixed before these runs.

## 5. Cost when there is nothing to find

| Program | CPU | GPU |
|---|---|---|
| Fresh products | -4% | 2% |
| Fresh centred Gram matrices | 1% | 0% |
| MLP inference | 2% | 1% |
| Transformer inference | 7% | 9% |
| Training under autograd | 5% | 1% |
| Subspace iteration | 8% | 33% (very noisy: earlier run -53%) |
| 1,000 tiny products | **81%** | 13% |

- **First use** needs a one-off calibration: 0.8-1.2 s on CPU, 0.4 s on GPU. It is not in the timings above.
- **GPU memory** in section 3 rose by up to 390 MB over native.
- **Transfers:** 20-100 row-index copies and 8-28 small readbacks per GPU search.

**Isolated ownership** compares every tensor with a private copy. It made all twelve scikit-learn searches slower than the best
baseline, by 18-214%, copying up to 21 GB and comparing up to 74 GB in one search. In one test its snapshots
overflowed the 8 GB card. It is a debugging tool, not a default.

## 6. Correctness

**Tests.** 603 pass: the original 205 and 398 new ones. Random programs that mix reuse with mutations found four algebra or bookkeeping
bugs that the hand-written tests had missed. After the last of those fixes about 41,000 random programs passed, and 6,800 more after the
GPU change below. Error estimates cannot catch wrong algebra; only tests can.

**An error in EXP-02's published claim.** Changing a low-rank factor of an *older* stored result could silently corrupt a later answer.
Fixed, tested, and noted in the EXP-02 report. Its data is unchanged.

**GPU accuracy.** On the digits features, one native float32 `XᵀX` is already off by 3.6e-5. Adding and subtracting such results made
a weakly regularised ridge fail badly: R² of -3.70 instead of 0.65. Stored GPU products are now summed in short blocks, which cut the
error to 9e-7. That ridge then landed closer to the float64 answer (0.6543 against 0.6545) than native did (0.6471).

**Remaining risk.** For scaler + ridge, some features are nearly constant and scaling magnifies rounding. Scores moved by up to 0.05 on
CPU and 0.03 on GPU against native. A product within tolerance does not guarantee a result within tolerance.

## 7. Held-out suite

42 small programs, one per kind of opportunity, written after the engine was frozen and run once per device. The author of the engine
wrote them, so this is weaker than independent evidence. A hand-written reuse at least 10% faster than native defines "profitable".

- **Found:** repeats, scaled and summed weights, low-rank updates, row subsets, and every Gram matrix over added, removed, moved,
  masked or permuted rows, including ones whose base was never stored.
- **Missed, though the operations are supported:** transposed repeats, `torch.lerp`, sums on the left, changed or appended columns, column
  subsets, centring or scaling after only a raw Gram matrix was stored, and row-and-column subsets of a kernel matrix.
- **Missed, outside the contract:** `einsum`, `torch.cov`, `addmm`, sample weights, reassociation, batched products. Counting these,
  recall is 56% on CPU and 60% on GPU.
- One found case on CPU and two on GPU gained no time. Over all profitable in-scope cases the engine captured 44% (CPU) and 48% (GPU)
  of the time the hand-written versions saved.
- Wrong answers: none.

Several misses look fixable. Fixing them now and quoting the new score would no longer be a held-out result.

## 8. The six questions

1. **What can it discover now?** Repeated, scaled, summed and low-rank-updated products, and Gram or cross products over any
   mix of added, removed, reordered or overlapping rows, with centring and scaling when seen from the start.
2. **What remains impossible or uneconomical?** Anything through a nonlinearity, solve or decomposition; unwatched code; relations
   between unrelated-looking tensors; small products. Column changes are possible but not built.
3. **How much computation does it avoid?** 54-91% of matrix-product arithmetic where it applies. End to end, between 80% less time
   and 43% more.
4. **What already does this?** LIMA/SystemDS reuses products automatically, including appended rows and columns. LINVIEW covers
   low-rank updates, HADAD rewriting over stored results, and Differential Dataflow additions and removals. Incremental
   covariance and downdating are textbook. See [RESEARCH](../../docs/RESEARCH.md).
5. **Is there a meaningful technical advantage?** A narrow one. We did not find another system that does this for unmodified eager PyTorch,
   handles removed and arbitrary rows with one rule, and checks rounding first. It is an integration of known ideas, it was
   not benchmarked against those systems, and an expert's few lines beat it.
6. **Is EXP-04 worth building?** Not as planned.

## 9. Recommendation: PIVOT

- **Not GO:** two headline targets were missed or barely met, and the GPU, where EXP-02 looked best, lost on every outside search.
- **Not STOP:** on CPU, programs whose rows change saved 32-80% with no code change, on work where caching and compilers save nothing.

Narrow the project to that case: covariance and regression over changing rows, on CPU. Before writing more engine code, find **one
job from an outside user** and measure it. Continue only if it saves at least 20% over the best conventional baseline, and compare
directly with SystemDS. Otherwise stop. The low-accuracy GPU Gram matrix is worth reporting on its own.

## 10. What was not done

- `computefabric-exp03a.patch` was not on this machine, so it was neither reviewed nor used.
- SystemDS, LIMA, MEMPHIS and the others were read in part, not run.
- Peak memory was measured on the GPU only.
- One laptop (Core Ultra 7 255H, RTX 5050 Laptop, 8 GB), on AC power, 8 threads, float32, 8-17% background CPU load. Clocks vary
  between runs, so compare within rows.
- Error text in `blocks_cpu.json` had a local folder path replaced by `~`. No measurement was edited.

## Reproduce

```
uv run python native/build.py
uv run pytest -q
uv run python -m experiments.exp03.observers
uv run python -m experiments.exp03.controls --device cpu      # and cuda
uv run python -m experiments.exp03.heldout  --device cpu      # and cuda
uv run python -m experiments.exp03.blocks   --device cpu      # and cuda
uv run python -m experiments.exp03.external --device cpu --reps 3
uv run python -m experiments.exp03.external --device cpu --only 1 --reps 11
uv run python -m experiments.exp03.external --device cuda
```

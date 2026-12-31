# ComputeFabric: final report

**Status: CONCLUDED — RESEARCH PROTOTYPE.** 31 December 2026. Active development has ended.

ComputeFabric asked whether computers could take earlier computations apart and reuse the pieces for *different* requests, as a general
capability beyond caching. For dense matrix products we built it, and it works. It rarely saves time, an expert's few lines usually beat
it, and faster hardware makes it less useful. We did not establish a new computational primitive.

How sure each claim is:

| Mark | Meaning |
|---|---|
| **[M]** | Measured here. Raw data is in `reports/`, unless stated |
| **[L]** | From published work. We ran none of those systems |
| **[H]** | Reasoning or hypothesis. Not tested |

## 1. The idea and how it changed

Caches only help when a request repeats exactly. Much computing is *nearly* repeated: a model with a small change, a dataset with a few
rows added. The hypothesis was that a runtime could derive the new answer from old ones, automatically and safely.

| Stage | Question | Answer | Decision then |
|---|---|---|---|
| [EXP-01](reports/exp01/REPORT.md) | Is there arithmetic to save? | Yes, for structured changes. Ordinary training steps give almost none | PIVOT |
| [EXP-02](reports/exp02/REPORT.md) | Can an engine plan the reuse? | Yes, if the developer declares the structure | PIVOT |
| [EXP-03](reports/exp03/REPORT.md) | Can it find the structure itself? | In 67-69% of profitable held-out cases. It rarely helped outside software | PIVOT |
| [EXP-04A](reports/exp04a/REPORT.md) | Can results be reused by later programs? | Yes. One of five CPU workloads gained clearly, and none on GPU | STOP |
| Reassessment (literature only) | Is transferring *knowledge* a better goal than transferring results? | Valid, but established inside specialist tools | STOP |

## 2. What was built

- A C++20 engine that plans matrix products from stored results: exact, weighted, low-rank, and added or removed rows.
- `computefabric.auto()`, which watches ordinary PyTorch code, with no declarations.
- A cost model fitted per machine, a rounding-error check, and fallback to native execution.
- Mutation tracking with two ownership modes.
- An on-disk store shared between processes, with content identity, damage detection, eviction and deletion.
- 670 tests, including random programs that mix reuse, mutation and restarts.

## 3. What worked

- **Deriving results that were never stored [M].** One program built its answer from two finished programs' results and skipped 78% of
  the matrix arithmetic.
- **Changing rows on a CPU [M].** Our own test programs took 32-80% less time than the best of plain PyTorch, caching and the
  compiler modes that ran, with no code changes.
- **One outside case [M].** One of six scikit-learn searches took 41% less time on CPU.
- **Refusing bad reuse [M].** Unsupported and unsafe cases in the tests ran natively. The refusal is not free (section 4).

## 4. What failed, and why

| Failure [M] | Cause |
|---|---|
| All six scikit-learn searches (4-43%) and all three persistent workloads (48-68%) were slower on GPU | The GPU recomputes about as fast as we can look up, fetch and check |
| The three-program demonstration took 0.69 s, against 0.67 s natively | Loading, selecting rows and solving remain after the arithmetic is gone |
| Hand-written reuse won every CPU workload that had something to reuse | It avoids forming data the engine must still form |
| Nothing to reuse cost 49% with the store, and 81% on 1,000 tiny products without it | Saving for later is a bet, and watching has a price |
| LoRA on every layer gained 0% | A nonlinearity ends every linear relationship |
| Discovery missed its 80% target | Column changes, `lerp` and other supported forms were not recognised |

**Skipping arithmetic is not saving time.** The engine skipped 54-91% of product arithmetic in the scikit-learn searches and usually
gained little.

## 5. Corrected results

The original figures stay in the reports, with corrections above them. The closing audit recomputed the main tables from raw data.
Most matched. These did not, or needed context:

| Published | Correction | Found in |
|---|---|---|
| EXP-01: low-rank reuse 25.5x faster | About **14x** on mains power. The runs were on battery | EXP-02 |
| EXP-01: combining 2, 4, 8 results 31x, 17x, 9x faster | About **21x, 12x, 7.5x** on mains power | EXP-02 data; not stated until now |
| EXP-02: no result outside tolerance | **Wrong in general.** Changing an old low-rank factor could corrupt a later answer. Fixed | EXP-03 |
| EXP-02: 11 of 17 CPU operations within 10% of hand-written | Two more at n = 256, where hand-written code was 1.3-2.0x faster and the engine lost, were left out: **11 of 19** | Closing audit |
| EXP-03: GPU overhead 2% and 1% (fresh products, MLP) | Data says 1.5% and 0.5% | Closing audit |
| EXP-04A: still 14% ahead with program startup | **Not established.** Two usable repetitions: 19.6 and 19.9 s native, 19.0 and 15.1 s ours | Closing audit |
| EXP-04A: accuracy | On the CPU cross-validation chain, reused answers had **about 5x more error** than native (1.2e-3 against 2.6e-4) after the solve. Hand-written reuse had the same | Closing audit |
| EXP-04A: 708 tests | The default suite has **670**. 708 included extra random seeds | Closing audit |

The strongest persistent result, 25% on "drop bad rows and refit", stands for CPU time without startup. That job ran faster still on the
GPU with plain PyTorch (1.04 s against 2.52 s), though less accurately.

### Limits of the evidence

- One laptop, in normal use. Differences under about 10% are noise.
- We chose the workloads, and wrote the "held-out" suite. **No outside user's job was ever tested.**
- No competing system was run. `torch.compile` lacked its main code generator here.
- EXP-04A errors were measured in the first repetition only, for two of the four jobs in each chain.
- Some data was not kept: the block-size table in [EXPERIMENTS](docs/EXPERIMENTS.md) has no raw file or script, one early
  9,216-feature trial is gone, and a battery-powered transfer run was overwritten by its valid repeat.

## 6. Fundamental or fixable?

| Fundamental | Engineering |
|---|---|
| Linear identities stop at nonlinear functions | Missed patterns: columns, `lerp`, `einsum`, `addmm` |
| Subtracting nearly equal results destroys accuracy | GPU error estimate too low on some real data |
| A result as large as its inputs costs about as much to move as to recompute on fast hardware | Speculative writes, copies and extra memory |
| Whether two opaque arrays are usefully related cannot be known without work | One thread per session, one device per request, no half precision |
| A tolerance on one product does not bound later steps | No forced disk writes; CUDA not tested on Linux |

Fixing the right-hand column would improve the prototype. It would not change the conclusion **[H]**.

## 7. Why faster computing weakens numerical reuse

For a 9,000 x 4,608 matrix, whose result is 85 MB **[M]**:

| Step | CPU | GPU |
|---|---|---|
| Recompute | 593 ms | 41 ms |
| Identify the input | 12 ms | 12 ms |
| Read the result (cached / cold) | 18 / 31 ms | 18 / 31 ms |
| Upload | - | 10 ms |

On the GPU, the three reuse steps add up to about 40 ms from cached files: the same as recomputing. The network speed needed just to
break even rises from 1.2 to 52 Gbit/s (calculated, not measured).

The reason is general. Faster arithmetic shrinks what reuse saves, but not the cost of identifying, moving and checking data. Reuse pays
when

> chance of reuse × (recompute − fetch − check) > cost of storing + cost of looking up, including failed lookups

Matrix products have a poor ratio of computing time to bytes. Larger matrices help only slowly **[H]**: for square matrices, work grows
as n³ and data as n².

## 8. Knowledge transfer: valid, but not a platform

The better candidates for reuse are small, slow to find and cheap to check: proofs, constraints, search history. This is established:

- **Proofs [L].** [IBM (2011)](https://www.cs.utexas.edu/~hunt/FMCAD/FMCAD11/papers/8.pdf) re-verified unchanged designs 30-61x faster using stored proofs,
  and 2-3x faster after a large change. [FuseIC3](https://www.cs.utexas.edu/~hunt/FMCAD/FMCAD17/preprints/s7p2.pdf) reports a median of 1.75x across
  design variants.
- **Between different problems it weakens [L].** In [one optimization study](https://arxiv.org/abs/2308.08986), reusing branching history helped in
  general, but not when the objective changed. In [another](https://publikationen.bibliothek.kit.edu/1000170323/152753260), sharing learned clauses between
  similar problems gave slight or no speedup when they had to be checked.
- **AI experience [L].** In [one study](https://arxiv.org/abs/2610.27377), past runs cut one model's cost by 17% but made the strongest models worse.

It does not justify a general platform because:

1. **Validity is local.** A fact carries over only if the new problem implies it, or if it is checked again.
2. **Meaning is local.** Matching one problem's variables to another's is the hard part, and differs in every field.
3. **The valuable parts belong to the specialist tool.** A shared layer would mostly be storage **[H]**.

## 9. Existing work

| Area | Already exists [L] |
|---|---|
| Automatic partial reuse of matrix products | LIMA / SystemDS (2021); MEMPHIS adds GPU and Spark |
| Low-rank incremental updates | LINVIEW (2014) |
| Deriving results from stored views | HADAD (2021) |
| General additions and removals | Differential Dataflow |
| Persistent partial reuse | Incoop (2011), Data Canopy (2017) |
| Shared exact results between machines | Bazel, Nix, DVC |
| Reuse of proofs and solver results | IC3-based tools, GreenTrie, Cache-a-lot; Cadence describes proof caching |

We did not find our exact combination elsewhere: unmodified PyTorch, separate processes, rows both added and removed, and a rounding check.
That is an integration of known ideas, not a new technique, and our reading was partial. Details: [RESEARCH](docs/RESEARCH.md).

## 10. Findings worth revisiting on their own

None of these is claimed as new or commercially valuable.

| Finding | What we have | What is missing |
|---|---|---|
| **Block-wise GPU accumulation** | Summing `XᵀX` in blocks of 256 rows cut float32 error from 3.6e-5 to 8.4e-7 on real features, for 8.1 → 13.1 ms **[M, no raw file]**. Final ridge answers were 21-34x closer to float64 in two GPU workloads **[M]** | The end-to-end gain was not isolated from other differences. Splitting sums to reduce error is textbook; whether PyTorch users know the default loses this much is open |
| **Automatic detection** | Watching operator calls saw every product in our test programs, where graph capture failed on some | Columns and other missed forms |
| **Structured synthesis** | One rule, rows as multisets, covers appends, deletions, windows and folds | A workload where it beats a few hand-written lines |
| **Cross-process provenance** | Per-row content identity finds partial overlap with no names or paths | A single changed bit defeats it. Digests detect damage, not tampering |
| **Cost-aware decisions** | Measured costs correctly refused reuse on the GPU | It cannot know whether a stored result will ever be needed |
| **When knowledge beats recomputation** | The inequality in section 7 | Not tested on anything but matrices |

## 11. Unresolved

- Does any real user have a job where changing rows dominate CPU time? We never found out, and should have asked first.
- How would SystemDS or LIMA compare on our workloads?
- Do helper facts found by AI for one hardware proof survive real design changes? We found no test of this, which is weak evidence that
  none exists. [CLAD](https://arxiv.org/abs/2612.11771) reports 3.8-5.1x less time when reusing proofs between properties of one *unchanged*
  design **[L, preprint]**.
- Does CUDA execution work on Linux? Only the CPU path is tested there.

## 12. State of the repository

**Tests.** On 31 December 2026, after a clean rebuild on Windows: **670 passed, 0 failed, 0 skipped**, CUDA included. 
CI has no GPU, so CUDA tests are skipped there. Its first run on the EXP-03 and EXP-04A code built the engine on Linux and Windows. On each,
411 tests passed, 257 were skipped and 2 failed. The failures were in how the tests started helper programs, not in the engine. The same
fault let a third test, which kills a program mid-write, pass there without testing anything. All three tests were corrected.

**Known correctness issues**

- Writes through `.data` or DLPack aliases made *before* a session are invisible and can give stale answers.
- C++ extensions that skip PyTorch's change counter, and writes from other threads, are not detected.
- The error estimate is statistical, not a bound, and can be too low for GPU products not summed in blocks.
- Ill-conditioned later steps amplify small differences: scikit-learn scores moved by up to 0.05.
- Random programs repeatedly found wrong-answer bugs that hand-written tests missed. More may remain.

Do not use this for results that matter without checking them. The full list is in [LIMITATIONS](docs/LIMITATIONS.md).

**Reproducing.** Setup is in the [README](README.md), and each report ends with or links to its commands. EXP-02's speech workload needs
Windows voices and cached model files. Expect different absolute times.

## 13. Verdict

**CONCLUDED — RESEARCH PROTOTYPE.** Reopen only if one of these is *shown*, not predicted:

1. **A real job.** An outside user has a recurring workload where each result takes minutes or more to recompute, is small, and recurs with
   small changes. On it, reuse saves at least 20% end to end over the best of native GPU execution, exact caching and SystemDS.
2. **Changed hardware economics.** Identifying, fetching and checking a result costs under a tenth of recomputing it, on the hardware
   people actually use for that job. In section 7 the ratio is about 1.
3. **A cheap, general relevance test.** A published method decides which stored facts help an unfamiliar problem, for less than they save,
   across at least two unrelated fields.

These would not be enough: larger speedups on our own benchmarks, more rewrite rules, or another system lacking one of our features.

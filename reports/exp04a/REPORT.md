# EXP-04A: Persistent and transferable computation

> **Corrections (closure, 31 December 2026).** The text below is as published. Its verdict stands, but:
>
> - **"Still ahead ... with program startup, 14%" is not established.** Startup was timed in two repetitions only: 19.6 and 19.9 s
>   native, 19.0 and 15.1 s for ComputeFabric.
> - **An accuracy loss was left out.** On the CPU cross-validation chain, answers after the solve had about 5x more error than native
>   (1.2e-3 against 2.6e-4). Hand-written reuse had the same loss.
> - **Errors were measured in the first repetition only,** for the second and fourth job of each chain.
> - **A store written on Windows is now read correctly on Linux,** in CI. No network transfer was tested.
> - **The default test suite has 670 tests.** "708" includes extra random seeds.
> - **The 20-35x accuracy gain on the GPU** (21x and 34x, on two of three workloads) was not isolated from other differences.

December 2026. **Recommendation: STOP.** Do not build persistent or distributed computation infrastructure on this engine.

The mechanism works. A program can derive a result nobody stored from results that finished programs left on disk, with no
formula supplied. But it paid off clearly on one of five workloads, on the CPU only. It lost every GPU workload to plain
PyTorch, and every CPU workload with something to reuse to hand-written code. For that one winning workload, simply using the laptop's GPU was faster still.

## 1. Against the targets

| Target | Result | Verdict |
|---|---|---|
| Answers survive restarts | Yes: separate processes, concurrent writers, a writer killed mid-write | **Met** |
| No final formula supplied | Yes, inside `computefabric.auto(store=DIR)` | **Met** |
| Correct under the documented contracts | All final tests pass. Random programs found one wrong-answer bug, now fixed (section 6) | **Met in tests** |
| 15% beyond strong persistent caching on one meaningful workload | 25% on "drop bad rows and refit", CPU, whole chain. Real image features, but we chose the jobs | **Met once** |
| Still ahead after storage, checking and lookup | Yes, all are included above. Counting program startup too, 14% | **Met, barely** |

## 2. What was built

`native/store.{hpp,cpp}`, `native/sha256.cpp` and `native/history.cpp`, about 1,100 lines of C++, with no new dependencies.

- **Identity is content.** Each row is identified by SHA-256 of its bytes, cut to 128 bits; a matrix by its row ids, type and
  width. Addresses, names and positions play no part, so a reordered or trimmed dataset still matches row by row.
- **A record** holds the operation, the row ids or weighted and low-rank terms of its operands, type and shape, estimated rounding
  error, predicted cost, the machine and library version that made it, and a digest of the result. Source rows are stored too, so that
  they can later be subtracted.
- **Equal ids mean equal bytes, not a correct result.** Results made to a looser tolerance than the session's are refused, and
  derived answers pass the same rounding check as before. Results are not bit-for-bit equal to native ones.
- **Files** are written once under a temporary name, then renamed. Metadata and payload are checked on reading. The format is plain
  numbers with bounds checks: nothing in it is executed. There is a size budget with least-recently-used eviction, and
  `forget(tensor)` and `clear_store()`.
- **Trust:** one user, one directory. Digests catch damage, not malice. Files contain the source data unencrypted.
- **Planning is unchanged.** Stored records become ordinary entries of the existing planner, priced with their reading time.

## 3. Three programs

Real image features, 8,985 x 4,608. A computes a covariance over rows 0-5,999 and exits. B fits a classifier on rows 4,000-8,984
and exits. C fits one on all rows, which no program had computed.

C read two stored results and skipped 78% of its matrix arithmetic. It took **0.69 s, against 0.67 s without ComputeFabric.**
The demonstration succeeds and saves no time. Raw data: `programs.json`.

## 4. Benchmarks

Each chain is four separate processes. Times are seconds per chain, medians of 3 repetitions, and include loading, hashing, reading,
checking, computing and writing. The first job pays for producing and storing the history. Program startup is excluded.
"Saved" compares with the fastest of native, exact cache and block cache.

**CPU, 4,608 features**

| Workload | Native | Exact cache | Block cache | Hand-written | ComputeFabric | **Saved** | Later jobs only |
|---|---|---|---|---|---|---|---|
| Drop bad rows, refit | 3.38 | 3.73 | 7.34 | 2.03 | 2.52 | **25%** | 49% |
| New adapter on a frozen layer | 1.43 | 1.56 | - | 0.76 | 1.27 | **11%** | 28% |
| Data appended | 2.43 | 2.82 | 3.41 | 2.06 | 2.62 | **-8%** | 8% |
| Cross-validation folds | 3.02 | 3.48 | 6.51 | 2.35 | 3.36 | **-11%** | 4% |
| Nothing to reuse (control) | 3.21 | 3.71 | 7.23 | 3.38 | 4.80 | **-49%** | -50% |

**GPU (RTX 5050 Laptop), 4,608 features**

| Workload | Native | Exact cache | Hand-written | ComputeFabric | **Saved** |
|---|---|---|---|---|---|
| Drop bad rows, refit | 1.04 | 1.75 | 1.29 | 1.53 | **-48%** |
| New adapter on a frozen layer | 0.64 | 1.07 | 0.77 | 1.07 | **-68%** |
| Data appended | 0.91 | 1.59 | 1.53 | 1.41 | **-55%** |

**"Drop bad rows, refit" on the CPU, by size**

| Features | Best conventional | Hand-written | ComputeFabric | Saved | Repetitions, ComputeFabric against native |
|---|---|---|---|---|---|
| 2,304 | 1.01 | 0.50 | 0.94 | 7%, within noise | 0.88-1.15 against 1.03-1.30 |
| 4,608 | 3.38 | 2.03 | 2.52 | 25% | 2.33-2.62 against 3.32-4.30 |
| 9,216 | 16.15 | 8.03 | 10.96 | 32%, unreliable | 8.7-16.0 against 16.5-25.5 |

Cold disk, one repetition: 30% saved dropping rows, 43% lost on adapters.

What the numbers say:

- **Avoided arithmetic is still not avoided time.** In later jobs the engine skipped 65-99% of it on the CPU. Loading, selecting rows and
  solving remain.
- **Saving for later is a bet.** With nothing to reuse, ComputeFabric wrote 1 GB and lost 49%. Exact caching lost 16% the same way.
- **On the GPU nothing was stored or reused.** The engine judged, correctly, that recomputing was cheaper. It was still about 50%
  slower: watching costs about 20 ms per job, and it sums products in short blocks for accuracy. We did not trace the rest.
- **The GPU makes the CPU win moot here.** The winning chain takes 2.52 s on the CPU with ComputeFabric and 1.04 s natively on the
  GPU. That GPU answer is less accurate (error 1.6e-2 against 3.9e-4 after the solve); with block summation it is 4.7e-4 in 1.53 s,
  still faster than the CPU.
- **Startup hides most of the gain.** Whole processes took 17.0 s against 19.7 s native for the winning chain; importing PyTorch
  dominates.
- **More memory:** a peak of 1.38 GB against 0.93 GB native on the winning workload.
- **Calibration** takes about 3 s, once per machine and store. It is not in the tables.

## 5. Can results travel?

Between devices, yes: a record made on the CPU was used for a GPU request and the reverse, in tests. CPU and GPU Gram matrices were
never bitwise equal; they differed by 1.5e-7 to 2.2e-6 (relative), inside the 1e-5 tolerance.

| Gram matrix | Result size | Compute, CPU | Compute, GPU | Hash operand | Read, cached / cold | Network needed, CPU | Network needed, GPU |
|---|---|---|---|---|---|---|---|
| 20,000 x 256 | 0.3 MB | 5 ms | 0.4 ms | 2 ms | 0.1 / 0.4 ms | 0.8 Gbit/s | Never pays |
| 20,000 x 1,024 | 4 MB | 71 ms | 5 ms | 8 ms | 0.7 / 2 ms | 0.5 Gbit/s | Never pays |
| 20,000 x 2,304 | 21 MB | 340 ms | 24 ms | 14 ms | 4 / 9 ms | 0.5 Gbit/s | 47 Gbit/s |
| 9,000 x 4,608 | 85 MB | 593 ms | 41 ms | 12 ms | 18 / 31 ms | 1.2 Gbit/s | 52 Gbit/s |

"Network needed" is **calculated**, not measured: the speed at which fetching an exact result only breaks even, ignoring latency.

Between machines: not shown. A store written on Windows is checked in as a test for Linux CI, which has not run yet.

Reuse is invalid when types differ, when the record's tolerance is looser, when data was changed by even one bit (a re-exported or
re-normalised dataset matches nothing), or when needed rows are gone. It is uneconomical when results are nearly as large as their
operands, for narrow matrices, on GPUs, and when little will be reused.

## 6. Correctness

- 708 test runs passed, including the original 205. They cover flipped bytes in stored files, truncated files, 600 hostile files with
  valid digests, three concurrent programs, a killed writer, eviction during use, and random programs across restarts.
- **Random programs found a wrong-answer bug.** Deriving `AᵀA` from a stored `AᵀC`, where `C` differed from `A` in one row, subtracted
  the wrong row. It is fixed, with its own test, and about 600 further random programs were clean. Such bugs are the main risk: the
  rounding check cannot see wrong algebra.
- **Two performance bugs** were fixed before the reported runs: hashing silently ran on one thread, and files were read serially.
- We also added a rule that a result is written only if one reuse would repay it. We tuned while looking at two of these workloads
  (append, drop rows), so those are not held-out results.

## 7. What already exists

| System | Already does | Not found in what we read |
|---|---|---|
| [Bazel remote cache](https://bazel.build/remote/caching) | Content-addressed results keyed by hashed inputs, shared between machines, with fallback to running | Anything but exact matches |
| [DVC run cache](https://dvc.org/doc/user-guide/pipelines/run-cache), [joblib](https://joblib.readthedocs.io/en/stable/user_guide/memory.html), [Nix](https://nix.dev/manual/nix/2.28/store/derivation/outputs/content-address), [IncPy](https://pg.ucsd.edu/publications/IncPy-memoization-in-Python-interpreter_ISSTA-2011.pdf) | Persistent exact reuse of stages, functions or builds; IncPy does it automatically | Partial reuse inside a computation |
| [Incoop](https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R212_2013_2014/papers/bhatotia_SOCC_2011.pdf) (2011) | Persistent partial reuse across runs, with content-based chunks that survive insertions | Subtracting removed data; matrix algebra |
| [Data Canopy](https://nivdayan.github.io/datacanopy.pdf) (2017) | Stored per-chunk aggregates that assemble new statistics | Dense matrix products; unmodified programs |
| [F-IVM](https://arxiv.org/abs/2303.08583) | Maintains covariance matrices in a database under updates | Programs outside the database |
| [HELIX](https://arxiv.org/abs/1812.05762), [Collaborative Optimizer](https://www.academia.edu/93227525/Optimizing_Machine_Learning_Workloads_in_Collaborative_Environments) | Decide what to materialise and reuse across runs and users | Deriving a result that was never stored |
| [HADAD](https://arxiv.org/abs/2103.12317) | Derives linear algebra from views stored on disk, cost-based | Row-level relations; rounding checks |
| [LIMA](https://phaniarnab.github.io/assets/papers/LIMA_sigmod2021.pdf), MEMPHIS, [2026 follow-up](https://mboehm7.github.io/resources/sigmodrec2026.pdf) | Automatic partial reuse within one process; GPU and Spark | Reuse across processes: LIMA and the follow-up name it as an extension still to be made |

Every ingredient exists. What we did not find elsewhere is the combination: unmodified PyTorch programs, separate processes, results that
were never stored, additions *and* removals matched row by row. That is a real but narrow difference in function. It is an integration,
not a new technique, and **not** a performance advantage outside section 4's one case. LIMA and the follow-up paper were searched by
keyword; most other rows rest on search summaries and abstracts. None of these systems was run.

## 8. Answer and recommendation

**Can computation become a reusable infrastructure resource? Technically yes; economically, not for this kind of computation.** Dense
matrix products are among the cheapest things a computer does per byte moved. Identifying, storing and reading them costs a similar
order of time, and faster hardware makes that worse.

**STOP**, because:

1. The clear gain is confined to wide data, few changed rows, a CPU, and several reuses.
2. The person who knows their data changed by a few rows can write the update in some ten lines and be faster still.
3. On the GPU, where such work usually goes, even hand-written reuse from disk lost to recomputing.
4. Three experiments in a row found the same pattern, and no outside user has yet shown the need.

Keep the code as a research artefact. Do not start distributed work: the local result does not justify it. One finding is worth keeping
on its own: summing GPU Gram matrices in short blocks made final ridge answers about 20-35 times more accurate.

What would reopen this: a real job from an outside user whose *individual* results take minutes or more to recompute, are small, and
recur with small changes.

## 9. Limits of this evidence

- One laptop, in use during the runs (13-40% background load, 4-6 GB of memory free). Differences under about 10% are noise.
- At 9,216 features jobs ran short of memory. An earlier set at that size was discarded for swapping and kept as
  `jobs_cpu_9216_paging.json`. `jobs_cpu_2304_trial.json` is a single early repetition.
- Features come from 1,797 real digit images with four shifts each. Adapters are random matrices. Which rows are "bad" is random.
- The cold-disk runs used a fast SSD and one repetition. Writes were not forced to disk, so a power cut can lose recent files;
  damaged ones are then rejected.
- The hand-written versions trust that old rows did not change. ComputeFabric checks.

## Reproduce

Needs AC power and about 20 GB of free disk. The first two commands take a few minutes; the rest took about an hour.

```
uv run python -m experiments.exp04a.jobs --reps 1 --only append        # also prepares the data
uv run python -m experiments.exp04a.programs
uv run python -m experiments.exp04a.transfer
uv run python -m experiments.exp04a.jobs --reps 3
uv run python -m experiments.exp04a.jobs --reps 3 --device cuda --only append,curate,adapters
uv run python -m experiments.exp04a.jobs --reps 1 --cold --only curate,adapters
CF_JOBS_WIDTH=2304 uv run python -m experiments.exp04a.jobs --reps 3 --only curate
CF_JOBS_WIDTH=9216 uv run python -m experiments.exp04a.jobs --reps 3 --only curate
```

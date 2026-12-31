# Prior work, and what is left for us

The EXP-03 update is at the end and supersedes the MEMPHIS and LIMA rows of this table.

How far each source was read is stated, because it limits the claims. "Background" means general knowledge, not
re-checked for EXP-01.

| System | Reuse mechanism | Overlap with us | Read |
|---|---|---|---|
| [LINVIEW](https://arxiv.org/abs/1403.6968) (2014) | Low-rank factored deltas through linear algebra programs | Covers "incremental computation" for matrix programs | About a third of the text, rest summarized |
| [HADAD](https://arxiv.org/abs/2103.12317) (2021) | Rewrites linear algebra over materialized views, with soundness and completeness results | Closest to "synthesis" in theory | About a quarter verbatim, including its algebra rules |
| [LIMA / SystemDS](https://raw.githubusercontent.com/apache/systemds/main/src/main/java/org/apache/sysds/runtime/lineage/LineageRewriteReuse.java) (2021) | Lineage-keyed runtime cache with partial-reuse rewrites | **Closest system.** Appended rows/columns, Gram matrices, slicing | Full list of its 11 matchers and most of the rewrite code; paper unavailable |
| [SPORES](https://arxiv.org/abs/2002.07951) (2020) | Equality saturation for linear algebra | The search method we would use later | Search summary |
| [stratum](https://arxiv.org/abs/2603.03589) (2026) | Exact operator-hash cache, plan rewrites, batching of agent pipelines | Same customers, exact reuse only as far as read | About 40% of text |
| [FlowMesh](https://arxiv.org/abs/2510.26913) (2025) | Exact-match dedup plus batching | Exact reuse only as far as read | About 60% of text |
| MEMPHIS (EDBT 2025) | Extends LIMA-style reuse to Spark and GPU, per a later paper | Most relevant unread work | **Not read**: file was unreadable |
| [S-LoRA](https://arxiv.org/abs/2311.03285), [Punica](https://arxiv.org/abs/2310.18547) (2023) | Share one base computation across LoRA adapters in a batch | Removes the same redundancy when serving | Search summary |
| [Helix](https://arxiv.org/abs/1812.05762) (2018) | Chooses which intermediates to store or recompute | Storage cost model | Abstract |
| [DeltaCNN](https://arxiv.org/abs/2203.03996) (2022) | Sparse deltas through CNNs, truncating small ones | Crosses nonlinearities by approximating | Abstract |
| [DBToaster](https://arxiv.org/abs/1207.0137) (2012) | Higher-order deltas for SQL views | Delta theory | Abstract |
| [Incremental λ-calculus](https://arxiv.org/abs/1312.0658) (2013) | Static differentiation of programs | Delta theory | Abstract |
| Differential Dataflow, Adapton, Retiarii, egg, MLIR/ONNX/PyTorch compilers | Various | Mostly within one program or graph | Background |

## Not new

- Every identity we benchmarked. They are textbook linear algebra.
- Low-rank incremental maintenance (LINVIEW), rewriting over stored results (HADAD), and lineage-keyed runtime partial
  reuse (LIMA).

## Possibly open

None of the 11 matchers in SystemDS's rewrite source covers low-rank updates or weighted combinations of **several** cached
results, and we saw no cost model for choosing between plans. EXP-02 does all three on CPU and GPU. That is a new
*integration* of known ideas, not a new technique. HADAD's rules include distributivity and scalar factors, so it could
probably derive the same rewrites from a declared query. MEMPHIS must be read before making any novelty claim.

## A simplifying observation

`A(αB₁ + βB₂ + UVᵀ)` needs no special synthesis machinery. Distribute the product and every `A Bᵢ` becomes an ordinary
exact-match cache hit. "Synthesis" is therefore *distributive rewriting + exact cache + cost model*. This makes the engine
smaller, and makes the moat smaller too.

EXP-02 found one exception: deriving a result when no piece of it was ever stored alone, for example one variant from
another. That needs solving for weights, which the runtime does.

## EXP-03 update

Read this time: targeted sections (found by keyword, not cover to cover) of the LIMA, MEMPHIS, HADAD and LINVIEW papers;
SystemDS's `LineageRewriteReuse.java` (rule list, the append rule and its matcher) and a skim of `LineageCache.java`; the
Differential Dataflow README; PyTorch's `cse_pass.py`. No public LINVIEW or HADAD code turned up in a GitHub search, so for
those only the papers count. **None of these systems was run**, so there is no speed comparison with them.

| System | What it already does | What we did not find in it |
|---|---|---|
| LIMA / SystemDS | Automatic, at run time, without annotations. Appended rows and columns, column ranges, appended ones-columns. A compile-time rule turns cross-validation over a *list of folds* into sums of per-fold products | Removing rows (the rewrite file contains no subtraction), arbitrary row subsets, recentring, combining several results with weights. The append rule handles one appended row (`TODO: support for block of rows`). |
| MEMPHIS | LIMA's reuse extended to GPU and Spark, with memory management and delayed caching. Compared against PyTorch and faster on its workloads | New partial-reuse rules. Its contribution is where and when to cache |
| LINVIEW | Compiles a program into triggers that carry low-rank deltas through products, powers and inverses | Use without declaring what changes; choosing among several past results |
| HADAD | Finds rewrites over stored views from a set of algebraic laws, cost-based, with completeness results for its fragment | Running inside an eager program; relations at the level of rows; rounding error |
| Differential Dataflow | General additions and removals over collections, including iteration | Dense matrix kernels. Programs must be written in its operators |
| PyTorch compiler | CSE and pattern rewrites within one captured graph | Reuse between calls; any of the algebra above |

**Consequences for our claims**

- Automatic runtime reuse of matrix products, including partial reuse, is **not new**. LIMA had it in 2021.
- Subtracting removed rows is textbook downdating, and Differential Dataflow has the general form of it.
- What we have not found elsewhere is the combination: unmodified eager PyTorch and library code, one row-multiset rule that
  covers appends, removals, windows, folds and recentring, weighted and low-rank synthesis from several results, and a rounding
  check before the answer is used. That is an integration, and absence from what we read is weak evidence.
- LIMA and SystemDS are **ahead** on columns: our engine misses column subsets and appended columns, which they handle.

## EXP-04A update

Persistent and cross-process reuse was compared with build caches, DVC, joblib, Nix, IncPy, Incoop, Data Canopy, F-IVM, HELIX, the
Collaborative Optimizer, HADAD, LIMA and MEMPHIS in [section 7 of the report](../reports/exp04a/REPORT.md#7-what-already-exists).

- Persistent partial reuse is **not new**: Incoop (2011) and Data Canopy (2017) have it for chunks of data.
- LIMA and its authors' 2026 follow-up name reuse across processes as an extension still to be made. We built a version of it for matrix products.
  It works and rarely pays.

## Closing reassessment: transferring knowledge instead of results

A literature check only; nothing was built or run. It asked whether proofs, constraints or search experience are better things to reuse.
"Checked" means the quoted figure was found in the paper itself; none was read in full.

| Work | Finding | Read |
|---|---|---|
| [IBM, incremental hardware verification](https://www.cs.utexas.edu/~hunt/FMCAD/FMCAD11/papers/8.pdf) (2011) | 30-61x faster on unchanged designs, 2-3x after a large change | Checked |
| [FuseIC3](https://www.cs.utexas.edu/~hunt/FMCAD/FMCAD17/preprints/s7p2.pdf) (2017) | Median 1.75x across design variants | Checked |
| [CLAD](https://arxiv.org/abs/2612.11771) (2026 preprint) | 3.8-5.1x less time per property when reusing proofs on one design | Checked |
| [Cross-problem clause sharing](https://publikationen.bibliothek.kit.edu/1000170323/152753260) (thesis) | Slight or no speedup with checking, about 10% where checking could be skipped | Checked |
| [Reoptimization of integer programs](https://arxiv.org/abs/2308.08986) (2023) | Branching history helps in general, not when the objective changes | Checked |
| [Unit commitment](https://arxiv.org/abs/1902.01697) (2019) | 4.3x faster with guarantees, on similar instances | Checked |
| [Cache-a-lot](https://arxiv.org/abs/2504.07642) (2025) | Reuses solver results across formulas; saved 5% on one suite, far more on harder ones | Checked |
| [REM](https://arxiv.org/abs/2610.27377) (2026 preprint) | Agent memory cut one model's cost by 17%, but made the strongest models worse | Checked |
| [GreenTrie](https://arxiv.org/abs/1501.07174), [verification witnesses](https://www.sosy-lab.org/research/pub/2024-SPIN.Software_Verification_Witnesses_2.0.pdf), [Cadence proof caching](https://dvcon-proceedings.org/wp-content/uploads/ML_Driven-Verification-A-Step-Function-in-Productivity-and-Throughput.pdf) | Reuse across programs, exchange between tools, a commercial tool's technique | Search summary |

Program synthesis, abstract interpretation, provenance and meta-learning were not studied in depth.

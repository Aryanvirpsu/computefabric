# Prior work, and what is left for us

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

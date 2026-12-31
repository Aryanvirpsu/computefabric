# Limitations

Development has ended, so none of these will be fixed here. See the [final report](../FINAL_REPORT.md).

## EXP-04A persistent history

- **Slower than plain PyTorch in most cases tested,** including every GPU workload. With nothing to reuse it cost 49% on the CPU.
- **The store holds your data unencrypted,** source rows included. `store_rows=False` leaves rows out, but then removed rows
  cannot be subtracted, and low-rank factors are not kept either.
- **Digests detect damage, not tampering.** Do not point `store` at a directory others can write to.
- **Any changed bit is a different row.** Re-normalised or re-exported data matches nothing.
- **Relations between tensors must still be seen in the new process.** A merged weight file, for example, is opaque.
- **Writes are not forced to disk,** and concurrent writers can briefly exceed the budget.
- **Reuse can lose accuracy after a solve.** On the CPU cross-validation chain, error was about 5x that of native.
- **CUDA is not tested on Linux.** CI covers the CPU path there, including reading a store written on Windows. Big-endian machines will reject the files.

## EXP-03 automatic discovery

- **Only matrix products are avoided.** Forming operands, solves and eigendecompositions still run in full.
- **Not seen, so never reused:** `einsum`, `torch.cov`, `addmm`, batched products, sample weights, triangular updates, half
  precision, integers, sparse tensors, anything under autograd, and compiled or C++ code that bypasses PyTorch's Python API.
- **Missed although the operations are seen:** column subsets and appended columns, transposed repeats, `torch.lerp`, sums on the
  left, a centred product after only the raw one was stored (refused by design, because it can cancel badly), and row *and*
  column subsets of kernel matrices.
  The held-out suite lists them.
- **A miss is not free.** Storing a copy for possible reuse costs up to about a third of a product, for at most 16 products in a
  row without a hit. Every watched PyTorch call costs roughly 1 to 11 microseconds, which shows in programs made of tiny operations.
- **Tolerance is about the product, not what follows.** With nearly constant columns, scaled to unit variance, and almost no
  regularisation, scores from reused products differed from float64 more than native float32 did.
- **The GPU error estimate can be too low for products not summed in blocks** (synthesis and row copies). It was fitted to random
  data. On real image features native float32 itself was off by 3.6e-5, beyond the 1e-5 tolerance. Reuse inherits that error.
- **`isolated` mode is expensive.** It was slower than native in several GPU workloads and its snapshots, which the store budget
  does not count, overflowed an 8 GB card once.
- **`shared` mode has blind spots:** `.data` or DLPack aliases made before the session, and C++ writers that skip the change
  counter. Neither mode protects against concurrent writes.
- **One thread, dense matrices.** History is lost on exit unless a store is used.

## EXP-03 evidence

- The held-out suite was written by the author of the engine. It is frozen-then-tested, not independent.
- The outside *software* is scikit-learn; the *searches* run with it were chosen by us. No outside user's job was tested.
- One laptop, one CPU, one GPU. No comparison was run against SystemDS, LIMA or MEMPHIS.
- `torch.compile` could not use Inductor on this Windows GPU setup (no Triton), so its GPU rows use PyTorch's own graph
  capture and CSE without kernel generation.
- The `computefabric-exp03a.patch` named in the brief was not on this machine and was not reviewed.

## EXP-02 runtime

- **Structure must be declared** when using `Fabric` directly (EXP-03's `auto()` removes this). Users write `W + fab.low_rank(u, v)`; the engine does not discover it from tensors or from
  ordinary PyTorch code.
- **Writes through `tensor.data` are invisible** and can produce stale results. Use `ownership="isolated"`. NumPy-shared memory
  is now detected and copied.
- **The error estimate is statistical.** Its constants were fitted on one CPU and one GPU. Contrived data could exceed it.
- **The tolerance covers the matrix product only.** Later steps, such as ill-conditioned solves, can amplify it.
- **Only** float32 and float64, dense 2-D matrices, one device per request. Low-rank changes and combinations apply to the
  right-hand matrix only; appends are for whole blocks of rows. No half precision, which most large models use.
- **Stored results keep their inputs alive,** and that memory is not counted in the budget. With `Fabric`, history is lost on exit.
- **Rejecting after execution wastes that work:** on the GPU, cancellation is often only visible at the end.
- **Not thread-safe.**

## EXP-02 evidence

- Speech is synthetic (Windows voices); transcripts and model weights are real. Adapters trained for 60 steps on 110 clips,
  and only the rank-4 one improved held-out error.
- Workloads were chosen by us. No outside user's workload, no large language model, and no comparison run against SystemDS.
- GPU laptop clocks vary between runs. Compare within a table row, not across files.
- Memory peaks were not isolated per method for the transformer workload.

## EXP-01 evidence

- **Battery power.** Every run was on battery (41-51% charge) in Windows' Balanced plan. Identical 2048x2048 products
  took 38 to 71 ms across runs. Strategies were interleaved, so ratios within a row are sound; absolute times are not.
- **Background load.** 8-22% CPU use and about 4.5 GB free RAM when runs started.
- **Tail latency is weak.** With 5-20 samples per point, p95 is close to the maximum.
- **Small real data.** 1,797 digits and AlexNet, chosen because they were already on disk. No transformer was benchmarked
  and no outside user's workload was tested.
- **Partly built workloads.** Weights, images and adapters are real; the choice of workflow was ours.
- **No SystemDS/LIMA, sklearn or GPU comparison was run.**
- **Memory** is recorded as process peak, not per strategy. `history_mb` gives stored-result size.
- **Disk loads used a warm OS cache,** so real cold reads are slower.
- **Planning cost is a lower bound.** There is no planner; "lineage" means one key hash and a dictionary lookup.
- The JSON files have no usable commit id: the runs came before the repository's first commit.

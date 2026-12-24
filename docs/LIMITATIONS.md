# Limitations

## EXP-02 runtime

- **Structure must be declared.** Users write `W + fab.low_rank(u, v)`; the engine does not discover it from tensors or from
  ordinary PyTorch code.
- **Writes through `tensor.data` or NumPy views are invisible** and can produce stale results. Use `copy_inputs=True`.
- **The error estimate is statistical.** Its constants were fitted on one CPU and one GPU. Contrived data could exceed it.
- **The tolerance covers the matrix product only.** Later steps, such as ill-conditioned solves, can amplify it.
- **Only** float32 and float64, dense 2-D matrices, one device per request. Low-rank changes and combinations apply to the
  right-hand matrix only; appends are for whole blocks of rows. No half precision, which most large models use.
- **Stored results keep their inputs alive,** and that memory is not counted in the budget. History is lost on exit.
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

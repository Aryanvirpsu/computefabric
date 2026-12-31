# Architecture

## Planner and registry (EXP-02)

```
Python: Fabric, Matrix            src/computefabric/runtime.py
   |  declares W + u vᵀ, a*W1 + b*W2, X.append(rows); nothing is computed until @
   v
C++20 engine                      native/engine.{hpp,cpp}, bound with pybind11
   expression in normal form -> exact match? -> append? -> synthesis? -> native
                                    |              |            |
                                 registry      cost model   accuracy check
   v
PyTorch operators (CPU or CUDA)
```

| Part | How it works |
|---|---|
| Representation | Immutable, typed. A sum is stored as coefficients over input tensors plus low-rank terms, so equal expressions match regardless of how they were written |
| Identity | Storage address, layout and PyTorch's in-place change counter. Contents are hashed only when a store is used (EXP-04A) |
| Immutability | Inputs and stored results are checked against that counter on every use. Changed inputs raise an error; changed results are dropped. EXP-03 added the ownership rules below |
| Registry | In memory, least recently used evicted beyond a byte budget. Synthesized results are kept only when requested twice |
| Synthesis | Each stored result with the same left matrix is a vector over input tensors. The planner solves for weights over up to three of them, then prices any leftover full or low-rank products |
| Appends | `[X; E] @ W` stacks new rows; `[X; E]ᵀ[Y; F]` adds `EᵀF` |
| Cost model | Fixed + per-operation + per-byte times, fitted per device, plus the engine's own measured overhead |
| Accuracy check | Estimates rounding error, and bounds the answer's size from cached inner products of stored results. If cancellation cannot be ruled out, it measures the answer; above tolerance, it recomputes natively |

Rules and where they stop:

| Rule | Extra work for m×n times n×p | Not used when |
|---|---|---|
| Exact match | None | Any input changed |
| Low rank r | 2mr(n+p) | Rank is high, matrices are small, or the change cancels the stored result |
| Weighted combination of k | kmp | Weights cancel, or a needed piece costs a full product |
| Append k rows | 2knp | Row blocks of the two operands do not line up |

Nonlinear functions end reuse: the engine only sees matrix products, and everything downstream is recomputed.

## Automatic discovery (EXP-03)

```
with computefabric.auto():            src/computefabric/auto.py
   ordinary PyTorch, or a library on PyTorch tensors
   |  TorchFunctionMode sees each call; every call still runs as written, except 2-D matrix products
   v
describe the result                   native/discover.cpp
   sum of tensors + low-rank terms  |  rows drawn from source tensors, optionally shifted and scaled per column
   v
product requested -> exact? -> assemble from products over other rows? -> copy rows? -> synthesis? -> native
```

**Observation.** Operator-level interception was chosen over FX, Dynamo and TorchDispatchMode; measurements are in the
[EXP-03 report](../reports/exp03/REPORT.md). It sees library code and data-dependent control flow, and it still sees views,
transposes and `.data` as the user wrote them.

**Relations are observed, never guessed.** A description is recorded only when the operation that created it was watched.
Two tensors count as equal if they are the same storage, layout and version, or if one is a watched copy of the other. No
names are used and no unrelated tensors are compared.

**Rows as multisets.** `x[mask]`, `torch.cat`, slices and permutations become lists of (source tensor, row). The Gram matrix
`AᵀB` depends only on how often each row pair occurs, so the planner looks for stored products whose row counts, added and
subtracted, come close to the request, and computes the remaining rows. Appends, deletions, windows, folds and overlaps are
one rule. The search is greedy, over at most 32 stored products and 8 terms.

**Shift and scale.** With `A = (R - 1cᵀ)D`, `AᵀB` follows from the raw product and two column sums. Centred requests are
stored relative to the first mean seen, which avoids subtracting two large numbers later.

**Accuracy on CUDA.** Products that will be added and subtracted are summed in blocks of 256 rows. See `kBlock` in
`native/internal.hpp` for why.

**What gets stored.** 16 speculative copies, topped up by hits. Without credit, only operands seen before are stored, and not
after eight unused copies in a row.

### Ownership

| Mode | How a change is noticed | Cost |
|---|---|---|
| `shared` (default) | PyTorch's change counter. Memory that NumPy has touched, or that left through `.data` or DLPack during the session, is compared with a private copy on every use | Almost nothing for ordinary tensors |
| `isolated` | Every tracked tensor is compared with a private copy on every use | A copy and a comparison per tensor, plus the memory |

Results are always private copies. Neither mode is safe against another thread writing during a product, and `shared` cannot see
a `.data` or DLPack alias made before the session, or writes by C++ extensions that bypass the counter.

## Persistent history (EXP-04A)

`auto(store=DIR)` keeps results between processes. Without `store`, nothing here runs.

| File | Role |
|---|---|
| `native/sha256.cpp` | SHA-256, using the CPU's instructions for it when present |
| `native/store.cpp` | The directory: checked, write-once files; budget, eviction, deletion |
| `native/history.cpp` | Before a request, turns matching records into registry entries. Afterwards, writes results worth keeping |

- Rows are identified by the hash of their bytes. Hashing happens only if it costs under half the product, and stops after 8 lookups
  in a row that find nothing.
- A recalled entry has no data until the planner picks it. Its reading time is part of its price.
- Rows missing from this process are stand-ins ("ghosts") that can be read from the store when they must be subtracted.
- A result is written if getting it again would take longer than writing it.
- Calibration is kept in the store as JSON, one file per machine and setting.

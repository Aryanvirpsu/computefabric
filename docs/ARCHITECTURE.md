# Architecture (as built in EXP-02)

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
| Identity | Storage address, layout and PyTorch's in-place change counter. Contents are never hashed |
| Immutability | Inputs and stored results are checked against that counter on every use. Changed inputs raise an error; changed results are dropped |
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

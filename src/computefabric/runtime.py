"""Python front end: ordinary matrix syntax over the C++ engine.

    fab = Fabric()
    X, W = fab.matrix(x), fab.matrix(w)
    y = X @ (W + fab.low_rank(u, v))      # torch.Tensor; the engine chose how to get it
    fab.last_plan.kind                    # "native", "exact", "append" or "synthesis"
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import _core
from .calibrate import calibrate, check_overhead


@dataclass(frozen=True)
class LowRank:
    u: "Matrix"
    v: "Matrix"
    scale: float = 1.0

    def __rmul__(self, c: float) -> "LowRank":
        return LowRank(self.u, self.v, self.scale * c)


class Matrix:
    """An immutable expression. Building one never computes anything."""

    __slots__ = ("_fab", "_expr", "_trans")

    def __init__(self, fab: "Fabric", expr, trans: bool = False):
        self._fab, self._expr, self._trans = fab, expr, trans

    def _plain(self):
        if self._trans:
            raise _core.EngineError("a transposed matrix can only be the left operand of @; register w.T as its own matrix")
        return self._expr

    @property
    def T(self) -> "Matrix":
        return Matrix(self._fab, self._expr, not self._trans)

    @property
    def shape(self) -> tuple[int, int]:
        return self._expr.shape[::-1] if self._trans else self._expr.shape

    def __add__(self, o: "Matrix | LowRank") -> "Matrix":
        eng = self._fab._engine
        if isinstance(o, LowRank):
            return Matrix(self._fab, eng.low_rank(self._plain(), o.u._plain(), o.v._plain(), o.scale))
        return Matrix(self._fab, eng.combine([(1.0, self._plain()), (1.0, o._plain())]))

    def __sub__(self, o: "Matrix | LowRank") -> "Matrix":
        return self + (-1.0 * o)

    def __rmul__(self, c: float) -> "Matrix":
        return Matrix(self._fab, self._fab._engine.combine([(float(c), self._plain())]))

    def append(self, rows: torch.Tensor) -> "Matrix":
        return Matrix(self._fab, self._fab._engine.append(self._plain(), self._fab._engine.leaf(rows)))

    def __matmul__(self, o: "Matrix") -> torch.Tensor:
        return self._fab.matmul(self, o)


class Fabric:
    """Plans matrix products against everything it has computed before.

    tolerance     largest accepted estimate of relative Frobenius error; above it, run natively
    max_slowdown  extra time a cache miss may take in order to store a reusable base result
    budget_bytes  limit on stored results; least recently used go first
    ownership     "shared": inputs and results share memory with the caller. Counted writes are detected, and
                  memory NumPy has seen is copied. Writes through tensor.data or DLPack are NOT detected.
                  "isolated": private copies of every input, and results are never shared
    copy_inputs   copy inputs only; kept from EXP-02
    """

    def __init__(self, *, tolerance: float = 1e-5, max_slowdown: float = 0.10, min_gain: float = 0.05,
                 budget_bytes: int = 2 << 30, max_candidates: int = 8, copy_inputs: bool = False,
                 ownership: str = "shared", costs: dict[str, dict] | None = None):
        if ownership not in ("shared", "isolated"):
            raise ValueError("ownership must be 'shared' or 'isolated'")
        isolated = ownership == "isolated"
        self._engine = _core.Engine(tolerance=tolerance, max_slowdown=max_slowdown, min_gain=min_gain,
                                    budget_bytes=budget_bytes, max_candidates=max_candidates, copy_inputs=copy_inputs or isolated,
                                    copy_outputs=isolated, min_work=0.0)
        self.costs = {}
        for key, c in (costs or {}).items():
            self.set_cost(key, c)

    def calibrate(self, device: str = "cpu", dtype: torch.dtype = torch.float32) -> dict:
        key = f"{device}:{str(dtype).removeprefix('torch.')}"
        c = calibrate(device, dtype)
        # A probe that believes products are very slow always reuses, which exposes the true cost of doing so.
        c["check"] = check_overhead(Fabric(costs={key: {**c, "mm_per_flop": 1e-6}}), device, dtype)
        self.set_cost(key, c)
        return c

    def set_cost(self, key: str, c: dict) -> None:
        self._engine.set_cost(key, c)
        self.costs[key] = c

    def matrix(self, t: torch.Tensor) -> Matrix:
        return Matrix(self, self._engine.leaf(t))

    def low_rank(self, u: torch.Tensor, v: torch.Tensor, scale: float = 1.0) -> LowRank:
        """scale * u @ v.T"""
        return LowRank(self.matrix(u), self.matrix(v), scale)

    def matmul(self, a: Matrix, b: Matrix, *, store: bool = True) -> torch.Tensor:
        """With shared ownership, returned tensors may also be held by the store and earlier callers: clone before
        writing. If one is written to anyway, or handed to NumPy, the store notices and drops it.
        """
        return self._engine.matmul(a._expr, b._plain(), a._trans, store)

    def explain(self, a: Matrix, b: Matrix):
        return self._engine.explain(a._expr, b._plain(), a._trans)

    def clear(self) -> None:
        self._engine.clear()

    @property
    def last_plan(self):
        return self._engine.last_plan

    @property
    def stats(self) -> dict:
        return {**self._engine.stats, "stored_bytes": self._engine.stored_bytes, "stored_results": self._engine.stored_count}

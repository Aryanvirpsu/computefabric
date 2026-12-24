"""Fit the engine's cost model by timing PyTorch kernels on this machine."""
from __future__ import annotations

import itertools
import time

import torch


def _best(fn, sync, reps: int) -> float:
    fn(); sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(); sync()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]


def _fit(rows: list[list[float]], times: list[float]) -> list[float]:
    """Least squares on relative error with non-negative coefficients, by trying every active set."""
    X = torch.tensor(rows, dtype=torch.float64)
    y = torch.tensor(times, dtype=torch.float64)
    X = X / y[:, None]
    best, coef = float("inf"), None
    for k in range(1, X.shape[1] + 1):
        for cols in itertools.combinations(range(X.shape[1]), k):
            scale = X[:, cols].norm(dim=0)
            c = torch.linalg.lstsq(X[:, cols] / scale, torch.ones_like(y)[:, None], driver="gelsd").solution[:, 0] / scale
            if (c < 0).any():
                continue
            r = float((X[:, cols] @ c - 1).norm())
            if r < best - 1e-9:
                full = [0.0] * X.shape[1]
                for i, v in zip(cols, c.tolist(), strict=True):
                    full[i] = v
                best, coef = r, full
    return coef


def calibrate(device: str = "cpu", dtype: torch.dtype = torch.float32, reps: int = 5) -> dict:
    """Returns coefficients in seconds; takes a second or two."""
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    rows, times = [], []
    for m, n, p in [(256, 256, 256), (1024, 1024, 1024), (2048, 2048, 2048), (2048, 2048, 8), (2048, 8, 2048), (2048, 2048, 64),
                    (2048, 64, 2048), (8192, 1024, 8), (8192, 8, 1024), (8192, 1024, 1024), (2048, 256, 2048), (4096, 8, 4096)]:
        a, b = torch.randn(m, n, dtype=dtype, device=device), torch.randn(n, p, dtype=dtype, device=device)
        rows.append([1.0, 2.0 * m * n * p, 4.0 * (m * n + n * p + m * p)])
        times.append(_best(lambda: a @ b, sync, reps))
    mm = _fit(rows, times)
    rows, times = [], []
    for m, p in [(256, 256), (1024, 1024), (2048, 2048), (8192, 1024), (4096, 4096)]:
        c = torch.randn(m, p, dtype=dtype, device=device)
        rows.append([1.0, 8.0 * m * p])
        times.append(_best(lambda: c * 1.1, sync, reps))
    ax = _fit(rows, times)
    return {"mm_fixed": mm[0], "mm_per_flop": mm[1], "mm_per_byte": mm[2], "axpy_fixed": ax[0], "axpy_per_byte": ax[1], "check": 0.0}


def check_overhead(fabric, device: str, dtype: torch.dtype) -> float:
    """Time an engine that always reuses against the same arithmetic done bare. The gap is planning plus checking."""
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    r = lambda *s: torch.randn(*s, dtype=dtype, device=device)
    x, w = r(1024, 1024), r(1024, 1024)
    X, W = fabric.matrix(x), fabric.matrix(w)
    c = X @ W
    pairs = [(r(1024, 8) * 0.01, r(1024, 8)) for _ in range(82)]
    it = iter(pairs)
    auto = _best(lambda: X @ (W + fabric.low_rank(*next(it))), sync, 40)
    if fabric.last_plan.kind != "synthesis":
        raise RuntimeError(f"calibration did not exercise reuse: {fabric.last_plan.rejected}")
    u, v = pairs[0]
    return max(0.0, auto - _best(lambda: torch.addmm(c, x @ u, v.T), sync, 40))

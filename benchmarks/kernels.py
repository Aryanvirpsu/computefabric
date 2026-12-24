"""Hand-written reuse kernels for C = A @ B, and the discovery probes that would select them.

These are the specialised incremental baselines. A future engine can at best match
them; it adds planning cost on top. Every kernel states its flop count for
A: m x n, B: n x p.
"""
from __future__ import annotations

import hashlib

import torch

T = torch.Tensor


# ---- execution kernels -------------------------------------------------------

def direct(A: T, B: T, out: T | None = None) -> T:
    """2mnp flops."""
    return torch.mm(A, B, out=out)


def low_rank(C: T, A: T, U: T, V: T, out: T | None = None) -> T:
    """A(B + U V^T) = C + (A U) V^T.  2mr(n+p) flops, plus an mp-element pass over C."""
    return torch.addmm(C, A @ U, V.T, out=out)


def changed_cols(C: T, A: T, B_new: T, idx: T, out: T) -> T:
    """Columns idx of B replaced.  2mnk flops plus copying C."""
    out.copy_(C)
    out[:, idx] = A @ B_new[:, idx]
    return out


def changed_rows(C: T, A: T, B_old: T, B_new: T, idx: T, out: T | None = None) -> T:
    """Rows idx of B replaced: a rank-k update through A[:, idx].  2mkp flops."""
    return torch.addmm(C, A[:, idx], B_new[idx] - B_old[idx], out=out)


def appended_rows(C: T, A_extra: T, B: T) -> T:
    """Rows appended to A.  2*k*n*p flops."""
    return torch.cat([C, A_extra @ B])


def synthesize(Cs: list[T], coeffs: list[float], A: T | None = None, U: T | None = None,
               V: T | None = None, out: T | None = None) -> T:
    """A(sum c_i B_i + U V^T) = sum c_i C_i + (A U) V^T."""
    out = torch.mul(Cs[0], coeffs[0], out=out)
    for C, c in zip(Cs[1:], coeffs[1:], strict=True):
        out.add_(C, alpha=c)
    if U is not None:
        out.addmm_(A @ U, V.T)
    return out


# ---- identification and discovery --------------------------------------------

def content_hash(x: T) -> bytes:
    x = x.contiguous()
    h = hashlib.sha256(f"{x.dtype}{tuple(x.shape)}".encode())
    h.update(memoryview(x.numpy()).cast("B"))
    return h.digest()


def lineage_key(op: str, *parts: object) -> bytes:
    """Identity from operation lineage: hashes a short description, never tensor data."""
    return hashlib.sha256(repr((op, *parts)).encode()).digest()


def find_changed_cols(B_old: T, B_new: T) -> T:
    return (B_old != B_new).any(0).nonzero().squeeze(1)


def find_low_rank(B_old: T, B_new: T, max_rank: int, tol: float = 1e-5, oversample: int = 8):
    """Randomised range finder on B_new - B_old. Returns (U, V) or None.

    tol is relative to ||B_new||, so an accepted factorisation is a NUMERICAL match,
    not an exact one.
    """
    D = B_new - B_old
    k = max_rank + oversample
    if k >= min(D.shape):
        return None
    Q, _ = torch.linalg.qr(D @ torch.randn(D.shape[1], k, dtype=D.dtype))
    W = Q.T @ D
    if torch.addmm(D, Q, W, alpha=-1).norm() > tol * B_new.norm():
        return None
    return Q, W.T


def find_combination(Bs: list[T], B_new: T, tol: float = 1e-5, samples: int = 4096):
    """Fit coefficients on sampled entries, then verify on every entry. Returns list or None."""
    i = torch.randint(0, B_new.numel(), (samples,))
    M = torch.stack([b.reshape(-1)[i] for b in Bs], 1).double()
    y = B_new.reshape(-1)[i].double()
    c = torch.linalg.lstsq(M, y).solution
    if (M @ c - y).norm() > 10 * tol * y.norm():
        return None  # cheap rejection before touching the full tensors
    coeffs = [float(v) for v in c]
    resid = B_new.clone()
    for b, v in zip(Bs, coeffs, strict=True):
        resid.add_(b, alpha=-v)
    return coeffs if resid.norm() <= tol * B_new.norm() else None


def freivalds(A: T, B: T, C: T, tol: float = 1e-4) -> bool:
    """O(n^2) probabilistic check that C is close to A @ B."""
    x = torch.randn(B.shape[1], 1, dtype=B.dtype)
    lhs = A @ (B @ x)
    return bool((lhs - C @ x).norm() <= tol * lhs.norm())

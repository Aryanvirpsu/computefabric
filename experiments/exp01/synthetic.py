"""EXP-01 A-F: synthetic benchmarks, controls, discovery, storage and numerics (CPU, float32)."""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmarks import kernels as K
from benchmarks.harness import (compare, environment, rel_error, save, seed_all, speedups, tensor_mb)


def row(params: dict, strategies: dict, reps: int, **extra) -> dict:
    if params.get("n", 0) >= 4096:
        reps = min(reps, 9)  # long, low-variance calls
    t = compare(strategies, reps)
    r = {**params, "timings": t, "speedup_vs_direct": speedups(t), **extra}
    print(params, {k: round(v, 2) for k, v in r["speedup_vs_direct"].items()}, f"direct={t['direct']['median_ms']:.2f}ms",
          flush=True)
    return r


def calibrate(reps: int) -> dict:
    """Choose the fastest native configuration so the baseline is not a straw man."""
    A, B = torch.randn(2048, 2048), torch.randn(2048, 2048)
    out = torch.empty(2048, 2048)
    a, b, o = A.numpy(), B.numpy(), np.empty((2048, 2048), np.float32)
    res = {}
    for th in (4, 6, 8, 12, 14, 16):
        torch.set_num_threads(th)

        def openblas():
            with threadpool_limits(th, user_api="blas"):
                np.matmul(a, b, out=o)
        # Every core busy can stall for seconds, so take fewer samples there.
        res[th] = compare({"torch_mkl": lambda: K.direct(A, B, out), "numpy_openblas": openblas},
                          reps if th < 16 else 3, warmup=1)
        print(th, {k: round(v["median_ms"], 1) for k, v in res[th].items()}, flush=True)
    best = min(res, key=lambda th: res[th]["torch_mkl"]["median_ms"])
    torch.set_num_threads(best)
    return {"by_threads": res, "chosen_torch_threads": best}


def structured(sizes: list[int], reps: int) -> list[dict]:
    rows = []
    for n in sizes:
        A, B = torch.randn(n, n), torch.randn(n, n)
        C, out = A @ B, torch.empty(n, n)
        refA, c_hash = A.double(), K.content_hash(C)
        history = {K.lineage_key("matmul", "A", "B"): C}
        for r in ([16, 256, 1024] if n >= 4096 else sorted({1, 4, 16, 64, n // 8, n // 4, n // 2})):
            if r > n // 2:
                continue
            U, V = torch.randn(n, r) / r**0.5, torch.randn(n, r)
            B2 = B + U @ V.T

            def lineage():
                return K.low_rank(history[K.lineage_key("matmul", "A", "B")], A, U, V, out)

            def lineage_checked():
                assert K.content_hash(C) == c_hash
                return lineage()

            def hashed():
                K.content_hash(B2)  # name the incoming tensor by content, then use the declared delta
                return lineage()

            def discovered():
                f = K.find_low_rank(B, B2, r)
                return K.direct(A, B2, out) if f is None else K.low_rank(C, A, *f, out)

            ref = refA @ B2.double()
            err = {"direct": rel_error(K.direct(A, B2), ref), "low_rank": rel_error(K.low_rank(C, A, U, V), ref),
                   "bitwise_equal": torch.equal(K.direct(A, B2), K.low_rank(C, A, U, V))}
            rows.append(row({"n": n, "change": "low_rank", "k": r}, {
                "direct": lambda: K.direct(A, B2, out),
                "kernel": lambda: K.low_rank(C, A, U, V, out),
                "lineage": lineage, "lineage+integrity_hash": lineage_checked,
                "content_hash": hashed, "value_discovery": discovered}, reps,
                error=err, history_mb=tensor_mb(C)))
        for frac in (0.01, 0.1, 0.5):
            k = max(1, int(n * frac))
            idx = torch.randperm(n)[:k].sort().values
            Bc, Br = B.clone(), B.clone()
            Bc[:, idx], Br[idx] = torch.randn(n, k), torch.randn(k, n)
            E = torch.randn(k, n)
            Aext = torch.cat([A, E])
            rows.append(row({"n": n, "change": "columns", "k": k}, {
                "direct": lambda: K.direct(A, Bc, out),
                "kernel": lambda: K.changed_cols(C, A, Bc, idx, out),
                "value_discovery": lambda: K.changed_cols(C, A, Bc, K.find_changed_cols(B, Bc), out)}, reps))
            rows.append(row({"n": n, "change": "rows", "k": k}, {
                "direct": lambda: K.direct(A, Br, out),
                "kernel": lambda: K.changed_rows(C, A, B, Br, idx, out)}, reps))
            rows.append(row({"n": n, "change": "append_rows", "k": k}, {
                "direct": lambda: K.direct(Aext, B),
                "kernel": lambda: K.appended_rows(C, E, B)}, reps))
    return rows


def synthesis(sizes: list[int], reps: int) -> list[dict]:
    rows = []
    for n in sizes:
        A, out = torch.randn(n, n), torch.empty(n, n)
        for terms in (2, 4, 8):
            Bs = [torch.randn(n, n) for _ in range(terms)]
            Cs = [A @ b for b in Bs]
            coeffs = [round(0.3 + 0.17 * i, 2) * (-1) ** i for i in range(terms)]
            for r in (0, 16):
                U, V = (torch.randn(n, r), torch.randn(n, r)) if r else (None, None)
                target = K.synthesize(Bs, coeffs)
                if r:
                    target += U @ V.T

                def native_forming_input():
                    b = K.synthesize(Bs, coeffs)
                    if r:
                        b.addmm_(U, V.T)
                    return K.direct(A, b, out)

                s = {"direct": lambda: K.direct(A, target, out),
                     "direct_including_forming_B": native_forming_input,
                     "kernel": lambda: K.synthesize(Cs, coeffs, A, U, V, out)}
                if not r:
                    def discovered():
                        c = K.find_combination(Bs, target)
                        return K.direct(A, target, out) if c is None else K.synthesize(Cs, c, out=out)
                    s["value_discovery"] = discovered
                ref = A.double() @ target.double()
                rows.append(row({"n": n, "terms": terms, "residual_rank": r}, s, reps, history_mb=tensor_mb(*Cs),
                                error={"direct": rel_error(K.direct(A, target), ref),
                                       "synthesized": rel_error(K.synthesize(Cs, coeffs, A, U, V), ref)}))
    return rows


def controls(sizes: list[int], reps: int) -> list[dict]:
    """Cases where reuse should NOT win. Speedup below 1 is the price of having looked."""
    rows = []
    for n in sizes:
        A, B, B0 = torch.randn(n, n), torch.randn(n, n), torch.randn(n, n)
        C, out = A @ B, torch.empty(n, n)
        sparse = B.clone()
        mask = torch.rand(n, n) < 0.001
        sparse[mask] = torch.randn(int(mask.sum()))
        for name, B2 in {"replaced_dense": torch.randn(n, n), "sparse_0.1pct_scattered": sparse,
                         "relu_of_sum": torch.relu(B + B0)}.items():
            def probe_all():
                cols = K.find_changed_cols(B, B2)
                if len(cols) < n // 2:
                    return K.changed_cols(C, A, B2, cols, out)
                f = K.find_low_rank(B, B2, 16)
                if f is not None:
                    return K.low_rank(C, A, *f, out)
                c = K.find_combination([B, B0], B2)
                assert c is None
                return K.direct(A, B2, out)
            D = (B2 - B).to_sparse_csr() if name.startswith("sparse") else None
            s = {"direct": lambda: K.direct(A, B2, out), "failed_value_discovery": probe_all}
            if D is not None:
                Dt, At = (B2 - B).T.to_sparse_csr(), A.T.contiguous()
                s["sparse_delta_kernel"] = lambda: torch.add(C, (Dt @ At).T, out=out)
            rows.append(row({"n": n, "control": name, "changed_cols": len(K.find_changed_cols(B, B2))}, s, reps))
    # Thin output: B is a small head, so A @ B is already about as cheap as any update.
    A, B = torch.randn(8192, 1024), torch.randn(1024, 16)
    C, out = A @ B, torch.empty(8192, 16)
    U, V = torch.randn(1024, 4), torch.randn(16, 4)
    B2 = B + U @ V.T
    rows.append(row({"control": "thin_head_8192x1024x16", "k": 4}, {
        "direct": lambda: K.direct(A, B2, out), "low_rank_kernel": lambda: K.low_rank(C, A, U, V, out)}, reps))
    return rows


def storage(sizes: list[int], reps: int) -> list[dict]:
    rows = []
    for n in sizes:
        A, B = torch.randn(n, n), torch.randn(n, n)
        C, out = A @ B, torch.empty(n, n)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.npy"
            t0 = time.perf_counter()
            np.save(f, C.numpy(), allow_pickle=False)
            write_ms = (time.perf_counter() - t0) * 1e3
            rows.append(row({"n": n, "mb": tensor_mb(C)}, {
                "direct": lambda: K.direct(A, B, out),
                "disk_load_warm_os_cache": lambda: np.load(f, allow_pickle=False),
                "disk_load+hash": lambda: K.content_hash(torch.from_numpy(np.load(f, allow_pickle=False))),
                "ram_copy": lambda: out.copy_(C),
                "sha256": lambda: K.content_hash(C),
                "freivalds_check": lambda: K.freivalds(A, B, C),
                "lineage_lookup": lambda: K.lineage_key("matmul", "A", "B", 2048)}, reps, write_ms=write_ms))
    return rows


def numerics() -> dict:
    n = 512
    A, B = torch.randn(n, n), torch.randn(n, n)
    A64 = A.double()
    # Drift: C is updated in place 2000 times and never recomputed.
    C, Bt, drift = A @ B, B.clone(), []
    for step in range(1, 2001):
        u, v = torch.randn(n, 1), torch.randn(n, 1) * 0.1
        C.addmm_(A @ u, v.T)
        Bt.addmm_(u, v.T)
        if step in (1, 10, 100, 500, 1000, 2000):
            ref = A64 @ Bt.double()
            drift.append({"updates": step, "incremental": rel_error(C, ref), "direct": rel_error(A @ Bt, ref)})
    # Cancellation: target is the small difference of two nearly equal historical inputs.
    cancel = []
    for eps in (1.0, 1e-2, 1e-4, 1e-6):
        B1 = torch.randn(n, n)
        B2 = B1 + eps * torch.randn(n, n)
        target = B1 - B2
        ref = A64 @ target.double()
        cancel.append({"eps": eps, "synthesized": rel_error(K.synthesize([A @ B1, A @ B2], [1.0, -1.0]), ref),
                       "direct": rel_error(A @ target, ref)})
    return {"drift": drift, "cancellation": cancel}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="small sizes, few repetitions; smoke test only")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--sections", nargs="+", default=["structured", "synthesis", "controls", "storage", "numerics"])
    p.add_argument("--sizes", nargs="+", type=int, default=[128, 512, 1024, 2048, 4096])
    p.add_argument("--tag", default="", help="suffix for the result file")
    p.add_argument("--threads", type=int, help="skip calibration and use this many threads")
    a = p.parse_args()
    seed_all()
    reps = 3 if a.quick else a.reps
    sizes = [128, 256] if a.quick else a.sizes
    suffix = "_quick" if a.quick else a.tag
    cal = None
    if a.threads:
        torch.set_num_threads(a.threads)
    else:
        cal = calibrate(3 if a.quick else 10)
    env = environment()
    for name, fn in {"structured": lambda: {"rows": structured(sizes, reps)},
                     "synthesis": lambda: {"rows": synthesis([n for n in sizes if n > 128], reps)},
                     "controls": lambda: {"rows": controls([n for n in sizes if n > 128], reps)},
                     "storage": lambda: {"rows": storage([n for n in sizes if n > 128], reps)},
                     "numerics": numerics}.items():
        if name not in a.sections:
            continue
        print(f"== {name}")
        save(name + suffix, {"reps": reps, "calibration": cal, **fn()}, env)


if __name__ == "__main__":
    main()

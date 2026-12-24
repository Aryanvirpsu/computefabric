"""Unmodified scikit-learn running on PyTorch tensors: hyper-parameter searches on real image features.

native    scikit-learn as released
exact     every matrix product cached by the contents of its operands (what memoisation can achieve)
hand      the search rewritten by an expert: one Gram matrix per fold, added up and recentred
auto      native, inside `with computefabric.auto():`
isolated  the same with private snapshots of everything
"""
from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"

import argparse
import time

import numpy as np
import sklearn
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.overrides import TorchFunctionMode

import computefabric as cf
from benchmarks.harness import compare, environment, save, seed_all
from experiments.exp03.observers import OUT

ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]


class ExactCache(TorchFunctionMode):
    """Memoised products, keyed by contents. The hash is chosen for speed, which favours this baseline."""

    FUNCS = {torch.matmul, torch.mm, torch.Tensor.matmul, torch.Tensor.__matmul__, torch.Tensor.mm}

    def __init__(self):
        super().__init__()
        self.store, self.hits, self.requests = {}, 0, 0

    @staticmethod
    def digest(t):
        rows = torch.hash_tensor(t, dim=1).view(torch.int64)  # per row, then mixed with the row number
        i = torch.arange(1, len(rows) + 1, device=t.device)
        return t.shape, int(((rows ^ (rows >> 29)) * (2 * i + 1)).sum())

    def __torch_function__(self, f, types, args=(), kwargs=None):
        if f not in self.FUNCS or args[0].ndim != 2 or args[1].ndim != 2 or args[0].shape[0] * args[0].shape[1] * args[1].shape[1] < 1e7:
            return f(*args, **(kwargs or {}))
        a, b = args
        self.requests += 1
        same = a.data_ptr() == b.data_ptr()
        ha = self.digest(a.T if a.stride(0) < a.stride(1) else a)
        key = (ha, a.stride(0) < a.stride(1), ha if same else self.digest(b.T if b.stride(0) < b.stride(1) else b), b.stride(0) < b.stride(1))
        if key in self.store:
            self.hits += 1
            return self.store[key].clone()
        out = f(a, b)
        self.store[key] = out.clone()
        return out


def data(name: str, dev: str):
    """Features and one-hot labels, plus fold numbers that keep all variants of one image together."""
    if name == "digits":
        from experiments.exp01.realistic import aug_features
        x, y = aug_features()
        return x.contiguous().to(dev), F.one_hot(y, 10).float().to(dev), torch.arange(len(x)) % (len(x) // 5) % 5
    g = torch.Generator().manual_seed(0)
    x = torch.randn(60000, 1000, generator=g) * torch.linspace(0.2, 3, 1000) + 1
    y = x @ torch.randn(1000, 8, generator=g) * 0.05 + torch.randn(60000, 8, generator=g)
    return x.to(dev), y.to(dev), torch.randperm(60000, generator=g) % 5


def splits(fold: torch.Tensor, k: int):
    fold = fold if k == 5 else torch.arange(len(fold)) % (len(fold) // 5) % k
    return [((fold != i).nonzero()[:, 0].numpy(), (fold == i).nonzero()[:, 0].numpy()) for i in range(k)]


def r2(pred, y):
    return float((1 - (y - pred).square().sum(0) / (y - y.mean(0)).square().sum(0)).mean())


def hand_ridge(x, y, cv, alphas, scale=False):
    """Sums over folds of data moved by the overall mean, then corrected to each training mean."""
    mx, my = x.mean(0), y.mean(0)
    parts = []
    for _, te in cv:
        a, b = x[te] - mx, y[te] - my
        parts.append((a.T @ a, a.T @ b, a.sum(0), b.sum(0), len(te), a.double().square().sum(0)))
    G, R, sx, sy, n, sq = (sum(p[i] for p in parts) for i in range(6))
    out = np.zeros((len(cv), len(alphas)))
    for k, (_, te) in enumerate(cv):
        g, r, a, b, m, q = parts[k]
        n_ = n - m
        u, v = (sx - a) / n_, (sy - b) / n_
        A, B = (G - g).addr_(u, u, alpha=-n_), (R - r).addr_(u, v, alpha=-n_)
        # Variances in float64: differences of float32 sums turn constant columns into noise.
        s = ((sq - q) / n_ - u.double() ** 2).clamp_min(0).sqrt().float() if scale else torch.ones_like(u)
        s = torch.where(s < 1e-5, 1.0, s)
        A, B = A / s / s[:, None], B / s[:, None]
        z, t = (x[te] - mx - u) / s, y[te]
        for j, alpha in enumerate(alphas):
            M = A.clone()
            M.diagonal().add_(alpha)
            out[k, j] = r2(z @ torch.linalg.solve(M, B) + my + v, t)
    return out.mean(0)


def workloads() -> dict:
    ridge = Ridge(solver="cholesky")
    return {
        "ridge, 5 penalties, 5 folds": ("digits", 5, ridge, {"alpha": ALPHAS}, lambda x, y, cv: hand_ridge(x, y, cv, ALPHAS)),
        "ridge, 1 penalty, 10 folds": ("digits", 10, ridge, {"alpha": [100.0]}, lambda x, y, cv: hand_ridge(x, y, cv, [100.0])),
        "scaler + ridge, 5 penalties, 5 folds": ("digits", 5, make_pipeline(StandardScaler(), ridge), {"ridge__alpha": ALPHAS},
                                                 lambda x, y, cv: hand_ridge(x, y, cv, ALPHAS, scale=True)),
        "PCA + ridge, 3 sizes, 5 folds": ("digits", 5, make_pipeline(PCA(svd_solver="covariance_eigh"), ridge),
                                          {"pca__n_components": [32, 64, 128]}, None),
        "ridge, 60000 x 1000, 5 penalties": ("synthetic", 5, ridge, {"alpha": ALPHAS}, lambda x, y, cv: hand_ridge(x, y, cv, ALPHAS)),
        "ridge, 60000 x 1000, 1 penalty": ("synthetic", 5, ridge, {"alpha": [100.0]}, lambda x, y, cv: hand_ridge(x, y, cv, [100.0])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--only", type=int, nargs="*")
    a = p.parse_args()
    dev, sync = a.device, torch.cuda.synchronize if a.device == "cuda" else lambda: None
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    sklearn.set_config(array_api_dispatch=True)
    env = environment()
    from computefabric.auto import _cost
    t = time.perf_counter()
    cost = _cost(dev, torch.float32)
    calibration = time.perf_counter() - t
    rows, sets = {}, {}
    for i, (name, (ds, k, est, grid, hand)) in enumerate(workloads().items()):
        if a.only and i not in a.only:
            continue
        seed_all()
        if ds not in sets:
            sets.clear()
            sets[ds] = data(ds, dev)
        x, y, fold = sets[ds]
        cv = splits(fold, k)

        def native():
            return GridSearchCV(est, grid, cv=cv, refit=False, error_score="raise").fit(x, y).cv_results_["mean_test_score"]

        last = {}

        def under(make, label):
            def run():
                s = last[label] = make()
                with s:
                    return native()
            return run
        methods = {"native": native, "exact": under(ExactCache, "exact"), "auto": under(cf.auto, "auto")}
        isolated = under(lambda: cf.auto(ownership="isolated"), "isolated")
        if hand:
            methods["hand"] = lambda: hand(x, y, cv)
        ref = native()
        scores = {m: f() for m, f in methods.items()}
        diff = {m: float(np.abs(v - ref).max()) for m, v in scores.items()}
        peak = {}
        if dev == "cuda":
            for m, f in methods.items():
                last.clear()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                f()
                peak[m] = torch.cuda.max_memory_allocated() / 2**20
        last.clear()
        if dev == "cuda":
            torch.cuda.empty_cache()
        t = compare(methods, a.reps, 0, sync)
        stats, plan_exact = last["auto"].stats, last["exact"]
        with last["auto"]:  # the same search again, as in an interactive session: history is warm
            sync(); w = time.perf_counter(); native(); sync(); warm = time.perf_counter() - w
        session = last.pop("auto")
        del session
        last.pop("exact")
        if dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        # Snapshots can fill the GPU and make everything after them page, so isolated mode is timed last and alone.
        t.update(compare({"isolated": isolated}, a.reps, 0, sync))
        diff["isolated"] = float(np.abs(isolated() - ref).max())
        if dev == "cuda":
            peak["isolated"] = torch.cuda.max_memory_allocated() / 2**20
        istats = last.pop("isolated").stats
        m = {q: v["median_ms"] for q, v in t.items()}
        save_pct = lambda q, b: 100 * (1 - m[q] / m[b]) if q in m else None
        rows[name] = {"shape": list(x.shape), "folds": k, "timings": t, "auto_saving_vs_native_pct": save_pct("auto", "native"),
                      "auto_saving_vs_exact_pct": save_pct("auto", "exact"), "hand_saving_vs_native_pct": save_pct("hand", "native"),
                      "isolated_saving_vs_native_pct": save_pct("isolated", "native"), "max_score_difference": diff, "scores": ref.tolist(),
                      "auto_stats": stats, "isolated_stats": istats, "exact_hits": plan_exact.hits, "exact_requests": plan_exact.requests,
                      "arithmetic_avoided_pct": 100 * (1 - stats["flops_done"] / stats["flops_native"]), "warm_repeat_ms": warm * 1e3, "peak_gpu_mb": peak}
        print(name, {q: round(v) for q, v in m.items()}, "warm", round(warm * 1e3), "| vs native %.0f%% vs exact %.0f%% | flops avoided %.0f%%" % (
            rows[name]["auto_saving_vs_native_pct"], rows[name]["auto_saving_vs_exact_pct"], rows[name]["arithmetic_avoided_pct"]),
            "diff", {q: f"{v:.0e}" for q, v in diff.items()}, {q: stats[q] for q in ("native", "exact", "rows", "numerical_rejections", "unprofitable", "readbacks")}, flush=True)
    compiled = {}
    x, y = torch.randn(400, 50, device=dev), torch.randn(400, 3, device=dev)
    try:
        torch.compile(lambda: Ridge(solver="cholesky").fit(x, y).predict(x))()
        compiled["ridge_fit"] = "ran"
    except Exception as e:  # noqa: BLE001  recorded as the result
        compiled["ridge_fit"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}"
    print("torch.compile on scikit-learn:", compiled)
    save(f"external_{dev}" + ("_part" if a.only else ""), {"reps": a.reps, "sklearn": sklearn.__version__, "calibration_s": calibration, "cost_model": cost, "rows": rows,
                             "torch_compile": compiled}, env, OUT)


if __name__ == "__main__":
    main()

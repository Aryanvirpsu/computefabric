"""Phase E: statistics over changing sets of rows, and products with changing weights.

Every program is ordinary PyTorch. `special` is the established incremental algorithm for the task (running sums,
up- and downdating), `cse` the whole program traced and passed through PyTorch's own common-subexpression
elimination, `compile` torch.compile of the whole program.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch._functorch.compile_utils import fx_graph_cse
from torch.fx.experimental.proxy_tensor import make_fx

import computefabric as cf
from benchmarks.harness import compare, environment, save, seed_all
from experiments.exp03.external import ExactCache
from experiments.exp03.observers import OUT


def solve(g, r, lam=10.0):
    return torch.linalg.solve(g + lam * torch.eye(len(g), device=g.device, dtype=g.dtype), r)


def tasks(dev: str) -> dict:
    n, p = (24000, 1000) if dev == "cpu" else (60000, 2000)
    x = torch.randn(n, p, device=dev) + 0.5
    y = x[:, :4] * 2 + torch.randn(n, 4, device=dev)
    step, win = n // 20, n // 2
    out = {}

    def folds(x, y):
        r = []
        for k in range(5):
            keep = torch.arange(len(x), device=x.device) % 5 != k
            a, b = x[keep], y[keep]
            r.append(solve(a.T @ a, a.T @ b))
        return torch.stack(r)

    def folds_special(x, y):
        g = [(x[k::5].T @ x[k::5], x[k::5].T @ y[k::5]) for k in range(5)]
        G, R = sum(a for a, _ in g), sum(b for _, b in g)
        return torch.stack([solve(G - a, R - b) for a, b in g])
    out["ridge over 5 folds"] = (folds, folds_special)

    def append(x, y):
        r = []
        for m in range(win, len(x) + 1, step):
            a, b = x[:m], y[:m]
            r.append(solve(a.T @ a, a.T @ b))
        return torch.stack(r)

    def append_special(x, y):
        G, R, r = x[:win].T @ x[:win], x[:win].T @ y[:win], []
        for m in range(win, len(x) + 1, step):
            if m > win:
                a, b = x[m - step:m], y[m - step:m]
                G, R = G + a.T @ a, R + a.T @ b
            r.append(solve(G, R))
        return torch.stack(r)
    out["ridge, data appended"] = (append, append_special)

    def window(x, y):
        r = []
        for s in range(0, len(x) - win + 1, step):
            a, b = x[s:s + win], y[s:s + win]
            r.append(solve(a.T @ a, a.T @ b))
        return torch.stack(r)

    def window_special(x, y):
        G, R, r = x[:win].T @ x[:win], x[:win].T @ y[:win], []
        for s in range(0, len(x) - win + 1, step):
            if s:
                a, b, c, d = x[s + win - step:s + win], y[s + win - step:s + win], x[s - step:s], y[s - step:s]
                G, R = G + a.T @ a - c.T @ c, R + a.T @ b - c.T @ d
            r.append(solve(G, R))
        return torch.stack(r)
    out["ridge, sliding window"] = (window, window_special)

    gone = [torch.randperm(n, device=dev)[:n // 20] for _ in range(8)]
    masks = []
    for g in gone:
        m = torch.ones(n, dtype=torch.bool, device=dev)
        m[g] = False
        masks.append(m.nonzero()[:, 0])

    def subsets(x, y):
        r = []
        for i in masks:
            a = x[i]
            a = a - a.mean(0)
            r.append(a.T @ a / (len(a) - 1))
        return torch.stack(r)

    def subsets_special(x, y):
        mu = x.mean(0)
        z = x - mu
        G, r = z.T @ z, []
        for g in gone:
            d = z[g]
            s, m = d.sum(0), len(z) - len(d)
            r.append((G - d.T @ d - torch.outer(s, s) / m) / (m - 1))
        return torch.stack(r)
    out["covariance of 8 overlapping 95% samples"] = (subsets, subsets_special)

    w = torch.randn(p, p, device=dev)
    lr = [(torch.randn(p, 8, device=dev), torch.randn(8, p, device=dev)) for _ in range(8)]

    def adapters(x, y):
        z = x[:n // 4]
        return torch.stack([(z @ (w + u @ v)).square().mean() for u, v in lr])

    def adapters_special(x, y):
        z = x[:n // 4]
        base = z @ w
        return torch.stack([(base + (z @ u) @ v).square().mean() for u, v in lr])
    out["8 rank-8 variants of one matrix"] = (adapters, adapters_special)

    ws = [torch.randn(p, p, device=dev) for _ in range(3)]
    mix = [(0.2, 0.3, 0.5), (0.5, 0.25, 0.25), (0.1, 0.8, 0.1), (0.6, 0.2, 0.2), (1.0, 1.0, -1.0)]

    def merges(x, y):
        z = x[:n // 4]
        return torch.stack([(z @ q).square().mean() for q in ws] + [(z @ (a * ws[0] + b * ws[1] + c * ws[2])).square().mean() for a, b, c in mix])

    def merges_special(x, y):
        z = x[:n // 4]
        r = [z @ q for q in ws]
        return torch.stack([q.square().mean() for q in r] + [(a * r[0] + b * r[1] + c * r[2]).square().mean() for a, b, c in mix])
    out["5 merges of 3 weight matrices"] = (merges, merges_special)
    return {k: (f, g, (x, y)) for k, (f, g) in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--reps", type=int, default=5)
    a = p.parse_args()
    dev, sync = a.device, torch.cuda.synchronize if a.device == "cuda" else lambda: None
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    env, rows = environment(), {}
    from computefabric.auto import _cost
    _cost(dev, torch.float32)
    seed_all()
    for name, (f, special, args) in tasks(dev).items():
        last = {}

        def under(make, label):
            def run():
                s = last[label] = make()
                with s:
                    return f(*args)
            return run
        isolated = under(lambda: cf.auto(ownership="isolated"), "isolated")
        methods = {"native": lambda: f(*args), "exact": under(ExactCache, "exact"), "special": lambda: special(*args),
                   "auto": under(cf.auto, "auto")}
        errors = {}
        try:
            g = make_fx(f)(*args)
            g = torch.fx.GraphModule(g, fx_graph_cse(g.graph))
            g(*args)
            methods["cse"] = lambda: g(*args)
        except Exception as e:  # noqa: BLE001
            errors["cse"] = f"{type(e).__name__}: {str(e)[:200]}"
        try:
            torch._dynamo.reset()
            # Inductor needs Triton for CUDA, which has no Windows build. Without it: PyTorch's own capture,
            # decomposition and partitioner (with CSE), executed by the ordinary kernels.
            try:
                h = torch.compile(f)
                h(*args)
                backend = "inductor"
            except Exception as e:  # noqa: BLE001
                errors["inductor"] = f"{type(e).__name__}: {str(e)[:120]}"
                torch._dynamo.reset()
                h = torch.compile(f, backend="aot_eager_decomp_partition")
                h(*args)
                backend = "aot_eager_decomp_partition"
            errors["compile_backend"] = backend
            methods["compile"] = lambda: h(*args)
        except Exception as e:  # noqa: BLE001
            errors["compile"] = f"{type(e).__name__}: {str(e)[:200]}"
        ref = f(*[t.double() for t in args]) if "variants" not in name and "merges" not in name else f(*args).double()
        home = str(Path.home())
        errors = {k: v.replace(home, "~").replace(home.replace("\\", "/"), "~") for k, v in errors.items()}  # results are published
        err = {k: float((m().double() - ref).norm() / ref.norm()) for k, m in methods.items()}
        peak = {}
        if dev == "cuda":
            for k, m in methods.items():
                last.clear()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                m()
                peak[k] = (torch.cuda.max_memory_allocated() - base) / 2**20
        # Snapshots can fill the GPU and make everything after them page, so isolated mode is timed last and alone.
        last.clear()
        if dev == "cuda":
            torch.cuda.empty_cache()
        t = compare(methods, a.reps, 1, sync)
        t.update(compare({"isolated": isolated}, a.reps, 0, sync))
        iso = isolated()
        err["isolated"] = float((iso.double() - ref).norm() / ref.norm())
        istats = last.pop("isolated").stats
        del iso
        if dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            isolated()
            peak["isolated"] = (torch.cuda.max_memory_allocated() - base) / 2**20
            last.pop("isolated")
            torch.cuda.empty_cache()
        ms = {k: v["median_ms"] for k, v in t.items()}
        st = last["auto"].stats
        strong = min(v for k, v in ms.items() if k in ("native", "exact", "cse", "compile"))
        rows[name] = {"timings": t, "relative_error": err, "failed": errors, "auto_stats": st, "isolated_stats": istats, "extra_peak_gpu_mb": peak,
                      "auto_saving_vs_best_general_pct": 100 * (1 - ms["auto"] / strong), "special_saving_vs_best_general_pct": 100 * (1 - ms["special"] / strong),
                      "arithmetic_avoided_pct": 100 * (1 - st["flops_done"] / st["flops_native"])}
        print(name, {k: round(v) for k, v in ms.items()}, "| saves auto %.0f%% special %.0f%% flops %.0f%%" % (
            rows[name]["auto_saving_vs_best_general_pct"], rows[name]["special_saving_vs_best_general_pct"], rows[name]["arithmetic_avoided_pct"]),
            {k: f"{v:.0e}" for k, v in err.items()}, {k: st[k] for k in ("native", "exact", "rows", "synthesis", "unprofitable", "numerical_rejections")}, errors, flush=True)
    save(f"blocks_{dev}", {"reps": a.reps, "rows": rows}, env, OUT)


if __name__ == "__main__":
    main()

"""EXP-02 microbenchmarks: one request at a time, five ways, on CPU and CUDA.

native        plain PyTorch with the changed matrix already built, which flatters native
native_build  the same, also building that matrix, which is what a caller holding U and V really pays
cache_merged  exact-match cache on the program as usually written, X @ (W + U V^T)
cache_split   exact-match cache with subexpression reuse, program written as X @ W + (X @ U) V^T
hand          specialised code: knows which tensors to reuse, checks nothing
auto          ComputeFabric, given only the declared expression
"""
from __future__ import annotations

import argparse
import gc

import torch

from benchmarks.harness import ROOT, compare, environment, save, seed_all, tensor_mb
from computefabric import Fabric

OUT = ROOT / "reports" / "exp02"
TOL = 1e-5


class ExactCache:
    """Exact matching by operand identity, the way a common-subexpression cache works."""

    def __init__(self):
        self.d, self.keep = {}, []

    def mm(self, a, b):
        k = (id(a), a._version, id(b), b._version)
        if k not in self.d:
            self.d[k] = a @ b
            self.keep.append((a, b))  # ids are only unique while the tensors live
        return self.d[k]


def rel(x, ref):
    return float((x.double() - ref).norm() / ref.norm())


class Bench:
    def __init__(self, dev: str, reps: int):
        self.dev, self.reps = dev, reps
        self.sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
        self.fab = Fabric(tolerance=TOL)
        self.costs = self.fab.calibrate(dev)
        self.rows = []

    def randn(self, *s):
        return torch.randn(*s, device=self.dev)

    def run(self, name: str, params: dict, native, split, hand, auto, reference, history: list[torch.Tensor], build=None):
        """Each argument is a zero-argument callable; auto must issue a request it has not seen before."""
        cache = ExactCache()
        merged = lambda: (cache.d.get(object()), native())[1]  # never matches: the input is new every time
        t = compare({"native": native, "cache_merged": merged, "cache_split": split, "hand": hand, "auto": auto,
                     **({"native_build": lambda: (build(), native())[1]} if build else {})},
                    self.reps, 2, self.sync)
        self._last = True  # check accuracy on the same input the other methods used
        out = auto()
        self._last = False
        plan = self.fab.last_plan
        ref = reference()
        m = {k: v["median_ms"] for k, v in t.items()}
        row = {"case": name, "device": self.dev, **params, "timings": t, "plan": plan.kind, "planning_us": plan.plan_s * 1e6,
               "predicted_ms": plan.predicted_s * 1e3, "error_estimate": plan.error_estimate, "rejected": plan.rejected,
               "speedup_auto_vs_native": m["native"] / m["auto"], "speedup_hand_vs_native": m["native"] / m["hand"],
               "auto_overhead_vs_hand_pct": 100 * (m["auto"] / m["hand"] - 1),
               "auto_loss_vs_best_native_pct": 100 * (m["auto"] / m["native"] - 1),
               "error": {"auto": rel(out, ref), "native": rel(native(), ref), "hand": rel(hand(), ref)},
               "history_mb": tensor_mb(*history)}
        row["within_estimate"] = plan.kind not in ("append", "synthesis") or row["error"]["auto"] <= plan.error_estimate
        if self.dev == "cuda":
            peaks = {}
            for k, f in {"native": native, "hand": hand, "auto": auto}.items():
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                r = f()
                self.sync()
                peaks[k] = (torch.cuda.max_memory_allocated() - before) / 2**20
                del r
            row["extra_gpu_mb_during_request"] = peaks
        self.rows.append(row)
        print(self.dev, name, params, plan.kind, f"native {m['native']:.2f} split {m['cache_split']:.2f} hand {m['hand']:.2f} "
              f"auto {m['auto']:.2f} build {m.get('native_build', 0):.2f} ms | {row['speedup_auto_vs_native']:.1f}x, {row['auto_overhead_vs_hand_pct']:+.0f}% vs hand, "
              f"err {row['error']['auto']:.1e} (est {plan.error_estimate:.1e}) {'' if row['within_estimate'] else 'ESTIMATE EXCEEDED'}", flush=True)

    def fresh(self, make):
        """Cycle through pre-made inputs so every request is new, without timing their creation."""
        pool = [make() for _ in range(self.reps + 5)]
        i = iter(range(10**9))
        return lambda: pool[next(i) % len(pool)]

    def low_rank(self, n: int, r: int, scale: float = 0.1, name: str = "low_rank"):
        f = self.fab
        f.clear()
        x, w = self.randn(n, n), self.randn(n, n)
        X, W = f.matrix(x), f.matrix(w)
        C = X @ W
        make = lambda: (self.randn(n, r) * scale / r**0.5, self.randn(n, r))
        u, v = make()
        d = w + u @ v.T
        nxt = self.fresh(make)
        cache = ExactCache()
        self.run(name, {"n": n, "rank": r, "delta_scale": scale}, lambda: x @ d,
                 lambda: torch.addmm(cache.mm(x, w), x @ u, v.T), lambda: torch.addmm(C, x @ u, v.T),
                 lambda: (lambda p: X @ (W + f.low_rank(*p)))((u, v) if self._last else nxt()),
                 lambda: x.double() @ (w.double() + u.double() @ v.double().T), [C], lambda: torch.addmm(w, u, v.T))

    _last = False

    def combination(self, n: int, terms: int, r: int):
        f = self.fab
        f.clear()
        x, ws = self.randn(n, n), [self.randn(n, n) for _ in range(terms)]
        X, Ws = f.matrix(x), [f.matrix(w) for w in ws]
        Cs = [X @ W for W in Ws]
        c = [round(0.3 + 0.17 * i, 2) * (-1) ** i for i in range(terms)]
        make = lambda: (self.randn(n, r) / r**0.5, self.randn(n, r))
        u, v = make()
        d = sum(ci * w for ci, w in zip(c, ws, strict=True)) + u @ v.T
        nxt = self.fresh(make)
        cache = ExactCache()

        def arith(cs):
            out = cs[0] * c[0]
            for q, ci in zip(cs[1:], c[1:], strict=True):
                out.add_(q, alpha=ci)
            return out.addmm_(x @ u, v.T)

        def auto():
            e = c[0] * Ws[0]
            for ci, W in zip(c[1:], Ws[1:], strict=True):
                e = e + ci * W
            return X @ (e + f.low_rank(*((u, v) if self._last else nxt())))
        self.run("combination", {"n": n, "terms": terms, "rank": r}, lambda: x @ d, lambda: arith([cache.mm(x, w) for w in ws]),
                 lambda: arith(Cs), auto,
                 lambda: x.double() @ (sum(ci * w.double() for ci, w in zip(c, ws, strict=True)) + u.double() @ v.double().T), Cs,
                 lambda: sum(ci * w for ci, w in zip(c, ws, strict=True)).addmm_(u, v.T))

    def sibling(self, n: int, r: int):
        """Only another variant is stored, not the base. Splitting the product finds nothing to reuse."""
        f = Fabric(tolerance=TOL, max_slowdown=0.0, costs=self.fab.costs)
        self.fab, keep = f, self.fab
        x, w = self.randn(n, n), self.randn(n, n)
        make = lambda: (self.randn(n, r) * 0.1 / r**0.5, self.randn(n, r))
        (u1, v1), (u, v) = make(), make()
        X, W = f.matrix(x), f.matrix(w)
        C1 = X @ (W + f.low_rank(u1, v1))
        assert f.last_plan.kind == "native"
        d = w + u @ v.T
        nxt = self.fresh(make)
        U, V = lambda: torch.cat([u, -u1], 1), lambda: torch.cat([v, v1], 1)
        self.run("sibling", {"n": n, "rank": r}, lambda: x @ d, lambda: x @ d, lambda: torch.addmm(C1, x @ U(), V().T),
                 lambda: X @ (W + f.low_rank(*((u, v) if self._last else nxt()))),
                 lambda: x.double() @ (w.double() + u.double() @ v.double().T), [C1], lambda: torch.addmm(w, u, v.T))
        self.fab = keep

    def append(self, m: int, n: int, frac: float, gram: bool):
        f = self.fab
        f.clear()
        x, w, k = self.randn(m, n), self.randn(n, n), int(m * frac)
        X, W = f.matrix(x), f.matrix(w)
        C = (X.T @ X) if gram else (X @ W)
        make = lambda: self.randn(k, n)
        e = make()
        full, nxt = torch.cat([x, e]), self.fresh(make)
        native = (lambda: full.T @ full) if gram else (lambda: full @ w)
        hand = (lambda: torch.addmm(C, e.T, e)) if gram else (lambda: torch.cat([C, e @ w]))

        def auto():
            Y = X.append(e if self._last else nxt())
            return f.matmul(Y.T, Y, store=False) if gram else f.matmul(Y, W, store=False)
        fd = full.double()
        self.run("append_gram" if gram else "append_rows", {"m": m, "n": n, "added": k}, native, native, hand, auto,
                 lambda: fd.T @ fd if gram else fd @ w.double(), [C])

    def unrelated(self, n: int):
        f = self.fab
        f.clear()
        x = self.randn(n, n)
        X = f.matrix(x)
        X @ f.matrix(self.randn(n, n))
        d, nxt = self.randn(n, n), self.fresh(lambda: self.randn(n, n))
        nat = lambda: x @ d
        self.run("control_unrelated", {"n": n}, nat, nat, nat, lambda: f.matmul(X, f.matrix(d if self._last else nxt()), store=False),
                 lambda: x.double() @ d.double(), [])

    def thin(self):
        f = self.fab
        f.clear()
        x, w = self.randn(8192, 1024), self.randn(1024, 16)
        X, W = f.matrix(x), f.matrix(w)
        C = X @ W
        make = lambda: (self.randn(1024, 4) * 0.1, self.randn(16, 4))
        u, v = make()
        d, nxt = w + u @ v.T, self.fresh(make)
        self.run("control_thin_output", {"m": 8192, "n": 1024, "p": 16}, lambda: x @ d, lambda: torch.addmm(C, x @ u, v.T),
                 lambda: torch.addmm(C, x @ u, v.T), lambda: X @ (W + f.low_rank(*((u, v) if self._last else nxt()))),
                 lambda: x.double() @ (w.double() + u.double() @ v.double().T), [C], lambda: torch.addmm(w, u, v.T))

    def cold(self, n: int, r: int, variants: int = 12):
        """From an empty store: how many related requests until the engine is ahead?"""
        x, w = self.randn(n, n), self.randn(n, n)
        uv = [(self.randn(n, r) * 0.1 / r**0.5, self.randn(n, r)) for _ in range(variants)]
        import time

        def timeline(step):
            self.sync()
            t0, out = time.perf_counter(), []
            for p in uv:
                step(*p)
                self.sync()
                out.append((time.perf_counter() - t0) * 1e3)
            return out

        def native_merged(u, v):
            return x @ torch.addmm(w, u, v.T)

        runs = {"native": [], "hand": [], "auto": []}
        for _ in range(7):
            runs["native"].append(timeline(native_merged))
            box = {}
            def hand(u, v):
                if "c" not in box:
                    box["c"] = x @ w
                return torch.addmm(box["c"], x @ u, v.T)
            runs["hand"].append(timeline(hand))
            f = Fabric(tolerance=TOL, costs=self.fab.costs)
            X, W = f.matrix(x), f.matrix(w)
            runs["auto"].append(timeline(lambda u, v: X @ (W + f.low_rank(u, v))))
        med = {k: torch.tensor(v).median(0).values.tolist() for k, v in runs.items()}
        be = next((i + 1 for i in range(variants) if med["auto"][i] < med["native"][i]), None)
        self.rows.append({"case": "cold_start", "device": self.dev, "n": n, "rank": r, "cumulative_ms": med, "break_even_request": be})
        print(self.dev, "cold", n, {k: [round(v[0], 1), round(v[-1], 1)] for k, v in med.items()}, "break-even", be, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("SKIPPED: no CUDA device")
    torch.set_num_threads(a.threads)
    seed_all()
    env = environment()
    with torch.no_grad():
        b = Bench(a.device, a.reps)
        big = 4096
        for n in (256, 1024, 2048, big):
            for r in (8, 64):
                b.low_rank(n, r)
        b.low_rank(2048, 256)
        b.low_rank(2048, 1024, name="control_high_rank")
        b.low_rank(2048, 16, scale=1.0)
        for n, t in ((2048, 2), (2048, 4), (big, 2)):
            b.combination(n, t, 16)
        for n in (2048, big):
            b.sibling(n, 8)
        for frac in (0.01, 0.1):
            b.append(8192, 2048, frac, gram=False)
            b.append(16384, 2048, frac, gram=True)
        for n in (256, 1024, 2048):
            b.unrelated(n)
        b.thin()
        for n in (1024, 2048, big):
            b.cold(n, 8)
        gc.collect()
    save(f"micro_{a.device}", {"reps": a.reps, "tolerance": TOL, "cost_model": b.costs, "rows": b.rows}, env, OUT)


if __name__ == "__main__":
    main()

"""How many profitable opportunities does the engine find? One small program per kind of opportunity.

Written after the implementation was frozen, and reported as first run. It is still not independent evidence: the
author of the engine also chose the cases. To limit that, cases were listed from the operations in the EXP-03 brief
(products, sums, scaling, transposition, concatenation, slicing and indexing), not from what the engine handles, and a
hand-written alternative that reuses the earlier results decides, by measurement, whether an opportunity was profitable.

in_scope   the opportunity needs only operations the engine claims to observe
profitable the hand-written version beats native by 10% or more
found      the engine answered from history
gained     and was at least 5% faster than native
"""
from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F

import computefabric as cf
from benchmarks.harness import environment, save, seed_all
from experiments.exp03.observers import OUT


class Case(NamedTuple):
    before: Callable  # () -> earlier results; runs first, inside the session
    ask: Callable  # () -> the request, ordinary PyTorch
    hand: Callable  # (earlier results) -> the same answer, reusing them
    in_scope: bool = True


def cases(dev: str) -> dict[str, Case]:
    n, p = (16000, 800) if dev == "cpu" else (40000, 2000)
    r = lambda *s: torch.randn(*s, device=dev)
    x, y, w, v, z = r(n, p), r(n, p), r(p, p), r(p, p), r(n, p)
    u1, t1, u2, t2 = r(p, 8), r(8, p), r(p, 8), r(8, p)
    more = r(n // 10, p)
    perm = torch.randperm(n, device=dev)
    keep = torch.rand(n, device=dev) < 0.9
    out_ = (~keep).nonzero()[:, 0]
    k = n // 10
    gram = lambda a: a.T @ a
    mu, sd = x.mean(0), x.std(0)
    sx = x.sum(0)
    c = {
        "same product again": Case(lambda: x @ w, lambda: x @ w, lambda s: s.clone()),
        "same product, operand copied": Case(lambda: x @ w, lambda: x.clone() @ w, lambda s: s.clone()),
        "transposed request": Case(lambda: x @ w, lambda: w.T @ x.T, lambda s: s.T.contiguous()),
        "through F.linear": Case(lambda: x @ w, lambda: F.linear(x, w.T), lambda s: s.clone()),
        "scaled weight": Case(lambda: x @ w, lambda: x @ (w / 3), lambda s: s / 3),
        "scaled data": Case(lambda: x @ w, lambda: (2 * x) @ w, lambda s: 2 * s),
        "sum of two weights": Case(lambda: (x @ w, x @ v), lambda: x @ (w + v), lambda s: s[0] + s[1]),
        "interpolated weights": Case(lambda: (x @ w, x @ v), lambda: x @ torch.lerp(w, v, 0.3), lambda s: torch.lerp(s[0], s[1], 0.3)),
        "difference recovers a weight": Case(lambda: (x @ (w + v), x @ v), lambda: x @ w, lambda s: s[0] - s[1]),
        "sum of data": Case(lambda: (x @ w, y @ w), lambda: (x + y) @ w, lambda s: s[0] + s[1]),
        "low-rank update": Case(lambda: x @ w, lambda: x @ (w + u1 @ t1), lambda s: s + (x @ u1) @ t1),
        "two low-rank updates": Case(lambda: x @ (w + u1 @ t1), lambda: x @ (w + u1 @ t1 + u2 @ t2), lambda s: s + (x @ u2) @ t2),
        "one low-rank update exchanged for another": Case(lambda: x @ (w + u1 @ t1), lambda: x @ (w + u2 @ t2),
                                                         lambda s: s + (x @ u2) @ t2 - (x @ u1) @ t1),
        "few columns of the weight changed": Case(lambda: x @ w, lambda: x @ torch.cat([w[:, :-40], v[:, -40:]], 1),
                                                 lambda s: torch.cat([s[:, :-40], x @ v[:, -40:]], 1)),
        "columns of the weight": Case(lambda: x @ w, lambda: x @ w[:, : p // 2], lambda s: s[:, : p // 2].clone()),
        "weight with columns appended": Case(lambda: x @ w, lambda: x @ torch.cat([w, v[:, :80]], 1), lambda s: torch.cat([s, x @ v[:, :80]], 1)),
        "first rows": Case(lambda: x @ w, lambda: x[: n // 2] @ w, lambda s: s[: n // 2].clone()),
        "selected rows": Case(lambda: x @ w, lambda: x[perm[: n // 2]] @ w, lambda s: s[perm[: n // 2]]),
        "rows appended": Case(lambda: x @ w, lambda: torch.cat([x, more]) @ w, lambda s: torch.cat([s, more @ w])),
        "Gram, rows appended": Case(lambda: gram(x), lambda: gram(torch.cat([x, more])), lambda s: s + gram(more)),
        "Gram, rows removed": Case(lambda: gram(x), lambda: gram(x[k:]), lambda s: s - gram(x[:k])),
        "Gram, window moved": Case(lambda: gram(x[: n // 2]), lambda: gram(x[k // 2: n // 2 + k // 2]),
                                   lambda s: s + gram(x[n // 2: n // 2 + k // 2]) - gram(x[: k // 2])),
        "Gram, boolean mask": Case(lambda: gram(x), lambda: gram(x[keep]), lambda s: s - gram(x[out_])),
        "Gram, rows permuted": Case(lambda: gram(x), lambda: gram(x[perm]), lambda s: s.clone()),
        "Gram from its folds": Case(lambda: [gram(b) for b in x.chunk(5)], lambda: gram(x), lambda s: sum(s)),
        "Gram, base never stored": Case(lambda: (gram(x[: n // 2]), gram(x[n // 2:])), lambda: gram(x[k:]), lambda s: s[0] + s[1] - gram(x[:k])),
        "Gram after centring": Case(lambda: gram(x), lambda: gram(x - mu), lambda s: s.addr(sx, mu, alpha=-1)),
        "Gram after standardising": Case(lambda: gram(x), lambda: gram((x - mu) / sd), lambda s: s.addr(sx, mu, alpha=-1) / sd / sd[:, None]),
        "Gram of scaled data": Case(lambda: gram(x), lambda: gram(0.5 * x), lambda s: s * 0.25),
        "Gram of some columns": Case(lambda: gram(x), lambda: gram(x[:, : p // 2]), lambda s: s[: p // 2, : p // 2].clone()),
        "Gram with a column appended": Case(lambda: gram(x), lambda: gram(torch.cat([x, y[:, :8]], 1)),
                                           lambda s: torch.cat([torch.cat([s, x.T @ y[:, :8]], 1), torch.cat([y[:, :8].T @ x, gram(y[:, :8])], 1)])),
        "cross product, rows removed": Case(lambda: x.T @ y, lambda: x[k:].T @ y[k:], lambda s: s - x[:k].T @ y[:k]),
        "cross product, sum of targets": Case(lambda: (x.T @ y, x.T @ z), lambda: x.T @ (y + z), lambda s: s[0] + s[1]),
        "one row block overwritten": Case(lambda: gram(x), lambda: gram(torch.cat([more, x[k:]])), lambda s: s + gram(more) - gram(x[:k])),
        "kernel matrix of some rows": Case(lambda: x[:p] @ x.T, lambda: x[: p // 2] @ x.T, lambda s: s[: p // 2].clone()),
        "kernel matrix, some rows and columns": Case(lambda: x[: 2 * p] @ x[: 2 * p].T, lambda: x[:p] @ x[:p].T, lambda s: s[:p, :p].clone()),
        # Outside the claimed scope: other operators, or algebra the planner does not have.
        "einsum": Case(lambda: gram(x), lambda: torch.einsum("ni,nj->ij", x, x), lambda s: s.clone(), False),
        "torch.cov after a Gram matrix": Case(lambda: gram(x), lambda: torch.cov(x.T), lambda s: s.addr(sx, mu, alpha=-1) / (n - 1), False),
        "addmm": Case(lambda: x @ w, lambda: torch.addmm(y, x, w), lambda s: s + y, False),
        "few sample weights changed": Case(lambda: gram(x), lambda: x.T @ (x * torch.where(keep, 1.0, 0.0)[:, None]), lambda s: s - gram(x[out_]), False),
        "other association order": Case(lambda: (x @ w) @ v, lambda: x @ (w @ v), lambda s: s.clone(), False),
        "batched products": Case(lambda: x.view(4, -1, p) @ w, lambda: torch.bmm(x.view(4, -1, p), w.expand(4, p, p)), lambda s: s.clone(), False),
    }
    return c


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a.add_argument("--reps", type=int, default=7)
    a = a.parse_args()
    dev, sync = a.device, torch.cuda.synchronize if a.device == "cuda" else lambda: None
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    env, rows = environment(), {}
    from computefabric.auto import _cost
    _cost(dev, torch.float32)
    seed_all()

    def timed(f, *args):
        sync()
        t = time.perf_counter()
        r = f(*args)
        sync()
        return (time.perf_counter() - t) * 1e3, r
    for name, c in cases(dev).items():
        ts = {"native": [], "hand": [], "auto": []}
        for _ in range(a.reps):
            t, ref = timed(c.ask)
            ts["native"].append(t)
            s = c.before()
            t, h = timed(c.hand, s)
            ts["hand"].append(t)
            del s
            with cf.auto() as f:
                s = c.before()
                t, got = timed(c.ask)
                plan = f.last_plan
            ts["auto"].append(t)
            err = {"hand": float((h.double() - ref.double()).norm() / ref.double().norm()), "auto": float((got.double() - ref.double()).norm() / ref.double().norm())}
            del s, h, got, ref, f
        m = {q: statistics.median(q_) for q, q_ in ts.items()}
        row = {"in_scope": c.in_scope, "ms": m, "samples_ms": ts, "relative_difference_from_native": err, "plan": plan.kind, "steps": plan.steps, "rejected": plan.rejected,
               "profitable": m["hand"] <= 0.9 * m["native"], "found": plan.kind != "native", "gained": plan.kind != "native" and m["auto"] <= 0.95 * m["native"]}
        rows[name] = row
        print(f"{name:42s} {m['native']:7.1f} {m['hand']:7.1f} {m['auto']:7.1f} {plan.kind:9s} {'in ' if c.in_scope else 'out'}"
              f" {'profitable' if row['profitable'] else '-':10s} {'found' if row['found'] else 'MISSED':6s} {'gained' if row['gained'] else '-':6s} {err['auto']:.0e} {plan.rejected[:1]}", flush=True)
    good = [r for r in rows.values() if r["in_scope"] and r["profitable"]]
    total = [r for r in rows.values() if r["profitable"]]
    summary = {"in_scope_profitable": len(good), "found": sum(r["found"] for r in good), "gained": sum(r["gained"] for r in good),
               "all_profitable": len(total), "all_found": sum(r["found"] for r in total), "all_gained": sum(r["gained"] for r in total),
               "time_saved_share_of_hand": sum(r["ms"]["native"] - r["ms"]["auto"] for r in good) / sum(r["ms"]["native"] - r["ms"]["hand"] for r in good)}
    print(summary)
    save(f"heldout_{dev}", {"reps": a.reps, "summary": summary, "rows": rows}, env, OUT)


if __name__ == "__main__":
    main()

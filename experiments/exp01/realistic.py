"""EXP-01 G: AI-development workloads on a real pretrained model and real (small) data.

Real: AlexNet ImageNet weights already on disk, scikit-learn's 1797 handwritten digits,
LoRA adapters actually trained here. Not real: scale. See reports/exp01/REPORT.md.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from sklearn.datasets import load_digits

from benchmarks import kernels as K
from benchmarks.harness import ROOT, compare, environment, rel_error, save, seed_all, speedups, tensor_mb

CKPT = Path.home() / ".cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
TMP = ROOT / "tmp"


def alexnet() -> torch.nn.Module:
    if not CKPT.exists():
        raise SystemExit(f"SKIPPED: no pretrained weights at {CKPT}; realistic workloads cannot run")
    m = torchvision.models.alexnet()
    m.load_state_dict(torch.load(CKPT, weights_only=True))
    return m.eval()


def images(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    d = load_digits()
    x = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16
    x = F.interpolate(x, size=(size, size), mode="bilinear").expand(-1, 3, -1, -1)
    mean, std = torch.tensor([.485, .456, .406]), torch.tensor([.229, .224, .225])
    return (x - mean[:, None, None]) / std[:, None, None], torch.tensor(d.target)


@torch.no_grad()
def conv_features(m, x, pool=True) -> torch.Tensor:
    f = lambda b: m.avgpool(m.features(b)) if pool else m.features(b)
    return torch.cat([f(b).flatten(1) for b in x.split(128)])


def cached(name: str, make):
    TMP.mkdir(exist_ok=True)
    p = TMP / f"{name}.pt"
    if p.exists():
        return torch.load(p, weights_only=True)
    v = make()
    torch.save(v, p)
    return v


def train_lora(X, y, W, b, rest, rank: int, lr: float, steps: int = 30):
    """Train a real adapter on fc6 plus a 10-class head. Returns U, V with W' = W + U V^T, and the head."""
    U = torch.zeros(W.shape[0], rank, requires_grad=True)
    V = (torch.randn(W.shape[1], rank) * 0.01).requires_grad_()
    head = torch.nn.Linear(4096, 10)
    opt = torch.optim.Adam([U, V, *head.parameters()], lr=lr)
    for _ in range(steps):
        i = torch.randint(0, len(X), (64,))
        h = F.relu(F.linear(X[i], W, b) + (X[i] @ V) @ U.T)
        loss = F.cross_entropy(head(rest(h)), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return U.detach(), V.detach(), head


def lora(reps: int) -> dict:
    """Validate several adapters / interpolated checkpoints of a frozen backbone on a fixed set."""
    m = alexnet()
    m.requires_grad_(False)
    x, y = images(224)
    X = cached("fc6_inputs_224", lambda: conv_features(m, x))
    fc6, fc7 = m.classifier[1], m.classifier[4]
    W, b = fc6.weight.detach(), fc6.bias.detach()
    rest = lambda h: F.relu(fc7(h))
    tr, va = slice(0, 1200), slice(1200, None)
    runs = [train_lora(X[tr], y[tr], W, b, rest, r, lr) for r, lr in ((4, 1e-3), (8, 1e-3), (16, 3e-4))]
    Xv, xv, yv = X, x, y  # time over the full set; accuracy is reported on held-out rows only
    out = {"images": len(Xv), "variants": []}
    with torch.no_grad():
        Y0 = F.linear(Xv, W)  # the historical result
        h0 = K.content_hash(Y0)
        buf = torch.empty_like(Y0)
        merged = [W + U @ V.T for U, V, _ in runs]
        tail = lambda z, head: head(rest(F.relu(z + b)))
        for (U, V, head), W2 in zip(runs, merged, strict=True):
            native = lambda: tail(K.direct(Xv, W2.T, buf), head)
            synth = lambda: tail(K.low_rank(Y0, Xv, V, U, buf), head)
            def synth_checked():
                assert K.content_hash(Y0) == h0
                return synth()
            def synth_discovered():
                f = K.find_low_rank(W.T, W2.T, U.shape[1])
                return tail(K.direct(Xv, W2.T, buf) if f is None else K.low_rank(Y0, Xv, *f, buf), head)
            t = compare({"direct": native, "reuse_given_lineage": synth, "reuse+integrity_hash": synth_checked,
                         "reuse_value_discovery": synth_discovered}, reps)
            if "whole_model_no_cache" not in out:  # same cost for every adapter, and slow: measure once
                out["whole_model_no_cache"] = compare(
                    {"x": lambda: tail(conv_features(m, xv) @ W2.T, head)}, 2, warmup=0)["x"]
            a, c = native().clone(), synth().clone()
            out["variants"].append({
                "rank": U.shape[1], "timings": t, "speedup_vs_feature_cache": speedups(t),
                "heldout_accuracy": [float((z[va].argmax(1) == yv[va]).float().mean()) for z in (a, c)],
                "prediction_flips": int((a.argmax(1) != c.argmax(1)).sum()), "logit_rel_error": rel_error(c, a.double())})
            print(U.shape[1], out["variants"][-1]["speedup_vs_feature_cache"], out["variants"][-1]["heldout_accuracy"], flush=True)
        # Checkpoint interpolation (as in weight averaging / WiSE-FT): W(a) = a W1 + (1-a) W2.
        Y1, Y2 = Xv @ merged[0].T, Xv @ merged[2].T
        head, alphas = runs[0][2], [i / 10 for i in range(11)]
        wb = torch.empty_like(W)
        def sweep_native():
            return [tail(K.direct(Xv, torch.lerp(merged[2], merged[0], a, out=wb).T, buf), head) for a in alphas]
        def sweep_synth():
            return [tail(K.synthesize([Y1, Y2], [a, 1 - a], out=buf), head) for a in alphas]
        def sweep_synth_cold():
            K.direct(Xv, merged[0].T, buf), K.direct(Xv, merged[2].T, buf)
            return sweep_synth()
        t = compare({"direct": sweep_native, "synthesis": sweep_synth, "synthesis_including_population": sweep_synth_cold}, 5, 1)
        flips = sum(int((p.argmax(1) != q.argmax(1)).sum()) for p, q in zip(sweep_native(), sweep_synth(), strict=True))
        out["interpolation_sweep_11_points"] = {"timings": t, "speedup_vs_feature_cache": speedups(t),
                                                "prediction_flips": flips, "history_mb": tensor_mb(Y1, Y2)}
        print("interp", speedups(t), "flips", flips, flush=True)
    out["history_mb_Y0"], out["features_mb"] = tensor_mb(Y0), tensor_mb(Xv)
    return out


def lora_loop(reps: int) -> dict:
    """One full develop iteration, training included: the honest denominator for the validation speedup."""
    m = alexnet()
    m.requires_grad_(False)
    x, y = images(224)
    X = cached("fc6_inputs_224", lambda: conv_features(m, x))
    fc6, fc7 = m.classifier[1], m.classifier[4]
    W, b, rest = fc6.weight.detach(), fc6.bias.detach(), lambda h: F.relu(fc7(h))
    Y0, buf = X @ W.T, torch.empty(len(X), 4096)
    def iteration(reuse: bool):
        U, V, head = train_lora(X[:1200], y[:1200], W, b, rest, 8, 1e-3)
        with torch.no_grad():
            z = K.low_rank(Y0, X, V, U, buf) if reuse else K.direct(X, (W + U @ V.T).T, buf)
            return head(rest(F.relu(z + b)))
    t = compare({"direct": lambda: iteration(False), "reuse": lambda: iteration(True)}, min(reps, 5), 1)
    print({k: v["median_ms"] for k, v in t.items()}, speedups(t))
    return {"train_steps": 30, "batch": 64, "timings": t, "speedup": speedups(t)}


def layers(reps: int) -> dict:
    """If layer L is modified: what is exactly cacheable, what synthesis can add, what must be redone."""
    m = alexnet()
    x, _ = images(224)
    b = x[:128]
    mods = list(m.features) + [m.avgpool, torch.nn.Flatten()] + list(m.classifier)
    inputs, names = [b], []
    with torch.no_grad():
        for mod in mods:
            inputs.append(mod(inputs[-1]).clone())
            names.append(type(mod).__name__)
        # ReLU here is in-place, so each call gets the saved input cloned outside the reported time.
        ms = []
        for mod, i in zip(mods, inputs, strict=False):
            ts = []
            for _ in range(reps):
                j = i.clone()
                t = time.perf_counter()
                mod(j)
                ts.append(time.perf_counter() - t)
            ms.append(sorted(ts)[len(ts) // 2] * 1e3)
    total = sum(ms)
    rows = [{"layer": f"{i}:{n}", "ms": ms[i], "exact_cache_pct": 100 * sum(ms[:i]) / total,
             "synthesis_ceiling_pct": 100 * ms[i] / total, "must_recompute_pct": 100 * sum(ms[i + 1:]) / total}
            for i, n in enumerate(names) if n in ("Conv2d", "Linear")]
    for r in rows:
        print({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()})
    return {"total_ms_batch128": total, "rows": rows}


def aug_features() -> tuple[torch.Tensor, torch.Tensor]:
    """Digits plus four one-pixel shifts (standard augmentation), through frozen AlexNet convs: 8985 x 2304."""
    def make():
        m = alexnet()
        x, y = images(128)
        shifts = [(0, 0), (0, 16), (0, -16), (16, 0), (-16, 0)]
        X = torch.cat([conv_features(m, x.roll(s, (2, 3)), pool=False) for s in shifts])
        return {"X": X, "y": y.repeat(5)}
    d = cached("aug_features_128", make)
    X = d["X"]
    return (X - X.mean(0)) / (X.std(0) + 1e-3), d["y"]


def gram(reps: int) -> dict:
    X, y = aug_features()
    N, p = X.shape
    Y = F.one_hot(y, 10).float()
    base = torch.arange(N) % (N // 5)          # all shifts of one image share a fold: no leakage
    folds = [(base % 5 == k).nonzero().squeeze(1) for k in range(5)]
    parts = [(X[f], Y[f]) for f in folds]
    rest = [(torch.cat([parts[j][0] for j in range(5) if j != k]), torch.cat([parts[j][1] for j in range(5) if j != k]))
            for k in range(5)]
    lambdas = [10.0 ** e for e in torch.linspace(0, 4, 10).tolist()]
    eye = torch.eye(p)
    solve = lambda G, R, lam: torch.cholesky_solve(R, torch.linalg.cholesky(G + lam * eye))
    acc = lambda W, k: float((parts[k][0] @ W).argmax(1).eq(parts[k][1].argmax(1)).float().mean())

    def no_reuse():
        return [acc(solve(A.T @ A, A.T @ B, lam), k) for k, (A, B) in enumerate(rest) for lam in lambdas]

    def exact_cache():
        o = []
        for k, (A, B) in enumerate(rest):
            G, R = A.T @ A, A.T @ B
            o += [acc(solve(G, R, lam), k) for lam in lambdas]
        return o

    def grams():
        Gs, Rs = [a.T @ a for a, _ in parts], [a.T @ b for a, b in parts]
        return Gs, Rs, torch.stack(Gs).sum(0), torch.stack(Rs).sum(0)

    def synthesis():
        Gs, Rs, G, R = grams()
        return [acc(solve(G - Gs[k], R - Rs[k], lam), k) for k in range(5) for lam in lambdas]

    def expert_manual():
        Gs, Rs, G, R = grams()
        o = []
        for k in range(5):
            w, Q = torch.linalg.eigh(G - Gs[k])
            QR = Q.T @ (R - Rs[k])
            PQ = parts[k][0] @ Q
            truth = parts[k][1].argmax(1)
            o += [float((PQ @ (QR / (w + lam)[:, None])).argmax(1).eq(truth).float().mean()) for lam in lambdas]
        return o

    t = compare({"direct": exact_cache, "synthesis": synthesis, "expert_manual_eigh": expert_manual}, 5, 1)
    t["no_reuse"] = compare({"x": no_reuse}, 2, 0)["x"]
    A = rest[0][0]
    parts_ms = compare({"direct": lambda: A.T @ A, "subtract": grams}, 5, 1)
    accs = {f.__name__: f() for f in (exact_cache, synthesis, expert_manual)}
    r = {"rows": N, "features": p, "timings": t, "speedup_vs_exact_cache": speedups(t),
         "component_timings": {"one_training_gram": parts_ms["direct"], "all_fold_grams": parts_ms["subtract"]},
         "max_accuracy_difference": {k: max(abs(a - b) for a, b in zip(v, accs["exact_cache"], strict=True)) for k, v in accs.items()},
         "best_accuracy": max(accs["exact_cache"])}
    print({k: v for k, v in r.items() if "timings" not in k}, flush=True)

    # Dataset statistics refreshed after each arriving batch.
    batches = X.split(N // 20)
    def recompute():
        for i in range(1, len(batches) + 1):
            Z = X[:sum(len(q) for q in batches[:i])]
            Z.mean(0), Z.T @ Z
    def incremental():
        G, s, n = torch.zeros(p, p), torch.zeros(p), 0
        for q in batches:
            G.addmm_(q.T, q); s += q.sum(0); n += len(q)
            s / n
        return G
    ts = compare({"direct": recompute, "incremental": incremental}, 5, 1)
    ref = X.double().T @ X.double()
    r["dataset_statistics"] = {"refreshes": len(batches), "timings": ts, "speedup_vs_recompute": speedups(ts),
                               "error": {"incremental": rel_error(incremental(), ref), "direct": rel_error(X.T @ X, ref)}}
    print("stats", speedups(ts), flush=True)
    return r


def sgd(reps: int) -> dict:
    """Do ordinary training steps leave low-rank weight changes that reuse could exploit?"""
    X, y = aug_features()
    X, y = X[:, :], y
    rows = []
    for name, make in {"sgd": lambda p: torch.optim.SGD(p, 0.01), "sgd_momentum_wd": lambda p: torch.optim.SGD(p, 0.01, 0.9, weight_decay=1e-4),
                       "adam": lambda p: torch.optim.Adam(p, 1e-3)}.items():
        seed_all()
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 10))
        opt, W0 = make(net.parameters()), net[0].weight.detach().clone()
        C, buf = X @ W0.T, torch.empty(len(X), 1024)
        for step in range(1, 101):
            i = torch.randint(0, len(X), (32,))
            opt.zero_grad()
            F.cross_entropy(net(X[i]), y[i]).backward()
            opt.step()
            if step in (1, 4, 16, 100):
                W = net[0].weight.detach()
                s = torch.linalg.svdvals(W - W0)
                tail = s.flip(0).square().cumsum(0).sqrt().flip(0)
                need = int((tail > 1e-5 * W.norm()).sum())
                def attempt():
                    f = K.find_low_rank(W0.T, W.T, 128)
                    return K.direct(X, W.T, buf) if f is None else K.low_rank(C, X, *f, buf)
                t = compare({"direct": lambda: K.direct(X, W.T, buf), "reuse_attempt": attempt}, reps)
                rows.append({"optimizer": name, "steps": step, "rank_needed_at_1e-5": need, "full_rank": min(W.shape),
                             "timings": t, "speedup_vs_direct": speedups(t)})
                print(name, step, "rank", need, speedups(t), flush=True)
    return {"rows": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sections", nargs="+", default=["layers", "lora", "gram", "sgd"])
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--threads", type=int, default=14, help="take this from the synthetic calibration")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    env = environment()
    for s in a.sections:
        seed_all()
        print("==", s)
        save(f"real_{s}", {"reps": a.reps, **globals()[s](a.reps)}, env)


if __name__ == "__main__":
    main()

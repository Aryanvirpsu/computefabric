"""EXP-02 end-to-end workloads on real pretrained models.

adapters  score many LoRA adapters of a speech transformer on a fixed validation set
strength  sweep the strength of one trained adapter
growing   refit ridge probes on transformer features as new recordings arrive
ridge     the same algebra on EXP-01's AlexNet features, on CPU or CUDA
csepass   does PyTorch's own graph optimiser already remove the redundancy?

Methods: native recomputes everything; exact also keeps every intermediate that is unchanged; hand adds
specialised reuse; auto replaces only the hand-written algebra with ComputeFabric.
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from benchmarks.harness import compare, environment, save, seed_all, speedups
from computefabric import Fabric
from experiments.exp02.micro import OUT
from experiments.exp02.speech import LAYERS, Wav2Vec2, load_audio, word_error_rate

BATCH = 16


def batched(fn, *xs):
    return torch.cat([fn(*b) for b in zip(*(x.split(BATCH) for x in xs), strict=True)])


def rates(t: dict) -> dict:
    m = {k: v["median_ms"] for k, v in t.items()}
    return {"auto_saving_vs_native_pct": 100 * (1 - m["auto"] / m["native"]), "auto_saving_vs_exact_pct": 100 * (1 - m["auto"] / m["exact"]),
            "hand_saving_vs_exact_pct": 100 * (1 - m["hand"] / m["exact"]), "auto_overhead_vs_hand_pct": 100 * (m["auto"] / m["hand"] - 1)}


def show(name, t, r):
    print(name, {k: round(v["median_ms"], 1) for k, v in t.items()}, {k: round(v, 1) for k, v in r.items()}, flush=True)


def peak_mb(fn) -> float:
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20


def train_ffn_adapter(m: Wav2Vec2, ffn_in, texts, rank: int, lr: float, steps: int = 60):
    """Fit a real adapter on the last feed-forward layer with the speech-recognition (CTC) loss."""
    from experiments.exp02.speech import LABELS
    u = torch.zeros(3072, rank, device=ffn_in.device, requires_grad=True)
    v = (torch.randn(768, rank, device=ffn_in.device) * 0.02).requires_grad_()
    opt = torch.optim.Adam([u, v], lr=lr)
    ids = [torch.tensor([LABELS.index(c) for c in t.strip().replace(" ", "|")]) for t in texts]
    name = f"encoder.transformer.layers.{LAYERS - 1}.feed_forward.intermediate_dense"
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(0, len(ids), (16,)).tolist()
            h = m.linear(name, ffn_in[i]) + (ffn_in[i] @ v) @ u.T
            logp = m.head(m.feed_forward(LAYERS - 1, ffn_in[i], h)).log_softmax(-1).transpose(0, 1)
            loss = F.ctc_loss(logp, torch.cat([ids[j] for j in i]), torch.full((16,), logp.shape[0]),
                              torch.tensor([len(ids[j]) for j in i]), zero_infinity=True)
            opt.zero_grad(); loss.backward(); opt.step()
    return u.detach(), v.detach()


class Setup:
    def __init__(self, dev: str):
        self.dev, self.m = dev, Wav2Vec2(dev)
        audio, self.texts = load_audio()
        self.audio = audio.to(dev)
        m = self.m
        self.last_in = batched(lambda b: m.layers(m.embed(b), 0, LAYERS - 1), self.audio)
        self.ffn_in = batched(lambda x: m.attend(LAYERS - 1, x, *m.qkv(LAYERS - 1, x)), self.last_in)
        self.train = slice(0, 110)
        self.held = slice(110, None)

    def score(self, x):
        """Transcribe and grade; part of every method, because a real evaluation needs it."""
        hyp = self.m.decode(self.m.head(x))
        return word_error_rate(hyp[self.held], self.texts[self.held])


def adapters(dev: str, reps: int) -> dict:
    s = Setup(dev)
    m, L = s.m, LAYERS - 1
    pre = f"encoder.transformer.layers.{L}"
    fab = Fabric(budget_bytes=3 << 30)
    costs = fab.calibrate(dev)
    rows = []

    # Case 1: adapter on the last feed-forward layer. Its input is unchanged, so everything before is an exact hit.
    trained = [train_ffn_adapter(m, s.ffn_in[s.train], s.texts[s.train], r, lr) for r, lr in ((4, 3e-3), (8, 3e-3), (16, 1e-3))]
    W, b = m.p[pre + ".feed_forward.intermediate_dense.weight"], m.p[pre + ".feed_forward.intermediate_dense.bias"]
    flat = s.ffn_in.reshape(-1, 768)
    Y0 = flat @ W.T
    X, WT = fab.matrix(flat), fab.matrix(W.T)
    X @ WT

    def finish(y):
        h = (y + b).view(*s.ffn_in.shape[:2], -1)
        return s.score(batched(lambda x, hh: m.feed_forward(L, x, hh), s.ffn_in, h))

    def native(u, v):
        Wn, old = W + u @ v.T, m.p[pre + ".feed_forward.intermediate_dense.weight"]
        m.p[pre + ".feed_forward.intermediate_dense.weight"] = Wn
        try:
            return s.score(batched(lambda a: m.layers(m.embed(a)), s.audio))
        finally:
            m.p[pre + ".feed_forward.intermediate_dense.weight"] = old

    base_wer = finish(Y0)
    for (u, v), (r, lr) in zip(trained, ((4, 3e-3), (8, 3e-3), (16, 1e-3)), strict=True):
        exact = lambda: finish(flat @ (W + u @ v.T).T)
        hand = lambda: finish(torch.addmm(Y0, flat @ v, u.T))
        auto = lambda: finish(X @ (WT + fab.low_rank(v.clone(), u)))  # clone: a new adapter each time, never an exact hit
        t = compare({"exact": exact, "hand": hand, "auto": auto}, reps, 2, torch.cuda.synchronize)
        kind = fab.last_plan.kind
        t["native"] = compare({"x": lambda: native(u, v)}, 3, 1, torch.cuda.synchronize)["x"]
        ref = flat.double()[:4000] @ (W.double() + u.double() @ v.double().T).T
        y = (X @ (WT + fab.low_rank(v.clone(), u)))[:4000]
        row = {"case": "last_ffn", "rank": r, "timings": t, **rates(t), "plan": kind,
               "wer_base": base_wer, "wer": {"native": native(u, v), "exact": exact(), "hand": hand(), "auto": auto()},
               "activation_error": float((y.double() - ref).norm() / ref.norm()), "error_estimate": fab.last_plan.error_estimate,
               "peak_gpu_mb": {"exact": peak_mb(exact), "hand": peak_mb(hand), "auto": peak_mb(auto)},
               "history_mb": Y0.nbytes / 2**20}
        rows.append(row)
        show(f"last_ffn r={r} {kind} WER {base_wer:.3f}->{row['wer']}", t, rates(t))

    # Case 2: q and v projections of the last layer. Attention and the feed-forward block must be redone.
    # Case 3: q and v of every layer, the usual LoRA recipe. Only the first layer's inputs are unchanged.
    # Timing does not depend on adapter values, so these use small random ones.
    fab.clear()
    del Y0, X, WT
    first_in = batched(m.embed, s.audio)
    for case, start, x_in in (("last_layer_qv", L, s.last_in), ("all_layers_qv", 0, first_in)):
        flat2 = x_in.reshape(-1, 768)
        base = {(i, c): m.p[f"encoder.transformer.layers.{i}.attention.{c}_proj.weight"] for i in range(start, LAYERS) for c in "qv"}
        lora = {k: (torch.randn(768, 8, device=dev) * 0.003, torch.randn(768, 8, device=dev)) for k in base}
        X2 = fab.matrix(flat2)
        proj = {c: fab.matrix(base[start, c].T) for c in "qv"}
        hist = {c: X2 @ proj[c] for c in "qv"}
        kproj = m.linear(f"encoder.transformer.layers.{start}.attention.k_proj", x_in)

        def run(first_qv, from_audio=False):
            """first_qv returns the first modified layer's q and v products, or None to compute them in line."""
            for k, (u, v) in lora.items():
                m.p[f"encoder.transformer.layers.{k[0]}.attention.{k[1]}_proj.weight"] = base[k] + u @ v.T
            try:
                if from_audio:
                    return s.score(batched(lambda a: m.layers(m.embed(a)), s.audio))
                n = f"encoder.transformer.layers.{start}.attention"
                q, v = ((y + m.p[f"{n}.{c}_proj.bias"]).view_as(x_in) for c, y in zip("qv", first_qv(), strict=True))
                return s.score(batched(lambda x, q, k, v: m.layers(m.feed_forward(start, m.attend(start, x, q, k, v)), start + 1),
                                       x_in, q, kproj, v))
            finally:
                for k, w in base.items():
                    m.p[f"encoder.transformer.layers.{k[0]}.attention.{k[1]}_proj.weight"] = w

        nm = f"encoder.transformer.layers.{start}.attention"
        methods = {
            "exact": lambda: run(lambda: [flat2 @ m.p[f"{nm}.{c}_proj.weight"].T for c in "qv"]),
            "hand": lambda: run(lambda: [torch.addmm(hist[c], flat2 @ lora[start, c][1], lora[start, c][0].T) for c in "qv"]),
            "auto": lambda: run(lambda: [X2 @ (proj[c] + fab.low_rank(lora[start, c][1].clone(), lora[start, c][0])) for c in "qv"])}
        t = compare(methods, reps if start else 3, 1, torch.cuda.synchronize)
        kind = fab.last_plan.kind
        t["native"] = compare({"x": lambda: run(None, True)}, 3, 1, torch.cuda.synchronize)["x"]
        rows.append({"case": case, "rank": 8, "timings": t, **rates(t), "plan": kind, "wer": {k: f() for k, f in methods.items()}})
        show(f"{case} {kind}", t, rates(t))
        fab.clear()
    return {"clips": len(s.texts), "frames": len(flat), "cost_model": costs, "rows": rows}


def strength(dev: str, reps: int) -> dict:
    """Eleven strengths of one trained adapter. Also the strongest native rival: evaluate them as one planned batch."""
    s = Setup(dev)
    m, L = s.m, LAYERS - 1
    u, v = train_ffn_adapter(m, s.ffn_in[s.train], s.texts[s.train], 8, 3e-3)
    n = f"encoder.transformer.layers.{L}.feed_forward.intermediate_dense"
    W, b, flat = m.p[n + ".weight"], m.p[n + ".bias"], s.ffn_in.reshape(-1, 768)
    alphas = [i / 10 for i in range(11)]
    fab = Fabric(budget_bytes=3 << 30)
    fab.calibrate(dev)

    def finish(y):
        h = (y + b).view(*s.ffn_in.shape[:2], -1)
        return s.score(batched(lambda x, hh: m.feed_forward(L, x, hh), s.ffn_in, h))

    def exact():
        return [finish(flat @ (W + a * (u @ v.T)).T) for a in alphas]

    def hand():
        y0, xv = flat @ W.T, flat @ v
        return [finish(torch.addmm(y0, xv, u.T, alpha=a)) for a in alphas]

    def auto():  # starts empty every time, so building the history is included
        fab.clear()
        X, WT, d = fab.matrix(flat), fab.matrix(W.T), fab.low_rank(v, u)
        return [finish(X @ (WT + a * d if a else WT)) for a in alphas]

    t = compare({"exact": exact, "hand": hand, "auto": auto}, max(3, reps // 3), 1, torch.cuda.synchronize)
    m0 = {k: x["median_ms"] for k, x in t.items()}
    out = {"points": 11, "timings": t, "auto_saving_vs_exact_pct": 100 * (1 - m0["auto"] / m0["exact"]),
           "auto_overhead_vs_hand_pct": 100 * (m0["auto"] / m0["hand"] - 1), "wer": {"exact": exact(), "hand": hand(), "auto": auto()},
           "stats": fab.stats}
    print("strength", {k: round(x, 1) for k, x in m0.items()}, out["wer"], fab.stats, flush=True)
    return out


def ridge_refits(blocks, held, dev: str, reps: int, prepare=None) -> dict:
    """After each arriving block: update X'X and X'Y, solve five penalties, grade on held-out data."""
    hx, hy = held
    p, lambdas = hx.shape[1], [1.0, 10.0, 100.0, 1000.0, 10000.0]
    eye = torch.eye(p, device=dev)
    truth = hy.argmax(1)
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)

    def solve(G, R):
        return [float((hx @ torch.cholesky_solve(R, torch.linalg.cholesky(G + lam * eye))).argmax(1).eq(truth).float().mean()) for lam in lambdas]

    def get(i):
        return prepare(i) if prepare else blocks[i]

    def native():  # exact caching cannot help: every X'X is over data not seen before
        xs, ys, out = [], [], []
        for i in range(len(blocks)):
            x, y = get(i)
            xs.append(x); ys.append(y)
            X, Y = torch.cat(xs), torch.cat(ys)
            out.append(solve(X.T @ X, X.T @ Y))
        return out

    def hand():
        G = R = None
        out = []
        for i in range(len(blocks)):
            x, y = get(i)
            G, R = (x.T @ x, x.T @ y) if G is None else (G.addmm_(x.T, x), R.addmm_(x.T, y))
            out.append(solve(G, R))
        return out

    fab = Fabric()
    costs = fab.calibrate(dev)

    def auto():
        fab.clear()
        X = Y = None
        out = []
        for i in range(len(blocks)):
            x, y = get(i)
            X, Y = (fab.matrix(x), fab.matrix(y)) if X is None else (X.append(x), Y.append(y))
            out.append(solve(X.T @ X, X.T @ Y))
        return out

    t = compare({"native": native, "hand": hand, "auto": auto}, reps, 1, sync)
    m = {k: v["median_ms"] for k, v in t.items()}
    acc = {"native": native(), "hand": hand(), "auto": auto()}
    diff = {k: max(abs(a - b) for r, q in zip(v, acc["native"], strict=True) for a, b in zip(r, q, strict=True)) for k, v in acc.items()}
    out = {"device": dev, "arrivals": len(blocks), "rows": sum(len(b[0]) for b in blocks), "features": p, "timings": t,
           "auto_saving_vs_native_pct": 100 * (1 - m["auto"] / m["native"]), "auto_overhead_vs_hand_pct": 100 * (m["auto"] / m["hand"] - 1),
           "speedup": speedups(t, "native"), "max_accuracy_difference": diff, "best_accuracy": max(map(max, acc["native"])),
           "stats": fab.stats, "cost_model": costs}
    print({k: round(v, 1) for k, v in m.items()}, {k: v for k, v in out.items() if k.startswith(("auto_", "max_", "best", "stats"))}, flush=True)
    return out


def growing(dev: str, reps: int) -> dict:
    s = Setup(dev)
    m = s.m

    def features(audio):
        def f(a):
            outs, x = [], m.embed(a)
            for i in range(LAYERS):
                x = m.layer(i, x)
                if i in (3, 7, 11):
                    outs.append(x)
            return torch.cat([torch.cat(outs, -1), F.one_hot(m.head(x).argmax(-1), 32).float()], -1)
        z = batched(f, audio).flatten(0, 1)
        return z[:, :-32], z[:, -32:]
    # The probe predicts the character the full model hears in each frame, from three layers' activations.
    clips = list(s.audio[s.train].split(11))
    blocks = [features(c) for c in clips]
    held = features(s.audio[s.held])
    print("features already extracted:")
    a = ridge_refits(blocks, held, dev, reps)
    print("including feature extraction for each arrival:")
    b = ridge_refits(blocks, held, dev, max(3, reps // 2), prepare=lambda i: features(clips[i]))
    return {"features_ready": a, "including_extraction": b}


def ridge(dev: str, reps: int) -> dict:
    from experiments.exp01.realistic import aug_features
    x, y = aug_features()
    x, y = x.to(dev), F.one_hot(y, 10).float().to(dev)
    who = torch.arange(len(x)) % (len(x) // 5)  # all shifts of an image stay on one side of the split
    tr, he = (who < 1500).nonzero()[:, 0].to(dev), (who >= 1500).nonzero()[:, 0].to(dev)
    return ridge_refits(list(zip(x[tr].split(750), y[tr].split(750), strict=True)), (x[he], y[he]), dev, reps)


def csepass(dev: str, reps: int) -> dict:
    """Count matrix products before and after PyTorch's common-subexpression pass, for eight adapters in one graph."""
    from torch._functorch.compile_utils import fx_graph_cse
    from torch.fx.experimental.proxy_tensor import make_fx
    x, w = torch.randn(64, 32), torch.randn(32, 48)
    us, vs = [torch.randn(32, 2) for _ in range(8)], [torch.randn(48, 2) for _ in range(8)]
    merged = lambda x, w, us, vs: [x @ (w + u @ v.T) for u, v in zip(us, vs, strict=True)]
    split = lambda x, w, us, vs: [x @ w + (x @ u) @ v.T for u, v in zip(us, vs, strict=True)]
    big = lambda g: sum(n.target is torch.ops.aten.mm.default and n.meta["val"].shape == (64, 48)
                        and n.args[1].meta["val"].shape == (32, 48) for n in g.nodes)
    out = {}
    for name, fn in {"merged": merged, "split": split}.items():
        g = make_fx(fn, tracing_mode="fake")(x, w, us, vs).graph
        out[name] = {"full_products_before": big(g), "full_products_after": big(fx_graph_cse(g))}
    print(out)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sections", nargs="+", default=["adapters", "strength", "growing", "ridge", "csepass"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--reps", type=int, default=9)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("SKIPPED: no CUDA device")
    torch.set_num_threads(a.threads)
    env = environment()
    for s in a.sections:
        seed_all()
        print("==", s, flush=True)
        t = time.perf_counter()
        with torch.no_grad():
            r = globals()[s](a.device, a.reps)
        save(f"{s}_{a.device}", {"reps": a.reps, "section_seconds": time.perf_counter() - t, **r}, env, OUT)


if __name__ == "__main__":
    main()

"""Programs with nothing worth reusing. The only question is what watching them costs."""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

import computefabric as cf
from benchmarks.harness import compare, environment, save, seed_all
from experiments.exp03.observers import OUT


def programs(dev: str) -> dict:
    r = lambda *s: torch.randn(*s, device=dev)
    out = {}
    n = 1024 if dev == "cpu" else 2048

    def fresh_products():
        for _ in range(8):
            r(n, n) @ r(n, n)
    out["fresh products"] = fresh_products

    def fresh_grams():
        for _ in range(8):
            x = r(4 * n, n)
            x = x - x.mean(0)
            x.T @ x
    out["fresh centred Gram matrices"] = fresh_grams

    mlp = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 1024)).to(dev)

    def inference():
        for _ in range(10):
            mlp(r(1024, 1024))
    out["MLP inference"] = inference

    layer = nn.TransformerEncoderLayer(512, 8, 2048, batch_first=True, dropout=0.0, device=dev).eval()
    enc = nn.ModuleList([layer] * 4)

    def transformer():
        for _ in range(3):
            h = r(16, 128, 512)
            for m in enc:
                h = m(h)
    out["transformer inference"] = transformer

    def power_iteration():
        w, v = r(n, n), r(n, 64)
        for _ in range(20):
            v = torch.linalg.qr(w @ v).Q
    out["subspace iteration"] = power_iteration

    train = nn.Sequential(nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 512)).to(dev)
    opt = torch.optim.Adam(train.parameters())

    def training():
        with torch.enable_grad():
            for _ in range(10):
                x = r(512, 512)
                opt.zero_grad()
                (train(x) - x).square().mean().backward()
                opt.step()
    out["training (autograd)"] = training

    def many_small():
        a, b = r(32, 32), r(32, 32)
        for _ in range(1000):
            a = torch.tanh(a @ b)
    out["1000 tiny products"] = many_small
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--reps", type=int, default=9)
    a = p.parse_args()
    torch.set_num_threads(8)
    env, sync, rows = environment(), torch.cuda.synchronize if a.device == "cuda" else lambda: None, {}
    from computefabric.auto import _cost
    _cost(a.device, torch.float32)
    with torch.no_grad():
        for name, f in programs(a.device).items():
            seed_all()
            shared, isolated = cf.auto(), cf.auto(ownership="isolated")

            def under(s):
                def g():
                    with s:
                        f()
                return g
            t = compare({"native": f, "shared": under(shared), "isolated": under(isolated)}, a.reps, 1, sync)
            base = t["native"]["median_ms"]
            rows[name] = {"timings": t, "overhead_pct": {k: 100 * (t[k]["median_ms"] / base - 1) for k in ("shared", "isolated")},
                          "stats": shared.stats}
            print(name, {k: round(v["median_ms"], 2) for k, v in t.items()}, {k: round(v, 1) for k, v in rows[name]["overhead_pct"].items()},
                  {k: v for k, v in shared.stats.items() if k in ("requests", "native", "exact", "rows", "synthesis", "declined")}, flush=True)
    save(f"controls_{a.device}", {"reps": a.reps, "rows": rows}, env, OUT)


if __name__ == "__main__":
    main()

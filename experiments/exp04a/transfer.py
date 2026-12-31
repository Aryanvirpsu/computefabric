"""When is a stored Gram matrix worth moving? Costs of identity, storage and transfer against computing it again.

    python -m experiments.exp04a.transfer

Measured: hashing, writing, reading (cached by the system and not), host-to-GPU copies, products on both devices, and
how far apart the two devices' answers are. Computed, not measured: the network speed at which fetching breaks even.
"""
from __future__ import annotations

import shutil
import time

import torch

from benchmarks.harness import ROOT, environment, save, seed_all
from computefabric import _core
from experiments.exp04a.jobs import WORK, purge


def best(fn, n=5):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]


def main():
    seed_all()
    torch.set_num_threads(8)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    folder = WORK / "transfer"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    out = []
    for n, p in ((20000, 256), (20000, 1024), (20000, 2304), (9000, 4608)):
        x = torch.randn(n, p) * torch.linspace(0.1, 3, p) + 0.5
        g = x.T @ x
        r = {"rows": n, "cols": p, "operand_mb": x.nbytes / 1e6, "result_mb": g.nbytes / 1e6}
        r["hash_operand_s"] = best(lambda: _core.content_id(x))
        f = folder / "g.bin"
        r["write_s"] = best(lambda: f.write_bytes(memoryview(g.numpy())), 3)
        buf = torch.empty_like(g)

        def read():
            with open(f, "rb", buffering=0) as h:
                m = memoryview(buf.numpy()).cast("B")
                at = 0
                while at < len(m):
                    at += h.readinto(m[at:at + (1 << 24)])
        r["read_cached_s"] = best(read)
        cold = []
        for _ in range(3):
            purge(folder)
            t = time.perf_counter(); read(); cold.append(time.perf_counter() - t)
        r["read_cold_s"] = sorted(cold)[1]
        r["hash_result_s"] = best(lambda: _core.content_id(g))
        ref = None
        for d in devices:
            sync = torch.cuda.synchronize if d == "cuda" else lambda: None
            y = x.to(d); sync()

            def product():
                product.out = y.T @ y
                sync()
            product()
            r[f"product_{d}_s"] = best(product)
            if ref is None:
                z = x.double(); ref = z.T @ z; del z
            r[f"error_{d}"] = float((product.out.cpu().double() - ref).norm() / ref.norm())
            if d == "cuda":
                r["cpu_against_cuda"] = float((product.out.cpu().double() - g.double()).norm() / ref.norm())
                r["bitwise_equal"] = bool(torch.equal(product.out.cpu(), g))
                r["upload_result_s"] = best(lambda: (g.to(d), sync()))
                r["download_operand_s"] = best(lambda: y.cpu())
            extra = r.get("upload_result_s", 0) if d == "cuda" else 0
            # identify the operand, check the result, move it; what is left of the product's time is for the network
            left = r[f"product_{d}_s"] - r["hash_operand_s"] - r["hash_result_s"] - extra
            r[f"breakeven_network_gbit_{d}"] = 8 * g.nbytes / left / 1e9 if left > 0 else None
        out.append(r)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        product.out = None
        torch.cuda.empty_cache()
    shutil.rmtree(folder)
    save("transfer", {"sizes": out}, environment(), ROOT / "reports" / "exp04a")


if __name__ == "__main__":
    main()

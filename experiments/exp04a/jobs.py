"""EXP-04A benchmark: chains of separate processes that share nothing but a directory.

    python -m experiments.exp04a.jobs [--device cuda] [--cold] [--reps 3] [--only append,folds]

Each job loads its data from a file, computes, and exits. Every method runs the same jobs in the same order, from its
own empty directory. Reported per job: time from having imported everything to having the answer (load, hash, look up,
read, check, compute, write), and the wall time of the whole process.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "tmp" / "exp04a"
METHODS = ["native", "exact", "chunks", "hand", "auto"]
STEPS = 4
WIDTH = int(os.environ.get("CF_JOBS_WIDTH", 4608))  # features a row, at most 9216. At 9216 a job needs several GB


# ---- persistent products: the baselines -----------------------------------------------------------------------

class Native:
    def __init__(self, folder): pass
    def gram(self, a, b): return a.T @ b
    def mm(self, a, b): return a @ b


class Exact(Native):
    """Memoised by SHA-256 of the operands, results checked on reading: the same hash and care as ComputeFabric."""

    def __init__(self, folder):
        from computefabric import _core
        self.id, self.folder, self.ids = _core.content_id, folder, {}

    def of(self, t):
        k = (t.data_ptr(), t.shape, t.stride())
        if k not in self.ids:
            self.ids[k] = self.id(t).decode()
        return self.ids[k]

    def memo(self, kind, a, b, fn):
        path = self.folder / f"{kind}-{self.of(a)}-{self.of(b)}.npz"
        name = next(self.folder.glob(path.stem + ".*.npy"), None)
        if name is not None:
            out = torch.from_numpy(np.load(name))
            if self.id(out).decode() == name.suffixes[-2][1:]:
                return out.to(a.device)
        out = fn()
        c = out.cpu()
        final = self.folder / f"{path.stem}.{self.id(c).decode()}.npy"
        tmp = final.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.save(f, c.numpy())
        os.replace(tmp, final)
        return out

    def gram(self, a, b): return self.memo("g", a, b, lambda: a.T @ b)
    def mm(self, a, b): return self.memo("m", a, b, lambda: a @ b)


class Chunks(Exact):
    """Subexpression caching: products over rows are sums over blocks of rows, and each block is memoised."""
    SIZE = 1024

    def gram(self, a, b):
        if len(a) * a.shape[1] * b.shape[1] < 1e9:
            return a.T @ b
        out = None
        for x, y in zip(a.split(self.SIZE), b.split(self.SIZE)):
            g = super().gram(x, x if a is b else y)
            out = g.clone() if out is None else out.add_(g)
        return out


def read(name):
    return torch.load(WORK / f"{name}.pt", weights_only=True)


# ---- the jobs, written as ordinary programs -----------------------------------------------------------------------

def solve(g, r, lam=10.0):
    return torch.cholesky_solve(r, torch.linalg.cholesky(g + lam * torch.eye(len(g), dtype=g.dtype, device=g.device)))


def rows_of(name: str, k: int, n: int) -> torch.Tensor:
    """Which rows of the data file job k works on."""
    if name == "append":
        return torch.arange(5000 + 900 * k)
    if name == "window":
        return torch.arange(900 * k, 900 * k + 5000)
    if name == "folds":  # four training sets, each without one fifth; the first job fits everything
        return torch.arange(n) if k == 0 else torch.nonzero(torch.arange(n) % (n // 5) % 5 != k)[:, 0]
    if name == "curate":  # every job drops other suspicious rows
        return torch.arange(n) if k == 0 else torch.nonzero(torch.rand(n, generator=torch.Generator().manual_seed(k)) > 0.03)[:, 0]
    raise KeyError(name)


def ridge(p: Native, x, y):
    return solve(p.gram(x, x), p.gram(x, y))


def job(name, k, method, folder, dev):
    """Returns the answer, and what the answer should be computed from."""
    p = {"native": Native, "auto": Native, "hand": Native, "exact": Exact, "chunks": Chunks}[method](folder)
    if name == "adapters":  # one frozen layer, another low-rank adapter in every job
        x, w = (read(f).to(dev) for f in ("fc6_x", "fc6_w"))
        g = torch.Generator().manual_seed(k)
        u, v = (0.01 * torch.randn(len(w), 8, generator=g)).to(dev), (0.01 * torch.randn(w.shape[1], 8, generator=g)).to(dev)
        if method == "hand":
            f = folder / "base.npy"
            if f.exists():
                base = torch.from_numpy(np.load(f)).to(dev)
            else:
                base = x @ w
                np.save(f, base.cpu().numpy())
            return base + (x @ u) @ v.T, (x, w + u @ v.T, False)
        z = w + u @ v.T
        return p.mm(x, z), (x, z, False)
    if name == "unrelated":  # negative control: nothing recurs
        g = torch.Generator().manual_seed(k)
        x, y = torch.randn(9000, WIDTH, generator=g).to(dev), torch.randn(9000, 10, generator=g).to(dev)
        return ridge(p, x, y), (x, y, True)
    x, y = read(f"wide_{WIDTH}").to(dev), read("digits_y").to(dev)
    i = rows_of(name, k, len(x))
    idx = i.to(dev)
    if method == "hand":
        return hand(name, k, x, y, i, folder), (x[idx], y[idx], True)
    x, y = x[idx], y[idx]
    return ridge(p, x, y), (x, y, True)


def hand(name, k, x, y, i, folder):
    """Knows how the jobs are related, and trusts that the old rows have not changed."""
    f = folder / "sums.npz"
    dev = x.device
    of = lambda s: (x[s].T @ x[s], x[s].T @ y[s])
    if not f.exists():
        g, r = of(i.to(dev))
        np.savez(f, g=g.cpu().numpy(), r=r.cpu().numpy())
        return solve(g, r)
    z = np.load(f)
    g, r = torch.from_numpy(z["g"]).to(dev), torch.from_numpy(z["r"]).to(dev)
    old = rows_of(name, 0 if name in ("folds", "curate") else k - 1, len(x))
    plus, minus = np.setdiff1d(i, old, assume_unique=True), np.setdiff1d(old, i, assume_unique=True)
    for s, sign in ((plus, 1), (minus, -1)):
        if len(s):
            a, b = of(torch.from_numpy(s).to(dev))
            g.add_(a, alpha=sign); r.add_(b, alpha=sign)
    if name in ("append", "window"):
        np.savez(f, g=g.cpu().numpy(), r=r.cpu().numpy())
    return solve(g, r)


# ---- one process -------------------------------------------------------------------------------------------------

def worker(name, k, method, folder, dev, verify):
    import computefabric
    torch.set_num_threads(8)
    sync = torch.cuda.synchronize if dev == "cuda" else lambda: None
    torch.ones(8, 8, device=dev) @ torch.ones(8, 8, device=dev); sync()
    stats = {}
    t = time.perf_counter()
    if method == "auto":
        with computefabric.auto(store=folder) as cf:
            out, (a, b, normal) = job(name, k, method, folder, dev)
            sync()
        seconds = time.perf_counter() - t
        stats = {k: v for k, v in cf.stats.items() if v}
    else:
        out, (a, b, normal) = job(name, k, method, folder, dev)
        sync()
        seconds = time.perf_counter() - t
    peak = psutil.Process().memory_info().peak_wset / 1e6
    error = None
    if verify:
        a, b = a.double(), b.double()
        ref = solve(a.T @ a, a.T @ b) if normal else a @ b
        error = float((out.double() - ref).norm() / ref.norm())
    print(json.dumps({"seconds": seconds, "error": error, "peak_mb": peak, "stats": stats}))


def purge(folder: Path) -> None:
    """Put files out of the Windows page cache: opening a file unbuffered discards its cached pages."""
    import ctypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    for f in folder.iterdir():
        if f.is_file():
            h = k.CreateFileW(str(f), 0x80000000, 7, None, 3, 0x20000000, None)
            if h not in (None, ctypes.c_void_p(-1).value):
                k.CloseHandle(ctypes.c_void_p(h))


@torch.no_grad()
def prepare():
    from experiments.exp01.realistic import alexnet, aug_features, conv_features, images
    WORK.mkdir(parents=True, exist_ok=True)
    if not (WORK / "digits_x.pt").exists():
        x, y = aug_features()
        torch.save(x.contiguous().clone(), WORK / "digits_x.pt")
        torch.save(torch.nn.functional.one_hot(y, 10).float(), WORK / "digits_y.pt")
    if not (WORK / "wide_x.pt").exists():  # the same images and shifts at the resolution the network was trained for
        m = alexnet().to("cuda" if torch.cuda.is_available() else "cpu")
        im, _ = images(224)
        dev = next(m.parameters()).device
        x = torch.cat([conv_features(m, im.roll(s, (2, 3))[i:i + 128].to(dev)).cpu() for s in [(0, 0), (0, 28), (0, -28), (28, 0), (-28, 0)] for i in range(0, len(im), 128)])
        torch.save((x - x.mean(0)) / (x.std(0) + 1e-3), WORK / "wide_x.pt")
    if not (WORK / f"wide_{WIDTH}.pt").exists():  # the first channels
        torch.save(read("wide_x")[:, :WIDTH].contiguous().clone(), WORK / f"wide_{WIDTH}.pt")
    if not (WORK / "fc6_x.pt").exists():
        x = torch.load(ROOT / "tmp" / "fc6_inputs_224.pt", weights_only=True)
        torch.save(x.contiguous().clone(), WORK / "fc6_x.pt")
        torch.save(alexnet().classifier[1].weight.detach().T.contiguous(), WORK / "fc6_w.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--only", default="append,folds,curate,adapters,unrelated")
    ap.add_argument("--worker", nargs=6)
    a = ap.parse_args()
    if a.worker:
        n, k, m, f, d, v = a.worker
        return worker(n, int(k), m, Path(f), d, v == "1")
    from benchmarks.harness import environment, save
    from computefabric.auto import _stored_cost
    torch.set_num_threads(8)
    if (b := psutil.sensors_battery()) and not b.power_plugged:
        raise SystemExit("on battery: timings would be worthless. Plug in the charger")
    prepare()
    costs = WORK / "costs"
    costs.mkdir(exist_ok=True)
    t = time.perf_counter()
    _stored_cost(costs, a.device, torch.float32)
    env = environment() | {"calibration_s": time.perf_counter() - t, "cold": a.cold, "device": a.device}
    data = {}
    for name in a.only.split(","):
        # chunks: only products over rows can be split into blocks
        methods = [m for m in METHODS if m != "chunks" or (name != "adapters" and a.device == "cpu")]
        runs = {m: [] for m in methods}
        for rep in range(a.reps):
            for m in methods if rep % 2 == 0 else methods[::-1]:
                folder = WORK / "store"
                shutil.rmtree(folder, ignore_errors=True)
                shutil.copytree(costs, folder)
                chain = []
                for k in range(STEPS):
                    if a.cold:
                        purge(folder); purge(WORK)
                    t = time.perf_counter()
                    p = subprocess.run([sys.executable, "-m", "experiments.exp04a.jobs", "--worker", name, str(k), m, str(folder), a.device, str(int(rep == 0 and k in (1, STEPS - 1)))],
                                       cwd=ROOT, capture_output=True, text=True)
                    if p.returncode:
                        raise SystemExit(p.stderr[-2000:])
                    r = json.loads(p.stdout.splitlines()[-1])
                    r["wall"] = None if rep == 0 else time.perf_counter() - t  # the first repetition also verifies
                    chain.append(r)
                runs[m].append({"jobs": chain, "disk_bytes": sum(f.stat().st_size for f in folder.iterdir() if f.suffix != ".json")})
        med = lambda m, k: statistics.median(r["jobs"][k]["seconds"] for r in runs[m])
        summary = {m: {"first_s": med(m, 0), "later_s": sum(med(m, k) for k in range(1, STEPS)), "total_s": sum(med(m, k) for k in range(STEPS)),
                       "wall_s": sum(statistics.median([r["jobs"][k]["wall"] for r in runs[m][1:]]) for k in range(STEPS)) if a.reps > 1 else None,
                       "worst_error": max(j["error"] for j in runs[m][0]["jobs"] if j["error"] is not None), "disk_mb": runs[m][0]["disk_bytes"] / 1e6,
                       "peak_mb": max(j["peak_mb"] for r in runs[m] for j in r["jobs"]),
                       "spread": max(max(r["jobs"][k]["seconds"] for r in runs[m]) / min(r["jobs"][k]["seconds"] for r in runs[m]) for k in range(STEPS))}
                   for m in methods}
        data[name] = {"summary": summary, "runs": runs}
        best = min(summary[m]["total_s"] for m in ("native", "exact", "chunks") if m in methods)
        print(f"\n{name}: auto saves {100 * (1 - summary['auto']['total_s'] / best):.0f}% of the best conventional method over the whole chain")
        for m in methods:
            s = summary[m]
            print(f"  {m:7} first {s['first_s']:.3f}  later {s['later_s']:.3f}  total {s['total_s']:.3f} s  wall {s['wall_s'] or 0:.1f}  err {s['worst_error']:.1e}  disk {s['disk_mb']:.0f} MB  peak {s['peak_mb']:.0f} MB  spread {s['spread']:.2f}", flush=True)
        save(f"jobs_{a.device}{'_cold' if a.cold else ''}_{WIDTH}", data, env, ROOT / "reports" / "exp04a")
    shutil.rmtree(WORK / "store", ignore_errors=True)


if __name__ == "__main__":
    main()

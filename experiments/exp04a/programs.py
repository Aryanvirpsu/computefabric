"""Three separately written programs that share only a directory. None of them mentions the others or a formula.

    python -m experiments.exp04a.programs

A explains variance (covariance of images 0-5999), B fits a classifier (images 4000-8984), both exit. C then fits a
classifier on everything, which nobody has computed. Prints what C did and compares its answer with float64.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time

import torch

from experiments.exp04a.jobs import ROOT, WIDTH, WORK, prepare, read, solve


def pca(x):
    x = x[:6000]
    return torch.linalg.eigvalsh(x.T @ x / len(x))


def classifier(x, y):
    x, y = x[4000:], y[4000:]
    return solve(x.T @ x, x.T @ y)


def everything(x, y):
    return solve(x.T @ x, x.T @ y)


def main():
    if len(sys.argv) > 1:
        import computefabric
        which, folder = sys.argv[1:]
        torch.set_num_threads(8)
        x, y = read(f"wide_{WIDTH}"), read("digits_y")
        fn = {"A": lambda: pca(x), "B": lambda: classifier(x, y), "C": lambda: everything(x, y)}[which]
        t = time.perf_counter()
        with computefabric.auto(store=folder) as cf:
            out = fn()
        t = time.perf_counter() - t
        s = cf.stats
        r = {"program": which, "seconds": t, "work_avoided": 1 - s["flops_done"] / s["flops_native"], "plans": {k: s[k] for k in ("native", "exact", "rows", "synthesis")},
             "results_read": s["fetched"], "results_written": s["remembered"], "disk_mb": s["disk_bytes"] / 1e6, "damaged": s["damaged"]}
        if which == "C":
            t = time.perf_counter()
            plain = fn()
            r["seconds_without"] = time.perf_counter() - t
            d = x.double()
            ref = everything(d, y.double())
            r["error"], r["error_without"] = (float((o.double() - ref).norm() / ref.norm()) for o in (out, plain))
        return print(json.dumps(r))
    from benchmarks.harness import environment, save
    prepare()
    folder = WORK / "programs"
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(WORK / "costs", folder)
    out = []
    for w in "ABC":
        p = subprocess.run([sys.executable, "-m", "experiments.exp04a.programs", w, str(folder)], cwd=ROOT, capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(p.stderr[-2000:])
        out.append(json.loads(p.stdout.splitlines()[-1]))
        print(out[-1])
    save("programs", {"programs": out}, environment(), ROOT / "reports" / "exp04a")
    shutil.rmtree(folder)


if __name__ == "__main__":
    main()

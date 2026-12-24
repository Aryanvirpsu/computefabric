"""Timing, environment capture and result recording shared by every experiment."""
from __future__ import annotations

import json
import platform
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "exp01"
SEED = 20261223


def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _cmd(args: list[str]) -> str | None:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20, cwd=ROOT).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def environment() -> dict:
    bat = psutil.sensors_battery()
    vm = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "cpu": _cmd(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]),
        "logical_cpus": psutil.cpu_count(),
        "ram_total_gb": round(vm.total / 2**30, 1),
        "ram_available_gb": round(vm.available / 2**30, 1),
        "on_ac_power": None if bat is None else bat.power_plugged,
        "battery_percent": None if bat is None else bat.percent,
        "background_cpu_percent": psutil.cpu_percent(interval=1.0),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu": _cmd(["nvidia-smi", "--query-gpu=name,driver_version,pstate,clocks.sm,power.draw,temperature.gpu",
                     "--format=csv,noheader"]),
        "git_commit": _cmd(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(_cmd(["git", "status", "--porcelain"])),
        "seed": SEED,
    }


def summarize(samples: list[float]) -> dict:
    s = sorted(samples)
    return {
        "median_ms": statistics.median(s) * 1e3,
        "p95_ms": float(np.percentile(s, 95)) * 1e3,
        "min_ms": s[0] * 1e3,
        "max_ms": s[-1] * 1e3,
        "n": len(s),
    }


def compare(strategies: dict[str, Callable[[], object]], reps: int = 15, warmup: int = 2,
            sync: Callable[[], object] = lambda: None) -> dict[str, dict]:
    """Time strategies in a freshly shuffled order each round.

    Interleaving means thermal and background drift hits every strategy equally,
    instead of favouring whichever was measured first. Pass torch.cuda.synchronize as sync for GPU work.
    """
    for _ in range(warmup):
        for fn in strategies.values():
            fn()
    times: dict[str, list[float]] = {k: [] for k in strategies}
    order = list(strategies)
    rng = random.Random(SEED)
    for _ in range(reps):
        rng.shuffle(order)
        for name in order:
            sync()
            t = time.perf_counter()
            result = strategies[name]()
            sync()
            times[name].append(time.perf_counter() - t)
            del result  # freeing it must not be charged to the next strategy
    return {k: summarize(v) for k, v in times.items()}


def speedups(timings: dict[str, dict], base: str = "direct") -> dict[str, float]:
    b = timings[base]["median_ms"]
    return {k: b / v["median_ms"] for k, v in timings.items() if k != base}


def rel_error(x: torch.Tensor, ref64: torch.Tensor) -> dict:
    d = x.double() - ref64
    return {
        "rel_fro": float(d.norm() / ref64.norm()),
        "max_abs": float(d.abs().max()),
    }


def tensor_mb(*ts: torch.Tensor) -> float:
    return sum(t.numel() * t.element_size() for t in ts) / 2**20


def peak_rss_mb() -> float:
    """Process-lifetime peak resident memory."""
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20


def save(name: str, payload: dict, env: dict, folder: Path = RESULTS) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    env = {**env, "battery_percent_end": getattr(psutil.sensors_battery(), "percent", None),
           "process_peak_rss_mb": peak_rss_mb()}
    path.write_text(json.dumps({"experiment": name, "environment": env, **payload}, indent=1), encoding="utf-8")
    print(f"wrote {path}")
    return path

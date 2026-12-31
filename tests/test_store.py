"""Persistent history: results that outlive the process. A fresh session with fresh tensors stands in for a new process;
test_three_programs uses real ones."""
import hashlib
import os
import random
import struct
import subprocess
import sys
import textwrap
import threading

import pytest
import torch

import computefabric as cf
from computefabric import _core
from tests.test_auto import check, ints, session

FREE = {"hash": 0.0, "read": 0.0, "write": 0.0, "transfer": 0.0, "open": 0.0}


def stored(path, **kw):
    return session(**{"store": path, "io": FREE, **kw})


def fresh(*ts):
    """The same contents at other addresses, as a new process would load them."""
    return [torch.tensor(t.tolist(), dtype=t.dtype, device=t.device) for t in ts]


def files(path, kind=""):
    return sorted(p for p in path.iterdir() if p.suffix == ".cf" and p.name.startswith(kind))


def test_sha256_matches_hashlib():
    for n in [*range(0, 200), 1000, 4096, 100_003]:
        d = random.Random(n).randbytes(n)
        assert _core.sha256(d) == _core.sha256(d, allow_fast=False) == hashlib.sha256(d).digest(), n


# ---- reuse across sessions ----------------------------------------------------------------------------

def test_exact(tmp_path, device):
    x, w = ints(80, 60, device), ints(60, 70, device)
    check(stored(tmp_path), "native", lambda: x @ w)
    x, w = fresh(x, w)
    check(stored(tmp_path), "exact", lambda: x @ w)


def test_gram_from_two_earlier_programs(tmp_path, device):
    x = ints(300, 40, device)
    a, b = fresh(x[:180], x[120:])
    check(stored(tmp_path), "native", lambda: a.T @ a)
    check(stored(tmp_path), None, lambda: b.T @ b)
    y, = fresh(x)
    s = stored(tmp_path)
    check(s, "blocks", lambda: y.T @ y)
    assert s.stats["fetched"] >= 1 and s.stats["flops_done"] < 0.5 * s.stats["flops_native"]


def test_removed_rows_come_from_the_store(tmp_path, device):
    x = ints(300, 40, device)
    check(stored(tmp_path), "native", lambda: x.T @ x)
    y, = fresh(x[20:])
    check(stored(tmp_path), "blocks", lambda: y.T @ y)
    for p in files(tmp_path, "b-"):
        p.unlink()
    y, = fresh(x[10:])
    check(stored(tmp_path), None, lambda: y.T @ y)


def test_without_rows_only_additions(tmp_path):
    x = ints(300, 40)
    check(stored(tmp_path, store_rows=False), "native", lambda: x.T @ x)
    assert not files(tmp_path, "b-")
    y, = fresh(x[20:])
    check(stored(tmp_path, store_rows=False), "native", lambda: y.T @ y)
    z, = fresh(torch.cat([x, ints(20, 40)]))
    check(stored(tmp_path, store_rows=False), "blocks", lambda: z.T @ z)


def test_rows_in_another_order_and_repeated(tmp_path, device):
    x = ints(300, 40, device)
    x[7] = x[3]
    check(stored(tmp_path), "native", lambda: x.T @ x)
    y, = fresh(torch.cat([x[torch.randperm(300, device=device)], x[:9]]))
    check(stored(tmp_path), "blocks", lambda: y.T @ y)


def test_cross_products_and_centred_data(tmp_path, device):
    x, t = ints(300, 40, device), ints(300, 50, device)
    check(stored(tmp_path), "native", lambda: x.T @ t)
    a, b = fresh(x[30:], t[30:])
    check(stored(tmp_path), "blocks", lambda: a.T @ b)
    x, = fresh(x)
    f = lambda z: (z - z.mean(0)).T @ (z - z.mean(0))
    check(stored(tmp_path), None, lambda: f(x))
    y, = fresh(x[25:])
    check(stored(tmp_path), "blocks", lambda: f(y))


def test_gram_from_a_cross_product_that_differs_in_one_row(tmp_path, device):
    x = ints(300, 40, device)
    y = x.clone()
    y[5] += 1
    check(stored(tmp_path), "native", lambda: x.T @ y)
    x, = fresh(x)
    check(stored(tmp_path), "blocks", lambda: x.T @ x)


def test_rows_of_a_product(tmp_path, device):
    x, w = ints(200, 60, device), ints(60, 70, device)
    check(stored(tmp_path), "native", lambda: x @ w)
    y, v = fresh(torch.cat([x[50:], ints(10, 60, device)]), w)
    check(stored(tmp_path), "rows", lambda: y @ v)


def test_low_rank_variant_of_a_variant(tmp_path, device):
    x, w, u, v = ints(80, 60, device), ints(60, 70, device), ints(60, 2, device), ints(70, 2, device)
    check(stored(tmp_path, max_slowdown=0.0), None, lambda: x @ (w + u @ v.T))
    x, w = fresh(x, w)
    u2, v2 = ints(60, 2, device), ints(70, 2, device)
    s = stored(tmp_path)
    check(s, "synthesis", lambda: x @ (w + u2 @ v2.T))  # takes the old factors out and puts the new ones in
    assert s.stats["fetched"] == 1


def test_weighted_combination(tmp_path):
    x, w1, w2 = ints(80, 60), ints(60, 70), ints(60, 70)
    check(stored(tmp_path, max_slowdown=0.0), None, lambda: x @ (w1 + w2))
    x, w2 = fresh(x, w2)
    check(stored(tmp_path, max_slowdown=0.0), None, lambda: x @ w2)
    x, w1, w2 = fresh(x, w1, w2)
    s = stored(tmp_path)
    check(s, "synthesis", lambda: x @ (2 * w1))
    assert s.stats["fetched"] == 2


def test_transposed_operand_is_not_confused_with_its_twin(tmp_path):
    w, x = ints(60, 60), ints(80, 60)
    check(stored(tmp_path), None, lambda: x @ w)
    w, x = fresh(w, x)
    s = stored(tmp_path)
    check(s, None, lambda: x @ w.T)
    check(s, "exact", lambda: x @ w)


def test_moved_between_devices(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    x = ints(300, 40)
    check(stored(tmp_path), "native", lambda: x.T @ x)
    y, = fresh(x[10:])
    s = stored(tmp_path)
    check(s, "blocks", lambda: (lambda g: g.T @ g)(y.cuda()))
    z, = fresh(x[5:])
    check(stored(tmp_path), "blocks", lambda: z.T @ z)


def test_dtypes_do_not_mix(tmp_path):
    x = ints(300, 40)
    check(stored(tmp_path), "native", lambda: x.T @ x)
    y = x.float()
    s = stored(tmp_path)
    check(s, "native", lambda: y.T @ y)
    assert not s.stats["recalled"]


def test_mutation_changes_identity(tmp_path):
    x = ints(300, 40)
    s = stored(tmp_path)
    check(s, "native", lambda: x.T @ x)
    x[3] += 1
    check(s, None, lambda: x.T @ x)
    y, = fresh(x)
    check(stored(tmp_path), "exact", lambda: y.T @ y)


def test_looser_results_are_refused(tmp_path):
    torch.manual_seed(1)
    x = torch.randn(4000, 40)
    s = stored(tmp_path, tolerance=1e-2)
    with s:
        x[:3000].T @ x[:3000]
        x.T @ x
    assert s.last_plan.kind == "blocks"
    y, = fresh(x)
    s = stored(tmp_path, tolerance=1e-9)
    with s:
        y.T @ y
    assert s.last_plan.kind == "native"


# ---- damage, hostile files, limits ------------------------------------------------------------------------

def seeded(path):
    x = ints(300, 40)
    check(stored(path), "native", lambda: x.T @ x)
    return x


def test_every_damaged_byte_is_noticed(tmp_path):
    x = seeded(tmp_path)
    originals = {p: p.read_bytes() for p in files(tmp_path)}
    rng = random.Random(0)
    for p, data in originals.items():
        n = struct.unpack("<Q", data[8:16])[0]
        padding = range(32 + n, (32 + n + 63) // 64 * 64)
        spots = [*range(0, 32), *(rng.randrange(len(data)) for _ in range(120))]
        for i in spots:
            p.write_bytes(data[:i] + bytes([data[i] ^ (1 << rng.randrange(8))]) + data[i + 1:])
            y, = fresh(x[10:])
            s = stored(tmp_path)
            check(s, None, lambda: y.T @ y)
            unread = p.name[0] == "b" and i >= padding.stop + 10 * 40 * 8  # only the ten removed rows are read
            assert s.stats["damaged"] or i in padding or unread, i
            for q, d in originals.items():
                q.write_bytes(d)
            for q in files(tmp_path):
                if q not in originals:
                    q.unlink()


def test_truncated_and_foreign_files(tmp_path):
    x = seeded(tmp_path)
    for p in files(tmp_path):
        data = p.read_bytes()
        for n in (0, 7, 31, 40, len(data) // 2, len(data) - 1):
            p.write_bytes(data[:n])
            stored(tmp_path)
        p.write_bytes(data + b"x")
    (tmp_path / "r-junk.cf").write_bytes(os.urandom(5000))
    (tmp_path / "folder.cf").mkdir()
    y, = fresh(x)
    s = stored(tmp_path)
    check(s, "native", lambda: y.T @ y)
    assert s.stats["damaged"] >= 4


def test_wellformed_header_with_hostile_contents(tmp_path):
    """Whoever can write files can also write matching digests, so the parser itself must hold."""
    seeded(tmp_path)
    rng = random.Random(1)
    good = [p.read_bytes() for p in files(tmp_path)]
    for p in files(tmp_path):
        p.unlink()
    for k in range(600):
        data = rng.choice(good)
        n = struct.unpack("<Q", data[8:16])[0]
        meta = bytearray(data[32:32 + n])
        for _ in range(rng.randrange(1, 4)):
            at = rng.randrange(min(n, 80)) if rng.random() < 0.7 else rng.randrange(n)
            meta[at:at + 8] = rng.choice([b"\xff" * 8, b"\0" * 8, rng.randbytes(8), struct.pack("<Q", 1 << rng.randrange(64)), struct.pack("<d", float("nan"))])
        meta = bytes(meta[:n]) if rng.random() < 0.8 else bytes(meta[:rng.randrange(n)])
        head = data[:8] + struct.pack("<Q", len(meta)) + hashlib.sha256(meta).digest()[:16] + meta
        head += b"\0" * (-len(head) % 64)
        (tmp_path / f"r-{k}.cf").write_bytes(head + data[(32 + n + 63) // 64 * 64:])
    s = stored(tmp_path)
    x = ints(200, 40)
    with s:
        x.T @ x  # must not crash
    assert s.stats["damaged"] > 100


def test_budget_and_eviction(tmp_path):
    s = stored(tmp_path, store_bytes=300_000)
    for _ in range(12):
        x = ints(100, 60)
        check(s, None, lambda: x.T @ x)
    assert s.stats["disk_bytes"] <= 300_000 and s.stats["store_evicted"] > 0
    y, = fresh(x)
    check(stored(tmp_path), "exact", lambda: y.T @ y)  # the newest survived
    huge = stored(tmp_path / "tiny", store_bytes=100)
    check(huge, None, lambda: x.T @ x)
    assert not files(tmp_path / "tiny")


def test_forget_and_clear(tmp_path):
    x, other = ints(300, 40), ints(300, 40)
    s = stored(tmp_path)
    check(s, None, lambda: x.T @ x)
    check(s, None, lambda: other.T @ other)
    assert s.forget(x[17:18]) >= 2
    y, o = fresh(x, other)
    t = stored(tmp_path)
    check(t, "native", lambda: y.T @ y)
    check(t, "exact", lambda: o.T @ o)
    t.clear_store()
    assert not files(tmp_path)


def test_files_deleted_under_a_running_session(tmp_path):
    x = seeded(tmp_path)
    s = stored(tmp_path)
    y, = fresh(x[10:])
    check(s, "blocks", lambda: y.T @ y)
    for p in files(tmp_path):
        p.unlink()
    z, = fresh(x[5:])
    check(s, None, lambda: z.T @ z)


def test_broken_calibration_is_ignored(tmp_path, monkeypatch):
    auto = sys.modules["computefabric.auto"]
    monkeypatch.setattr(auto, "_COSTS", {})
    monkeypatch.setattr(auto, "_cost", lambda d, t: auto._COSTS.setdefault("cpu:float64", {"mm_per_flop": 1.0}))
    assert auto._stored_cost(tmp_path, "cpu", torch.float64) == {"mm_per_flop": 1.0}
    f, = tmp_path.glob("costs-*.json")
    f.write_text('{"mm_per_flop": 2.0}')
    auto._COSTS.clear()
    assert auto._stored_cost(tmp_path, "cpu", torch.float64) == {"mm_per_flop": 2.0}
    for bad in ("", "[]", '{"mm_per_flop": NaN}', '{"mm_per_flop": "x"}', '{"mm_per_flop": -1}', "\x00"):
        f.write_text(bad)
        auto._COSTS.clear()
        assert auto._stored_cost(tmp_path, "cpu", torch.float64) == {"mm_per_flop": 1.0}


# ---- real processes ------------------------------------------------------------------------------------------

PRELUDE = textwrap.dedent("""
    import sys, torch, computefabric as cf
    from tests.test_store import stored
    from pathlib import Path
    where = Path(sys.argv[1])
    torch.manual_seed(5)
    x = torch.randint(-9, 10, (400, 40), dtype=torch.float64)
    def gram(z):
        s = stored(where)
        with s:
            g = z.T @ z
        assert torch.equal(g, z.T @ z)
        return s
""")


def spawn(code, *args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}  # the package may not be installed, as in CI
    return subprocess.Popen([sys.executable, "-c", PRELUDE + textwrap.dedent(code), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def finish(p):
    out, err = p.communicate(timeout=120)
    assert p.returncode == 0, err
    return out


def test_three_programs(tmp_path):
    finish(spawn("gram(x[:250].clone())", tmp_path))
    finish(spawn("gram(x[200:].clone())", tmp_path))
    out = finish(spawn("s = gram(x.clone()); print(s.last_plan.kind, s.stats['fetched'], s.stats['flops_done'] / s.stats['flops_native'])", tmp_path))
    kind, fetched, work = out.split()
    assert kind == "blocks" and int(fetched) >= 1 and float(work) < 0.5


def test_concurrent_programs(tmp_path):
    loop = """
        import random
        rng = random.Random(int(sys.argv[2]))
        for _ in range(25):
            a = rng.randrange(0, 150); b = rng.randrange(250, 400)
            gram(x[a:b].clone())
    """
    for p in [spawn(loop, tmp_path, i) for i in range(3)]:
        finish(p)
    s = stored(tmp_path)
    assert s.stats["damaged"] == 0 and not list(tmp_path.glob("*.tmp"))


def test_killed_while_writing(tmp_path):
    p = spawn("""
        print("go", flush=True)
        while True:
            torch.manual_seed(torch.seed())
            gram(torch.randint(-9, 10, (3000, 300), dtype=torch.float64))
    """, tmp_path)
    assert p.stdout.readline().strip() == "go"  # otherwise it died early and this would test nothing
    t = threading.Timer(2.0, p.kill)
    t.start()
    p.communicate(timeout=60)
    s = stored(tmp_path)
    x = seeded(tmp_path)
    y, = fresh(x)
    check(s, "exact", lambda: y.T @ y)
    assert s.stats["damaged"] == 0


# ---- random programs ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(int(os.environ.get("CF_FUZZ_FROM", 0)), int(os.environ.get("CF_FUZZ_TO", 16))))
def test_random_programs_across_restarts(tmp_path, device, seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    data, weights, factors = [ints(200, 32, device)], [ints(32, 40, device) for _ in range(2)], [(ints(32, 2, device), ints(40, 2, device)) for _ in range(2)]
    kinds, fetched = set(), 0
    for _ in range(8):
        data, weights = fresh(*data), fresh(*weights)
        s = stored(tmp_path, max_slowdown=rng.choice([0.0, 0.5]), store_bytes=rng.choice([400_000, 1 << 30]), store_rows=rng.random() < 0.8,
                   ownership=rng.choice(["shared", "isolated"]))
        with s:
            local = list(data)
            for _ in range(6):
                t = rng.choice(local)
                n = len(t)
                z = rng.choice([lambda: t[rng.randrange(0, n // 4):n - rng.randrange(0, n // 4)], lambda: t[torch.randperm(n, device=device)[:n * 3 // 4]],
                                lambda: torch.cat([t, ints(rng.randrange(1, 40), 32, device)]), lambda: torch.cat([t, t[:7]]), lambda: t - t.mean(0),
                                lambda: (t - t.mean(0)) / (t.std(0) + 1), lambda: t.clone()])()
                if 60 < len(z) < 500 and z.abs().max() < 1e4:
                    local.append(z)
                if rng.random() < 0.2:
                    local[-1][rng.randrange(60)] += 1
                a, w, (u, v) = rng.choice(local[-3:]), rng.choice(weights), rng.choice(factors)
                other = next((d for d in reversed(local) if len(d) == len(a) and rng.random() < 0.5), a)
                for f in (lambda: a.T @ a, lambda: a.T @ other, lambda: a @ w, lambda: a @ (w + u @ v.T), lambda: a @ (weights[0] - 2 * weights[1]),
                          lambda: F_linear(a, w)):
                    got = f()
                    kinds.add(s.last_plan.kind)
                    with torch._C.DisableTorchFunction():
                        want = f()
                    assert torch.allclose(got, want, rtol=1e-9, atol=1e-5), s.last_plan.kind
            data = [d.clone() for d in rng.sample(local, min(3, len(local)))]
        fetched += s.stats["fetched"]
        assert s.stats["damaged"] == 0
    assert fetched and len(kinds) > 2


def F_linear(a, w):
    return torch.nn.functional.linear(a, w.T)


# ---- another machine -------------------------------------------------------------------------------------------

def golden():
    i = torch.arange(300 * 40, dtype=torch.float64).view(300, 40)
    return (i * 7919 % 19 - 9) + (i % 40 == i // 300)


def test_store_written_on_another_machine(tmp_path):
    """tests/data/store was written on Windows with an x86 CPU; CI reads it on Linux. Regenerate: python -m tests.test_store"""
    folder = os.path.join(os.path.dirname(__file__), "data", "store")
    for name in os.listdir(folder):
        (tmp_path / name).write_bytes(open(os.path.join(folder, name), "rb").read())
    x = golden()
    s = stored(tmp_path)
    check(s, "exact", lambda: x.T @ x)
    y, = fresh(x[20:])
    s = stored(tmp_path)
    check(s, "blocks", lambda: y.T @ y)
    assert s.stats["fetched"] == 1 and s.stats["damaged"] == 0


if __name__ == "__main__":
    x = golden()
    s = stored(os.path.join(os.path.dirname(__file__), "data", "store"))
    with s:
        x.T @ x

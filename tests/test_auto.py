"""Automatic discovery on ordinary PyTorch code. Integers in float64 leave wrong algebra nowhere to hide."""
import os
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import computefabric as cf

CHEAP = {"mm_fixed": 1e-6, "mm_per_flop": 1e-9, "mm_per_byte": 1e-12, "axpy_fixed": 1e-7, "axpy_per_byte": 1e-12, "check": 0.0}


def session(**kw):
    return cf.auto(**{"costs": {f"{d}:{t}": CHEAP for d in ("cpu", "cuda") for t in ("float32", "float64")}, "min_work": 0.0, **kw})


def ints(m, n, device="cpu"):
    return torch.randint(-9, 10, (m, n), dtype=torch.float64, device=device)


def check(s, kind, fn):
    """fn under the session must match fn outside it, and end with the expected kind of plan."""
    with s:
        got = fn()
    plan = s.last_plan
    want = fn()
    assert torch.allclose(got, want, rtol=1e-11, atol=1e-7), plan.kind
    if kind:
        assert plan.kind in ([kind] if isinstance(kind, str) else kind), (plan.kind, plan.rejected)
    return got


@pytest.fixture(params=["shared", "isolated"])
def own(request):
    return request.param


# ---- what is discovered ---------------------------------------------------------------------------

def test_exact(device, own):
    s, x, w = session(ownership=own), ints(80, 60, device), ints(60, 70, device)
    check(s, "native", lambda: x @ w)
    check(s, "exact", lambda: torch.matmul(x, w))
    check(s, "exact", lambda: F.linear(x, w.T))
    check(s, "exact", lambda: x.clone().mm(w.contiguous()))


@pytest.mark.parametrize("form", [
    lambda x, w, u, v: x @ (w + u @ v.T),
    lambda x, w, u, v: x @ (w - 3 * (u @ v.T)),
    lambda x, w, u, v: x @ torch.add(w, u @ v.T, alpha=2),
    lambda x, w, u, v: F.linear(x, (w + u @ v.T).T),
    lambda x, w, u, v: F.linear(x, w.T + v @ u.T),
    lambda x, w, u, v: x @ w.clone().add_(torch.mm(u, v.t())),
    lambda x, w, u, v: ((w + u @ v.T).T @ x.T).T,
])
def test_low_rank_written_many_ways(device, own, form):
    s, x, w, u, v = session(ownership=own), ints(80, 60, device), ints(60, 70, device), ints(60, 2, device), ints(70, 2, device)
    check(s, None, lambda: x @ w)
    check(s, "synthesis", lambda: form(x, w, u, v))


def test_variant_from_variant_and_weighted_sum(device):
    s = session(max_slowdown=0.0)
    x, w1, w2 = ints(80, 60, device), ints(60, 70, device), ints(60, 70, device)
    check(s, "native", lambda: x @ (w1 + w2))
    check(s, "native", lambda: x @ w2)
    check(s, "synthesis", lambda: x @ w1)  # never computed, nor any piece of it
    check(s, "synthesis", lambda: x @ (0.5 * w1 - 4 * w2))


def test_left_operand_can_be_the_one_that_changed(device):
    s, x, w, u, v = session(), ints(90, 80, device), ints(80, 70, device), ints(90, 2, device), ints(80, 2, device)
    check(s, None, lambda: x @ w)
    check(s, None, lambda: (w.T @ x.T).T)
    check(s, "synthesis", lambda: (x + u @ v.T) @ w)


def test_three_dimensional_input(device):
    s, x, w, b = session(), ints(80, 60, device).view(4, 20, 60), ints(70, 60, device), ints(70, 1, device)[:, 0]
    check(s, "native", lambda: F.linear(x, w, b))
    check(s, "exact", lambda: F.linear(x, w, b))
    check(s, "exact", lambda: x @ w.T)


SELECTIONS = {
    "slice": lambda x, i: x[int(i.min()):int(i.min()) + len(i)],
    "index": lambda x, i: x[i],
    "index_select": lambda x, i: x.index_select(0, i),
    "numpy": lambda x, i: x[i.cpu().numpy()],
    "mask": lambda x, i: x[torch.zeros(len(x), dtype=torch.bool, device=x.device).index_fill_(0, i, True)],
}


@pytest.mark.parametrize("how", SELECTIONS)
def test_folds(device, own, how):
    x, y = ints(400, 30, device), ints(400, 35, device)
    s, kinds, sel = session(ownership=own), [], SELECTIONS[how]
    perm = torch.arange(400, device=device) if how == "slice" else torch.randperm(400, device=device)
    for k in range(5):
        train = perm[torch.arange(400, device=device) // 80 != k] if how != "slice" else torch.arange(20 * k, 20 * k + 300, device=device)
        check(s, None, lambda: sel(x, train).T @ sel(x, train))
        kinds.append(s.last_plan.kind)
        check(s, None, lambda: sel(x, train).T @ sel(y, train))
        kinds.append(s.last_plan.kind)
    assert kinds[:2] == ["native"] * 2 and set(kinds[2:]) == {"blocks"}
    assert s.stats["flops_done"] < 0.6 * s.stats["flops_native"]


def test_append_remove_and_window(device, own):
    s, x = session(ownership=own), ints(500, 40, device)
    check(s, "native", lambda: x[:400].T @ x[:400])
    check(s, "blocks", lambda: x[20:430].T @ x[20:430])
    with s:
        z = torch.cat([x[20:430], ints(10, 40, device)])
    check(s, "blocks", lambda: z.T @ z)


def test_arriving_blocks_after_the_old_tensor_is_gone(device):
    s, x = session(), ints(300, 40, device)
    with s:
        x.T @ x
        for _ in range(4):
            x = torch.cat([x, ints(15, 40, device)])
            g = x.T @ x
            assert s.last_plan.kind == "blocks" and torch.equal(g, (x.cpu().T @ x.cpu()).to(device))


@pytest.mark.parametrize("prep", [
    lambda x: x - x.mean(0),
    lambda x: (x - x.mean(0)) / x.std(0),
    lambda x: x.clone().sub_(x.mean(0, keepdim=True)).div_(x.std(0) + 1),
    lambda x: 2 * (x * x.std(0) + 1.5 * x.mean(0)),
])
def test_centred_and_scaled_folds(device, own, prep):
    s, x, y = session(ownership=own), ints(400, 30, device), ints(400, 35, device)
    perm, kinds = torch.randperm(400, device=device), []
    for k in range(4):
        tr = perm[torch.arange(400, device=device) // 100 != k]
        check(s, None, lambda: prep(x[tr]).T @ prep(x[tr]))
        kinds.append(s.last_plan.kind)
        check(s, None, lambda: prep(x[tr]).T @ (y[tr] - y[tr].mean(0)))
        kinds.append(s.last_plan.kind)
    if prep(x[:2]).isfinite().all():
        assert "blocks" in kinds


def test_one_sided_centring_is_not_confused_with_two_sided(device):
    s, x = session(), ints(300, 40, device) + 3
    c = lambda: x - x.mean(0)
    check(s, None, lambda: c().T @ x)
    check(s, None, lambda: c().T @ c())
    check(s, None, lambda: x.T @ c())
    check(s, None, lambda: c().T @ c())
    check(s, "exact", lambda: (x.T @ x) + 0 * (x.T @ x))


def test_cross_product_with_partly_shared_rows_as_a_source(device):
    """X'Y where X and Y share only their first rows is a legitimate, but not symmetric, source for X'X."""
    s, x, p, q = session(ownership="isolated"), ints(300, 40, device), ints(20, 40, device), ints(20, 40, device)
    with s:
        a, b = torch.cat([x, p]), torch.cat([x, q])
    check(s, "native", lambda: a.T @ b)
    check(s, "blocks", lambda: a.T @ a)
    check(s, "blocks", lambda: x.T @ x)


def test_foreign_rows_whose_source_is_gone(device):
    """Taking away a stored result can remove rows the operands never had; those cannot be put back from them."""
    s, x = session(), ints(224, 40, device)
    with s:
        for n in (3, 7, 12):
            g = torch.cat([x[:60], ints(n, 40, device)])
            g.T @ g
            del g
        x.T @ x
        x = x[torch.arange(224, device=device) >= 55]
        got = x.T @ x
    assert torch.equal(got, x.T @ x)


def test_differences_of_stored_grams_stay_nearly_semidefinite(device):
    """Rank-deficient data and a small penalty: errors in the Gram matrix must stay far below the penalty."""
    gen = torch.Generator().manual_seed(0)
    x = (torch.randn(8000, 60, generator=gen).relu() @ torch.rand(60, 500, generator=gen)).to(device) + 5
    s, fold = session(), torch.arange(8000, device=device) % 5
    with s:
        for k in range(5):
            t = x[fold != k]
            t = t - t.mean(0)
            g = t.T @ t
            with torch._C.DisableTorchFunction():
                exact = t.double().T @ t.double()
                assert (g.double() - exact).norm() <= 5e-6 * exact.norm()
                assert torch.linalg.eigvalsh(g.double())[0] > -5e-6 * exact.norm()
    assert s.stats["rows"] > 0


def test_low_rank_variants_of_a_base_never_requested(device):
    """X (W + U V) for several U V, factors and updates being temporaries: the first request leaves X W behind."""
    n = 2000 if device == "cpu" else 4000
    x, w, s, kinds = torch.randn(2 * n, n, device=device), torch.randn(n, n, device=device), session(), []
    for _ in range(4):
        u, v = torch.randn(n, 8, device=device), torch.randn(8, n, device=device)
        with s:
            got = x @ (w + u @ v)
        kinds.append(s.last_plan.kind)
        assert torch.allclose(got, x @ (w + u @ v), rtol=1e-4, atol=1e-2)
    assert kinds == ["synthesis"] * 4


def test_bootstrap_repeats_rows(device):
    s, x = session(), ints(300, 40, device)
    check(s, None, lambda: x.T @ x)
    i = torch.randint(0, 300, (300,), device=device)
    check(s, None, lambda: x[i].T @ x[i])
    j = i.clone()
    j[:10] = 7
    check(s, "blocks", lambda: x[j].T @ x[j])


def test_rows_of_an_earlier_product(device, own):
    s, x, w = session(ownership=own), ints(300, 60, device), ints(60, 50, device)
    check(s, "native", lambda: x @ w)
    i = torch.randperm(300, device=device)[:200]
    check(s, "rows", lambda: x[i] @ w)
    check(s, "rows", lambda: x[40:260] @ w)
    with s:
        z = torch.cat([x, ints(30, 60, device)])
    check(s, "rows", lambda: z @ w)


# ---- what must not be reused ------------------------------------------------------------------------

def test_misaligned_rows_are_native(device):
    s, x, y = session(), ints(300, 40, device), ints(300, 45, device)
    check(s, "native", lambda: x.T @ y)
    i, j = torch.randperm(300, device=device)[:250], torch.randperm(300, device=device)[:250]
    check(s, "native", lambda: x[i].T @ y[j])


MUTATIONS = {
    "inplace": lambda t: t.add_(1),
    "setitem": lambda t: t.__setitem__((0, 0), 77.0),
    "view": lambda t: t[1:3].mul_(5),
    "transpose": lambda t: t.T[0].fill_(3),
    "out": lambda t: torch.add(t.clone(), 1, out=t),
    "copy": lambda t: t.copy_(t + 1),
    "data": lambda t: t.data.add_(1),
    "data_setter": lambda t: setattr(t, "data", t.clone() + 1),
    "detach": lambda t: t.detach().add_(1),
    "dlpack": lambda t: torch.from_dlpack(t.__dlpack__()).add_(1),
}


@pytest.mark.parametrize("name", MUTATIONS)
@pytest.mark.parametrize("which", ["x", "w", "u", "m", "sel"])
def test_every_input_mutation_is_noticed(device, own, name, which):
    x, w, u, v = ints(80, 60, device), ints(60, 70, device), ints(60, 2, device), ints(70, 2, device)
    s = session(ownership=own)
    with s:
        m, sel = w + u @ v.T, x[torch.arange(70, device=device)]
        x @ w, x @ m, sel @ w, sel.T @ sel
        MUTATIONS[name]({"x": x, "w": w, "u": u, "m": m, "sel": sel}[which])
        got = [x @ w, x @ m, sel @ w, sel.T @ sel, x @ (w + u @ v.T)]
    want = [x @ w, x @ m, sel @ w, sel.T @ sel, x @ (w + u @ v.T)]
    for g, r in zip(got, want, strict=True):
        assert torch.allclose(g, r, rtol=1e-11, atol=1e-7)


def test_mutation_between_sessions(own):
    x, w = ints(80, 60), ints(60, 70)
    s = session(ownership=own)
    with s:
        x @ w
    x[0] = 5
    w.data.add_(1) if own == "isolated" else w.add_(1)
    with s:
        got = x @ w
    assert torch.equal(got, x @ w)


@pytest.mark.parametrize("when", ["before", "during", "from_numpy"])
def test_numpy_writes(own, when):
    a = np.random.default_rng(0).integers(-9, 9, (80, 60)).astype(np.float64)
    x, w = (torch.from_numpy(a) if when == "from_numpy" else ints(80, 60)), ints(60, 70)
    if when == "before":
        a = x.numpy()
    s = session(ownership=own)
    with s:
        x @ w
        if when == "during":
            a = x.numpy()
        x @ w
        a[0, 0] += 100
        got = x @ w
        assert torch.equal(got, torch.from_numpy(a.copy()) @ w)
        x @ w
        assert s.last_plan.kind == "exact"  # unchanged since: still reusable, by comparison


def test_old_low_rank_factor_mutated(device):
    """EXP-02 planned with a factor of an older stored result that had since been overwritten."""
    x, w, u, v, p, q = ints(80, 60, device), ints(60, 70, device), ints(60, 2, device), ints(70, 2, device), ints(60, 2, device), ints(70, 2, device)
    f = cf.Fabric(costs={f"{d}:float64": CHEAP for d in ("cpu", "cuda")}, max_slowdown=0.0)
    X, W = f.matrix(x), f.matrix(w)
    X @ (W + f.low_rank(u, v))
    u.add_(5)
    assert torch.equal(X @ (W + f.low_rank(p, q)), x @ (w + p @ q.T))


def test_results_are_private(device, own):
    s, x, w = session(ownership=own), ints(300, 60, device), ints(60, 70, device)
    i = torch.arange(250, device=device)
    fns = [lambda: x @ w, lambda: x @ (w * 2), lambda: x[i] @ w, lambda: x.T @ x, lambda: x[i].T @ x[i]]
    want = [f() for f in fns]
    with s:
        for _ in range(4):
            for f, r in zip(fns, want, strict=True):
                out = f()
                assert torch.allclose(out, r, rtol=1e-12, atol=1e-8)
                out.data.fill_(float("nan"))
                if device == "cpu":
                    out.numpy()[:] = -1


def test_explicit_isolated_fabric(device):
    f = cf.Fabric(ownership="isolated", costs={f"{d}:float64": CHEAP for d in ("cpu", "cuda")})
    x, w = ints(30, 20, device), ints(20, 25, device)
    want, X, W = x @ w, f.matrix(x), f.matrix(w)
    for _ in range(3):
        out = X @ W
        assert torch.equal(out, want)
        out.data.zero_()
        x.data.add_(1)


def test_explicit_fabric_copies_memory_numpy_has_seen():
    a = np.ones((30, 20))
    f, x, w = cf.Fabric(), torch.from_numpy(a), ints(20, 25)
    X, W, want = f.matrix(x), f.matrix(w), x @ w
    a[:] = 7
    assert torch.equal(X @ W, want)
    assert torch.equal(f.matrix(x) @ W, x @ w)


def test_explicit_shared_fabric_refuses_inputs_exported_later():
    f, x, w = cf.Fabric(), ints(30, 20), ints(20, 25)
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    x.numpy()
    with pytest.raises(cf.EngineError):
        X @ W


# ---- the rest of PyTorch keeps working -----------------------------------------------------------------

def test_autograd_is_untouched(device):
    x, lin = ints(80, 60, device).float(), torch.nn.Linear(60, 70, device=device)
    lin(x).square().sum().backward()
    want = lin.weight.grad.clone()
    lin.zero_grad()
    with session() as s:
        for _ in range(3):
            lin.zero_grad()
            lin(x).square().sum().backward()
    assert torch.equal(lin.weight.grad, want) and s.stats["requests"] == 0


def test_training_then_evaluating(device):
    torch.manual_seed(0)
    x, lin = torch.randn(80, 60, device=device), torch.nn.Linear(60, 70, bias=False, device=device)
    opt = torch.optim.SGD(lin.parameters(), 0.01)
    with session():
        for _ in range(4):
            with torch.no_grad():
                got = lin(x)
            assert torch.allclose(got, x.cpu().to(device) @ lin.weight.detach().clone().T, atol=1e-5)
            lin(x).square().sum().backward()
            opt.step()


@pytest.mark.parametrize("mode", ["shared", "isolated"])
def test_inference_mode(device, mode):
    x, w = ints(80, 60, device), ints(60, 70, device)
    with session(ownership=mode) as s, torch.inference_mode():
        y = x * 2
        for _ in range(3):
            assert torch.equal(y @ w, 2 * (x @ w))
            y.add_(0)
        y.add_(1)
        assert torch.equal(y @ w, torch.mm(y.clone(), w))
    assert s.stats["exact"] >= 1  # x @ w itself is an ordinary tensor product


def test_odd_inputs_pass_through(device):
    a = ints(80, 60, device)
    with session():
        assert (a.cpu().to(torch.int64) @ a.cpu().to(torch.int64).T).dtype == torch.int64
        assert (a @ a[0]).shape == (80,)
        assert (a[None] @ a.T[None]).shape == (1, 80, 80)
        assert torch.equal(torch.mm(a, a.T, out=torch.empty(80, 80, dtype=a.dtype, device=device)), (a.cpu() @ a.cpu().T).to(device))
        assert torch.equal(a[::2] @ a.T, (a.cpu()[::2] @ a.cpu().T).to(device))
        assert torch.equal(a[:, ::2].T @ a, (a.cpu()[:, ::2].T @ a.cpu()).to(device))
        assert torch.equal(a.flip(0).T @ a.flip(0), (a.cpu().T @ a.cpu()).to(device))
        with pytest.raises(RuntimeError):
            a @ a
        e = a[:1].expand(80, 60)
        assert torch.equal(e @ a.T, (e.cpu() @ a.cpu().T).to(device))


def test_user_random_state_is_not_consumed():
    torch.manual_seed(3)
    want = torch.randn(3)
    torch.manual_seed(3)
    with cf.auto():
        x = torch.ones(300, 300)
        x @ x
    assert torch.equal(torch.randn(3), want)


def test_memory_is_released(device):
    import gc
    import weakref
    with session() as s:
        x = ints(300, 60, device)
        x @ ints(60, 70, device)
        r = weakref.ref(x.untyped_storage())
        del x
        gc.collect()
        for _ in range(40):
            ints(300, 60, device) @ ints(60, 70, device)
    assert s.stats["stored_results"] <= 40 and r() is None


def test_centring_far_from_zero_stays_accurate():
    """Stored relative to a provisional mean; raw products would lose most digits here."""
    s, x, kinds = session(), torch.randn(400, 40) + 5000, []
    with s:
        for k in range(4):
            t = x[torch.arange(400) % 4 != k]
            c = t - t.mean(0)
            g = c.T @ c
            kinds.append(s.last_plan.kind)
            r = c.double().T @ c.double()
            assert (g.double() - r).norm() < 1e-5 * r.norm()
    assert kinds == ["native"] + ["blocks"] * 3


def test_cancellation_is_caught():
    """The tail is the difference of two huge sums: cheapest by subtraction, and worthless."""
    s, x = session(), torch.randn(1600, 40)
    x[:700] *= 1e4
    with s:
        x.T @ x, x[:700].T @ x[:700]
        g = x[700:].T @ x[700:]
    r = x[700:].double().T @ x[700:].double()
    assert s.last_plan.kind == "native" and s.stats["numerical_rejections"] == 1
    assert (g.double() - r).norm() < 1e-6 * r.norm()


def test_rows_recovered_from_the_operands(device):
    """The arriving block is gone, one side is centred, the other is not."""
    s, x = session(), ints(300, 40, device)
    with s:
        for _ in range(3):
            c = x - x.mean(0)
            g = x.T @ c
            with torch._C.DisableTorchFunction():
                assert torch.allclose(g, x.T @ (x - x.mean(0)), rtol=1e-11, atol=1e-7)
            x = torch.cat([x, ints(30, 40, device)])
    assert s.last_plan.kind == "blocks"


def test_nan_and_inf_propagate():
    x, w = torch.randn(300, 60), torch.randn(60, 70)
    x[3, 3], x[5, 5] = float("nan"), float("inf")
    with session():
        for _ in range(3):
            assert (x @ w)[3].isnan().all() and not (x @ w)[4].isnan().any()
            t = x[10:]
            assert (t.T @ t).isfinite().all()


# ---- random programs -------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(int(os.environ.get("CF_FUZZ_FROM", 0)), int(os.environ.get("CF_FUZZ_TO", 16))))
def test_random_programs(device, own, seed):
    """Random selections, updates, mutations and products; every product must equal the same product run natively."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    s = session(ownership=own, max_slowdown=rng.choice([0.0, 0.5]), budget_bytes=rng.choice([200_000, 2 << 30]))
    data = [ints(200, 32, device) for _ in range(2)]
    weights = [ints(32, 40, device) for _ in range(2)]
    seen = set()
    with s:
        for _ in range(90):
            r = rng.random()
            if r < 0.30:
                t = rng.choice(data)
                n = len(t)
                pick = rng.choice([
                    lambda: t[rng.randrange(0, n // 4):n - rng.randrange(0, n // 4)], lambda: t[torch.randperm(n, device=device)[:n * 3 // 4]],
                    lambda: torch.cat([t, ints(rng.randrange(1, 40), 32, device)]), lambda: t - t.round().mean(0).round(),
                    lambda: t - t.mean(0), lambda: (t - t.mean(0)) / (t.std(0) + 1),
                    lambda: t * 2, lambda: t.clone(), lambda: torch.cat([t[:50], t[60:]])])
                z = pick()
                if 60 < len(z) < 600 and z.abs().max() < 1e4:
                    data.append(z)
            elif r < 0.45:
                w = rng.choice(weights)
                z = rng.choice([lambda: w + ints(32, 2, device) @ ints(2, 40, device), lambda: w - rng.choice(weights), lambda: 2 * w, lambda: w.clone()])()
                if 0 < z.abs().max() < 1e4:
                    weights.append(z)
            elif r < 0.55:
                rng.choice(list(MUTATIONS.values()))(rng.choice(data + weights))
            else:
                a, b = rng.choice(data[-4:]), rng.choice(weights[-4:])
                other = next((d for d in reversed(data) if len(d) == len(a) and rng.random() < 0.5), a)
                for f in (lambda a, b, c: a @ b, lambda a, b, c: a.T @ a, lambda a, b, c: a.T @ c):
                    got, want = f(a, b, other), None
                    seen.add(s.last_plan.kind)
                    with torch._C.DisableTorchFunction():
                        want = f(a, b, other)
                    assert torch.allclose(got, want, rtol=1e-9, atol=1e-5), s.last_plan.kind
            data, weights = data[-6:], weights[-6:]
    assert len(seen) > 1

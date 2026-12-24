"""Behaviour of the C++ runtime. Integer matrices in float64 check algebra with no rounding to hide behind."""
import random

import pytest
import torch

import computefabric as cf
from computefabric import EngineError

# Hand-set costs make planning deterministic: products are expensive, copies are cheap.
CHEAP_COPIES = {"mm_fixed": 1e-6, "mm_per_flop": 1e-9, "mm_per_byte": 1e-12, "axpy_fixed": 1e-7, "axpy_per_byte": 1e-12, "check": 0.0}
COSTLY_COPIES = {**CHEAP_COPIES, "axpy_per_byte": 1e-3}


def fabric(costs=CHEAP_COPIES, **kw):
    return cf.Fabric(costs={f"{d}:{t}": costs for d in ("cpu", "cuda") for t in ("float32", "float64")}, **kw)


def ints(m, n, device):
    return torch.randint(-9, 10, (m, n), dtype=torch.float64, device=device)


def rel(x, ref):
    return float((x.double() - ref).norm() / ref.norm())


# ---- each strategy is chosen and exact ------------------------------------------------

def test_first_request_is_native_then_exact(device):
    f, x, w = fabric(), ints(30, 20, device), ints(20, 25, device)
    X, W = f.matrix(x), f.matrix(w)
    a = X @ W
    assert f.last_plan.kind == "native" and torch.equal(a, x @ w)
    assert torch.equal(X @ W, a) and f.last_plan.kind == "exact"


def test_low_rank_reuses_base(device):
    f, x, w = fabric(), ints(60, 50, device), ints(50, 55, device)
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    u, v = ints(50, 2, device), ints(55, 2, device)
    assert torch.equal(X @ (W + 3.0 * f.low_rank(u, v)), x @ (w + 3 * u @ v.T))
    assert f.last_plan.kind == "synthesis"


def test_cold_low_rank_leaves_base_behind(device):
    f, x, w = fabric(max_slowdown=0.5), ints(60, 50, device), ints(50, 55, device)
    X, W = f.matrix(x), f.matrix(w)
    for i in range(3):
        u, v = ints(50, 1, device), ints(55, 1, device)
        assert torch.equal(X @ (W + f.low_rank(u, v)), x @ (w + u @ v.T))
    assert f.stats["synthesis"] == 3 and f.stats["stored_results"] == 1
    X @ W
    assert f.last_plan.kind == "exact"


def test_variant_from_another_variant_without_base(device):
    """The base product was never computed; only a sibling variant is stored."""
    f, x, w = fabric(max_slowdown=0.0), ints(60, 50, device), ints(50, 55, device)
    X, W = f.matrix(x), f.matrix(w)
    (u1, v1), (u2, v2) = [(ints(50, 2, device), ints(55, 2, device)) for _ in range(2)]
    X @ (W + f.low_rank(u1, v1))
    assert f.last_plan.kind == "native"
    assert torch.equal(X @ (W + f.low_rank(u2, v2)), x @ (w + u2 @ v2.T))
    assert f.last_plan.kind == "synthesis"


def test_linear_combination_with_residual(device):
    f, x = fabric(), ints(60, 50, device)
    w1, w2, u, v = ints(50, 55, device), ints(50, 55, device), ints(50, 2, device), ints(55, 2, device)
    X, W1, W2 = f.matrix(x), f.matrix(w1), f.matrix(w2)
    X @ W1, X @ W2
    assert torch.equal(X @ (2.0 * W1 - 3.0 * W2 + f.low_rank(u, v)), x @ (2 * w1 - 3 * w2 + u @ v.T))
    assert f.last_plan.kind == "synthesis"


def test_solves_for_a_result_from_mixtures(device):
    """Stored: X(W1+W2) and X W2. Asked: X W1. Neither splitting nor exact matching finds this."""
    f, x, w1, w2 = fabric(), ints(60, 50, device), ints(50, 55, device), ints(50, 55, device)
    X, W1, W2 = f.matrix(x), f.matrix(w1), f.matrix(w2)
    X @ (W1 + W2), X @ W2
    assert torch.equal(X @ W1, x @ w1)
    assert f.last_plan.kind == "synthesis"


def test_repeated_synthesis_becomes_an_exact_hit(device):
    f, x, w = fabric(), ints(60, 50, device), ints(50, 55, device)
    X, W, d = f.matrix(x), f.matrix(w), f.low_rank(ints(50, 2, device), ints(55, 2, device))
    X @ W
    kinds = []
    for _ in range(3):
        X @ (W + d)
        kinds.append(f.last_plan.kind)
    assert kinds == ["synthesis", "synthesis", "exact"]


def test_append_rows(device):
    f, x, w = fabric(), ints(60, 50, device), ints(50, 55, device)
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    for _ in range(3):
        e = ints(4, 50, device)
        X, x = X.append(e), torch.cat([x, e])
        assert torch.equal(X @ W, x @ w)
        assert f.last_plan.kind == "append"


def test_append_gram_and_cross_product(device):
    f, x, y = fabric(), ints(60, 40, device), ints(60, 45, device)
    X, Y = f.matrix(x), f.matrix(y)
    X.T @ X, X.T @ Y
    e, g = ints(5, 40, device), ints(5, 45, device)
    X, Y, x, y = X.append(e), Y.append(g), torch.cat([x, e]), torch.cat([y, g])
    assert torch.equal(X.T @ X, x.T @ x) and f.last_plan.kind == "append"
    assert torch.equal(X.T @ Y, x.T @ y) and f.last_plan.kind == "append"


def test_misaligned_append_is_not_reused(device):
    f, x, y = fabric(), ints(60, 40, device), ints(60, 45, device)
    X, Y = f.matrix(x), f.matrix(y)
    X.T @ Y
    X, Y = X.append(ints(6, 40, device)), Y.append(ints(2, 45, device)).append(ints(4, 45, device))
    out = X.T @ Y
    assert f.last_plan.kind == "native" and out.shape == (40, 45)


def test_randomised_requests_match_native_exactly(device):
    """Long random histories; every answer must equal native execution on integers."""
    rng = random.Random(1)
    for trial in range(6):
        torch.manual_seed(trial)
        f, x = fabric(tolerance=1e-3), ints(24, 20, device)
        X = f.matrix(x)
        ws = [ints(20, 22, device) for _ in range(3)]
        Ws = [f.matrix(w) for w in ws]
        kinds = set()
        for _ in range(40):
            c = [rng.choice([0, 0, 1, 1, 2, -1]) for _ in ws]
            if not any(c):
                continue
            e, m = None, torch.zeros_like(ws[0])
            for ci, W, w in zip(c, Ws, ws, strict=True):
                if ci:
                    e = float(ci) * W if e is None else e + float(ci) * W
                    m = m + ci * w
            if rng.random() < 0.5:
                u, v = ints(20, 1, device), ints(22, 1, device)
                e, m = e + f.low_rank(u, v), m + u @ v.T
            # Solved weights such as 1/3 are inexact, so allow float64 rounding and nothing more.
            assert rel(X @ e, x @ m) < 1e-13
            kinds.add(f.last_plan.kind)
        assert "synthesis" in kinds


# ---- falling back --------------------------------------------------------------------------

def test_native_when_reuse_is_predicted_slower(device):
    f, x, w = fabric(COSTLY_COPIES), ints(60, 50, device), ints(50, 55, device)
    X, W, W2 = f.matrix(x), f.matrix(w), f.matrix(ints(50, 55, device))
    X @ W, X @ W2
    X @ (W + f.low_rank(ints(50, 40, device), ints(55, 40, device)))
    assert f.last_plan.kind == "native" and f.last_plan.rejected


@pytest.mark.parametrize("n", [64, 1024])
@pytest.mark.parametrize("positive", [False, True])
def test_ordinary_float32_reuse_is_accepted_by_default(device, n, positive):
    """Guards against an error estimate so cautious that the engine never reuses anything."""
    make = torch.rand if positive else torch.randn
    f, x, w = fabric(), make(n, n, device=device), make(n, n, device=device)
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    u, v = make(n, 4, device=device), make(n, 4, device=device)
    out = X @ (W + f.low_rank(u, v))
    assert f.last_plan.kind == "synthesis", f.last_plan.rejected
    assert rel(out, x.double() @ (w.double() + u.double() @ v.double().T)) < f.last_plan.error_estimate < 1e-5


def test_unrelated_input_is_native(device):
    f, x = fabric(), ints(60, 50, device)
    X = f.matrix(x)
    X @ f.matrix(ints(50, 55, device))
    w = ints(50, 55, device)
    assert torch.equal(X @ f.matrix(w), x @ w) and f.last_plan.kind == "native"


@pytest.mark.parametrize("eps", [1e-2, 1e-4, 1e-6])
def test_cancellation_is_rejected(device, eps):
    f = fabric(tolerance=1e-6)
    x, w1 = torch.randn(200, 200, device=device), torch.randn(200, 200, device=device)
    w2 = w1 + eps * torch.randn_like(w1)
    X, W1, W2 = f.matrix(x), f.matrix(w1), f.matrix(w2)
    X @ W1, X @ W2
    out = X @ (W1 - W2)
    assert f.last_plan.kind == "native" and f.stats["numerical_rejections"] == 1
    assert rel(out, x.double() @ (w1 - w2).double()) < 1e-6


def test_cancellation_hidden_in_low_rank_term(device):
    """The correction removes nearly all of the stored result, which only the finished answer reveals."""
    f = fabric()
    x, u, v = torch.randn(200, 200, device=device), torch.randn(200, 2, device=device), torch.randn(200, 2, device=device)
    w = u @ v.T + 1e-5 * torch.randn(200, 200, device=device)
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    X @ (W - f.low_rank(u, v))
    assert f.last_plan.kind == "native" and f.stats["numerical_rejections"] == 1


def test_error_estimate_covers_measured_error(device):
    """The estimate is statistical, so check it over many shapes, scales, and sign patterns."""
    worst = 0.0
    for trial in range(60):
        torch.manual_seed(trial)
        rng = random.Random(trial)
        m, n, p, r = rng.randint(20, 300), rng.randint(20, 600), rng.randint(20, 300), rng.randint(1, 8)
        make = (lambda *s: torch.rand(*s, device=device)) if trial % 2 else (lambda *s: torch.randn(*s, device=device))
        x, w1, w2 = make(m, n), make(n, p), make(n, p) * 10 ** rng.uniform(-2, 2)
        u, v = make(n, r) * 10 ** rng.uniform(-3, 1), make(p, r)
        a, b = rng.uniform(-2, 2), rng.uniform(-2, 2)
        f = fabric(tolerance=1e-3)
        X, W1, W2 = f.matrix(x), f.matrix(w1), f.matrix(w2)
        X @ W1, X @ W2
        out = X @ (a * W1 + b * W2 + f.low_rank(u, v))
        if f.last_plan.kind != "synthesis":
            continue
        ref = x.double() @ (a * w1.double() + b * w2.double() + u.double() @ v.double().T)
        worst = max(worst, rel(out, ref) / f.last_plan.error_estimate)
    assert 0 < worst < 1


@pytest.mark.parametrize("rows", [1000, 8000, 30000])
@pytest.mark.parametrize("positive", [False, True])
def test_estimate_holds_for_long_sums(device, rows, positive):
    """GPU rounding grows with the length of the sums, which short test matrices do not show."""
    x, e = (torch.rand if positive else torch.randn)(rows, 64, device=device), torch.randn(rows // 50, 64, device=device)
    f = fabric(tolerance=1e-3)
    X = f.matrix(x)
    X.T @ X
    Y, y = X.append(e), torch.cat([x, e]).double()
    assert rel(Y.T @ Y, y.T @ y) < f.last_plan.error_estimate and f.last_plan.kind == "append"
    w, u, v = torch.randn(rows, 32, device=device), torch.randn(rows, 2, device=device) * 0.1, torch.randn(32, 2, device=device)
    W = f.matrix(w)
    X.T @ W
    out = X.T @ (W + f.low_rank(u, v))
    assert f.last_plan.kind == "synthesis"
    assert rel(out, x.double().T @ (w.double() + u.double() @ v.double().T)) < f.last_plan.error_estimate


def test_calibration_avoids_reuse_that_loses(device):
    """At small sizes the fixed cost of checking exceeds the arithmetic saved, and planning must know it."""
    f = cf.Fabric()
    c = f.calibrate(device)
    assert all(v >= 0 for v in c.values()) and c["check"] > 0 and c["mm_per_flop"] > 0
    x, w = torch.randn(128, 128, device=device), torch.randn(128, 128, device=device)
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    X @ (W + f.low_rank(torch.randn(128, 8, device=device), torch.randn(128, 8, device=device)))
    assert f.last_plan.kind == "native"


def test_long_append_chain_refreshes_before_tolerance(device):
    f = fabric(tolerance=1.5e-6)
    x = torch.randn(400, 32, device=device)
    X = f.matrix(x)
    X.T @ X
    kinds = []
    for _ in range(60):
        e = torch.randn(4, 32, device=device)
        X, x = X.append(e), torch.cat([x, e])
        g = X.T @ X
        kinds.append(f.last_plan.kind)
        assert rel(g, x.double().T @ x.double()) < 1.5e-6
    assert "append" in kinds and "native" in kinds


# ---- immutability --------------------------------------------------------------------------

def test_mutated_input_is_refused_then_treated_as_new(device):
    f, x, w = fabric(), ints(30, 20, device), ints(20, 25, device)
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    w[0, 0] += 1
    with pytest.raises(EngineError, match="modified in place"):
        X @ W
    assert torch.equal(X @ f.matrix(w), x @ w) and f.last_plan.kind == "native"


def test_mutation_through_a_view_or_optimizer_is_seen(device):
    f, x = fabric(), torch.randn(30, 20, device=device)
    lin = torch.nn.Linear(20, 25, bias=False, device=device)
    X, W = f.matrix(x), f.matrix(lin.weight.T)
    X @ W
    lin(x).sum().backward()
    torch.optim.SGD(lin.parameters(), 0.1).step()
    with pytest.raises(EngineError):
        X @ W


def test_mutated_result_is_dropped(device):
    f, x, w = fabric(), ints(30, 20, device), ints(20, 25, device)
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    (X @ W).zero_()
    assert torch.equal(X @ W, x @ w)
    assert f.stats["invalidated"] == 1


def test_synthesis_never_changes_stored_results(device):
    f, x, w = fabric(max_slowdown=1.0), ints(60, 50, device), ints(50, 55, device)
    X, W = f.matrix(x), f.matrix(w)
    for _ in range(4):
        out = X @ (W + f.low_rank(ints(50, 1, device), ints(55, 1, device)))
        out.zero_()
    assert torch.equal(X @ W, x @ w) and f.stats["invalidated"] == 0


def test_known_gap_data_alias_and_the_fix(device):
    """Writes through .data bypass PyTorch's counter. Private copies are the documented protection."""
    x, w = ints(30, 20, device), ints(20, 25, device)
    old = x @ w
    f, g = fabric(), fabric(copy_inputs=True)
    pairs = [(f.matrix(x), f.matrix(w)), (g.matrix(x), g.matrix(w))]
    for X, W in pairs:
        X @ W
    w.data[0, 0] += 1
    assert torch.equal(pairs[0][0] @ pairs[0][1], old)  # stale and undetected
    assert torch.equal(pairs[1][0] @ g.matrix(w), x @ w)  # re-registering sees the new contents


def test_same_storage_same_identity(device):
    f, x, w = fabric(), ints(30, 20, device), ints(25, 20, device)
    f.matrix(x) @ (W := f.matrix(w.T))
    f.matrix(x[:]) @ f.matrix(w.T)
    assert f.last_plan.kind == "exact"
    f.matrix(x[:20]) @ W
    assert f.last_plan.kind == "native"


# ---- limits and errors -----------------------------------------------------------------------

def test_budget_evicts_oldest(device):
    f, x = fabric(budget_bytes=2 * 30 * 25 * 8), ints(30, 20, device)
    X, Ws = f.matrix(x), [f.matrix(ints(20, 25, device)) for _ in range(3)]
    for W in Ws:
        X @ W
    assert f.stats["evicted"] == 1 and f.stats["stored_results"] == 2
    X @ Ws[2]
    assert f.last_plan.kind == "exact"
    X @ Ws[0]
    assert f.last_plan.kind == "native"


def test_works_under_inference_mode(device):
    f = fabric()
    x, w = ints(30, 20, device), ints(20, 25, device)
    with torch.inference_mode():
        X, W = f.matrix(x), f.matrix(w)
        assert torch.equal(X @ W, x @ w)
        with pytest.raises(EngineError, match="inference"):
            f.matrix(x * 2)


def test_bad_inputs(device):
    f = fabric()
    A, B = f.matrix(ints(3, 4, device)), f.matrix(ints(5, 6, device))
    for bad in (lambda: A @ B, lambda: A + B, lambda: f.matrix(torch.ones(3, device=device)),
                lambda: f.matrix(torch.ones(3, 3, dtype=torch.int32, device=device)),
                lambda: f.matrix(torch.ones(3, 3, dtype=torch.float16, device=device)),
                lambda: A.append(ints(2, 5, device)), lambda: A - A, lambda: float("nan") * A,
                lambda: A.T @ f.matrix(torch.ones(3, 3, device=device))):
        with pytest.raises(EngineError):
            bad()


def test_non_finite_values_never_pass_the_error_check(device):
    f, x, w = fabric(), torch.randn(60, 50, device=device), torch.randn(50, 55, device=device)
    w[0, 0] = float("nan")
    X, W = f.matrix(x), f.matrix(w)
    X @ W
    X @ (W + f.low_rank(torch.randn(50, 1, device=device), torch.randn(55, 1, device=device)))
    assert f.last_plan.kind == "native"

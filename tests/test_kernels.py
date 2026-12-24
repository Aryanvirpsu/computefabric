"""Algebraic rules are checked exactly on small integers, where no rounding can hide an error."""
import pytest
import torch

from benchmarks import kernels as K


def ints(*shape):
    return torch.randint(-9, 10, shape, dtype=torch.float64)  # exactly representable


@pytest.fixture(params=range(20))
def mats(request):
    torch.manual_seed(request.param)
    m, n, p = (int(v) for v in torch.randint(2, 12, (3,)))
    return ints(m, n), ints(n, p), ints(n, p)


def test_low_rank_exact(mats):
    A, B, _ = mats
    U, V = ints(B.shape[0], 2), ints(B.shape[1], 2)
    assert torch.equal(K.low_rank(A @ B, A, U, V), A @ (B + U @ V.T))


def test_changed_cols_exact(mats):
    A, B, B2 = mats
    idx = torch.tensor([0, B.shape[1] - 1]).unique()
    new = B.clone()
    new[:, idx] = B2[:, idx]
    C = A @ B
    assert torch.equal(K.changed_cols(C, A, new, idx, torch.empty_like(C)), A @ new)


def test_changed_rows_exact(mats):
    A, B, B2 = mats
    idx = torch.tensor([0, B.shape[0] - 1]).unique()
    new = B.clone()
    new[idx] = B2[idx]
    assert torch.equal(K.changed_rows(A @ B, A, B, new, idx), A @ new)


def test_append_exact(mats):
    A, B, _ = mats
    E = ints(3, A.shape[1])
    assert torch.equal(K.appended_rows(A @ B, E, B), torch.cat([A, E]) @ B)


def test_synthesis_exact(mats):
    A, B1, B2 = mats
    U, V = ints(B1.shape[0], 2), ints(B1.shape[1], 2)
    got = K.synthesize([A @ B1, A @ B2], [3.0, -2.0], A, U, V)
    assert torch.equal(got, A @ (3 * B1 - 2 * B2 + U @ V.T))


def test_kernels_do_not_mutate_history(mats):
    A, B1, B2 = mats
    C1, C2 = A @ B1, A @ B2
    before = C1.clone(), C2.clone()
    K.synthesize([C1, C2], [3.0, 2.0])
    K.low_rank(C1, A, ints(B1.shape[0], 1), ints(B1.shape[1], 1))
    assert torch.equal(C1, before[0]) and torch.equal(C2, before[1])


def test_discovery_accepts_real_relationships():
    torch.manual_seed(0)
    B1, B2 = torch.randn(200, 200), torch.randn(200, 200)
    U, V = torch.randn(200, 4), torch.randn(200, 4)
    assert K.find_low_rank(B1, B1 + U @ V.T, 4) is not None
    c = K.find_combination([B1, B2], 0.7 * B1 - 1.3 * B2)
    assert c == pytest.approx([0.7, -1.3], abs=1e-5)


def test_discovery_rejects_unrelated_and_nonlinear():
    torch.manual_seed(0)
    B1, B2, R = torch.randn(200, 200), torch.randn(200, 200), torch.randn(200, 200)
    assert K.find_low_rank(B1, R, 16) is None
    assert K.find_combination([B1, B2], R) is None
    assert K.find_combination([B1, B2], torch.relu(B1 + B2)) is None


def test_combination_rejects_single_corrupted_entry():
    """A sampled fit alone would miss this; the full verification must not."""
    torch.manual_seed(0)
    B1, B2 = torch.randn(300, 300), torch.randn(300, 300)
    bad = 0.5 * B1 + 0.5 * B2
    bad[17, 23] += 1.0
    assert K.find_combination([B1, B2], bad) is None


def test_content_hash_sees_dtype_shape_and_one_bit():
    x = torch.arange(12, dtype=torch.float32)
    y = x.clone()
    y[3] = torch.nextafter(y[3], torch.tensor(9.0))
    hashes = {K.content_hash(t) for t in (x, y, x.reshape(3, 4), x.reshape(4, 3), x.double())}
    assert len(hashes) == 5


def test_freivalds():
    torch.manual_seed(0)
    A, B = torch.randn(100, 100), torch.randn(100, 100)
    C = A @ B
    assert K.freivalds(A, B, C)
    C[5, 5] += 10
    assert not K.freivalds(A, B, C)

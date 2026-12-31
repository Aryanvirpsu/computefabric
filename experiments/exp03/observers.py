"""Phase B: which PyTorch mechanism should watch the program?

capture   how many of a program's matrix products each mechanism sees, in what form
overhead  cost per operation of merely watching, on operations too small to hide it
"""
from __future__ import annotations

import os
import time

os.environ["SCIPY_ARRAY_API"] = "1"  # read when scipy is imported

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

import computefabric as cf
from benchmarks.harness import ROOT, environment, save

OUT = ROOT / "reports" / "exp03"
MM = {"mm", "matmul", "__matmul__", "linear", "addmm", "bmm"}


class CountFunctions(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.products, self.selects, self.data = 0, 0, 0

    def __torch_function__(self, f, types, args=(), kwargs=None):
        n = getattr(f, "__name__", "")
        self.products += n in MM
        self.selects += n in ("index_select", "__getitem__")
        self.data += f == torch.Tensor.data.__get__
        return f(*args, **(kwargs or {}))


class CountDispatch(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.products, self.selects, self.data = 0, 0, 0

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        n = f.overloadpacket.__name__
        self.products += n in MM
        self.selects += n in ("index_select", "index", "slice")
        return f(*args, **(kwargs or {}))


def programs() -> dict:
    x, w = torch.randn(64, 32), torch.randn(32, 32)

    def straight(x, w):
        return x @ (w + w[:, :2] @ w[:2])

    def branch(x, w):  # which way it goes depends on the data
        y = x @ w
        return y @ w if float(y.sum()) > 0 else x @ w.T

    def loop(x, w):  # iterates until converged
        v = x[0:1].T
        for _ in range(100):
            u = w @ v
            v, old = u / u.norm(), v
            if float((v - old).norm()) < 1e-3:
                break
        return v @ v.T

    def hidden_write(x, w):
        a = x @ w
        w.data.add_(0)
        return a + x @ w

    def library(x, w):
        import sklearn
        from sklearn.linear_model import Ridge
        with sklearn.config_context(array_api_dispatch=True):
            return Ridge(solver="cholesky").fit(x, x[:, :2] @ w[:2, :3]).predict(x)
    return {k: (f, (x, w)) for k, f in {"straight-line": straight, "data-dependent branch": branch, "loop to convergence": loop,
                                        ".data write": hidden_write, "scikit-learn Ridge": library}.items()}


def capture() -> dict:
    rows = {}
    for name, (f, args) in programs().items():
        row = {}
        for label, mode in (("function_mode", CountFunctions()), ("dispatch_mode", CountDispatch())):
            with mode:
                f(*args)
            row[label] = {"products": mode.products, "selects": mode.selects, "sees_data_access": mode.data > 0}
        try:
            g = torch.fx.symbolic_trace(f)
            row["fx"] = {"products": sum(getattr(n.target, "__name__", str(n.target)) in MM for n in g.graph.nodes)}
        except Exception as e:  # noqa: BLE001  the failure is the finding
            row["fx"] = {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"}
        graphs = []

        def backend(gm, _):
            graphs.append(sum(n.op == "call_function" and getattr(n.target, "__name__", "") in MM or n.op == "call_method" and n.target in MM
                              for n in gm.graph.nodes))
            return gm.forward
        torch._dynamo.reset()
        t = time.perf_counter()
        try:
            torch.compile(f, backend=backend)(*args)
            row["dynamo"] = {"graphs": len(graphs), "products": sum(graphs), "first_call_s": time.perf_counter() - t}
        except Exception as e:  # noqa: BLE001
            row["dynamo"] = {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:120]}", "graphs": len(graphs), "products": sum(graphs)}
        rows[name] = row
        print(name, row, flush=True)
    return rows


def overhead() -> dict:
    a, b, big = torch.randn(4, 4), torch.randn(4, 4), torch.randn(64, 64)

    def per_op(f, n=20000):
        best = 9e9
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(n):
                f()
            best = min(best, (time.perf_counter() - t) / n)
        return best * 1e6

    out = {}
    cases = {"unwatched op (relu)": lambda: torch.relu(a), "tiny add": lambda: a + b, "tiny product": lambda: a @ b,
             "described add, 64x64": lambda: big + big}
    modes = {"none": None, "function_mode_empty": CountFunctions(), "dispatch_mode_empty": CountDispatch(), "computefabric": cf.auto()}
    for case, f in cases.items():
        out[case] = {}
        for name, m in modes.items():
            if m is None:
                out[case][name] = per_op(f)
            else:
                with m:
                    out[case][name] = per_op(f, 5000)
        print(case, {k: round(v, 2) for k, v in out[case].items()}, "us", flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(8)
    env = environment()
    with torch.no_grad():
        save("observers", {"capture": capture(), "overhead_us_per_op": overhead()}, env, OUT)

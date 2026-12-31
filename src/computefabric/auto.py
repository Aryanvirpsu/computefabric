"""Automatic discovery: watch ordinary PyTorch code and reuse earlier products where that is faster.

    with computefabric.auto() as cf:
        ...ordinary PyTorch, or a library running on PyTorch tensors...
    cf.stats, cf.last_plan

Every operation still runs as written, except matrix products, which the C++ engine may obtain another way.
Watching works by intercepting PyTorch's Python API (TorchFunctionMode) on the current thread.

The contract:
  - only dense 2-D float32/float64 products outside autograd are considered; everything else runs natively
  - results agree with native ones to `tolerance` (relative Frobenius norm, estimated), not bit for bit
  - results are ordinary private tensors; writing to them is fine
  - ownership="shared": in-place writes are seen through PyTorch's change counter; memory NumPy has seen, and
    memory exposed through .data or DLPack inside the session, is compared with a private copy on every use.
    A .data or DLPack alias made before the session, or by code calling PyTorch from C++, is not detected
  - ownership="isolated": every tracked tensor is compared with a private copy on every use
  - store=DIR keeps results on disk and uses results other processes left there (EXP-04A). Operands are matched by
    SHA-256 of their rows. The directory belongs to one user: files are checked for damage, not for malice, and hold
    the source rows as well as the results, unencrypted. Use forget(tensor) or clear_store() to delete them
  - neither mode protects against another thread writing while a product is running
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import tempfile
from pathlib import Path

import torch
from torch import Tensor
from torch.overrides import TorchFunctionMode

from . import _core
from .calibrate import calibrate, check_overhead

_COSTS: dict[str, dict] = {}  # measured once per process
_PLAIN = (Tensor, torch.nn.Parameter)
# Seconds per byte (and per file) to hash, to read and check, to write, and to copy to or from a GPU. Measured on the machine of the
# EXP-04A report; pass io={...} to correct them.
_IO = {"hash": 5e-11, "read": 2e-10, "write": 1e-9, "transfer": 1.5e-10, "open": 1e-3}
_SMALL = 1024  # tensors with fewer elements are not worth describing


def _cost(device: str, dtype: torch.dtype) -> dict:
    key = f"{device}:{str(dtype).removeprefix('torch.')}"
    if key not in _COSTS:
        from .runtime import Fabric
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []), torch.no_grad():
            c = calibrate(device, dtype)
            c["check"] = check_overhead(Fabric(costs={key: {**c, "mm_per_flop": 1e-6}}), device, dtype)
        _COSTS[key] = c
    return _COSTS[key]


def _machine() -> str:
    gpu = f"; {torch.cuda.get_device_name()}" if torch.cuda.is_available() else ""
    return f"torch {torch.__version__}; {platform.machine()} {platform.processor()}; {torch.get_num_threads()} threads{gpu}"


def _stored_cost(folder: Path, device: str, dtype: torch.dtype) -> dict:
    """Calibration takes seconds, which a short process never earns back, so a store keeps it per machine."""
    key = f"{device}:{str(dtype)[6:]}"
    path = folder / f"costs-{hashlib.sha256(f'{_machine()}|{key}'.encode()).hexdigest()[:16]}.json"
    if key not in _COSTS:
        try:
            c = json.loads(path.read_text())
            if isinstance(c, dict) and c and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in c.values()) and "mm_per_flop" in c:
                _COSTS[key] = c
        except (OSError, ValueError):
            pass
    c = _cost(device, dtype)
    if not path.exists():
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(c, f)
        try:
            os.replace(tmp, path)
        except OSError:  # another process holds it open (Windows)
            os.unlink(tmp)
    return c


def _matrix(x) -> bool:
    return type(x) in _PLAIN and x.ndim == 2 and x.numel() >= _SMALL and x.dtype in (torch.float32, torch.float64)


def _vector(x, like: Tensor):
    """x as a 1-D row to broadcast over the columns of `like`, or None."""
    if type(x) not in _PLAIN or x.dtype != like.dtype or x.device != like.device:
        return None
    if x.ndim == 2 and x.shape[0] == 1 and like.shape[0] > 1:
        x = x[0]
    return x if x.ndim == 1 and x.shape[0] == like.shape[1] and like.shape[1] > 1 else None


class Session(TorchFunctionMode):
    """See the module documentation. Re-entering a session keeps its history."""

    def __init__(self, *, ownership: str = "shared", tolerance: float = 1e-5, max_slowdown: float = 0.10, min_gain: float = 0.05,
                 budget_bytes: int = 2 << 30, max_candidates: int = 8, min_work: float = 2e-5, costs: dict[str, dict] | None = None,
                 store: str | os.PathLike | None = None, store_bytes: int = 4 << 30, store_rows: bool = True, io: dict | None = None):
        super().__init__()
        if ownership not in ("shared", "isolated"):
            raise ValueError("ownership must be 'shared' or 'isolated'")
        self._engine = _core.Engine(tolerance=tolerance, max_slowdown=max_slowdown, min_gain=min_gain, budget_bytes=budget_bytes,
                                    max_candidates=max_candidates, copy_inputs=ownership == "isolated", copy_outputs=True, min_work=min_work)
        self._ready = set()
        for key, c in (costs or {}).items():
            self._engine.set_cost(key, c)
            self._ready.add(key)
        self._stored = Path(store) if store is not None else None
        if self._stored:
            self._engine.attach(os.fspath(store), store_bytes, store_rows, _machine(), _IO | (io or {}))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        h = _HANDLERS.get(func)
        if h is None:
            return func(*args, **kwargs) if kwargs else func(*args)
        return h(self, func, args, kwargs or {})

    def _product(self, a: Tensor, b: Tensor):
        """The product if the engine took charge of it, else None."""
        if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
            return None
        if a.shape[0] * a.shape[1] * b.shape[1] < 100_000:
            return None
        key = f"{a.device.type}:{str(a.dtype)[6:]}"
        if key not in self._ready:
            if a.device.type not in ("cpu", "cuda"):
                return None
            self._engine.set_cost(key, _stored_cost(self._stored, a.device.type, a.dtype) if self._stored else _cost(a.device.type, a.dtype))
            self._ready.add(key)
        return self._engine.auto_matmul(a, b)

    def clear(self) -> None:
        """Forget everything in memory. The store is untouched."""
        self._engine.clear()

    def forget(self, data: Tensor) -> int:
        """Delete every stored file derived from any row of `data`, or from `data` as a whole. Returns the number deleted."""
        return self._engine.forget(data)

    def clear_store(self) -> None:
        self._engine.clear_store()

    @property
    def last_plan(self):
        return self._engine.last_plan

    @property
    def stats(self) -> dict:
        return {**self._engine.stats, "stored_bytes": self._engine.stored_bytes, "stored_results": self._engine.stored_count,
                **self._engine.store_stats}


def auto(**options) -> Session:
    return Session(**options)


# ---- one handler per kind of operation ------------------------------------------------------------
# Each runs the operation, then tells the engine how the result relates to the inputs.

def _tracked(out) -> bool:
    return _matrix(out) and not out.requires_grad


def _matmul(s: Session, func, args, kw):
    if not kw and len(args) == 2:
        a, b = args
        if type(a) in _PLAIN and _matrix(b):
            out = None
            if _matrix(a):
                out = s._product(a, b)
            elif a.ndim > 2 and a.dtype == b.dtype and a.is_contiguous() and a.shape[-1] == b.shape[0]:
                out = s._product(a.view(-1, a.shape[-1]), b)
                out = None if out is None else out.view(*a.shape[:-1], b.shape[1])
            if out is not None:
                if a.ndim == 2:
                    s._engine.note_product(out, a, b)  # stored or not, it may still be a low-rank update of something
                return out
            # A product with a small inner dimension is a low-rank matrix; larger ones carry no usable structure.
    out = func(*args, **kw)
    if not kw and len(args) == 2 and _tracked(out) and args[0].ndim == 2 and args[1].ndim == 2:
        s._engine.note_product(out, *args)
    return out


def _rmatmul(s, func, args, kw):
    return _matmul(s, lambda a, b: torch.matmul(a, b), (args[1], args[0]), kw) if type(args[1]) in _PLAIN else func(*args, **kw)


def _linear(s: Session, func, args, kw):
    x, w, b = (*args, *[None] * (3 - len(args)))[:3]
    x, w, b = kw.get("input", x), kw.get("weight", w), kw.get("bias", b)
    if type(x) in _PLAIN and _matrix(w) and x.ndim >= 2 and x.dtype == w.dtype and x.is_contiguous() \
            and not (torch.is_grad_enabled() and b is not None and b.requires_grad):
        out = s._product(x if x.ndim == 2 else x.view(-1, x.shape[-1]), w.t())
        if out is not None:
            out = out if x.ndim == 2 else out.view(*x.shape[:-1], w.shape[0])
            return out if b is None else out.add_(b)
    return func(*args, **kw)


def _additive(sign: float, inplace: bool, swap: bool = False):
    def h(s: Session, func, args, kw):
        if len(args) != 2 or set(kw) - {"alpha"} or not isinstance(kw.get("alpha", 1), (int, float)):
            return func(*args, **kw)
        a, b = args if not swap else args[::-1]
        c = sign * kw.get("alpha", 1)
        eng = s._engine
        if _matrix(a) and _matrix(b) and a.shape == b.shape:
            ea, eb = eng.describe(a), eng.describe(b)
            out = func(*args, **kw)
            if ea is not None and eb is not None and _tracked(out):
                eng.note_combine(out, ea, 1.0, eb, c)
            return out
        v = None
        if _matrix(a):
            v = _vector(b, a)
        elif _matrix(b) and sign > 0 and not inplace:
            a, b = b, a
            v = _vector(b, a)
        if v is None:
            return func(*args, **kw)
        ea = eng.describe(a)
        out = func(*args, **kw)
        if ea is not None and _tracked(out):
            eng.note_affine(out, ea, None, c * v)
        return out
    return h


def _scaling(divide: bool):
    def h(s: Session, func, args, kw):
        if kw or len(args) != 2:
            return func(*args, **kw)
        a, b = args
        if not _matrix(a) and _matrix(b) and not divide:
            a, b = b, a
        number = isinstance(b, (int, float)) and not isinstance(b, bool)
        if not _matrix(a) or not (number and b != 0 or (v := _vector(b, a)) is not None):
            return func(*args, **kw)
        ea = s._engine.describe(a)
        out = func(*args, **kw)
        if ea is not None and _tracked(out):
            if number:
                s._engine.note_combine(out, ea, 1 / b if divide else float(b), None, 0.0)
            else:
                s._engine.note_affine(out, ea, 1 / v if divide else v, None)
        return out
    return h


def _neg(s: Session, func, args, kw):
    out = func(*args, **kw)
    if _tracked(out) and (e := s._engine.describe(args[0])) is not None:
        s._engine.note_combine(out, e, -1.0, None, 0.0)
    return out


def _copy(s: Session, func, args, kw):
    a = args[0] if args else None
    if not _matrix(a):
        return func(*args, **kw)
    e = s._engine.describe(a)
    out = func(*args, **kw)
    if e is not None and out is not a and _tracked(out) and out.shape == a.shape and out.dtype == a.dtype and out.device == a.device:
        s._engine.note_copy(out, e)
    elif s._stored and e is not None and _tracked(out) and out.dtype == a.dtype and out.device != a.device:
        s._engine.note_moved(out, e)
    return out


def _select(s: Session, x: Tensor, index, out):
    if _tracked(out) and out.shape[1] == x.shape[1]:
        if not isinstance(index, Tensor):
            index = torch.as_tensor(index)
        if index.ndim == 1 and index.dtype in (torch.int64, torch.int32, torch.bool):
            s._engine.note_select(out, s._engine.describe(x), index)
    return out


def _getitem(s: Session, func, args, kw):
    x, key = args
    if not _matrix(x):
        return func(*args, **kw)
    if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], slice) and key[1] == slice(None):
        key = key[0]
    if isinstance(key, slice):  # a view: the engine relates it to x by its position in the same storage
        s._engine.touch(x)
        return func(*args, **kw)
    out = func(*args, **kw)
    if isinstance(key, Tensor) or isinstance(key, (list, range)) or type(key).__name__ == "ndarray":
        return _select(s, x, key, out)
    return out


def _index_select(s: Session, func, args, kw):
    out = func(*args, **kw)
    names = dict(zip(("input", "dim", "index"), args)) | kw
    if _matrix(names.get("input")) and names.get("dim") in (0, -2):
        return _select(s, names["input"], names["index"], out)
    return out


def _cat(s: Session, func, args, kw):
    out = func(*args, **kw)
    dim = args[1] if len(args) > 1 else kw.get("dim", kw.get("axis", 0))
    ts = args[0] if args else kw.get("tensors", ())
    if dim in (0, -2) and _tracked(out) and len(ts) <= 512 and all(type(t) in _PLAIN and t.ndim == 2 for t in ts):
        s._engine.note_cat(out, [s._engine.describe(t) for t in ts])
    return out


def _views(s: Session, func, args, kw):
    if args and _matrix(args[0]):
        s._engine.touch(args[0])
    return func(*args, **kw)


def _exposes(s: Session, func, args, kw):
    """The caller is about to hold memory whose writes PyTorch will not count."""
    if args and type(args[0]) in _PLAIN:
        s._engine.distrust(args[0])
    return func(*args, **kw)


def _table() -> dict:
    out = {}

    def add(handler, *names):
        for n in names:
            for space in (torch, Tensor, torch.linalg):
                f = getattr(space, n, None)
                if f is not None:
                    out[f] = handler
    add(_matmul, "matmul", "mm", "__matmul__")
    add(_rmatmul, "__rmatmul__")
    add(_linear, "_none")
    out[torch.nn.functional.linear] = _linear
    add(_additive(1.0, False), "add", "__add__", "__radd__")
    add(_additive(1.0, True), "add_", "__iadd__")
    add(_additive(-1.0, False), "sub", "subtract", "__sub__")
    add(_additive(-1.0, True), "sub_", "subtract_", "__isub__")
    add(_additive(-1.0, False, swap=True), "__rsub__")
    add(_scaling(False), "mul", "multiply", "__mul__", "__rmul__", "mul_", "multiply_", "__imul__")
    add(_scaling(True), "div", "divide", "true_divide", "__truediv__", "div_", "divide_", "true_divide_", "__itruediv__", "__div__", "__idiv__")
    add(_neg, "neg", "negative", "__neg__")
    add(_copy, "clone", "contiguous", "asarray", "to", "cpu", "cuda", "float", "double", "type")
    add(_getitem, "__getitem__")
    add(_index_select, "index_select")
    add(_cat, "cat", "concat", "concatenate", "vstack", "row_stack")
    add(_views, "narrow", "split", "chunk", "tensor_split", "vsplit", "unbind")
    add(_exposes, "__dlpack__", "untyped_storage", "storage", "data_ptr", "numpy", "__array__")
    out[Tensor.data.__get__] = _exposes
    return out


_HANDLERS = _table()

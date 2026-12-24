try:
    import torch  # noqa: F401  loads the libraries _core links against

    from .runtime import Fabric, LowRank, Matrix  # noqa: F401
    from .auto import Session, auto  # noqa: F401
    from ._core import EngineError  # noqa: F401
except ImportError as e:  # benchmarks from EXP-01 do not need the engine
    if "_core" not in str(e):
        raise

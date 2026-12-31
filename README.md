# ComputeFabric

[![CI](https://github.com/Aryanvirpsu/computefabric/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryanvirpsu/computefabric/actions/workflows/ci.yml)

Research into deriving new results from past computations instead of recomputing them.

**Status:** EXP-04A is finished: programs can now derive results from what earlier, finished programs left on disk. It works, but it
rarely saves time. The recommendation is **STOP**; read [the report](reports/exp04a/REPORT.md).
Earlier: [EXP-03](reports/exp03/REPORT.md), [EXP-02](reports/exp02/REPORT.md), [EXP-01](reports/exp01/REPORT.md).

```python
import computefabric

with computefabric.auto() as cf:             # watches this thread's PyTorch calls
    g1 = x.T @ x                             # computed and remembered
    g2 = x[mask].T @ x[mask]                 # from g1 minus the missing rows, if that is faster and accurate
cf.last_plan.kind                            # "native", "exact", "blocks", "rows" or "synthesis"
```

To keep results between programs, name a directory. It will hold copies of your data, unencrypted:

```python
with computefabric.auto(store="history") as cf:
    ...
```

Relationships can also be declared by hand:

```python
from computefabric import Fabric

fab = Fabric()
fab.calibrate("cuda")                        # measure this machine once
X, W = fab.matrix(x), fab.matrix(w)
y = X @ W                                    # computed and remembered
z = X @ (W + fab.low_rank(u, v))             # W + u vᵀ, from the stored result if that is faster and accurate
fab.last_plan.kind                           # "native", "exact", "append" or "synthesis"
```

Do not write to tensors through `.data` aliases made before a session; see [Limitations](docs/LIMITATIONS.md).

## Run it

Needs [uv](https://docs.astral.sh/uv/) and a C++20 compiler (tested with Visual Studio Build Tools on Windows). Run
benchmarks on AC power, one at a time.

```
uv sync
uv run python native/build.py                                        # about 1 minute
uv run pytest -q
uv run python -m experiments.exp02.micro --device cpu --reps 9
uv run python -m experiments.exp02.micro --device cuda
uv run python -m experiments.exp02.workloads --sections adapters strength growing ridge csepass --reps 7
uv run python -m experiments.exp02.workloads --sections ridge --device cpu --reps 5
```

EXP-03 and EXP-04A commands are listed at the end of their reports.

The workloads use torchvision's AlexNet and torchaudio's wav2vec 2.0 checkpoints from `~/.cache/torch/hub/checkpoints`, and
Windows' speech synthesiser. EXP-01 commands are unchanged:

```
uv run python -m experiments.exp01.synthetic --threads 8 --sizes 512 1024 2048
uv run python -m experiments.exp01.realistic --threads 8 --reps 9
```

## Docs

[Architecture](docs/ARCHITECTURE.md) · [Research](docs/RESEARCH.md) · [Roadmap](docs/ROADMAP.md) ·
[Limitations](docs/LIMITATIONS.md) · [Experiments](docs/EXPERIMENTS.md) · [Decisions](docs/DECISIONS.md)

## License

[MIT](LICENSE)

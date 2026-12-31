"""Build src/computefabric/_core.pyd:  uv run python native/build.py"""
import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
flags = ["/std:c++20", "/O2", "/GL-", "/W3", "/EHsc"] if os.name == "nt" else ["-std=c++20", "-O3", "-Wall"]

# CppExtension, not CUDAExtension: the engine only calls PyTorch operators, which pick the device
# themselves, so no CUDA toolkit is needed to build it.
setup(
    name="computefabric-core",
    packages=[],
    ext_modules=[CppExtension("computefabric._core", ["native/engine.cpp", "native/discover.cpp", "native/history.cpp", "native/store.cpp", "native/sha256.cpp", "native/bindings.cpp"],
                              include_dirs=[str(ROOT / "native")], extra_compile_args=flags)],
    cmdclass={"build_ext": BuildExtension},
    script_args=["build_ext", "--build-lib", "src", "--build-temp", "build"],
)

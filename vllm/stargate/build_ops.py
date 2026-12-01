#!/usr/bin/env python3
"""Build standalone Stargate Merlin extensions:
  1. `vllm/stargate/_stargate_merlin_ops.so`  (sm_86 CUDA ops via nvcc)
  2. `vllm/stargate/_stargate_cpu_cold_moe.so` (Zen-3 AVX2 CPU cold-expert op via g++)

Compiles ONLY our tiny standalone C++/CUDA sources (~20-30s total). Never
rebuilds vLLM's full C++ wheel.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSRC = HERE / "csrc"
CUDA_SRC = CSRC / "stargate_ops.cu"
CPU_SRC = CSRC / "cpu_cold_moe.cpp"
CUDA_BUILD_DIR = CSRC / "_build"
CPU_BUILD_DIR = CSRC / "_build_cpu"
CUDA_OUT_SO = HERE / "_stargate_merlin_ops.so"
CPU_OUT_SO = HERE / "_stargate_cpu_cold_moe.so"


def main() -> int:
    # Auto-detect bundled CUDA 13 toolkit in Merlin venv (use sys.prefix, not resolved symlink!).
    venv_cu13 = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
        / "cu13"
    )
    if venv_cu13.is_dir():
        os.environ["CUDA_HOME"] = str(venv_cu13)
        os.environ["PATH"] = f"{venv_cu13 / 'bin'}:{os.environ.get('PATH', '')}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

    from torch.utils.cpp_extension import load

    CUDA_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cuda_mod = load(
        name="_stargate_merlin_ops",
        sources=[str(CUDA_SRC)],
        extra_include_paths=[str(CSRC)],
        build_directory=str(CUDA_BUILD_DIR),
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_86,code=sm_86",
            "-std=c++20",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=True,
    )
    cuda_built = Path(cuda_mod.__file__)
    shutil.copy2(cuda_built, CUDA_OUT_SO)
    print(
        f"[OK] Built standalone sm_86 extension -> {CUDA_OUT_SO} "
        f"({CUDA_OUT_SO.stat().st_size / 1024:.1f} KiB)"
    )

    CPU_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cpu_mod = load(
        name="_stargate_cpu_cold_moe",
        sources=[str(CPU_SRC)],
        extra_include_paths=[str(CSRC)],
        build_directory=str(CPU_BUILD_DIR),
        extra_cflags=[
            "-O3",
            "-march=znver3",
            "-mavx2",
            "-mfma",
            "-std=c++20",
            "-pthread",
        ],
        extra_ldflags=["-pthread"],
        with_cuda=False,
        verbose=True,
    )
    cpu_built = Path(cpu_mod.__file__)
    shutil.copy2(cpu_built, CPU_OUT_SO)
    print(
        f"[OK] Built standalone Zen-3 AVX2 extension -> {CPU_OUT_SO} "
        f"({CPU_OUT_SO.stat().st_size / 1024:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

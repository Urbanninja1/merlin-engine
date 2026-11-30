#!/usr/bin/env python3
"""Build standalone sm_86 CUDA extension `vllm/stargate/_stargate_merlin_ops.so`.

Compiles ONLY `vllm/stargate/csrc/stargate_ops.cu` for RTX 3090 (`sm_86`) using
the Merlin venv's CUDA 13.0 toolchain (~15-25 seconds). Never rebuilds vLLM C++.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "csrc" / "stargate_ops.cu"
BUILD_DIR = HERE / "csrc" / "_build"
OUT_SO = HERE / "_stargate_merlin_ops.so"


def main() -> int:
    # Auto-detect bundled CUDA 13 toolkit in Merlin venv (use sys.prefix, not resolved symlink!).
    venv_cu13 = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia" / "cu13"
    if venv_cu13.is_dir():
        os.environ["CUDA_HOME"] = str(venv_cu13)
        os.environ["PATH"] = f"{venv_cu13 / 'bin'}:{os.environ.get('PATH', '')}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

    from torch.utils.cpp_extension import load

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    mod = load(
        name="_stargate_merlin_ops",
        sources=[str(SRC)],
        build_directory=str(BUILD_DIR),
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_86,code=sm_86",
            "-std=c++20",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=True,
    )
    built = Path(mod.__file__)
    shutil.copy2(built, OUT_SO)
    print(f"[OK] Built standalone sm_86 extension -> {OUT_SO} ({OUT_SO.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

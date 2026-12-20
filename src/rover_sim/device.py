"""Accelerator selection for PyTorch and JAX.

`torch_device()` picks CUDA (NVIDIA, or AMD via ROCm builds), then Apple MPS,
then DirectML (any DX12 GPU on Windows, if `torch-directml` is installed),
then CPU. Override with the env var BOGIE_DEVICE (e.g. "cpu", "cuda:1").

`jax_backend()` reports what JAX will run on (gpu/tpu/cpu). JAX picks its
backend at import; install `jax[cuda12]` on Linux + NVIDIA for GPU.
"""

from __future__ import annotations

import os
from functools import lru_cache


@lru_cache(maxsize=None)
def torch_device():
    import torch

    forced = os.environ.get("BOGIE_DEVICE")
    if forced:
        if forced == "dml":
            import torch_directml  # type: ignore

            return torch_directml.device()
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    try:
        import torch_directml  # type: ignore

        return torch_directml.device()
    except Exception:  # noqa: BLE001 - optional backend
        pass
    return torch.device("cpu")


def jax_backend() -> str:
    try:
        import jax

        return jax.default_backend()
    except Exception:  # noqa: BLE001
        return "unavailable"


def describe() -> dict:
    import platform

    out = {"platform": platform.platform(), "jax": jax_backend()}
    try:
        import torch

        d = torch_device()
        out.update(torch=torch.__version__, torch_device=str(d), cuda=torch.cuda.is_available())
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        out["torch"] = f"unavailable: {e}"
    return out

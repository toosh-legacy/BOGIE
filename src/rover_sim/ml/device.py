"""Accelerator selection for PyTorch and JAX.

`torch_device()` picks CUDA (NVIDIA, or AMD via ROCm builds), then Apple MPS,
then CPU. Override with the env var BOGIE_DEVICE (e.g. "cpu", "cuda:1", "dml").

DirectML (any DX12 GPU on Windows, e.g. AMD/Intel integrated graphics) is
opt-in with BOGIE_DEVICE=dml: on a Radeon 860M it was 9x slower than 16 CPU
cores for the default surrogate and only broke even on wide models
(runs/summaries/bench_gpu.json), so it is never picked automatically.

`jax_backend()` reports what JAX will run on (gpu/tpu/cpu). JAX picks its
backend at import; install `jax[cuda12]` on Linux + NVIDIA for GPU.
"""

from __future__ import annotations

import os
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@cache
def torch_device() -> torch.device:
    """PyTorch device: ``BOGIE_DEVICE`` if set (``dml`` = DirectML), else CUDA/ROCm, then MPS, then CPU."""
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
    return torch.device("cpu")


def jax_backend() -> str:
    """JAX default backend name (gpu/tpu/cpu), or ``unavailable`` if JAX is not installed."""
    try:
        import jax

        return jax.default_backend()
    except Exception:  # noqa: BLE001
        return "unavailable"


def describe() -> dict:
    """Platform, JAX backend and PyTorch device details, for recording in benchmark outputs."""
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

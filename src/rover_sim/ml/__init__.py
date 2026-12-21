"""Learned models: datasets, MLP and graph surrogates, conformal calibration, generative CVAE.

``dataset``, ``calibration`` and ``device`` are NumPy-only; the model modules import
PyTorch at module level (``pip install -e .[ml]``). ``device`` picks the accelerator.
"""

__all__ = ["calibration", "dataset", "device", "generative", "gnn", "surrogate"]

"""Reproducibility helpers."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy's legacy global RNG and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - also covers third-party code using the global RNG
    torch.manual_seed(seed)


def make_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """A dedicated torch generator, independent of the global RNG state."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator

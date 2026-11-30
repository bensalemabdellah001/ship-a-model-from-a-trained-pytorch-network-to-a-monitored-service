"""Global RNG seeding."""

import random

import numpy as np
import torch


def set_seed(seed):
    """Seed Python's random, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

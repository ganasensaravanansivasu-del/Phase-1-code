"""Select the DeepXDE PyTorch backend and seed the RNGs.

Import this module before the rest of the project.
"""

import os
import random

os.environ.setdefault("DDE_BACKEND", "pytorch")

import numpy as np
import torch

import deepxde as dde  # noqa: E402

from config import RANDOM_SEED


def configure_runtime(seed=RANDOM_SEED):
    """Seed NumPy / PyTorch / DeepXDE and report the active device."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dde.config.set_random_seed(seed)
    device = torch.get_default_device()
    print(f"Device: {device}")
    return dde

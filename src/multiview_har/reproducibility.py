"""Random seeds and deterministic execution (protocol, section 7).

For a given seed, the same architecture starts from the same initial weights and sees the mini-batches in the
same order, whatever its input variables: runs are then paired by seed (protocol, section 5.5).
"""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch (CPU and CUDA) generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_determinism(enabled: bool = True) -> None:
    """Request deterministic algorithms (warnings instead of errors when an operation has no deterministic version).

    On GPU, cuBLAS needs CUBLAS_WORKSPACE_CONFIG before its first use; any remaining non-determinism is
    documented with the results (protocol, section 7).
    """
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = enabled
    torch.backends.cudnn.benchmark = not enabled
    torch.use_deterministic_algorithms(enabled, warn_only=True)


def make_generator(seed: int) -> torch.Generator:
    """Dedicated generator for the shuffling of the training loader (independent of model initialisation)."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and random in DataLoader worker processes from the PyTorch worker seed."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

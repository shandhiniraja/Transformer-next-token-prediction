"""Small helper functions: paths, seeding, device selection."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

# All paths are built from this file's location, so the project works no matter
# which directory you launch Python from (and on Windows, macOS and Linux).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def ensure_dirs() -> None:
    """Create the data/models/outputs folders if they do not exist."""
    for folder in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Use a GPU if one happens to be available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

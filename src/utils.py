# ============================================================
# Utility Functions
# ============================================================
# This file contains helper functions that can be used
# in train.py, evaluate.py, inference.py, etc.

import os
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Neural network training has random parts:
    - random weight initialization
    - data shuffling
    - some GPU operations

    By setting seeds, we make experiments more repeatable.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_dir(path: str) -> None:
    """
    Create a directory if it does not exist.
    """
    os.makedirs(path, exist_ok=True)


def calculate_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Calculate classification accuracy.

    Args:
        logits: raw model outputs with shape [batch_size, num_classes]
        labels: true class labels with shape [batch_size]

    Returns:
        accuracy as a float between 0 and 1
    """
    preds = logits.argmax(dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    accuracy = correct / total
    return accuracy
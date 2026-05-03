# ============================================================
# Dataset and DataLoader
# ============================================================
# This file is responsible only for:
# - defining transformations
# - downloading/loading MNIST dataset
# - creating train and test DataLoaders

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from config import BATCH_SIZE, DATA_DIR


def get_mnist_loaders():
    """
    Create and return train and test DataLoaders for MNIST.

    Returns:
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
    """

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader
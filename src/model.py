# ============================================================
# CNN Model for MNIST
# ============================================================
# This file contains only the neural network architecture.

import torch
import torch.nn as nn


class MNISTCNN(nn.Module):
    """
    A simple Convolutional Neural Network for MNIST classification.

    Input shape:
        [batch_size, 1, 28, 28]

    Output shape:
        [batch_size, 10]
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # Input: [batch_size, 1, 28, 28]
            # Output: [batch_size, 8, 28, 28]
            nn.Conv2d(
                in_channels=1,
                out_channels=8,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Input: [batch_size, 8, 28, 28]
            # Output: [batch_size, 8, 14, 14]
            nn.MaxPool2d(kernel_size=2),

            # Input: [batch_size, 8, 14, 14]
            # Output: [batch_size, 16, 14, 14]
            nn.Conv2d(
                in_channels=8,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Input: [batch_size, 16, 14, 14]
            # Output: [batch_size, 16, 7, 7]
            nn.MaxPool2d(kernel_size=2)
        )

        self.classifier = nn.Sequential(
            # Input: [batch_size, 16, 7, 7]
            # Output: [batch_size, 16 * 7 * 7]
            nn.Flatten(),

            # Input: [batch_size, 784]
            # Output: [batch_size, 10]
            nn.Linear(16 * 7 * 7, 10)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: input images with shape [batch_size, 1, 28, 28]

        Returns:
            logits with shape [batch_size, 10]
        """
        x = self.features(x)
        x = self.classifier(x)
        return x
# ============================================================
# Evaluation Script
# ============================================================
# This file loads the saved model and evaluates it on test data.

import torch
import torch.nn as nn

from config import MODEL_PATH
from dataset import get_mnist_loaders
from model import MNISTCNN


def evaluate(model, test_loader, criterion, device):
    """
    Evaluate the model on test data.
    """

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size

            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return average_loss, accuracy


def main():
    """
    Main evaluation pipeline.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    _, test_loader = get_mnist_loaders()

    model = MNISTCNN().to(device)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    criterion = nn.CrossEntropyLoss()

    test_loss, test_acc = evaluate(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
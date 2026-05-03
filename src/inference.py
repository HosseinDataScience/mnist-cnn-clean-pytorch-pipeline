# ============================================================
# Inference Script
# ============================================================
# This file loads the saved model and predicts one test image.

import random
import torch
import matplotlib.pyplot as plt

from torchvision import datasets, transforms

from config import DATA_DIR, MODEL_PATH, SEED
from model import MNISTCNN
from utils import set_seed


def main():
    """
    Main inference pipeline.
    """

    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.ToTensor()

    test_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    model = MNISTCNN().to(device)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    model.eval()

    random_index = random.randint(0, len(test_dataset) - 1)

    image, true_label = test_dataset[random_index]

    input_tensor = image.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        predicted_label = logits.argmax(dim=1).item()

    print(f"Sample index: {random_index}")
    print(f"True Label: {true_label}")
    print(f"Predicted Label: {predicted_label}")

    plt.imshow(image.squeeze(0), cmap="gray")
    plt.title(f"True: {true_label} | Predicted: {predicted_label}")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
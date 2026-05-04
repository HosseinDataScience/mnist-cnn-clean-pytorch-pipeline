# MNIST CNN Classifier - Phase 1

## Project Status

Phase 1 completed.

This project is a clean PyTorch implementation of a Convolutional Neural Network classifier for the MNIST dataset.

The main goal of this project is not to achieve state-of-the-art accuracy.  
The main goal is to convert a simple educational training script into a clean, reproducible, modular, and trackable machine learning project.

## What This Project Demonstrates

- PyTorch Dataset and DataLoader usage
- Image transformation with torchvision
- CNN model definition using `nn.Module`
- Training loop implementation
- Evaluation loop implementation
- Model saving with `torch.save`
- Model loading with `load_state_dict`
- Single-image inference
- Training history tracking
- Loss and accuracy curve generation
- Basic ML project structure
- Environment reproducibility with `requirements.txt`
- Clean version control setup with `.gitignore`

## Project Structure

```text
mnist_cnn_project/
│
├── data/                  # Ignored by Git - downloaded dataset
├── models/                # Ignored by Git - saved trained models
├── outputs/               # Ignored by Git - generated outputs
│   └── plots/             # Ignored by Git - generated training curves
│
├── src/
│   ├── config.py          # Project configuration
│   ├── dataset.py         # Dataset and DataLoader creation
│   ├── model.py           # CNN model definition
│   ├── train.py           # Training pipeline and plot generation
│   ├── evaluate.py        # Evaluation pipeline for saved model
│   ├── inference.py       # Single-image inference pipeline
│   └── utils.py           # Utility functions
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Model Architecture

Input:

```text
[batch_size, 1, 28, 28]
```

Architecture:

```text
Conv2d(1 → 8) → ReLU → MaxPool2d
Conv2d(8 → 16) → ReLU → MaxPool2d
Flatten
Linear(16 * 7 * 7 → 10)
```

Output:

```text
[batch_size, 10]
```

The output values are raw logits.  
They are passed directly to `CrossEntropyLoss`.

## Current Result

Latest run:

```text
Device: CPU

Epochs: 5

Final Train Loss: 0.0544
Final Train Accuracy: 0.9835

Final Test Loss: 0.0499
Final Test Accuracy: 0.9844
```

## Generated Outputs

After training, the project generates training curves inside:

```text
outputs/plots/
```

Generated files:

```text
loss_curve.png
accuracy_curve.png
```

These files are not committed to GitHub because `outputs/` is ignored by `.gitignore`.

## How to Create Virtual Environment

```cmd
python -m venv .venv
.venv\Scripts\activate
```

## How to Install Requirements

```cmd
pip install -r requirements.txt
```

## How to Train

```cmd
python src\train.py
```

## How to Evaluate

```cmd
python src\evaluate.py
```

## How to Run Inference

```cmd
python src\inference.py
```

## Completed Phases

- Phase 0: Clean PyTorch MNIST training/evaluation/inference pipeline
- Phase 1: Training history tracking and loss/accuracy curve generation

## Future Improvements

- Phase 2: Add confusion matrix
- Phase 3: Add wrong prediction visualization
- Phase 4: Add basic error analysis
- Phase 5: Adapt the same structure to Fashion-MNIST
- Phase 6: Move to CIFAR-10 classification
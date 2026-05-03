# MNIST CNN Classifier - Phase 0

## Project Status

Phase 0 completed.

This project is a clean PyTorch implementation of a Convolutional Neural Network classifier for the MNIST dataset.

The main goal of this phase is not to achieve state-of-the-art accuracy.  
The main goal is to convert a simple educational training script into a clean, reproducible, and modular machine learning project.

## What This Project Demonstrates

- PyTorch Dataset and DataLoader usage
- Image transformation with torchvision
- CNN model definition using `nn.Module`
- Training loop implementation
- Evaluation loop implementation
- Model saving with `torch.save`
- Model loading with `load_state_dict`
- Single-image inference
- Basic ML project structure
- Environment reproducibility with `requirements.txt`
- Clean version control setup with `.gitignore`

## Project Structure

```text
mnist_cnn_project/
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── utils.py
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

## Current Result

Add your final test accuracy here after training.

Example:

```text
Test Accuracy: 0.9840
```

## Future Improvements

This repository is planned to be improved in later phases:

- Phase 1: Save training and evaluation history
- Phase 2: Plot loss and accuracy curves
- Phase 3: Add confusion matrix
- Phase 4: Add wrong prediction visualization
- Phase 5: Add basic error analysis
- Phase 6: Adapt the same structure to Fashion-MNIST
- Phase 7: Move to CIFAR-10 classification
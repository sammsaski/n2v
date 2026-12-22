"""Train the convolutional MNIST classifier of the extended tutorial on a convolutional network (optional).

The trained model is shipped as models/mnist_cnn_classifier.pth, so the tutorial does not need this script. Run it
to train the model again: it downloads MNIST into outputs/mnist/ beside this script (ignored by git), trains the
architecture of mnist.py for 10 epochs, and overwrites models/mnist_cnn_classifier.pth. It needs torchvision and a
network connection.

Architecture: Conv2d(1, 8, 3, padding=1) -> ReLU -> AvgPool2d(2, 2) ->
              Conv2d(8, 16, 3, padding=1) -> ReLU -> AvgPool2d(2, 2) ->
              Flatten -> Linear(7*7*16, 10)

The model uses average pooling instead of max pooling. Average pooling is a linear map, so n2v's rule for it maps
one set to one set; the exact rule of max pooling can split a set into several.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from mnist import CNNMnistClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "outputs", "mnist")
MODEL_PATH = os.path.join(HERE, "models", "mnist_cnn_classifier.pth")


def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def test_epoch(model, loader, device):
    """Evaluate on test set."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100. * correct / total
    return accuracy


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- Load MNIST Dataset ---
    print("\nLoading MNIST dataset...")

    # ToTensor scales the pixel values to [0, 1]; the tutorial steps scale them the same way.
    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = datasets.MNIST(
        root=DATA_DIR, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=DATA_DIR, train=False, download=True, transform=transform
    )

    batch_size = 128
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # --- Define and Train CNN Model ---
    model = CNNMnistClassifier().to(device)
    print(f"\n{model}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 10

    print("\nTraining...\n")

    test_accuracies = []
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_acc = test_epoch(model, test_loader, device)
        test_accuracies.append(test_acc)

        print(f"Epoch [{epoch+1}/{num_epochs}]  "
              f"Loss: {train_loss:.4f}  "
              f"Train: {train_acc:.2f}%  "
              f"Test: {test_acc:.2f}%")

    print(f"\nFinal test accuracy: {test_accuracies[-1]:.2f}%")

    # --- Save Model ---
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'test_accuracy': test_accuracies[-1],
        'architecture': 'CNN: Conv(8)-AvgPool-Conv(16)-AvgPool-FC(10)',
    }, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")
    print("\nThe extended tutorial verifies this model: python extended_convolutional_network.py")

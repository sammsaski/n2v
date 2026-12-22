"""The MNIST material of tutorial steps 4 and 5: two trained classifiers, ten test images, and the robustness
property of one image.

Both classifiers were trained by train_fc.py and train_cnn.py and are shipped in models/, so nothing is trained or
downloaded here. The images are ten MNIST test images, one per digit, read from data/mnist_test_samples.npz, with
pixel values scaled to [0, 1] as in training.
"""

import os

import numpy as np
import torch
import torch.nn as nn

import n2v

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
SAMPLES = os.path.join(HERE, "data", "mnist_test_samples.npz")
NUM_CLASSES = 10


class FCMnistClassifier(nn.Module):
    """A fully connected classifier: 784 pixels, two hidden layers of 30 ReLU neurons, 10 class scores."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 30),
            nn.ReLU(),
            nn.Linear(30, 30),
            nn.ReLU(),
            nn.Linear(30, 10),
        )

    def forward(self, x):
        return self.network(x)


class CNNMnistClassifier(nn.Module):
    """A convolutional classifier: two blocks of a 3x3 convolution, a ReLU and a 2x2 average pooling, then one
    linear layer from the 7x7x16 features to 10 class scores."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),    # 1x28x28 -> 8x28x28
            nn.ReLU(),
            nn.AvgPool2d(2, 2),                           # -> 8x14x14
            nn.Conv2d(8, 16, kernel_size=3, padding=1),   # -> 16x14x14
            nn.ReLU(),
            nn.AvgPool2d(2, 2),                           # -> 16x7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(7 * 7 * 16, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _load(model, file_name):
    """Load the trained weights of `file_name` into `model` and return it in evaluation mode."""
    checkpoint = torch.load(os.path.join(MODELS, file_name), map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def load_fc_model():
    """The trained fully connected classifier, in evaluation mode."""
    return _load(FCMnistClassifier(), "mnist_fc_classifier.pth")


def load_cnn_model():
    """The trained convolutional classifier, in evaluation mode."""
    return _load(CNNMnistClassifier(), "mnist_cnn_classifier.pth")


def load_images():
    """The ten test images as an array (10, 28, 28) of values in [0, 1], and their labels (10,)."""
    samples = np.load(SAMPLES)
    return samples["images"].astype(np.float64) / 255.0, samples["labels"].astype(int)


def predict(model, image):
    """The class that `model` gives `image`: an array (28, 28), or its 784 entries flat."""
    with torch.no_grad():
        scores = model(torch.as_tensor(image, dtype=torch.float32).reshape(1, 1, 28, 28))
    return int(scores.argmax())


# [box]
def perturbation_box(image, radius):
    """The lower and the upper image of the box around `image`: every pixel may move by up to `radius` (an
    L-infinity ball), and stays inside the pixel range [0, 1]."""
    return np.clip(image - radius, 0.0, 1.0), np.clip(image + radius, 0.0, 1.0)
# [box-end]


# [property]
def robustness_property(image, label, radius):
    """The property "every image of the box around `image` gets the class `label`", as an n2v.Spec.

    A HalfSpace G y <= g describes UNSAFE outputs. An output is unsafe when another class j scores at least as
    high as `label`: y[label] - y[j] <= 0. There is one such HalfSpace per other class, and a list of HalfSpaces
    is unsafe where one of them holds.
    """
    unsafe = []
    for j in range(NUM_CLASSES):
        if j != label:
            row = np.zeros((1, NUM_CLASSES))
            row[0, label], row[0, j] = 1.0, -1.0
            unsafe.append(n2v.HalfSpace(row, np.array([0.0])))
    lower, upper = perturbation_box(image, radius)
    return n2v.Spec.from_box(lower, upper, unsafe)
# [property-end]


# [margins]
def lowest_margins(result, label):
    """For each class j other than `label`, a lower bound of y[label] - y[j] over every output set of `result`.

    Returns a dict from j to its bound. When every bound is above 0, no output of the sets is unsafe.
    """
    others = [j for j in range(NUM_CLASSES) if j != label]
    differences = np.zeros((len(others), NUM_CLASSES))
    differences[:, label] = 1.0
    differences[np.arange(len(others)), others] = -1.0
    lows = [output_set.affine_map(differences).bounds()[0] for output_set in result]
    return dict(zip(others, np.min(lows, axis=0)))
# [margins-end]

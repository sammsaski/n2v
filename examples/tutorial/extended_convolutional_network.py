"""Extended tutorial: a convolutional network.

The network is the convolutional MNIST classifier of mnist.py, with two blocks of a convolution, a ReLU and an
average pooling, then one linear layer. The pipeline is the one of steps 1 to 4 of the tutorial: load the network,
define the specification and verify it with n2v.verify. The one change is the set representation. The input set of
the reach stage is an ImageStar, a star whose center and generators are images of shape (height, width, channels), so
that the rules of convolution and pooling can work on it. The second half of the script builds this set by hand and
looks at its reach set. The specification is the robustness specification of step 4.

Run: python extended_convolutional_network.py [--save-dir DIR]
The figure goes to DIR, or to outputs/ beside this script.
"""

import argparse
import os

import matplotlib.colors
import numpy as np

import n2v
from mnist import NUM_CLASSES, load_cnn_model, load_images, lowest_margins, predict, robustness_property
from plotting import COLORS, TEXT, new_axes, save

IMAGE = 3       # the test image of a 3, as in step 4
RADIUS = 0.01   # L-infinity radius, in pixel values


def section(title):
    """Print the title of a part of the output."""
    print(f"\n== {title} ==")


def draw_ranges(low, high, label, radius, save_dir):
    """The range of each class score over the output sets, with the lowest score of the true class marked."""
    fig, ax = new_axes(xlabel="class", ylabel="score", figsize=(6.4, 3.9))
    classes = np.arange(NUM_CLASSES)
    light_orange = [channel + (1 - channel) * 0.65 for channel in matplotlib.colors.to_rgb(COLORS["approx"])]
    ax.bar(classes, high - low, bottom=low, width=0.55, color=light_orange, edgecolor=COLORS["approx"],
           linewidth=1.2, label=f"range of the score (approx method, radius {radius})")
    ax.bar([label], [high[label] - low[label]], bottom=[low[label]], width=0.55, color=COLORS["approx"],
           edgecolor=TEXT, linewidth=1.4)
    ax.axhline(low[label], color=TEXT, linestyle="--", linewidth=1.0,
               label=f"lowest score of the true class {label}")
    ax.set_xticks(classes, [f"{j}\n(true)" if j == label else str(j) for j in classes])
    ax.set_ylim(low.min() - 1.0, high.max() + 1.0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False)
    return save(fig, save_dir, "output_ranges.svg")


# [image-star]
def image_star(spec):
    """The input set of a specification over one 28 x 28 image with one channel, as an ImageStar.

    A specification keeps its bounds flat, row after row. An ImageStar takes them as arrays of shape (height, width,
    channels).
    """
    region = spec.regions[0]
    return n2v.ImageStar.from_bounds(region.lb.reshape(28, 28, 1), region.ub.reshape(28, 28, 1))
# [image-star-end]


def main():
    parser = argparse.ArgumentParser(description="Extended tutorial: a convolutional network.")
    parser.add_argument("--save-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                        help="folder for the figure")
    save_dir = parser.parse_args().save_dir

    section("The neural network")
    # [load]
    model = load_cnn_model()
    images, labels = load_images()
    image, label = images[IMAGE], int(labels[IMAGE])
    net = n2v.NeuralNetwork(model, input_size=(1, 28, 28))
    print(net)
    print(f"The test image shows a {label}, and the model predicts {predict(model, image)}.")
    # [load-end]

    section("The specification")
    # [specification]
    spec = robustness_property(image, label, RADIUS)
    region = spec.regions[0]
    print("number of inputs:", region.lb.size)
    print(f"pixel values between {region.lb.min():g} and {region.ub.max():g}, each within {RADIUS} of the image")
    # [specification-end]

    section("Verifying the specification")
    # [verify]
    result = n2v.verify(net, spec)
    print(result)
    # [verify-end]

    section("A larger radius")
    # [larger]
    larger = n2v.verify(net, robustness_property(image, label, 0.02))
    print(larger)
    print(f"The counterexample is classified as {predict(model, larger.counterexample.x)}.")
    # [larger-end]

    section("The input set of the reach stage")
    # [input-set]
    input_set = image_star(spec)
    print(input_set)
    # [input-set-end]

    section("The reach set")
    # [reach]
    reached = n2v.reach(net, input_set, "approx")
    print(reached.record)
    print(reached)
    # [reach-end]

    section("The property on the reach set")
    # [check]
    low, high = reached.bounds()
    for j in range(NUM_CLASSES):
        print(f"class {j}: score in [{low[j]:7.3f}, {high[j]:7.3f}]{'  <- true class' if j == label else ''}")
    margins = lowest_margins(reached, label)
    for j, bound in margins.items():
        print(f"lower bound of y[{label}] - y[{j}]: {bound:7.3f}")
    print("every bound above 0:", min(margins.values()) > 0)
    # [check-end]
    draw_ranges(low, high, label, RADIUS, save_dir)


if __name__ == "__main__":
    main()

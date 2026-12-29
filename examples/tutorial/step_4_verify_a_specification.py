"""Step 4 of the tutorial: verify a specification of a classifier.

The network is the fully connected MNIST classifier of mnist.py: 784 pixels, two hidden layers of 30 ReLU neurons,
10 class scores. The specification is the robustness of one test image: every image within L-infinity distance
`radius` of it gets the same class. The script verifies it with n2v.verify at four radii: UNSAT (proved) at two of
them and SAT (with a counterexample) at the other two. Then it picks weaker methods, which answer UNKNOWN at two
radii, and settles these UNKNOWNs, one with the exact method and one with a stronger search for a counterexample.

Run: python step_4_verify_a_specification.py [--save-dir DIR]
Figures go to DIR, or to outputs/ beside this script.
"""

import argparse
import os

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np

import n2v
from mnist import load_fc_model, load_images, lowest_margins, perturbation_box, predict, robustness_property
from plotting import COLORS, TEXT, new_axes, save

IMAGE = 3                          # the test image of a 3 (index 18 of the MNIST test set)
RADII = (0.01, 0.015, 0.02, 0.03)  # L-infinity radii, in pixel values


def section(title):
    """Print the title of a part of the output."""
    print(f"\n== {title} ==")


def draw_counterexample(image, label, counterexample, found_class, radius, save_dir):
    """The test image, the counterexample and their difference, side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    panels = [(image, f"test image\nmodel says {label}", "gray_r", 0.0, 1.0),
              (counterexample, f"counterexample\nmodel says {found_class}", "gray_r", 0.0, 1.0),
              (counterexample - image, "difference\n(counterexample - test image)", "RdBu_r", -radius, radius)]
    for ax, (picture, title, colormap, low, high) in zip(axes, panels):
        shown = ax.imshow(picture, cmap=colormap, vmin=low, vmax=high)
        ax.set_title(title, color=TEXT, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(shown, cax=axes[2].inset_axes([1.05, 0.0, 0.06, 1.0]))
    return save(fig, save_dir, "counterexample.png")


def draw_margins(margins, label, radius, save_dir):
    """For each other class j, the lower bound of y[label] - y[j] over the approximate and over the exact sets."""
    others = list(margins["approx"])
    fig, ax = new_axes(xlabel="other class j", ylabel=f"lower bound of $y_{label} - y_j$", figsize=(6.4, 4.0))
    light_red = [channel + (1 - channel) * 0.9 for channel in matplotlib.colors.to_rgb(COLORS["unsafe"])]
    ax.axhspan(-1.5, 0, color=light_red, linewidth=0)
    ax.axhline(0, color=COLORS["unsafe"], linewidth=1.0)
    ax.text(-0.45, -0.75, f"unsafe side: class j scores at least as high as class {label}",
            color=COLORS["unsafe"], ha="left", va="center", fontsize=9)
    positions = np.arange(len(others))
    for shift, method in ((-0.2, "approx"), (0.2, "exact")):
        values = np.array([margins[method][j] for j in others])
        ax.bar(positions + shift, values, width=0.4, color=COLORS[method], label=f"{method} method")
        lowest = int(np.argmin(values))
        ax.annotate(f"{values[lowest]:.2f}", (positions[lowest] + shift, values[lowest]),
                    xytext=(0, 3 if values[lowest] > 0 else -11), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(positions, [str(j) for j in others])
    ax.set_xlim(-0.6, len(others) - 0.4)
    ax.set_ylim(-1.5, max(max(m.values()) for m in margins.values()) + 0.8)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
              title=f"output sets of the input box of radius {radius}", title_fontsize=9, alignment="left")
    return save(fig, save_dir, "margins.svg")


def main():
    parser = argparse.ArgumentParser(description="Step 4 of the tutorial: verify a specification.")
    parser.add_argument("--save-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                        help="folder for the figures")
    save_dir = parser.parse_args().save_dir

    section("The network and the image")
    # [load]
    model = load_fc_model()
    images, labels = load_images()
    image, label = images[IMAGE], int(labels[IMAGE])
    net = n2v.NeuralNetwork(model)
    print(net)
    print(f"The test image shows a {label}, and the model predicts {predict(model, image)}.")
    # [load-end]

    section("n2v.verify at four radii")
    # [verify]
    results = {}
    for radius in RADII:
        spec = robustness_property(image, label, radius)
        results[radius] = n2v.verify(net, spec)
        print(f"radius {radius}: {results[radius]}")
    # [verify-end]

    section("The counterexample")
    # [counterexample]
    found = results[0.03].counterexample
    adversarial = found.x.reshape(28, 28)
    print(f"largest pixel change: {np.max(np.abs(adversarial - image)):.4f}")
    print(f"scores at the counterexample: {np.round(found.y, 2)}")
    print(f"the model classifies the counterexample as {predict(model, adversarial)}")
    # [counterexample-end]
    draw_counterexample(image, label, adversarial, predict(model, adversarial), 0.03, save_dir)

    section("Two radii with weaker methods")
    # [unknown]
    weaker = (n2v.FalsifyConfig(method="random+pgd"), "approx")
    for radius in (0.015, 0.02):
        result = n2v.verify(net, robustness_property(image, label, radius), methods=weaker)
        print(f"radius {radius}: {result}")
    # [unknown-end]

    section("Radius 0.015 with the exact stage")
    # [exact]
    spec = robustness_property(image, label, 0.015)
    result = n2v.verify(net, spec, methods=("falsify", "approx", "exact"))
    print(result)
    # [exact-end]

    section("What the reach stages check")
    # [margins]
    lower, upper = perturbation_box(image, 0.015)
    input_set = n2v.Star.from_bounds(lower.reshape(-1), upper.reshape(-1))
    margins = {}
    for method in ("approx", "exact"):
        reach_result = n2v.reach(net, input_set, method)
        margins[method] = lowest_margins(reach_result, label)
        j = min(margins[method], key=margins[method].get)
        print(f"{method:<6}  output sets: {len(reach_result):>2}  lowest bound: {margins[method][j]:6.3f} "
              f"(class {j})  reach time: {reach_result.seconds:.2f} s")
    # [margins-end]
    draw_margins(margins, label, 0.015, save_dir)

    section("Searching at radius 0.02")
    # [search]
    spec = robustness_property(image, label, 0.02)
    searches = {
        "default (random+apgd)": n2v.FalsifyConfig(),
        "random": n2v.FalsifyConfig(method="random"),
        "pgd": n2v.FalsifyConfig(method="pgd"),
        "pgd, n_steps=200": n2v.FalsifyConfig(method="pgd", n_steps=200),
        "apgd": n2v.FalsifyConfig(method="apgd"),
        "square": n2v.FalsifyConfig(method="square"),
        "strong": n2v.FalsifyConfig(method="strong"),
    }
    for name, config in searches.items():
        searched = n2v.falsify(net, spec, config)
        print(f"{name:<21} {searched.verdict:<8} {searched.seconds:.2f} s")
    # [search-end]

    section("A stronger search inside n2v.verify")
    # [strong]
    result = n2v.verify(net, spec, methods=(n2v.FalsifyConfig(method="strong"), "split"))
    print(result)
    print(f"the model classifies the counterexample as {predict(model, result.counterexample.x)}")
    # [strong-end]


if __name__ == "__main__":
    main()

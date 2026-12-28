"""Verify a trained MNIST classifier under rotation, blur, a change of light and a patch.

The image is a 7 from the MNIST test set, and the network the convolutional classifier of the tutorial. The script
1. proves or refutes that the network still sees a 7, for ten kinds of perturbation;
2. searches the largest angle up to which every rotation is proved;
3. draws the perturbed images, and those that the network gets wrong.

Run (about half a minute on one machine):

    python examples/perturbations/rotate_blur_occlude.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tutorial"))
from mnist import SAMPLES, load_cnn_model  # noqa: E402

from n2v import perturbations  # noqa: E402

LABEL = 7


def questions(image):
    """What may happen to the image."""
    return [
        perturbations.Rotation(image, (-10, 10)),
        perturbations.Translation(image, (-2, 2), direction=(0, 1)),
        perturbations.Scaling(image, (0.8, 1.2)),
        perturbations.GaussianBlur(image, (0, 1.5)),
        perturbations.MotionBlur(image, 7, angle=45),
        perturbations.Brightness(image, (-0.2, 0.2)),
        perturbations.Contrast(image, (0.5, 1.5)),
        perturbations.Gamma(image, (0.5, 2)),
        perturbations.Haze(image, (0, 0.5)),
        perturbations.Occlusion(image, (3, 3), stride=2),
    ]


def largest_angle(net, image, step=1.0, limit=45.0):
    """The largest multiple of `step` for which every rotation by at most that angle is proved."""
    proved = 0.0
    while proved < limit:
        # Only the two new parts of the range are left to prove.
        parts = (proved, proved + step), (-proved - step, -proved)
        if not all(perturbations.Rotation(image, part).verify(net, LABEL, pieces=1).verdict == "UNSAT" for part in parts):
            break
        proved += step
    return proved


def draw(image, cases, answers, path):
    """One column per perturbation: its two ends, and the counterexample if there is one."""
    fig, axes = plt.subplots(3, len(cases), figsize=(1.1 * len(cases), 3.8))
    for column, (case, answer) in enumerate(zip(cases, answers)):
        if isinstance(case, perturbations.Occlusion):
            ends = [case.apply(case.positions[len(case.positions) // k], 1.0) for k in (3, 2)]
        else:
            ends = [case.apply(value) for value in case.range]
        for ax, picture in zip(axes[:, column], ends + [answer.image]):
            ax.axis("off")
            if picture is not None:
                ax.imshow(picture[0], cmap="gray", vmin=0, vmax=1)
        axes[0, column].set_title(type(case).__name__, fontsize=7)
    for ax, text in zip(axes[:, 0], ("one end", "other end", "wrong class")):
        ax.text(-0.1, 0.5, text, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=7)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"Figure: {path}")


def main():
    image = np.load(SAMPLES)["images"][LABEL][None] / 255.0        # (1, 28, 28), pixels in [0, 1]
    net = load_cnn_model()

    print(f"=== Is it still a {LABEL}? ===")
    cases, answers = questions(image), []
    for case in cases:
        answers.append(case.verify(net, LABEL))
        print(f"{case}\n    {answers[-1]}")

    print("\n=== How far can the image be turned? ===")
    print(f"Every rotation by at most {largest_angle(net, image):g} degrees is proved")

    print("\n=== The images ===")
    draw(image, cases, answers, os.path.join(HERE, "outputs", "perturbations.png"))


if __name__ == "__main__":
    main()

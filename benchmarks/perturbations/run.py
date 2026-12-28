"""Benchmark of n2v.perturbations on the two trained MNIST classifiers of the tutorial.

Each of the ten images, one per digit, goes through ten perturbations. The table counts the answers and gives the
median and the largest time of one answer. "Wrong" counts the proofs that a grid of 2000 values of the parameter (for
the patch, 20 random patches at each position) refutes; it must be 0.

Run (about a minute with 4 processes):

    python benchmarks/perturbations/run.py [--jobs 4]
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "tutorial"))
import mnist  # noqa: E402

from n2v import perturbations as P  # noqa: E402

KINDS = {
    "rotation, 10 degrees": lambda x: P.Rotation(x, (-10, 10)),
    "translation, 2 pixels": lambda x: P.Translation(x, (-2, 2)),
    "scaling, 0.8 to 1.2": lambda x: P.Scaling(x, (0.8, 1.2)),
    "Gaussian blur, sigma 1.5": lambda x: P.GaussianBlur(x, (0, 1.5)),
    "motion blur, 7 pixels": lambda x: P.MotionBlur(x, 7, angle=45),
    "brightness, 0.1": lambda x: P.Brightness(x, (-0.1, 0.1)),
    "contrast, 0.5 to 1.5": lambda x: P.Contrast(x, (0.5, 1.5)),
    "gamma, 0.5 to 2": lambda x: P.Gamma(x, (0.5, 2)),
    "haze, 0.2": lambda x: P.Haze(x, (0, 0.2)),
    "patch, 3 by 3": lambda x: P.Occlusion(x, (3, 3), stride=3),
}
NETWORKS = {"fully connected": mnist.load_fc_model, "convolutional": mnist.load_cnn_model}


def refuted(case, net, label):
    """Whether a concrete image of the perturbation leaves the class."""
    if isinstance(case, P.Occlusion):
        rng = np.random.default_rng(1)
        images = [case.apply(position, rng.uniform(0, 1, size=(1, *case.size)))
                  for position in case.positions for _ in range(20)]
    else:
        images = [case.apply(value) for value in np.linspace(*case.range, 2000)]
    with torch.no_grad():
        return bool(torch.any(net(torch.tensor(np.stack(images), dtype=torch.float32)).argmax(1) != label))


def row(network, kind):
    """One line of the table."""
    torch.set_num_threads(1)
    net, data = NETWORKS[network](), np.load(mnist.SAMPLES)
    verdicts, times, wrong = [], [], 0
    for image, label in zip(data["images"] / 255.0, data["labels"]):
        case = KINDS[kind](image[None])
        answer = case.verify(net, int(label))
        verdicts.append(answer.verdict)
        times.append(answer.seconds)
        wrong += answer.verdict == "UNSAT" and refuted(case, net, int(label))
    counts = " | ".join(str(verdicts.count(v)) for v in ("UNSAT", "SAT", "UNKNOWN"))
    return f"| {network} | {kind} | {counts} | {np.median(times):.1f} | {max(times):.1f} | {wrong} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=4, help="processes to use")
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        rows = [pool.submit(row, network, kind) for network in NETWORKS for kind in KINDS]
        print("| Network | Perturbation | UNSAT | SAT | UNKNOWN | Median time (s) | Longest (s) | Wrong |")
        print("|---|---|---|---|---|---|---|---|")
        for line in rows:
            print(line.result(), flush=True)


if __name__ == "__main__":
    main()

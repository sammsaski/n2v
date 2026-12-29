"""Extended tutorial: an ACAS Xu benchmark instance from an ONNX file and a VNN-LIB file.

Verifies two instances of the ACAS Xu benchmark, each given as an ONNX file (the network) and a VNN-LIB file (the
specification). Network 2_1 violates property 2, and the search finds a counterexample. Network 1_5 satisfies
property 3: the default stages prove it by splits, and the exact method proves it as well. Then the same instance piece by piece:
the network as n2v loads it and the specification as n2v reads it.

Run:
    python examples/tutorial/extended_acasxu_benchmark.py

The exact stage runs on up to 8 worker processes. The figure of the counterexample is written to --save-dir
(default: outputs/ beside this script).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime

import n2v
from plotting import COLORS, GRID, TEXT, save

# [files]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "acasxu")
NETWORK_1_5 = os.path.join(DATA, "ACASXU_run2a_1_5_batch_2000.onnx")
NETWORK_2_1 = os.path.join(DATA, "ACASXU_run2a_2_1_batch_2000.onnx")
PROPERTY_2 = os.path.join(DATA, "prop_2.vnnlib")
PROPERTY_3 = os.path.join(DATA, "prop_3.vnnlib")
ADVISORIES = ["clear of conflict", "weak left", "weak right", "strong left", "strong right"]
# [files-end]


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n=== {text} ===")


def style(ax):
    """Give a pair of axes the common look of the tutorial's figures."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_counterexample(region, counterexample, save_dir):
    """Draw the input box of the property with the counterexample in it, and the five scores at the counterexample."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.1, 1.0]})
    rows = np.arange(len(region.lb))
    for row in rows:
        left.plot([region.lb[row], region.ub[row]], [row, row], color=COLORS["input"], linewidth=7, alpha=0.35,
                  solid_capstyle="butt", label="input box of property 2" if row == 0 else None)
    left.plot(counterexample.x, rows, "o", color=COLORS["unsafe"], markersize=6, label="counterexample x")
    left.set_yticks(rows, [f"X_{row}" for row in rows])
    left.set_ylim(len(rows) - 0.4, -0.9)
    left.set_xlabel("input value (as the network reads it)")
    left.set_title("Input", color=TEXT, loc="left")
    left.legend(loc="lower right", fontsize=8.5, frameon=False)
    style(left)

    largest = int(np.argmax(counterexample.y))
    for row in rows:
        kind = "unsafe" if row == largest else "input"
        label = "largest score" if row == largest else ("other scores" if row == (largest + 1) % len(rows) else None)
        right.barh(row, counterexample.y[row], color=COLORS[kind], height=0.6, label=label)
    right.axvline(0.0, color="#9c9c9c", linewidth=0.8)
    right.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8.5, frameon=False)
    right.set_yticks(rows, [f"Y_{row} {name}" for row, name in zip(rows, ADVISORIES)])
    right.set_ylim(len(rows) - 0.4, -0.9)
    right.set_xlabel("score at x")
    right.set_title("Output", color=TEXT, loc="left")
    style(right)
    fig.tight_layout()
    return save(fig, save_dir, "counterexample.svg")


def main():
    parser = argparse.ArgumentParser(description="Extended tutorial: an ACAS Xu benchmark instance.")
    parser.add_argument("--save-dir", default=os.path.join(HERE, "outputs"), help="folder for the figure")
    args = parser.parse_args()

    heading("network 2_1, property 2, the default stages")
    # [verify-sat]
    answer = n2v.verify(NETWORK_2_1, PROPERTY_2)
    print(answer)
    # [verify-sat-end]

    heading("the counterexample")
    # [counterexample]
    counterexample = answer.counterexample
    print("x:", counterexample.x)
    print("y:", counterexample.y)
    print("largest score:", ADVISORIES[int(np.argmax(counterexample.y))])
    # [counterexample-end]

    heading("the counterexample, run by ONNX Runtime")
    # [onnxruntime]
    session = onnxruntime.InferenceSession(NETWORK_2_1, providers=["CPUExecutionProvider"])
    network_input = session.get_inputs()[0]
    print("input:", network_input.name, network_input.shape, network_input.type)
    x = counterexample.x.astype(np.float32).reshape(network_input.shape)
    y = session.run(None, {network_input.name: x})[0].ravel()
    print("y:", y)
    print("largest score:", ADVISORIES[int(np.argmax(y))])
    # [onnxruntime-end]

    heading("network 1_5, property 3, the default stages")
    # [verify-unsat]
    answer = n2v.verify(NETWORK_1_5, PROPERTY_3)
    print(answer)
    # [verify-unsat-end]

    heading("network 1_5, property 3, with an exact stage")
    # [verify-exact]
    exact = n2v.ReachConfig(method="exact", parallel=True, n_workers=min(8, os.cpu_count() or 1))
    answer = n2v.verify(NETWORK_1_5, PROPERTY_3, methods=("falsify", "approx", exact))
    print(answer)
    # [verify-exact-end]

    heading("the network as n2v loads it")
    # [load-network]
    net = n2v.NeuralNetwork.from_onnx(NETWORK_1_5)
    print(net)
    # [load-network-end]

    heading("the property as n2v reads it")
    # [load-property]
    prop = n2v.load_vnnlib(PROPERTY_3)
    spec = n2v.Spec.from_vnnlib(prop)
    print("input regions:", len(spec.regions))
    region = spec.regions[0]
    print("lower ends:", region.lb)
    print("upper ends:", region.ub)
    for group in region.unsafe:
        for halfspace in group:
            print("unsafe when G y <= g, with")
            print("G =")
            print(halfspace.G)
            print("g =", halfspace.g.ravel())
    # [load-property-end]

    heading("the pieces, verified")
    # [verify-pieces]
    print("every layer has an exact rule:", n2v.check_support(net, method="exact").supported)
    answer = n2v.verify(net, spec)
    print(answer)
    # [verify-pieces-end]

    region_2 = n2v.Spec.from_vnnlib(n2v.load_vnnlib(PROPERTY_2)).regions[0]
    path = draw_counterexample(region_2, counterexample, args.save_dir)
    print(f"\nfigure: {os.path.basename(path)}")


if __name__ == "__main__":
    main()

"""Probabilistic reachability with the conformal method, on a model that n2v can only call.

The model is a small PyTorch network (4 inputs, two hidden layers of 10 ReLU neurons, 3 outputs) hidden behind a plain
function from a batch of inputs to a batch of outputs, both NumPy arrays. The input region is the box [-0.5, 0.5]^4.
The script
1. computes a probabilistic box with n2v.conformal_reach on the function;
2. reads the result: its bounds, its coverage and confidence, the statement it carries, membership, an affine map of
   it, and what it refuses;
3. checks the coverage on fresh samples;
4. runs the same method through n2v.reach on the network itself, beside the exact and the approximate method, and
   compares the three results.

Run (about 10 seconds on one machine):

    python examples/probabilistic/conformal_reach.py
"""

import time

import numpy as np
import torch
import torch.nn as nn

import n2v


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n=== {text} ===")


def build_network():
    """4 inputs, two hidden layers of 10 ReLU neurons, 3 outputs; weights drawn with a fixed seed."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 10), nn.ReLU(), nn.Linear(10, 10), nn.ReLU(), nn.Linear(10, 3))
    return model.eval()


def as_function(network):
    """The network as a plain function: an array of inputs, one per row, to an array of outputs, one per row.

    The conformal method only calls the model, so any such function will do: a model of another framework, an
    ensemble, a remote service.
    """
    def model(inputs):
        with torch.no_grad():
            return network(torch.as_tensor(inputs, dtype=torch.float32)).numpy()
    return model


def print_bounds(lower, upper, indent="  "):
    """Print the interval of every output."""
    for k in range(len(lower)):
        print(f"{indent}output {k + 1} in [{lower[k]:.4f}, {upper[k]:.4f}]")


def main():
    network = build_network()
    model = as_function(network)
    lb = np.full(4, -0.5)
    ub = np.full(4, 0.5)
    input_box = n2v.Box(lb, ub)

    heading("The conformal method on a function")
    # The defaults are m=8000 and epsilon=0.001. Smaller values keep this run short; the surrogate is the default,
    # the clipping block. The seed fixes the samples, so every run gives the same box.
    config = n2v.ConformalReachConfig(m=1000, epsilon=0.01, seed=0)
    print(f"m={config.m} calibration samples, {config.training_samples} training samples, ell={config.ell}, "
          f"epsilon={config.epsilon}, surrogate={config.surrogate!r}")
    start = time.perf_counter()
    result = n2v.conformal_reach(model, input_box, config)
    print(f"{time.perf_counter() - start:.1f} seconds")

    heading("Reading the probabilistic box")
    print(result)
    lower, upper = result.bounds()
    print_bounds(lower, upper)
    coverage, confidence = result.get_guarantee()
    print(f"coverage {coverage}, confidence {confidence:.4f}")
    print(result.get_guarantee_string())

    center_output = model(np.zeros((1, 4)))[0]
    print(f"\nthe output of the center of the box, {np.round(center_output, 4)}, is in the box: "
          f"{result.contains(center_output)}")
    print(f"the point upper + 1 is in the box: {result.contains(upper + 1.0)}")

    # An affine map keeps the statement: here the difference output 1 - output 2.
    difference = result.affine_map(np.array([[1.0, -1.0, 0.0]]))
    low, high = difference.bounds()
    print(f"\noutput 1 - output 2 in [{low[0]:.4f}, {high[0]:.4f}], with the same statement: {difference}")

    print("\nA probabilistic box is not a Box, and a conversion to a sound set is refused:")
    print(f"  isinstance(result, n2v.Box) is {isinstance(result, n2v.Box)}")
    try:
        result.to_star()
    except n2v.UnsupportedError as refusal:
        print(f"  to_star() refused: {refusal}")

    heading("Checking the coverage on fresh samples")
    # The statement: with probability at least the confidence over the draw of the calibration samples, the output of
    # an input drawn uniformly from the input box lies in the probabilistic box with probability at least the
    # coverage. The check estimates that probability for this one box from fresh inputs.
    rng = np.random.default_rng(1)
    fresh_outputs = model(rng.uniform(lb, ub, size=(20000, 4)))
    inside = result.contains(fresh_outputs)
    print(f"{inside.sum()} of {len(inside)} fresh outputs lie in the box: a share of {inside.mean():.4f}, "
          f"against the stated coverage {result.coverage}")

    heading("The same method through n2v.reach, beside the exact and the approximate method")
    star = n2v.Star.from_bounds(lb, ub)
    exact = n2v.reach(network, star, "exact")
    approx = n2v.reach(network, star, "approx")
    start = time.perf_counter()
    conformal = n2v.reach(network, input_box, "conformal", config=config)
    conformal_seconds = time.perf_counter() - start
    same = np.array_equal(conformal.lb, result.lb) and np.array_equal(conformal.ub, result.ub)
    print(f"n2v.reach(network, box, 'conformal', config=config) gives the same box as the function run: {same}")

    exact_lower, exact_upper = exact.bounds()
    rows = [
        ("exact", f"{len(exact)} Star", exact.seconds, exact_lower, exact_upper, "holds every output"),
        ("approx", f"{len(approx)} Star", approx.seconds, *approx.bounds(), "holds every output"),
        ("conformal", "ProbabilisticBox", conformal_seconds, *conformal.bounds(),
         f"holds at least {conformal.coverage:.0%} of the outputs, with confidence {conformal.confidence:.4f}"),
    ]
    print(f"\n{'method':<10} {'result':<17} {'seconds':>7}   {'mean width':>10}   what the result states")
    for method, kind, seconds, low, high, statement in rows:
        print(f"{method:<10} {kind:<17} {seconds:7.2f}   {np.mean(high - low):10.4f}   {statement}")

    print(f"\n{'':<9} {'exact bounds':>18}   {'probabilistic box':>18}")
    for k in range(3):
        print(f"output {k + 1}  [{exact_lower[k]:7.4f}, {exact_upper[k]:7.4f}]   "
              f"[{conformal.lb[k, 0]:7.4f}, {conformal.ub[k, 0]:7.4f}]")
    ends_inside = int(np.sum(conformal.lb.ravel() > exact_lower) + np.sum(conformal.ub.ravel() < exact_upper))
    outside = int(np.sum(~conformal.contains(fresh_outputs)))
    print(f"\nThe probabilistic box ends inside the exact bounds at {ends_inside} of its 6 ends, and {outside} of the "
          f"{len(fresh_outputs)} fresh")
    print("outputs above lie outside it. The exact sets hold every output; the probabilistic box is not sound, and its")
    print("statement allows a share epsilon of the outputs outside.")


if __name__ == "__main__":
    main()

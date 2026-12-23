"""Cone LPs: the same bounds, faster, wherever outputs depend on few neurons.

    python benchmarks/cone_lp/run.py [--large]

Runs approximate star reachability and `bounds()` twice, over whole LPs and with
cone LPs, and compares every bound. n2v uses cone LPs on its own: nothing in the
calls below asks for them.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from n2v.nn import NeuralNetwork
from n2v.nn.graph_neural_network import GraphNeuralNetwork
from n2v.sets import GraphStar, ImageStar, Star
from n2v.utils import GCNLayerSpec, SAGELayerSpec, load_gnn_mat
from n2v.utils.predicate_cone import whole_lps


def grid_adjacency(side):
    """Adjacency matrix of a side x side grid graph."""
    path = np.eye(side, k=1) + np.eye(side, k=-1)
    return np.kron(path, np.eye(side)) + np.kron(np.eye(side), path)


def weights(*shape, k):
    """Reproducible weights; nnv's cone_lp_benchmark.m builds the same networks."""
    i = np.arange(1, np.prod(shape) + 1).reshape(shape, order='F')
    return np.cos(k + 1.7 * i ** 2) / 2


def gcn(side, F=4, eps=.05):
    """Two GCN layers on a grid graph, whose adjacency is normalised as usual with self-loops."""
    A = grid_adjacency(side) + np.eye(side ** 2)
    scale = 1 / np.sqrt(A.sum(1))
    net = GraphNeuralNetwork([GCNLayerSpec(weights(F, F, k=k), np.zeros(F)) for k in (1, 2)],
                             adjacency=A * scale * scale[:, None])
    X = weights(side ** 2, F, k=0)
    return net, GraphStar.from_bounds(X - eps, X + eps)


def sage(side, F=4, eps=.05):
    """Two GraphSAGE layers on a grid graph."""
    net = GraphNeuralNetwork([SAGELayerSpec(weights(F, F, k=k), weights(F, F, k=k + 1), np.zeros(F))
                              for k in (1, 3)], adjacency=grid_adjacency(side))
    X = weights(side ** 2, F, k=0)
    return net, GraphStar.from_bounds(X - eps, X + eps)


def power_flow(kind, buses=118, eps=.01):
    """Networks that predict the power flow of an IEEE bus system (bundled)."""
    fixtures = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "gnn"
    model = load_gnn_mat(fixtures / f"ieee{buses}_pf" / f"{kind}_pf_ieee{buses}.mat")
    X = model.X_test[0]
    return (GraphNeuralNetwork.from_model(model),
            GraphStar.from_bounds(X - eps, X + eps, adjacency=model.adjacency))


def cnn(size, activation=nn.ReLU, eps=.05, pool=False):
    """Three convolutions, with a stride or a max pool in the middle."""
    convs = [nn.Conv2d(1, 4, 3, padding=1), nn.Conv2d(4, 4, 3, padding=1, stride=1 if pool else 2),
             nn.Conv2d(4, 2, 3, padding=1)]
    for k, c in enumerate(convs):
        w = weights(3, 3, c.in_channels, c.out_channels, k=k + 1)
        c.weight.data = torch.tensor(w.transpose(3, 2, 0, 1), dtype=torch.float32)
        c.bias.data.zero_()
    layers = [convs[0], activation(), nn.MaxPool2d(2) if pool else convs[1]]
    layers += ([] if pool else [activation()]) + [convs[2], activation()]
    x = weights(size, size, 1, k=0)
    return (NeuralNetwork(nn.Sequential(*layers).eval()),
            ImageStar.from_bounds(x - eps, x + eps))


def dense(width, eps=.05):
    """A fully connected network, where every cone holds all variables: no speed-up is expected."""
    sizes = (20, width, width, 10)
    layers = []
    for k, (n, m) in enumerate(zip(sizes, sizes[1:])):
        linear = nn.Linear(n, m)
        linear.weight.data = torch.tensor(weights(m, n, k=k + 1) / 4, dtype=torch.float32)
        linear.bias.data.zero_()
        layers += [linear, nn.ReLU()]
    return (NeuralNetwork(nn.Sequential(*layers[:-1]).eval()),
            Star.from_bounds(-eps * np.ones(20), eps * np.ones(20)))


def timed(net, x):
    """Time of the reach and of the output bounds, those bounds, and the output set."""
    start = time.perf_counter()
    out = net.reach(x, method='approx')[0]
    lb, ub = out.bounds()
    return time.perf_counter() - start, np.array([lb, ub]).ravel(), out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--large", action="store_true", help="larger graphs and images (minutes)")
    big = p.parse_args().large
    cases = [
        ("GCN, grid graph", *gcn(16 if big else 9)),
        ("GraphSAGE, grid graph", *sage(16 if big else 9)),
        ("GCN, IEEE-118 grid", *power_flow("gcn")),
        ("GraphSAGE, IEEE-118 grid", *power_flow("sage")),
        ("GINE, IEEE-118 grid", *power_flow("gine_pretrain")) if big else
        ("GINE, IEEE-24 grid", *power_flow("gine_pretrain", 24)),
        ("CNN, ReLU", *cnn(24 if big else 14)),
        ("CNN, ReLU + max pool", *cnn(20 if big else 12, pool=True)),
        ("CNN, sigmoid", *cnn(14 if big else 8, nn.Sigmoid)),
        ("Dense, ReLU", *dense(100 if big else 60)),
    ]
    print(f"{'network':<26}{'outputs':>8}{'predicates':>11}{'whole LP (s)':>12}"
          f"{'cone LP (s)':>12}{'speed-up':>10}{'max. difference':>17}")
    same = True
    for name, net, x in cases:
        with whole_lps():
            slow, a, _ = timed(net, x)
        fast, b, out = timed(net, x)
        gap = np.abs(a - b).max()
        same &= gap < 1e-5
        print(f"{name:<26}{a.size // 2:>8}{out.num_generators:>11}{slow:>12.2f}{fast:>12.2f}"
              f"{slow / fast:>9.1f}x{gap:>17.1e}", flush=True)
    print("\nAll bounds agree." if same else "\nBOUNDS DIFFER.")
    raise SystemExit(not same)


if __name__ == "__main__":
    main()

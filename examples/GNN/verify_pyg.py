"""
Verify a PyTorch Geometric GNN directly with GraphNeuralNetwork.from_pyg.

Builds a small (untrained) two-layer GCN on a ring graph and converts it.
from_pyg compares the converted network with the model on random node
features and refuses a model whose forward computes another function. The
example then compares approx-star and exact reach under an L_inf
perturbation of the node features, and checks node-level local robustness
with verify-or-falsify, where a counterexample is replayed on the model.

Requires torch_geometric (pip install torch_geometric).

Usage:
    python examples/GNN/verify_pyg.py
"""

import numpy as np
import torch
from torch_geometric.nn import GCNConv

from n2v.nn import GraphNeuralNetwork
from n2v.sets import GraphStar


# [model]
class GCN(torch.nn.Module):
    def __init__(self, f_in, hidden, f_out):
        super().__init__()
        self.conv1 = GCNConv(f_in, hidden)
        self.conv2 = GCNConv(hidden, f_out)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))   # ReLU between layers only
        return self.conv2(x, edge_index)
# [model-end]


def main() -> None:
    torch.manual_seed(0)
    # [from-pyg]
    N, F = 8, 3
    ring = [(i, (i + 1) % N) for i in range(N)]
    edge_index = torch.tensor(ring + [(j, i) for i, j in ring]).T   # undirected
    model = GCN(F, 8, 2).double().eval()

    # relu_hidden/relu_output describe the activations in GCN.forward, and
    # from_pyg checks the converted network against the model itself.
    net = GraphNeuralNetwork.from_pyg(model, edge_index, num_nodes=N,
                                      relu_hidden=True, relu_output=False)
    print(net)
    # [from-pyg-end]
    X = np.random.default_rng(0).normal(size=(N, F))
    with torch.no_grad():
        Y = model(torch.as_tensor(X), edge_index).numpy()

    eps = 0.05
    gs = GraphStar.from_bounds(X - eps, X + eps)
    for method in ("approx", "exact"):
        sets = net.reach(gs, method=method)
        ranges = [s.bounds() for s in sets]
        lb = np.min([r[0] for r in ranges], axis=0)
        ub = np.max([r[1] for r in ranges], axis=0)
        print(f"{method:6s} reach: {len(sets):3d} set(s), max output width {np.max(ub - lb):.3f}")

    print(f"\nnode outputs within +/- delta of f(X) under eps = {eps}:")
    for delta in (0.15, 0.10):
        res = net.verify(X - eps, X + eps, Y - delta, Y + delta)
        msg = res.verdict
        if res.verdict == "SAT":
            y = res.counterexample.y.reshape(Y.shape)
            margin = float(np.max(np.abs(y - Y) - delta))
            msg += f" (counterexample violates the spec by {margin:.3f})"
        print(f"  delta = {delta:.2f}: {msg}")


if __name__ == "__main__":
    main()

# Graph neural networks

Two scripts on the verification of graph neural networks for node-level tasks. The node features vary inside a box, the box is mapped through the graph layers as a `GraphStar`, and a box on the outputs is checked on the reach set. Where the reach set leaves the answer open, a search looks for a counterexample.

The extended tutorial [A graph neural network](../../docs/getting-started/extended-tutorials/graph-neural-network.md) introduces the topic with the script `examples/tutorial/extended_graph_neural_network.py`. Read it first. The method is the one of Tumlin et al., "Reachability-Based Formal Verification of Graph Neural Networks with Node and Edge Features" (SAIV 2026), and the layer rules are compared with NNV in `tests/soundness/test_cross_tool_*.py`.

## The scripts

### `verify_pyg.py`: a model of PyTorch Geometric

```bash
pip install -e ".[gnn]"      # installs torch_geometric
python examples/GNN/verify_pyg.py
```

Builds a GCN with two layers on a ring graph and loads it with `GraphNeuralNetwork.from_pyg`. The script compares the reach sets of the approximate and the exact method, and verifies that the outputs of every node stay within a distance of the outputs of the unperturbed input.

### `verify_gnn.py`: a `.mat` checkpoint, with the reach set of single nodes

```bash
python examples/GNN/verify_gnn.py
python examples/GNN/verify_gnn.py --eps 0.01 --delta 0.05
python examples/GNN/verify_gnn.py --checkpoint MODEL.mat --targets 0 40 80
```

Loads a checkpoint and compares the network with the predictions that the file stores. The script then computes the reach set of the whole graph and of the k-hop subgraph of a few target nodes, verifies the robustness of each target node, verifies a specification that the model violates, and checks the bounds on sampled inputs. It defaults to the power-flow model of the tutorial and runs any GCN, SAGE or GINE checkpoint in the `.mat` format that `n2v/utils/gnn_loader.py` describes.

## Usage

```python
from n2v.nn import GraphNeuralNetwork
from n2v.sets import GraphStar

# from a PyTorch Geometric model (GCNConv, SAGEConv or GINEConv layers)
net = GraphNeuralNetwork.from_pyg(model, data.edge_index, data.num_nodes,
                                  edge_attr=data.edge_attr,  # GINEConv only
                                  relu_hidden=True, relu_output=False)
# or from a .mat checkpoint
net = GraphNeuralNetwork.from_mat("model.mat")
print(net)                                       # the layers with n2v's references

X = data.x.numpy()
res = net.verify(X - eps, X + eps, spec_lb, spec_ub)  # res.verdict is 'UNSAT', 'SAT' or 'UNKNOWN'
gs = GraphStar.from_bounds(X - eps, X + eps)
out = net.reach(gs)                              # a ReachResult of output GraphStars
per_node = net.reach_subgraph(gs, target_nodes)  # one result per node, on its k-hop subgraph
```

`relu_hidden` and `relu_output` state where the `forward` of the model applies a ReLU, since the layer modules of PyTorch Geometric hold no activation. `from_pyg` compares the network it built with the model on random inputs and refuses a model that computes another function.

## Supported

| Component | Methods | Notes |
| --- | --- | --- |
| `GCNConv` | approx, exact | normalized or raw adjacency, optional edge weights |
| `SAGEConv` | approx, exact | `aggr` mean or add, with or without root weight |
| `GINEConv` of PyTorch Geometric, and GIN with edge features of Hu et al. | approx | `nn` is `Linear`, `ReLU`, `Linear` |
| ReLU between layers | approx, exact | the exact rule returns a union of GraphStars |
| Sum and mean pooling over the nodes | approx, exact | `global_add_pool_star_exact`, `global_mean_pool_star_exact` of `n2v.nn.layer_ops` |
| k-hop subgraph reach | as on the whole graph | the bounds of a target node equal those on the whole graph |
| `verify` | | a box on the outputs over a box of node features, and a counterexample that the model confirms |

The exact method splits a set at every ReLU whose input can change sign, so the number of sets can grow exponentially with the number of such neurons. Use it on small graphs.

## Scope

- `GraphNeuralNetwork` covers node-level outputs. A graph-level model is composed from the layer rules, with the pooling rules at its end.
- The input set of `GraphNeuralNetwork` is over the node features. The rule of a GINE layer, `gine_star_approx`, also takes a set of edge features.
- The approximate ReLU rule bounds every neuron from the interval estimate of the set by default. With `relax_method` and `relax_factor`, `reach` bounds a share of the neurons by linear programs, which gives a tighter set.

## Components

- `n2v.GraphStar`: the set of node feature matrices (`n2v/sets/graph_star.py`)
- `n2v.nn.GraphNeuralNetwork`: the network with its graph (`reach`, `verify`, `reach_subgraph`)
- `n2v.nn.layer_ops.{gcn,sage,gine,global_add_pool,global_mean_pool}_reach`: the rule of each layer
- `n2v.utils.load_gnn_mat`, `n2v.utils.convert_pyg`: the loaders
- `n2v.utils.{gnn_verify,gnn_falsify,subgraph}`: the check of an output box, the search for a counterexample, the k-hop subgraph

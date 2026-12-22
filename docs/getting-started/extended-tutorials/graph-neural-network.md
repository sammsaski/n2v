# A graph neural network

This tutorial verifies a specification on a graph neural network, a network whose input is a graph with a feature vector on every node. The pipeline is the one of the main tutorial, which is to load the network, define the specification and verify it. Two things change. The network is an [`n2v.nn.GraphNeuralNetwork`](#n2v.nn.GraphNeuralNetwork), which holds the layers together with the graph they run on, and the input set is a GraphStar, a star whose center and generators are matrices with one row per node. The model and the specification come from the power-flow study of Tumlin et al. (2026), who introduced the GraphStar.

What you will learn:

- How to load a graph neural network and read the table of its layers.
- How to verify a specification over the node features with [`GraphNeuralNetwork.verify`](#n2v.nn.GraphNeuralNetwork.verify).
- What a GraphStar is, and how to compute its reach set with [`GraphNeuralNetwork.reach`](#n2v.nn.GraphNeuralNetwork.reach).
- How to compute the reach set of one node on the part of the graph that the node depends on.
- How to load a model of PyTorch Geometric.

## Run the script

```bash
python examples/tutorial/extended_graph_neural_network.py
```

The figure goes to an `outputs/` folder beside the script, or to the folder given with `--save-dir DIR`. The model is part of the repository.

## The neural network

A power grid is a graph. Its nodes are the buses, the points where generators and loads connect, and its edges are the transmission lines. The power-flow problem asks for the electrical state of every bus, given the power that is fed in and drawn. The model of this tutorial predicts that state for the IEEE 24-bus system.

Every bus has four features, which are its active power injection, its reactive power injection, its voltage magnitude and its bus type. Every line has two features, its conductance and its susceptance. For every bus the model returns four values, the generated active and reactive power, the voltage magnitude and the voltage angle. All values are normalized by constants that the checkpoint stores.

The model has three GINE layers (Hu et al., 2020) with 32 hidden features. A GINE layer sums, for every node, the features of its neighbors and a linear map of the features of the connecting edges, and passes each sum through two linear layers with a ReLU between them.

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [load]"
:end-before: "# [load-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_graph_neural_network/output.txt
:language: text
:class: output
:start-after: "== The neural network =="
:end-before: "== The graph and one input =="
```

[`load_gnn_mat`](#n2v.utils.load_gnn_mat) reads a checkpoint in the `.mat` format that NNV uses for graph neural networks. The file holds the weights, the graph and a few test inputs. `GraphNeuralNetwork.from_model` builds the network from it. The printed table lists the layers with the reference that n2v gives each one, as in [step 1](../tutorial/step-1-load-a-network.md), and the number of features of every node after the layer.

```{note}
A model of PyTorch Geometric loads without a checkpoint file. The section [A PyTorch Geometric model](#a-pytorch-geometric-model) shows how.
```

## The graph and one input

One input of the network is a node feature matrix with one row per bus. The script takes the first test input of the checkpoint.

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [input]"
:end-before: "# [input-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_graph_neural_network/output.txt
:language: text
:class: output
:start-after: "== The graph and one input =="
:end-before: "== Verifying the specification =="
```

The 92 edges are the 34 connections between buses, each in both directions, and one self-loop per bus, which lets a node read its own features. A load bus, of bus type 1, is a bus whose voltage is unknown before the power flow is solved, so its voltage is what the model has to predict. `evaluate` runs the network on one node feature matrix. Multiplied by the constant of the checkpoint, the predicted voltages are in per unit, the fraction of the nominal voltage.

## The specification

A grid operates safely while the voltage magnitude of every bus stays close to its nominal value. For the IEEE 24-bus system, Tumlin et al. (2026) use the range from 0.95 to 1.05 per unit. The power injections are measured or forecast quantities, so they are known only up to an error. The specification of this tutorial combines the two.

- **The input set**: every node feature matrix in which the active and the reactive power of every bus lie within a radius of the given value, with the other features unchanged.
- **The property**: the predicted voltage magnitude of every load bus lies in the safe range.

The unsafe region holds the outputs in which the voltage of at least one load bus is below 0.95 or above 1.05 per unit.

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [specification-function]"
:end-before: "# [specification-function-end]"
```

The specification is four arrays. The two input bounds have the shape of the node feature matrix, and the two output bounds have the shape of the output, both with one row per node. An infinite output bound leaves the entry free, so only the voltage column of the load buses is constrained. The radius is in the normalized units of the features.

## Verifying the specification

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [verify]"
:end-before: "# [verify-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_graph_neural_network/output.txt
:language: text
:class: output
:start-after: "== Verifying the specification =="
:end-before: "== A larger radius =="
```

The verdict is `UNSAT`. For every input of the box, the predicted voltage of every load bus stays in the safe range. The result is an [`n2v.VerifyResult`](#n2v.VerifyResult) as in [step 4](../tutorial/step-4-verify-a-specification.md), with one line per stage that ran. The `approx` stage computed the reach set of the box with the approximate method and found it free of the unsafe region.

`verify` takes these keyword arguments:

- `method` is the method of the reach stage, `'approx'` by default. `'exact'` is available for networks of GCN or SAGE layers.
- `target_nodes` restricts the output box to the listed nodes. Without it, every node is checked against its row of the output bounds.
- `falsify` controls the search for a counterexample, which runs when the reach stage leaves the specification open. It is on by default.
- `seed` fixes the random inputs of the search.

At the radius 0.01 the reach stage leaves the specification open, and the search finds a counterexample.

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [larger]"
:end-before: "# [larger-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_graph_neural_network/output.txt
:language: text
:class: output
:start-after: "== A larger radius =="
:end-before: "== The input set of the reach =="
```

The verdict is `SAT`. The counterexample is a node feature matrix of the box for which the network itself returns an unsafe output. `counterexample.x` is the flat input and `counterexample.y` the flat output, and reshaped to one row per node the output shows the voltage of bus 16 below 0.95 per unit.

The rest of this tutorial explains the set behind the reach stage and looks at the stage from the inside.

## Why a GraphStar

A layer of a graph neural network combines the features of each node with those of its neighbors. Written with matrices, it multiplies the node feature matrix $X \in \mathbb{R}^{N \times F}$, with one row per node, from the left by a matrix of the graph and from the right by a weight matrix.

The GraphStar (Tumlin et al., 2026) is the star set for node feature matrices. Its center and its generators are matrices of the shape of $X$,

$$\Theta = \{\, C + \alpha_1 V_1 + \dots + \alpha_m V_m \;:\; P\alpha \le q \,\},$$

with a center matrix $C$, generator matrices $V_1, \dots, V_m$, and the linear constraints of a star on the predicate variables $\alpha$. Every point of the set is a node feature matrix.

Keeping the rows is what makes the layers simple to map. Both products of a layer are linear, so a GraphStar is mapped through them exactly by applying the same two products to the center and to every generator, and the constraints stay as they are. A ReLU treats a GraphStar like a star, one value at a time, with the exact and the approximate rule of [step 3](../tutorial/step-3-exact-and-approximate.md). The chapter [Graph neural networks](../../overview/graph-neural-networks.md) of the theory section gives the rule of each layer type.

## Building a GraphStar

`verify` builds its GraphStar itself from the input bounds. To look at the reach set, the script builds the same set with [`n2v.GraphStar.from_bounds`](#n2v.GraphStar.from_bounds), which takes the lower and the upper node feature matrix.

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [input-set]"
:end-before: "# [input-set-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_graph_neural_network/output.txt
:language: text
:class: output
:start-after: "== The input set of the reach =="
:end-before: "== The reach set =="
```

A GraphStar built from bounds has one predicate variable for each entry whose two bounds differ. Here these are the two power features of the 24 buses, which gives 48 generators.

## Computing the reach set

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [reach]"
:end-before: "# [reach-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_graph_neural_network/output.txt
:language: text
:class: output
:start-after: "== The reach set =="
:end-before: "== The specification on the reach set =="
```

`reach` returns an [`n2v.ReachResult`](#n2v.ReachResult) with the record of the run, which reads as in [step 2](../tutorial/step-2-reachable-sets.md). Each GINE layer ran the rule `gine_star_approx`, with one set in and one set out. The sums over the neighbors and the linear layers of a GINE layer are mapped exactly, and its ReLUs are mapped with the approximate rule, so the closing line reports an over-approximation at all three layers. The result is one GraphStar over the 24 by 4 outputs.

`reach` takes the method as its second argument, `'approx'` by default, and the keyword arguments `relax_method` and `relax_factor` of the relaxed variants of the approximate ReLU rule, which [Reachability, layer by layer](../../overview/reachability.md#relu-approximately) explains.

## The specification on the reach set

The output set holds every output of the inputs of the box, so the specification holds when no output of the set is unsafe. The script reads the range of the voltage of each load bus from the bounds of the reach set.

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [voltage-ranges]"
:end-before: "# [voltage-ranges-end]"
```

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [check]"
:end-before: "# [check-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_graph_neural_network/output.txt
:language: text
:class: output
:start-after: "== The specification on the reach set =="
:end-before: "== The reach set of one node =="
```

A reach result returns its bounds as flat vectors, and its `output_shape` gives the shape with one row per node. Every range lies inside the safe range, which is the `UNSAT` that `verify` returned.

```{figure} ../../_generated/tutorial/extended_graph_neural_network/voltage_ranges.svg
:alt: Thirteen vertical bars, one per load bus, over a shaded band from 0.95 to 1.05 per unit. For the radius 0.001 each bar is a thin line inside the band. For the radius 0.01 the bars are longer, and those of buses 2, 4 and 16 reach below the band.

The range of the predicted voltage of each load bus over the reach set, for the two radii. The shaded band is the safe range. At the radius 0.001 every range lies inside it. At the radius 0.01 the ranges of buses 2, 4 and 16 reach below 0.95 per unit.
```

At the radius 0.01 three ranges leave the safe range. The reach set of the approximate method holds every output of the box and may hold further points, so a range that leaves the safe range proves nothing by itself. The stage therefore answered `UNKNOWN`, and the search settled the question with the counterexample at bus 16.

## The reach set of one node

A layer of a graph neural network passes information along one edge. After three layers, the output of a node depends only on the nodes within three hops of it. [`reach_subgraph`](#n2v.nn.GraphNeuralNetwork.reach_subgraph) uses this. For each target node it cuts the graph and the input set down to the neighborhood of the node and computes the reach set of this smaller network.

```{literalinclude} ../../../examples/tutorial/extended_graph_neural_network.py
:language: python
:start-after: "# [subgraph]"
:end-before: "# [subgraph-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_graph_neural_network/output.txt
:language: text
:class: output
:start-after: "== The reach set of one node =="
```

The method returns one result per target node. `n_sub_nodes` is the size of the neighborhood, and `target_bounds()` gives the bounds of the outputs of the target node. The voltage range of bus 2 equals the one read from the whole graph. On this small grid the neighborhood covers 19 of the 24 buses. On a large grid it is a small part of the graph, and Tumlin et al. (2026) report neighborhoods of 15 to 35 of the 118 buses of the IEEE 118-bus system.

## A PyTorch Geometric model

[`GraphNeuralNetwork.from_pyg`](#n2v.nn.GraphNeuralNetwork.from_pyg) builds the network from a model of PyTorch Geometric (Fey and Lenssen, 2019) with `GCNConv`, `SAGEConv` or `GINEConv` layers. It needs the optional package torch_geometric, which `pip install -e ".[gnn]"` installs. The example `examples/GNN/verify_pyg.py` defines a model with two `GCNConv` layers and loads it.

```{literalinclude} ../../../examples/GNN/verify_pyg.py
:language: python
:start-after: "# [model]"
:end-before: "# [model-end]"
```

```{literalinclude} ../../../examples/GNN/verify_pyg.py
:language: python
:start-after: "# [from-pyg]"
:end-before: "# [from-pyg-end]"
:dedent: 4
```

The conv layers hold the weights, and the ReLUs between them sit in the `forward` of the model. `relu_hidden` states that the model applies a ReLU after every layer but the last, and `relu_output` that it applies one after the last layer. `from_pyg` then runs the model and the network it built on four random inputs. It raises a `ModelError` when the outputs differ by more than 0.0001 relative to the largest output, so a `forward` that computes another function is caught at loading. A model whose `forward` takes other arguments than the node features and the edge list is passed with the argument `forward`.

`reach` and `verify` work as above. A counterexample of `verify` is confirmed on the PyTorch Geometric model itself, in the number type of its weights.

## Recap

- A graph neural network is an `n2v.nn.GraphNeuralNetwork`, loaded from a `.mat` checkpoint with `from_model` or from a PyTorch Geometric model with `from_pyg`.
- `net.verify(input_lb, input_ub, output_lb, output_ub)` verifies that the outputs stay in a box for every node feature matrix of an input box, and answers `SAT`, `UNSAT` or `UNKNOWN`.
- The input set of the reach is a GraphStar, a star whose center and generators are node feature matrices. Build one with `n2v.GraphStar.from_bounds(lower, upper)` and map it with `net.reach`.
- `net.reach_subgraph` computes the reach set of single nodes on their neighborhoods.

Related pages:

- [Graph neural networks](../../overview/graph-neural-networks.md) defines the layers, the GraphStar and the rules.
- [Set representations](../../overview/set-representations.md) defines the star.
- [What a result means](../../overview/what-a-result-means.md) states what each verdict promises.
- [How to read the record of a run](../../how-to/reachability/read-the-record-of-a-run.md) goes further on the record.
- In the glossary: [reachable set](../../reference/glossary.md#reachable-set), [record of the run](../../reference/glossary.md#record-of-the-run), [over-approximation](../../reference/glossary.md#over-approximation).

## References

- Tumlin, A.M., Wooding, B., Shao, Z., Manzanas Lopez, D., Derr, T., Johnson, T.T. "Reachability-Based Formal Verification of Graph Neural Networks with Node and Edge Features." *SAIV 2026*. [arXiv:2609.30079](https://arxiv.org/abs/2609.30079).
- Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V., Leskovec, J. "Strategies for Pre-training Graph Neural Networks." *ICLR 2020*. [arXiv:1905.12265](https://arxiv.org/abs/1905.12265).
- Fey, M., Lenssen, J.E. "Fast Graph Representation Learning with PyTorch Geometric." *ICLR 2019 Workshop on Representation Learning on Graphs and Manifolds*. [arXiv:1903.02428](https://arxiv.org/abs/1903.02428).

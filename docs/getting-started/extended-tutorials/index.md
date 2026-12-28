# Extended tutorials

The extended tutorials apply the pipeline of the [tutorial](../tutorial/index.md) to further cases. Each one has its own page and its own script, like a step of the tutorial, and each can be read on its own once you know steps 1 to 4.

| Tutorial | What it covers |
|---|---|
| [A convolutional network](convolutional-network.md) | The robustness specification of step 4 on a convolutional classifier, and the ImageStar that represents its input set. |
| [An ACAS Xu benchmark instance](acas-xu-benchmark.md) | Two instances of a standard benchmark, each given as an ONNX file and a VNN-LIB file, with an exact stage on several worker processes. |
| [Probabilistic reachability](probabilistic-reachability.md) | A box that holds most outputs of a model, with a stated coverage and confidence, computed from samples. |
| [A graph neural network](graph-neural-network.md) | A specification on the node features of a power-flow model, the GraphStar that represents its input set, and a model of PyTorch Geometric. |
| [Your own network](own-network.md) | A network from another domain, a cruise controller, from the first support check to three verdicts, a layer without a rule and a model that n2v can only call. |

The scripts are in the folder `examples/tutorial` of the repository, beside the scripts of the four steps, and run the same way.

```bash
python examples/tutorial/extended_convolutional_network.py
```

```{toctree}
:hidden:
:maxdepth: 1

convolutional-network
acas-xu-benchmark
probabilistic-reachability
graph-neural-network
own-network
```

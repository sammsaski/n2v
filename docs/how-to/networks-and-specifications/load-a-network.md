# How to load a network

This guide hands n2v a PyTorch model or an ONNX file and reads the table that n2v prints for it.

## A PyTorch model

Wrap the model in [`n2v.NeuralNetwork`](#n2v.NeuralNetwork) and print it. The model here is the tiny network of the tutorial.

```python
import torch
import torch.nn as nn

import n2v

model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
    model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
    model[0].bias.zero_()
    model[2].bias.zero_()
model.eval()

net = n2v.NeuralNetwork(model)
print(net)
```

```text
NeuralNetwork: 3 layers, weights float32
  ref       layer   reads
  Linear_1  Linear  input
  ReLU_2    ReLU    Linear_1
  Linear_3  Linear  ReLU_2
```

The first line gives the number of layers and the number type of the weights. Below it comes one row per layer, in the order of the graph:

- `ref` is the [layer reference](../../reference/glossary.md#layer-reference), the type of the layer and its position, counted from 1. The record of a run, the report of `n2v.check_support` and the `layer_methods` option name a layer by its reference.
- `layer` is the type of the layer. A function or method that the forward of the model calls, such as `torch.flatten` or `x.view`, gets a row of its own, with the name of the call as its type (`flatten`, `view`).
- `reads` names the layers whose output the layer takes. `input` is the input of the network. A layer that joins two branches lists both.

The functions of n2v (`n2v.reach`, `n2v.verify`, `n2v.check_support`) also take the PyTorch model itself. A `NeuralNetwork` traces the model with `torch.fx` once and keeps the graph, so the references it prints are those of every run, and it carries the input size.

## Give the input size

With the input size, without the batch axis, the table gains the output shape of every layer:

```python
net = n2v.NeuralNetwork(model, input_size=(2,))
print(net)
```

```text
NeuralNetwork: 3 layers, weights float32, input (2,)
  ref       layer   output shape  reads
  Linear_1  Linear  (1, 3)        input
  ReLU_2    ReLU    (1, 3)        Linear_1
  Linear_3  Linear  (1, 2)        ReLU_2
```

The model runs once on zeros of that size, and a size that the model does not take is refused with a `ValueError`. Give the input size for a network that reads images, in the layout the model takes, such as `n2v.NeuralNetwork(cnn, input_size=(1, 28, 28))` for a grayscale 28 by 28 image. `n2v.verify` searches for counterexamples with inputs of this shape. Without it the search feeds flat vectors, which a convolution does not take.

## An ONNX file

Load the file with `n2v.NeuralNetwork.from_onnx`. The path is relative to the root of the repository. The file is one of the ACAS Xu networks shipped with the tutorial.

```python
acas = n2v.NeuralNetwork.from_onnx("examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx")
print(acas)
```

```text
NeuralNetwork: 22 layers, weights float32
  ref        layer    output shape  reads
  Sub_1      Sub      (1, 1, 1, 5)  input
  Flatten_2  Flatten  (1, 5)        Sub_1
  MatMul_3   MatMul   (1, 50)       Flatten_2
  Add_4      Add      (1, 50)       MatMul_3
  ReLU_5     ReLU     (1, 50)       Add_4
  MatMul_6   MatMul   (1, 50)       ReLU_5
  Add_7      Add      (1, 50)       MatMul_6
  ReLU_8     ReLU     (1, 50)       Add_7
  MatMul_9   MatMul   (1, 50)       ReLU_8
  Add_10     Add      (1, 50)       MatMul_9
  ReLU_11    ReLU     (1, 50)       Add_10
  MatMul_12  MatMul   (1, 50)       ReLU_11
  Add_13     Add      (1, 50)       MatMul_12
  ReLU_14    ReLU     (1, 50)       Add_13
  MatMul_15  MatMul   (1, 50)       ReLU_14
  Add_16     Add      (1, 50)       MatMul_15
  ReLU_17    ReLU     (1, 50)       Add_16
  MatMul_18  MatMul   (1, 50)       ReLU_17
  Add_19     Add      (1, 50)       MatMul_18
  ReLU_20    ReLU     (1, 50)       Add_19
  MatMul_21  MatMul   (1, 5)        ReLU_20
  Add_22     Add      (1, 5)        MatMul_21
```

The layers carry the names of the ONNX operations (`Sub`, `MatMul`, `Add`). The table has an output shape column because the file declares the shape of its input, here `(1, 1, 1, 5)`. `n2v.verify` also takes the path of an ONNX file in place of a model and loads it the same way.

## What the ONNX load checks

`from_onnx` reads the file with `n2v.utils.load_onnx`, which returns a PyTorch module, and wraps that module. On the way it takes five steps.

1. It checks the file with the checker of the `onnx` package.
2. It refuses a node that the converter is known to read as another operation than the file states, with an `UnsupportedError` that names the node.
3. It converts the graph to a PyTorch module. Before the conversion, two steps change the graph without changing its function. A subgraph that only computes shapes is folded to constants, with the batch axis fixed to 1, and quantize and dequantize nodes over constants are folded into the weights. A file of an opset that the converter has no rule for is converted to opset 13 first.
4. It sets the module to evaluation mode and keeps the input shape and number type that the file declares. The record of a run states that number type as the ONNX input type.
5. It compares the module with ONNX Runtime on 4 random inputs, drawn uniformly from $[-1, 1)$ in the shape and number type that the file declares (an open axis taken as 1). A module whose outputs differ from those of ONNX Runtime by more than $10^{-4}$ is refused. The difference is divided by the largest absolute output of ONNX Runtime where that exceeds 1. A file that ONNX Runtime cannot run, or whose input is not a floating-point tensor, is refused with an `UnsupportedError`.

The comparison of step 5 can be switched off for a file that ONNX Runtime cannot run:

```python
acas = n2v.NeuralNetwork.from_onnx(
    "examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx", check_onnxruntime=False)
```

A verdict on an ONNX model is a verdict on the converted module. With the comparison switched off, nothing compares the outputs of that module with those of the file.

## Where to go next

- The messages of a refused load, with their causes, are in [Troubleshooting](../../reference/troubleshooting.md).
- Which ONNX operations load: [ONNX and VNN-LIB support](../../reference/onnx-and-vnnlib-support.md). Which layer has a rule for which set type: [Layer support](../../reference/layer-support.md), or [How to check support before a run](../reachability/check-support-before-a-run.md) for your own network.
- The tutorial loads a network in [Step 1](../../getting-started/tutorial/step-1-load-a-network.md) and an ONNX file in the extended tutorial [An ACAS Xu benchmark instance](../../getting-started/extended-tutorials/acas-xu-benchmark.md). The layers that a network is made of are explained in [Neural networks](../../overview/neural-networks.md).

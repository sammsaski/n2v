# Networks and specifications

These guides prepare what a run takes, namely the network, the specification to verify and the set of inputs to start from.

- [How to load a network](load-a-network.md): a PyTorch model or an ONNX file, the table that n2v prints for it, and what the ONNX load checks.
- [How to write a specification](write-a-specification.md): an input box and its unsafe outputs in code, several unsafe sets, the robustness of a classifier, and a specification from a VNN-LIB file.
- [How to build an input set](build-an-input-set.md): a set from bounds for each set type, an image with a perturbation as an image star, and the set that `n2v.verify` builds itself.

```{toctree}
:hidden:

load-a-network
write-a-specification
build-an-input-set
```

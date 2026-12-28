# The n2v tutorial

The scripts of the four tutorial steps and of the five extended tutorials. Each script has a page in the documentation, under Get Started, that goes through it part by part, with the printed output and the figures. The sources of the pages are in `docs/getting-started/tutorial/` and `docs/getting-started/extended-tutorials/`.

| Step | Script | What it shows |
|---|---|---|
| 1 | `step_1_load_a_network.py` | Load a network into `n2v.NeuralNetwork` from a PyTorch model or an ONNX file, read the table of its layers, with the reference n2v gives each layer, and ask `n2v.check_support` which methods are supported. |
| 2 | `step_2_reachable_sets.py` | Read the input set of a specification from a VNN-LIB file, compute its reachable set with `n2v.reach` and the exact method, read the record of the run, and compare `bounds()` with `estimate_bounds()`. |
| 3 | `step_3_exact_and_approximate.py` | Compare the exact and the approximate method, choose the method of one layer with `layer_methods`, list the rules with `n2v.check_support`, and accept an approximation at a layer without an exact rule. |
| 4 | `step_4_verify_a_specification.py` | Verify whether an MNIST classifier is robust around an image with `n2v.verify`, with a proof, a counterexample or an open answer. |
| extended | `extended_convolutional_network.py` | Verify the specification of step 4 on a convolutional classifier, with an ImageStar as the input set. |
| extended | `extended_acasxu_benchmark.py` | Verify ACAS Xu benchmark instances given as an ONNX network and a VNN-LIB specification. |
| extended | `extended_probabilistic_reachability.py` | Bound the outputs of any model with a stated coverage and confidence, and compare the bound with the exact reachable set. |
| extended | `extended_graph_neural_network.py` | Verify the voltages that a graph neural network predicts for a power grid, with a GraphStar as the input set and the reach set of one node. |
| extended | `extended_own_network.py` | Verify a network from another domain, a cruise controller with inputs in physical units, and see what to do about an `UNKNOWN`, a layer without a rule, and a model that n2v can only call. |

## How to run a step

Install n2v as the installation page of the documentation describes, then run a script from the root of the repository:

```bash
python examples/tutorial/step_1_load_a_network.py
```

Each script prints what its page shows and builds everything it needs, so any step runs on its own. Figures go to an `outputs/` folder beside the scripts, which git ignores, or to the folder given with `--save-dir DIR`.

## The other files

| File | What it holds |
|---|---|
| `tiny_network.py` | The tiny network of steps 1 to 3, with two inputs, three hidden ReLU neurons, two outputs, fixed weights. Run as a script, it writes the network as an ONNX file. |
| `plotting.py` | The drawing helpers that the steps and the figures of the documentation share. |
| `mnist.py` | The two MNIST classifiers of steps 4 and 5, the loading of the sample images, and the robustness property of an image with the check of its margins on reachable sets. |
| `train_fc.py`, `train_cnn.py` | Optional scripts that train the two classifiers again. They download MNIST. The trained models are already in `models/`. |
| `models/` | The trained classifiers, and the power-flow model of the graph tutorial as a `.mat` checkpoint. |
| `data/` | The tiny network as an ONNX file with two VNN-LIB specifications, ten MNIST test images, one per digit, and the ACAS Xu files of the extended tutorial. `prop_2_v2.vnnlib` and `prop_3_v2.vnnlib` are two of its properties in VNN-LIB 2.1, for the `n2v` command. |

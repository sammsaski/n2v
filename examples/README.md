# n2v examples

Programs that run n2v from start to end. The quickstart and the four tutorial steps teach the tool in order, and five extended tutorials apply it to further cases. The other scripts each show one topic in more depth.

## How to run

Install n2v as the [installation page](../docs/getting-started/installation.md) describes, then run a script from the root of the repository, for example:

```bash
python examples/quickstart.py
```

Every script listed below builds what it needs, uses fixed seeds and downloads nothing. The speech case of `CaseStudies/` also needs two packages, and is skipped without them. A script that draws a figure writes it to an `outputs/` folder beside itself (git ignores these folders). The tutorial steps also take `--save-dir DIR`. `FairN2V/` writes its tables and figures to its own `results/` folder.

The times below were measured on one machine with 4 threads. Each includes about 4.5 seconds to import n2v.

## The scripts

| Script | What it shows | Time |
|---|---|---|
| [`quickstart.py`](quickstart.py) | A first run on a tiny network, with its layers, a specification read from a VNN-LIB file, the reachable set with the record of the run, one specification proved and one with a counterexample. | 5 s |
| [`tutorial/step_1_load_a_network.py`](tutorial/step_1_load_a_network.py) | Load a network into `n2v.NeuralNetwork` from a PyTorch model or an ONNX file, read the table of its layers, and ask `n2v.check_support` which methods are supported. | 5 s |
| [`tutorial/step_2_reachable_sets.py`](tutorial/step_2_reachable_sets.py) | Read the input set of a specification from a VNN-LIB file, compute its reachable set with `n2v.reach` and the exact method, and read the record of the run. | 8 s |
| [`tutorial/step_3_exact_and_approximate.py`](tutorial/step_3_exact_and_approximate.py) | The exact and the approximate method, a method per layer, `n2v.check_support`, and a layer without an exact rule. | 6 s |
| [`tutorial/step_4_verify_a_specification.py`](tutorial/step_4_verify_a_specification.py) | Verify the robustness of an MNIST classifier around one image with `n2v.verify`: all three verdicts. | 28 s |
| [`tutorial/extended_convolutional_network.py`](tutorial/extended_convolutional_network.py) | The specification of step 4 on a convolutional classifier, with an ImageStar as the input set. | 12 s |
| [`tutorial/extended_acasxu_benchmark.py`](tutorial/extended_acasxu_benchmark.py) | Verify ACAS Xu instances given as an ONNX file and a VNN-LIB file. | 29 s |
| [`tutorial/extended_probabilistic_reachability.py`](tutorial/extended_probabilistic_reachability.py) | Bound the outputs of a model with a stated coverage and confidence, and see what such a bound does not promise. | 14 s |
| [`tutorial/extended_graph_neural_network.py`](tutorial/extended_graph_neural_network.py) | Verify the voltages that a graph neural network predicts for a power grid, with a GraphStar as the input set and the reach set of one node. | 7 s |
| [`tutorial/extended_own_network.py`](tutorial/extended_own_network.py) | Verify a network from another domain, a cruise controller with inputs in physical units, with a proof, a counterexample, an `UNKNOWN` that the exact method decides, a layer without a rule, and a model that n2v can only call. | 19 s |
| [`set_types/compare_set_types.py`](set_types/compare_set_types.py) | One small network run with Box, Zono, Star (exact and approximate), Hexatope and Octatope, with bounds, widths, number of sets and time in one table, and a check that every approximate result holds the exact one. | 9 s |
| [`probabilistic/conformal_reach.py`](probabilistic/conformal_reach.py) | The conformal method on a model that n2v can only call. It shows reading the probabilistic box, a check of its coverage on fresh samples, and the same method through `n2v.reach` beside the exact and the approximate method. | 8 s |
| [`probabilistic/surrogates_and_pca.py`](probabilistic/surrogates_and_pca.py) | The naive and the clipping block surrogate of the conformal method, the number of training samples, and the PCA option on a network with 100 outputs. Draws one figure. | 31 s |
| [`control/cruise_control.py`](control/cruise_control.py) | Verify an adaptive cruise control with an ONNX controller: a proof for 5 seconds of driving, also between the samples, a trajectory that breaks the safe distance when the cars start closer, and a figure of the reachable sets over time. | 19 s |
| [`control/pendulum.py`](control/pendulum.py) | Verify a pendulum whose dynamics are a Python function, with an ONNX controller: a proof for one second at every time, a trajectory that leaves the safe range from a larger initial set, and a figure of the sets of both states. | 12 s |
| [`perturbations/rotate_blur_occlude.py`](perturbations/rotate_blur_occlude.py) | Verify the convolutional MNIST classifier of the tutorial under ten perturbations of an image, among them rotation, blur, haze and a patch, find the largest angle that is proved, and draw the images. | 31 s |
| [`neural_ode/classifier.py`](neural_ode/classifier.py) | Train a small classifier with a neural ODE in the middle, prove for 20 test points that no input near them changes the class, and draw the sets inside the block over time. | 54 s |
| [`settings/solver_and_parallel.py`](settings/solver_and_parallel.py) | Choose the LP solver for the process, a block, one run or one query, worker processes for the exact method, and threads for a bounds query. | 30 s |
| [`CaseStudies/`](CaseStudies/) | Four networks that classify digits, detect speech, estimate depth and compute with spikes, each certified under random noise with the same call of `n2v.scenario_verify`. Its [README](CaseStudies/README.md) gives the results. | about 3 min |
| [`KAN/`](KAN/) | Kolmogorov-Arnold networks: a tour of reachable sets and verdicts on a trained KAN, and a benchmark of all methods against reference verdicts. Its [README](KAN/README.md) gives how to run them and the results. | see its README |
| [`NeuralCBF/`](NeuralCBF/) | Neural barrier functions: a trained KAN barrier and a small network barrier for a pendulum, and a benchmark over plants and architectures. Its [README](NeuralCBF/README.md) gives how to run them and the results. | see its README |
| [`FairN2V/`](FairN2V/) | Verification of counterfactual and individual fairness of two classifiers trained on the UCI Adult-Income dataset, with the exact method, after [FairNNV](https://doi.org/10.1145/3677052.3698677) (Tumlin et al., 2024). Its [README](FairN2V/README.md) gives how to run it and its run time. | see its README |
| [`GNN/`](GNN/) | Two further scripts on graph neural networks. One loads a model of PyTorch Geometric and compares the approximate and the exact method. The other runs any checkpoint in the `.mat` format, with the reach set of single nodes. Its [README](GNN/README.md) gives how to run them. | see its README |

The tutorial folder also holds the shared helpers of the steps (`tiny_network.py`, `plotting.py`, `mnist.py`), the trained MNIST classifiers and sample data, and two optional training scripts. Its [README](tutorial/README.md) lists them.

## Recommended order

1. `quickstart.py`, for a first run.
2. The tutorial, steps 1 to 4 in order, then the extended tutorials. Each script has a page in the documentation that goes through it part by part (sources in [`docs/getting-started/`](../docs/getting-started/)).
3. `set_types/compare_set_types.py`, to choose a set type and a method.
4. `probabilistic/conformal_reach.py`, then `probabilistic/surrogates_and_pca.py`, for models that the sound methods do not reach.
5. `control/cruise_control.py`, then `control/pendulum.py`, for a network that steers a system.
6. `settings/solver_and_parallel.py`, when runs get long.
7. `CaseStudies/`, for recurrent, spiking and other networks that n2v can only call.
8. `FairN2V/`, a complete study on a real dataset.
9. `GNN/`, after the extended tutorial on a graph neural network.
10. `KAN/verify_kan.py`, then `NeuralCBF/verify_cbf.py`, for networks with splines and for controlled systems.

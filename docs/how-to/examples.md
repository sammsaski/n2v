# Example scripts

The example scripts are complete programs that run n2v from start to end. This page lists them all, with what each one shows, the page or guides that go with it, and its run time.

## How to run a script

Install n2v as [Installation](../getting-started/installation.md) describes, then run a script from the root of the repository:

```bash
python examples/set_types/compare_set_types.py
```

Every script listed below builds what it needs, uses fixed seeds and downloads nothing. A script that draws a figure writes it to an `outputs/` folder beside itself. The tutorial steps also take `--save-dir DIR`. `FairN2V/` writes its tables and figures to its own `results/` folder.

The times were measured on one machine with 4 threads. Each includes about 4.5 seconds to import n2v.

## The quickstart and the tutorial

These scripts teach the tool in order. Each has a page that goes through it part by part, with its printed output and its figures.

| Script | What it shows | Page | Time |
|---|---|---|---|
| [quickstart.py](https://github.com/sammsaski/n2v/blob/main/examples/quickstart.py) | A first run on a tiny network, with its layers, a specification read from a VNN-LIB file, the reachable set with the record of the run, one specification proved and one with a counterexample. | [Quickstart](../getting-started/quickstart.md) | 5 s |
| [step_1_load_a_network.py](https://github.com/sammsaski/n2v/blob/main/examples/tutorial/step_1_load_a_network.py) | Load a network into `n2v.NeuralNetwork` from a PyTorch model or an ONNX file, read the table of its layers, and ask `n2v.check_support` which methods are supported. | [Step 1: Load a network](../getting-started/tutorial/step-1-load-a-network.md) | 5 s |
| [step_2_reachable_sets.py](https://github.com/sammsaski/n2v/blob/main/examples/tutorial/step_2_reachable_sets.py) | Read the input set of a specification from a VNN-LIB file, compute its reachable set with `n2v.reach` and the exact method, and read the record of the run. | [Step 2: Reachable sets](../getting-started/tutorial/step-2-reachable-sets.md) | 8 s |
| [step_3_exact_and_approximate.py](https://github.com/sammsaski/n2v/blob/main/examples/tutorial/step_3_exact_and_approximate.py) | The exact and the approximate method, a method per layer, `n2v.check_support`, and a layer without an exact rule. | [Step 3: Exact and approximate](../getting-started/tutorial/step-3-exact-and-approximate.md) | 6 s |
| [step_4_verify_a_specification.py](https://github.com/sammsaski/n2v/blob/main/examples/tutorial/step_4_verify_a_specification.py) | Verify the robustness of an MNIST classifier around one image with `n2v.verify`: all three verdicts. | [Step 4: Verify a specification](../getting-started/tutorial/step-4-verify-a-specification.md) | 28 s |
| [extended_convolutional_network.py](https://github.com/sammsaski/n2v/blob/main/examples/tutorial/extended_convolutional_network.py) | The specification of step 4 on a convolutional classifier, with an ImageStar as the input set. | [A convolutional network](../getting-started/extended-tutorials/convolutional-network.md) | 12 s |
| [extended_acasxu_benchmark.py](https://github.com/sammsaski/n2v/blob/main/examples/tutorial/extended_acasxu_benchmark.py) | Verify ACAS Xu instances given as an ONNX file and a VNN-LIB file. | [An ACAS Xu benchmark instance](../getting-started/extended-tutorials/acas-xu-benchmark.md) | 29 s |
| [extended_probabilistic_reachability.py](https://github.com/sammsaski/n2v/blob/main/examples/tutorial/extended_probabilistic_reachability.py) | Bound the outputs of a model with a stated coverage and confidence, and see what such a bound does not promise. | [Probabilistic reachability](../getting-started/extended-tutorials/probabilistic-reachability.md) | 14 s |
| [extended_graph_neural_network.py](https://github.com/sammsaski/n2v/blob/main/examples/tutorial/extended_graph_neural_network.py) | Verify the voltages that a graph neural network predicts for a power grid, with a GraphStar as the input set and the reach set of one node. | [A graph neural network](../getting-started/extended-tutorials/graph-neural-network.md) | 7 s |

## One topic each

These scripts go deeper into one topic. They have no page of their own. The script prints what it shows, and the guides of the third column explain the topic.

| Script | What it shows | Guides | Time |
|---|---|---|---|
| [set_types/compare_set_types.py](https://github.com/sammsaski/n2v/blob/main/examples/set_types/compare_set_types.py) | One small network run with Box, Zono, Star (exact and approximate), Hexatope and Octatope, with output bounds, their widths, the number of sets and the time in one table, which rule ran at each ReLU layer, and a check that every approximate result holds the exact one. | [How to choose a set type and a method](reachability/choose-a-set-type-and-a-method.md), [How to check support before a run](reachability/check-support-before-a-run.md) | 9 s |
| [probabilistic/conformal_reach.py](https://github.com/sammsaski/n2v/blob/main/examples/probabilistic/conformal_reach.py) | The conformal method on a model that n2v can only call. It shows reading the probabilistic box (bounds, coverage, confidence, membership, an affine map, what it refuses), a check of its coverage on fresh samples, and the same method through `n2v.reach` beside the exact and the approximate method. | [How to bound a black-box model](probabilistic/bound-a-black-box-model.md) | 8 s |
| [probabilistic/surrogates_and_pca.py](https://github.com/sammsaski/n2v/blob/main/examples/probabilistic/surrogates_and_pca.py) | The naive and the clipping block surrogate on the tiny network, with a figure of their boxes over the exact reachable set, the number of training samples, and the clipping block with and without PCA on a network with 100 outputs. Every box is checked on fresh samples. | [How to choose the surrogate and the sample sizes](probabilistic/choose-the-surrogate-and-the-sample-sizes.md) | 31 s |
| [control/cruise_control.py](https://github.com/sammsaski/n2v/blob/main/examples/control/cruise_control.py) | Verify an adaptive cruise control with an ONNX controller: a proof for 5 seconds of driving, also between the samples, a trajectory that breaks the safe distance when the cars start closer, and a figure of the reachable sets over time. | [How to verify a closed loop](control-systems/verify-a-closed-loop.md), [How to handle a long run](control-systems/handle-a-long-run.md) | 19 s |
| [control/pendulum.py](https://github.com/sammsaski/n2v/blob/main/examples/control/pendulum.py) | Verify a pendulum whose dynamics are a Python function, with an ONNX controller: a proof for one second at every time, a trajectory that leaves the safe range from a larger initial set, and a figure of the sets of both states. | [How to verify a nonlinear plant](control-systems/verify-a-nonlinear-plant.md) | 12 s |
| [perturbations/rotate_blur_occlude.py](https://github.com/sammsaski/n2v/blob/main/examples/perturbations/rotate_blur_occlude.py) | Verify the convolutional MNIST classifier of the tutorial under ten perturbations of an image, among them rotation, blur, haze and a patch, find the largest angle that is proved, and draw the images. | [How to verify an image under rotation, blur, light or a patch](verification/verify-a-perturbed-image.md) | 31 s |
| [neural_ode/classifier.py](https://github.com/sammsaski/n2v/blob/main/examples/neural_ode/classifier.py) | Train a small classifier with a neural ODE in the middle, prove for 20 test points that no input near them changes the class, and draw the sets inside the block over time. | 54 s |
| [settings/solver_and_parallel.py](https://github.com/sammsaski/n2v/blob/main/examples/settings/solver_and_parallel.py) | The three HiGHS methods timed on one exact run, naming a solver for the process, a block, one run or one query, a CVXPY solver, worker processes for the exact method, and threads for a bounds query over 100 outputs. | [How to choose an LP solver](performance/choose-an-lp-solver.md), [How to run in parallel](performance/run-in-parallel.md) | 30 s |
| [CaseStudies/](https://github.com/sammsaski/n2v/tree/main/examples/CaseStudies) | Four networks that classify digits, detect speech, estimate depth and compute with spikes, each certified under random noise with the same call of `n2v.scenario_verify`. Its README gives the results. | [How to certify a property from samples](probabilistic/certify-a-property-from-samples.md) | about 3 min |
| [KAN/](https://github.com/sammsaski/n2v/tree/main/examples/KAN) | Kolmogorov-Arnold networks: a tour of reachable sets and verdicts on a trained KAN, and a benchmark of all methods against reference verdicts. | [How to verify a Kolmogorov-Arnold network](verification/verify-a-kan.md) | see its README |
| [NeuralCBF/](https://github.com/sammsaski/n2v/tree/main/examples/NeuralCBF) | Neural barrier functions: a trained KAN barrier and a small network barrier for a pendulum, and a benchmark over plants and architectures. | [How to verify a neural barrier function](verification/verify-a-neural-barrier-function.md) | see its README |
| [FairN2V/](https://github.com/sammsaski/n2v/tree/main/examples/FairN2V) | Verification of counterfactual and individual fairness of two classifiers trained on the UCI Adult-Income dataset, with the exact method, after [FairNNV](https://doi.org/10.1145/3677052.3698677) (Tumlin et al., 2024). Its README gives how to run it and its run time. | | see its README |
| [GNN/](https://github.com/sammsaski/n2v/tree/main/examples/GNN) | Two further scripts on graph neural networks. One loads a model of PyTorch Geometric and compares the approximate and the exact method. The other runs any checkpoint in the `.mat` format, with the reach set of single nodes. Its README gives how to run them. | [A graph neural network](../getting-started/extended-tutorials/graph-neural-network.md) | see its README |

## Recommended order

1. The quickstart, for a first run.
2. The tutorial, steps 1 to 4 in order, then the extended tutorials.
3. `compare_set_types.py`, to see what each set type and method gives on the same network.
4. `conformal_reach.py`, then `surrogates_and_pca.py`, for models that the sound methods do not reach.
5. `cruise_control.py`, then `pendulum.py`, for a network that steers a system.
6. `solver_and_parallel.py`, when runs get long.
7. `CaseStudies/`, for recurrent, spiking and other networks that n2v can only call.
8. `FairN2V/`, a complete study on a real dataset.
9. `GNN/`, after the extended tutorial on a graph neural network.
10. `KAN/verify_kan.py`, then `NeuralCBF/verify_cbf.py`, for networks with splines and for controlled systems.

For one specific task, the [how-to guides](index.md) give a short answer each. For the settings of every function, see [Settings](../reference/settings.md).

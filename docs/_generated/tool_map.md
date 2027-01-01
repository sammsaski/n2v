**Network and specification**

| Part | What it does | Source |
|---|---|---|
| [`n2v.NeuralNetwork`](https://sammsaski.github.io/n2v/overview/neural-networks.html) | Wraps a PyTorch module as a graph of layers | [n2v/nn/neural_network.py](https://github.com/sammsaski/n2v/blob/main/n2v/nn/neural_network.py) |
| [`n2v.utils.load_onnx`](https://sammsaski.github.io/n2v/reference/onnx-and-vnnlib-support.html) | Loads an ONNX file and compares it with ONNX Runtime | [n2v/utils/model_loader.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/model_loader.py) |
| [`n2v.nn.GraphNeuralNetwork`](https://sammsaski.github.io/n2v/overview/graph-neural-networks.html) | Graph layers GCN, SAGE and GINE, also from PyTorch Geometric | [n2v/nn/graph_neural_network.py](https://github.com/sammsaski/n2v/blob/main/n2v/nn/graph_neural_network.py) |
| [`n2v.load_vnnlib`](https://sammsaski.github.io/n2v/overview/specifications.html) | Reads VNN-LIB 1.0 and 2.0 | [n2v/utils/load_vnnlib.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/load_vnnlib.py) |
| [`n2v.Spec`](https://sammsaski.github.io/n2v/overview/specifications.html) | Input region and unsafe outputs, built in code | [n2v/specs/types.py](https://github.com/sammsaski/n2v/blob/main/n2v/specs/types.py) |

**Search for a counterexample**

| Part | What it does | Source |
|---|---|---|
| [`n2v.verify`](https://sammsaski.github.io/n2v/overview/from-sets-to-a-verdict.html) | Runs the stages in order until one decides | [n2v/_api/verify.py](https://github.com/sammsaski/n2v/blob/main/n2v/_api/verify.py) |
| [`n2v.falsify`](https://sammsaski.github.io/n2v/overview/falsification.html) | Runs the search alone. A counterexample is checked once more on the network | [n2v/_api/verify.py](https://github.com/sammsaski/n2v/blob/main/n2v/_api/verify.py) |
| [`n2v.FalsifyConfig`](https://sammsaski.github.io/n2v/how-to/verification/search-for-a-counterexample.html) | The attacks (random, PGD, APGD, Square), their budget and their order | [n2v/utils/falsify.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/falsify.py) |

**Compute a set that holds every output**

| Part | What it does | Source |
|---|---|---|
| [`n2v.reach`](https://sammsaski.github.io/n2v/overview/reachability.html) | Maps the input set through the network, one rule per layer, exact or approximate | [n2v/nn/reach.py](https://github.com/sammsaski/n2v/blob/main/n2v/nn/reach.py) |
| [`n2v.ReachConfig`](https://sammsaski.github.io/n2v/reference/settings.html) | Method, method per layer, relaxation, LP solver | [n2v/nn/reach.py](https://github.com/sammsaski/n2v/blob/main/n2v/nn/reach.py) |
| [`n2v.check_support`](https://sammsaski.github.io/n2v/reference/layer-support.html) | Lists the rule of every layer without a run | [n2v/_api/support.py](https://github.com/sammsaski/n2v/blob/main/n2v/_api/support.py) |
| [`n2v.Star`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Affine image of a polytope. Exact for piecewise-linear networks | [n2v/sets/star.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/star.py) |
| [`n2v.ImageStar`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Star whose points are images, for convolutional networks | [n2v/sets/image_star.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/image_star.py) |
| [`n2v.Zono`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Affine image of a cube | [n2v/sets/zono.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/zono.py) |
| [`n2v.ImageZono`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Zonotope whose points are images | [n2v/sets/image_zono.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/image_zono.py) |
| [`n2v.Box`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Lower and upper bound per entry | [n2v/sets/box.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/box.py) |
| [`n2v.Hexatope`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Affine image of a set cut out by difference constraints | [n2v/sets/hexatope.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/hexatope.py) |
| [`n2v.Octatope`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Like the hexatope, with sums and differences of two variables | [n2v/sets/octatope.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/octatope.py) |
| [`n2v.GraphStar`](https://sammsaski.github.io/n2v/overview/graph-neural-networks.html) | Star over the node features of a graph | [n2v/sets/graph_star.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/graph_star.py) |
| [Layer rules](https://sammsaski.github.io/n2v/reference/layer-support.html) | The table of rules: layer, set type, method | [n2v/reachability/registry.py](https://github.com/sammsaski/n2v/blob/main/n2v/reachability/registry.py) |
| [`n2v.utils.solve_lp`](https://sammsaski.github.io/n2v/how-to/performance/choose-an-lp-solver.html) | One interface to HiGHS and the solvers of CVXPY | [n2v/utils/lpsolver.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/lpsolver.py) |
| [Cone programs](https://sammsaski.github.io/n2v/overview/cone-linear-programs.html) | Linear programs with only the variables that an output depends on | [n2v/utils/predicate_cone.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/predicate_cone.py) |
| [Checked bounds](https://sammsaski.github.io/n2v/overview/what-a-result-means.html) | Bounds from LP multipliers that hold in exact arithmetic | [n2v/utils/ns_certificate.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/ns_certificate.py) |
| [Splits](https://sammsaski.github.io/n2v/overview/proofs-by-splits.html) | The method 'split' of n2v.verify. Cuts the input box or the activations until linear bounds decide every part | [n2v/refine/decide.py](https://github.com/sammsaski/n2v/blob/main/n2v/refine/decide.py) |
| [Backward bounds](https://sammsaski.github.io/n2v/overview/from-sets-to-a-verdict.html) | The method 'backward' of n2v.verify. Bounds the property from the last layer to the first, also through attention | [n2v/sets/implicit_star.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/implicit_star.py) |
| [`n2v.nncs.NNCS`](https://sammsaski.github.io/n2v/overview/control-systems.html) | A network that steers a linear or nonlinear plant: simulate, reach and verify over many steps | [n2v/nncs/closed_loop.py](https://github.com/sammsaski/n2v/blob/main/n2v/nncs/closed_loop.py) |

**Bound the outputs of random inputs**

| Part | What it does | Source |
|---|---|---|
| [`n2v.conformal_reach`](https://sammsaski.github.io/n2v/overview/probabilistic-reachability.html) | Surrogate and conformal calibration. Returns a box | [n2v/probabilistic/conformal_reach.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/conformal_reach.py) |
| [`n2v.flow_reach`](https://sammsaski.github.io/n2v/how-to/probabilistic/bound-a-black-box-model.html) | A learned flow and conformal calibration. Returns a set that need not be convex | [n2v/probabilistic/flow/reach.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/flow/reach.py) |
| [Surrogates](https://sammsaski.github.io/n2v/how-to/probabilistic/choose-the-surrogate-and-the-sample-sizes.html) | Mean of the samples, or projection on their convex hull | [n2v/probabilistic/surrogates/clipping_block.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/surrogates/clipping_block.py) |
| [`n2v.probabilistic.conformal.conformal_inference`](https://sammsaski.github.io/n2v/overview/probabilistic-reachability.html) | Scores, threshold and confidence | [n2v/probabilistic/conformal.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/conformal.py) |
| Rare events | Adaptive multilevel splitting for small probabilities on a flow set | [n2v/probabilistic/flow/amls_bounded.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/flow/amls_bounded.py) |

**Results**

| Part | What it does | Source |
|---|---|---|
| [`n2v.VerifyResult`](https://sammsaski.github.io/n2v/overview/what-a-result-means.html) | Verdict, counterexample, reason and one record per stage | [n2v/results.py](https://github.com/sammsaski/n2v/blob/main/n2v/results.py) |
| [`n2v.ReachResult`](https://sammsaski.github.io/n2v/how-to/reachability/read-the-record-of-a-run.html) | Output sets, their bounds and the rule that ran at every layer | [n2v/results.py](https://github.com/sammsaski/n2v/blob/main/n2v/results.py) |
| [`n2v.ProbabilisticBox`](https://sammsaski.github.io/n2v/overview/probabilistic-reachability.html) | Box with its coverage and confidence | [n2v/sets/probabilistic_box.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/probabilistic_box.py) |
| [`n2v.ProbabilisticSet`](https://sammsaski.github.io/n2v/overview/probabilistic-reachability.html) | Set of a learned flow with its coverage and confidence | [n2v/probabilistic/flow/sets.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/flow/sets.py) |

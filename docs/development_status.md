# Development Status

Feature inventory and development roadmap for n2v.

Last updated: 2026-12-14 (names of the API and removed features; the inventory tables were last reviewed 2026-03-23)

---

## Table of Contents

- [Completed Features](#completed-features)
  - [Set Representations](#set-representations)
  - [Layer Operations](#layer-operations)
  - [Verification Methods](#verification-methods)
  - [Falsification](#falsification)
  - [Performance Optimizations](#performance-optimizations)
  - [ONNX Support](#onnx-support)
  - [VNN-COMP Infrastructure](#vnn-comp-infrastructure)
  - [Testing](#testing)
  - [Documentation](#documentation)
- [Known Limitations](#known-limitations)
- [To-Do](#to-do)
  - [Missing Layers](#missing-layers)
  - [Missing Set Type Coverage](#missing-set-type-coverage)
  - [Falsification Improvements](#falsification-improvements)
  - [Infrastructure](#infrastructure)
  - [Documentation](#documentation-1)

---

## Completed Features

### Set Representations

| Set Type | Description | Status |
|----------|-------------|--------|
| Star | Polytopic constraints `x = c + V·α, C·α ≤ d` | Complete |
| ImageStar | 4D Star for CNNs (H, W, C, generators+1) | Complete |
| Zono | Zonotope `x = c + V·α, α ∈ [-1,1]` | Complete |
| ImageZono | 4D Zono for CNNs | Complete |
| Box | Axis-aligned hyperrectangle `lb ≤ x ≤ ub` | Complete |
| ProbabilisticBox | A box of outputs with a conformal guarantee (coverage, confidence); not a sound set | Complete |
| Hexatope | DCS-constrained zonotope; bounds by LP, minimum-cost flow as an experimental option | Complete |
| Octatope | UTVPI-constrained zonotope; bounds by LP, minimum-cost flow as an experimental option | Complete |
| HalfSpace | Linear constraint `G·x ≤ g` | Complete |

The sound set types support: `from_bounds()`, `affine_map()`, `bounds()`, `estimate_bounds()`, `contains()`, `is_empty()`.

### Layer Operations

#### Exact (Linear) Layers

| Layer | Star/ImageStar | Zono/ImageZono | Box | Hex/Oct |
|-------|:--------------:|:--------------:|:---:|:-------:|
| Linear (`nn.Linear`) | Done | Done | Done | Done |
| Conv2D (`nn.Conv2d`) | Done | Done | -- | -- |
| Conv1D (`nn.Conv1d`) | Done | Done | Done | -- |
| BatchNorm (`nn.BatchNorm1d/2d`) | Done | Done | Done | Done |
| AvgPool2D (`nn.AvgPool2d`) | Done | Done | -- | -- |
| GlobalAvgPool (`nn.AdaptiveAvgPool2d(1)`) | Done | Done | -- | -- |
| Flatten (`nn.Flatten`) | Done | Done | No-op | No-op |
| Pad (`nn.ZeroPad2d`, `nn.ConstantPad2d`) | Done | Done | -- | -- |
| Upsample (`nn.Upsample`, nearest) | Done | Done | -- | -- |
| Reduce (ReduceSum, ReduceMean) | Done | Done | Done | -- |
| Transpose | Done | Done | Done | -- |
| Neg | Done | Done | Done | Done |
| Identity / Dropout / Cast | No-op | No-op | No-op | No-op |
| Sequential (`nn.Sequential`) | Recursive | Recursive | Recursive | Recursive |

#### Nonlinear Layers

| Layer | Star exact | Star approx | Zono | Box | Hex/Oct |
|-------|:----------:|:-----------:|:----:|:---:|:-------:|
| ReLU (`nn.ReLU`) | 2-way split | Triangle relaxation | Band relaxation | Elementwise | Relaxation |
| LeakyReLU (`nn.LeakyReLU`) | 2-way split | Modified triangle | Interval over-approx | Elementwise | -- |
| Sigmoid (`nn.Sigmoid`) | -- (approx only) | Tangent/secant S-curve | Interval over-approx | Monotone | -- |
| Tanh (`nn.Tanh`) | -- (approx only) | S-curve (shared w/ sigmoid) | Interval over-approx | Monotone | -- |
| Neural ODE (`n2v.nn.NeuralODE`) | Matrix exponential (linear dynamics) | Linearization per substep | As Star | Bounds of the star | -- |
| Sign | 2-way split | Parallelogram relaxation | Interval over-approx | Elementwise | -- |
| KAN (`n2v.nn.KANLinear`) | Split at the knots (order 1, no base branch) | Lines around each edge, optional split at the knots | Chord slope and error generators | Ranges of the edges | -- |
| MaxPool2D (`nn.MaxPool2d`) | Split + LP candidates | New predicate variables | Bounds over-approx | -- | -- |

### Verification Methods

| Method | Guarantee | Description |
|--------|-----------|-------------|
| `exact` | Sound and complete | Star splitting at nonlinear layers |
| `approx` | Sound (over-approximate) | Triangle/S-curve relaxation, no splitting |
| `conformal` | Coverage with confidence | Calibrated conformal reach via `conformal_reach` / `ConformalReachConfig` |
| `clopper_pearson` | Coverage with confidence | Exact binomial bound via `clopper_pearson_reach`; `clopper_pearson_verify` checks a property directly and returns a counterexample if a draw is one |
| `scenario` | Coverage with confidence | Scenario-approach bound via `scenario_reach`, no held-out draws; `scenario_verify` checks a property like `clopper_pearson_verify` |
| `flow_matching` | Coverage with confidence | Flow-matching probabilistic reach via `flow_reach` / `FlowReachConfig` |
| `n2v.nncs.NNCS` | Sound; exact at the samples for linear plants and piecewise linear networks with `exact` | Closed loops of a neural network and a plant, over a number of control steps and at every time between them |
| `n2v.perturbations` | Sound (over-approximate) | One class for every value of a rotation, a blur, a change of light or another perturbation with one parameter, or for a patch at every position |
| `verify_kan` | Sound; complete for piecewise linear KANs | Star sets, IBP, CROWN, alpha- and beta-CROWN and a MILP for Kolmogorov-Arnold networks |
| `verify_cbf` | Sound | Neural control barrier functions by branch and bound with CROWN-style bounds |

### Falsification

| Method | Description |
|--------|-------------|
| `random` | Uniform sampling from input bounds |
| `pgd` | Projected Gradient Descent with multiple restarts |
| `apgd` | PGD with a step that halves on a plateau |
| `random+apgd` | The default: random first, `apgd` if no counterexample found |
| `random+pgd` | Random first, PGD if no counterexample found |
| `square` | Gradient-free random search over blocks of coordinates |
| `strong` | Random, then `apgd`, then `square` |

### Performance Optimizations

| Feature | Description |
|---------|-------------|
| Direct HiGHS API (highspy) | Batch LP solving via `solve_lp_batch()`; builds HiGHS model once for all objectives. Install: `pip install -e ".[highs]"` |
| HiGHS | Default solver (`'highs'`), called through scipy and highspy |
| Dimension-level batching | `bounds()` batches all min/max LPs into a single `solve_lp_batch()` call |
| Cone LPs | Each star query is solved over the predicate variables it depends on, with the same bounds; see `docs/overview/cone-linear-programs.md` |
| Parallel LP solving | Multi-worker via ThreadPoolExecutor; `n2v.set_parallel(True, n_workers=N)` |
| Bounds pre-pass | `bounds_prepass='zonotope'` or `'interval'` of a `ReachConfig`: bounds on the input of every ReLU and LeakyReLU, so that no LP is solved for a neuron they decide |
| 4D ImageStar ops | Conv2D and pooling applied directly to 4D tensors without flattening |

### ONNX Support

Models loaded via `load_onnx()` are converted to PyTorch `GraphModule` via onnx2torch. The graph execution engine handles these ONNX-specific operations:

| Operation | Description |
|-----------|-------------|
| OnnxReshape | Format conversion (NCHW to HWC and back) |
| OnnxConcat | Concatenation along specified axis |
| OnnxSlice / OnnxSliceV9 | Rectangular slicing with axis mapping |
| OnnxSplit / OnnxSplit13 | Splitting along axis |
| OnnxBinaryMathOperation | Add, Sub, Mul, Div (one computed operand, one constant) |
| OnnxMatMul | Matrix multiplication with constant weights |
| OnnxReduceSum / OnnxReduceMean | Reduction along specified axes |
| OnnxResize | Nearest-neighbor upsampling (scale detection via forward probing) |
| OnnxTranspose | Coordinate permutation |
| OnnxNeg | Negation |
| OnnxCast | Type casting (no-op) |
| OnnxPad | Zero-padding |

Element-wise multiplication between two computed (non-constant) Star operands uses McCormick relaxation (4 envelope constraints per dimension).

### VNN-COMP Infrastructure

| Component | Description |
|-----------|-------------|
| `vnncomp/vnncomp_runner.py` | Decides one instance (falsify, approx, exact) by the settings of its benchmark |
| `vnncomp/benchmark_configs.py` | Settings per benchmark |
| `vnncomp/BENCHMARK_SUPPORT.md` | What is supported per benchmark |
| `benchmarks/` | Suite that runs a manifest of instances and compares two states of n2v |
| VNN-COMP output format | `sat`/`unsat`/`unknown`/`timeout` + counterexample formatting |

### Testing

| Category | Count | Description |
|----------|-------|-------------|
| Default tier | about 16,000 cases | Unit, soundness, contract and differential tests |
| Slow and corpus tiers | about 110 cases | Long-running cases and whole benchmark files |

Soundness test coverage exists for: Linear, ReLU, LeakyReLU, Sigmoid, Tanh, Conv2D, Conv1D, MaxPool2D, AvgPool2D, Flatten, Sign, Upsample, BatchNorm, Probabilistic.

### Documentation

| Document | Description |
|----------|-------------|
| `README.md` | Project overview, usage guide, API reference |
| `docs/theory/theoretical-foundations.md` | Mathematical details for all layers, relaxations, algorithms |
| `docs/theory/probabilistic-verification.md` | Conformal inference theory and API guide |
| `docs/user-guide/lp-solvers.md` | LP solver selection and benchmarking guide |
| `examples/ACASXu/README.md` | ACAS Xu benchmark guide |
| `vnncomp/README.md` | VNN-COMP benchmark guide |

---

## Known Limitations

1. **Falsification assumes hyperbox inputs** — Random sampling and PGD projection operate on axis-aligned bounds `[lb, ub]`. For polytope input sets (Star with non-trivial constraints), counterexamples outside the true input region may be tested, or valid counterexamples may be missed.

2. **Upsample only supports nearest-neighbor** — Bilinear and bicubic interpolation are not implemented. Only integer scale factors work.

3. **OnnxResize requires forward probing** — Scale factors are detected by running a dummy forward pass because not all ONNX attributes are stored.

4. **Hexatope/Octatope MCF solver** — The minimum-cost flow option of `optimize_linear()` is experimental and not certified, and it may return None. The bounds of the two set types come from the LP.

5. **Conv2D requires image-aware sets** — Cannot apply Conv2D to a flat Star or Box; must use ImageStar or ImageZono with known spatial dimensions.

6. **Sigmoid/Tanh have no exact Star method** — Only approximation is available. `method='exact'` is refused for a network with such a layer unless `layer_methods` accepts the approximate rule there.

7. **Approx ReLU neuron classification strategy** — The approximate Star ReLU by default uses the interval estimate of `estimate_bounds()` (predicate bounds, no LP solves) to classify neurons as active/inactive/unstable. This is fast but may over-count unstable neurons, adding unnecessary triangle relaxation constraints. The `relax_method` values `'range'`, `'area'` and `'bound'` solve LPs for a share of the crossing neurons. An alternative is an LP per neuron for tighter classification, which MATLAB NNV uses in `reach_star_approx2`. Investigating the speed-tightness trade-off between these approaches is future work, especially for deep networks where over-approximation error compounds across layers.

---

## To-Do

### Missing Layers

#### High Priority
- [x] **LayerNorm** (`nn.LayerNorm`) and RMSNorm — Used in transformers. One rule for the whole quotient.
- [x] **GELU** (`nn.GELU`), SiLU — Common in transformers. Lines above and below the curve.

#### Medium Priority
- [ ] **Conv3D** (`nn.Conv3d`) — 3D convolutions for volumetric data.
- [ ] **GlobalMaxPool** (`nn.AdaptiveMaxPool2d`) — Like MaxPool but over entire spatial dimensions.
- [ ] **MaxUnpool2D** (`nn.MaxUnpool2d`) — Inverse of MaxPool.
- [ ] **GroupConv** — Grouped convolutions (used in ResNeXt, MobileNet).

#### Low Priority
- [ ] **LSTM / GRU / RNN** — Recurrent layers. Would require unrolling or custom handling.
- [ ] **HardSigmoid / HardSwish** — Piecewise linear approximations to sigmoid/swish.
- [ ] **Attention / MultiHeadAttention** — Transformer core. Complex; involves softmax + matmul.

### Missing Set Type Coverage

These are operations that work for Star/ImageStar but not yet for other set types. Listed in rough priority order:

- [ ] Conv2D on Box (build convolution matrix, apply as affine map)
- [ ] MaxPool2D on Box (interval max over pooling windows)
- [ ] AvgPool2D on Box (interval mean)
- [ ] Concat on Zono (generator concatenation along axis)
- [ ] Slice on Zono (generator slicing)
- [ ] Split on Zono (generator splitting)
- [ ] Residual Add on Zono (Minkowski sum of two Zonos from shared input)
- [ ] LeakyReLU on Hexatope/Octatope
- [ ] Sigmoid/Tanh on Hexatope/Octatope

### Falsification Improvements

- [ ] **Polytope input sampling** — Support non-hyperbox input sets via hit-and-run sampling or LP-based projection for the falsification module.
- [ ] **Gradient-free methods** — CMA-ES or other derivative-free optimizers as alternatives to PGD for networks with zero-gradient activations (e.g., Sign).

### Infrastructure

- [ ] **GitHub Actions CI/CD** — Automated test runs on push/PR.
- [ ] **LP strategy benchmarking** — Benchmark parallel-only vs batch-only vs parallel+batch on high-core-count machines to determine optimal default strategy for `bounds()`.
- [ ] **Approx ReLU neuron classification** — Evaluate the interval estimate of `estimate_bounds()` against an LP per neuron for neuron classification in approximate Star ReLU. Compare speed and tightness trade-off against current hybrid approach. See Known Limitations #7.

### Documentation

- [ ] **CLAUDE.md layer table** — Update to match current state (some entries still show "In progress" for completed layers).

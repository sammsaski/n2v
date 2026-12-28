"""The answers of ``n2v supports <capability>`` (VNN-LIB 2.1, section 6.4).

``CAPABILITIES`` is the one place where they are written. A key is the option without its leading ``--``, a value
the lines printed on stdout. A claim means that a query of that kind is handled in general: the answer is right or
``unknown``. n2v also answers some queries that it does not claim (see the guide "How to verify from the command
line").
"""

CAPABILITIES = {
    # --- 6.4.1 ONNX capabilities ---
    # The lowest and the highest opset. onnxruntime has no kernels for Gemm, Add and others below 7. From 18 on, the
    # loader refuses Split, Pad, Resize and ReduceMean.
    "onnx-opset-versions": ["7", "17"],
    # The reach sets are sound over the real numbers and do not model the rounding inside a network, so no
    # floating-point type may be claimed (section 4.1.6).
    "onnx-element-types": ["real"],
    # No types after a name: every type of --onnx-element-types. An operator is listed when its main form is verified
    # and every form that n2v cannot verify is refused. tests/unit/cli/test_onnx_operators.py runs each of them and
    # fails when a layer type gets a rule in n2v and no operator here. Resize has a rule from opset 11 on.
    "onnx-operators": [
        "Add", "AveragePool", "BatchNormalization", "Cast", "Ceil", "Clip", "Concat", "Constant", "ConstantOfShape",
        "Conv", "ConvTranspose", "Cos", "Div", "Dropout", "Equal", "Erf", "Expand", "Flatten", "Floor", "Gather",
        "Gemm", "GlobalAveragePool", "Greater", "GreaterOrEqual", "Identity", "LayerNormalization", "LeakyRelu",
        "Less", "LessOrEqual", "MatMul", "MaxPool", "Mul", "Neg", "Pad", "Pow", "Reciprocal", "ReduceMean",
        "ReduceSum", "Relu", "Reshape", "Resize", "Round", "Shape", "Sigmoid", "Sign", "Sin", "Slice", "Softmax",
        "Split", "Sqrt", "Squeeze", "Sub", "Tanh", "Transpose", "Unsqueeze", "Upsample", "Where",
    ],
    # --- 6.4.2 VNN-LIB query capabilities ---
    "vnnlib-versions": ["2.0", "2.1"],
    "hidden-node-theories": ["NH"],
    "multiple-input-output-theories": ["SIO"],
    # Queries over two networks run, but a proof loses the link between their inputs for most graphs.
    "multiple-network-theories": ["SNET"],
    "multiple-node-comparison-theories": ["SNC"],
    # Linear terms over outputs and products run too. LIN is not claimed, because a linear constraint over several
    # inputs is refused.
    "arithmetic-complexity-theories": ["BND", "OUTC"],
    # An `or` over inputs becomes one region per alternative.
    "optimised-disjunctive-reasoning": ["false"],
    # --- 6.4.3 Output capabilities ---
    "serialise-assignments": ["true"],
    "unsat-proofs": ["false"],
}

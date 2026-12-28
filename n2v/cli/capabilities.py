"""Answers to ``n2v supports <capability>`` (VNN-LIB 2.0 standard, section 5.4).

=============================================================================
SINGLE SOURCE OF TRUTH FOR THE ``supports`` COMMAND.
Every capability answer lives in the ``CAPABILITIES`` table below and nowhere
else.  Each key is the command-line flag (without the leading ``--``); each
value is the exact list of lines printed on stdout, one per line.

These are the INDEPENDENTLY VERIFIED answers (capability-verification pass:
probe models compared against onnxruntime, see the review report).  The
``verify`` command also reads ``onnx-operators`` from here: it prints a
warning on stderr when a model uses an operator outside that list (the
verdict itself is never changed).
=============================================================================
"""

CAPABILITIES = {
    # --- 5.4.1 ONNX capabilities --------------------------------------------
    # Newline-separated pair: minimum, maximum opset (inclusive).  Below 7
    # onnxruntime has no Gemm-6/Add-6 kernels; at 18 Split/Resize/ReduceMean
    # stop loading.  Opsets 7-10 load via onnx.version_converter -> 13.
    "onnx-opset-versions": ["7", "17"],
    # n2v propagates float64 sets with no floating-point-rounding analysis, so
    # it is NOT float-sound and may only claim `real` (standard section 4.1.6).
    "onnx-element-types": ["real"],
    # "<Op> [element types...]"; an empty type list means every type reported
    # by --onnx-element-types.  Only operators whose common forms are sound and
    # whose unsupported forms fail LOUDLY are listed.  Excluded for silent
    # unsoundness: Sign, Softmax, MaxPool, Pad, AveragePool, Cast (and the
    # ReduceMax/Min/L2/... family, computed as a sum); excluded as only a
    # degenerate form works: Clip, Resize, DequantizeLinear, Shape,
    # ConstantOfShape.
    
    # TODO: automate generating this list of onnx operators supported
    "onnx-operators": [
        "Add", "BatchNormalization", "Ceil", "Concat", "Constant", "Conv",
        "ConvTranspose", "Cos", "Div", "Dropout", "Flatten", "Floor", "Gather",
        "Gemm", "GlobalAveragePool", "LeakyRelu", "MatMul", "Mul", "Neg",
        "Pow", "ReduceMean", "ReduceSum", "Relu", "Reshape", "Round",
        "Sigmoid", "Sin", "Slice", "Split", "Squeeze", "Sub", "Tanh",
        "Transpose", "Unsqueeze", "Upsample",
    ],
    # --- 5.4.2 VNN-LIB query capabilities -----------------------------------
    # Inclusive min/max pair.  Both `(vnnlib-version 2.0)` (PDF grammar) and
    # `(vnnlib-version <2.0>)` (official parser / VNN-COMP corpus) are accepted.
    "vnnlib-versions": ["2.0", "2.0"],
    "hidden-node-theories": ["NH"],
    "multiple-input-output-theories": ["SIO"],
    # Relational (2-network) queries run, but their sat is conceded to
    # unknown, so MENET/MINET are not claimed.
    "multiple-network-theories": ["SNET"],
    "multiple-node-comparison-theories": ["SNC"],
    "arithmetic-complexity-theories": ["BND", "OUTC"],
    # DNF is a syntactic Cartesian product (no lazy/learning strategy).
    "optimised-disjunctive-reasoning": ["false"],
    # --- 5.4.3 Other capabilities -------------------------------------------
    "serialise-assignments": ["true"],
}

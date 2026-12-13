"""
Tests for model preprocessing utilities (softmax stripping).
"""

import pytest
import torch
import torch.nn as nn
import torch.fx

from n2v.utils.model_preprocessing import (
    has_softmax,
    strip_final_softmax,
)


class _SoftmaxNet(nn.Module):
    """Small MLP ending in nn.Softmax, used to exercise the fx GraphModule path."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 3)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        return self.softmax(self.fc2(torch.relu(self.fc1(x))))


class _FunctionalSoftmaxNet(nn.Module):
    """MLP ending in a *functional* softmax (call_function, not a module).

    Traces to a graph whose output is produced by a torch.nn.functional.softmax
    call rather than an nn.Softmax module.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x):
        return torch.nn.functional.softmax(self.fc2(torch.relu(self.fc1(x))), dim=-1)


class _MethodSoftmaxNet(nn.Module):
    """MLP ending in a tensor-method softmax (``x.softmax(-1)``).

    Traces to a graph whose output is produced by a call_method node (target
    'softmax') rather than a module or a call_function.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).softmax(dim=-1)


class TestStripFinalSoftmax:
    """Tests for strip_final_softmax (Sequential and fx GraphModule paths)."""

    def test_sequential_removes_softmax(self):
        """Trailing nn.Softmax is dropped from an nn.Sequential model."""
        torch.manual_seed(0)

        model = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3), nn.Softmax(dim=-1)
        )
        model.eval()

        stripped = strip_final_softmax(model)

        assert not has_softmax(stripped), "Stripped model still contains Softmax"
        assert len(stripped) == 3, "Trailing Softmax should be removed from Sequential"

    def test_sequential_outputs_logits(self):
        """Stripped Sequential outputs pre-softmax logits (re-applying softmax
        reproduces the original probabilities)."""
        torch.manual_seed(0)

        model = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3), nn.Softmax(dim=-1)
        )
        model.eval()
        x = torch.randn(5, 4)

        stripped = strip_final_softmax(model)
        logits = stripped(x)

        assert torch.allclose(torch.softmax(logits, dim=-1), model(x), atol=1e-6)

    def test_sequential_preserves_argmax_and_argmin(self):
        """Dropping softmax leaves the predicted class unchanged for both the
        argmax and argmin conventions, since softmax is order-preserving."""
        torch.manual_seed(0)

        model = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3), nn.Softmax(dim=-1)
        )
        model.eval()
        x = torch.randn(16, 4)

        stripped = strip_final_softmax(model)

        assert torch.equal(stripped(x).argmax(dim=-1), model(x).argmax(dim=-1))
        assert torch.equal(stripped(x).argmin(dim=-1), model(x).argmin(dim=-1))

    def test_graph_module_removes_softmax(self):
        """Trailing Softmax is dropped from a torch.fx.GraphModule via graph
        surgery (the orphaned submodule is replaced with Identity)."""
        torch.manual_seed(0)

        gm = torch.fx.symbolic_trace(_SoftmaxNet())
        gm.eval()
        assert isinstance(gm, torch.fx.GraphModule)
        assert has_softmax(gm)

        stripped = strip_final_softmax(gm)

        assert not has_softmax(stripped), "Stripped GraphModule still contains Softmax"

    def test_graph_module_outputs_logits(self):
        """Stripped GraphModule outputs pre-softmax logits and preserves the
        predicted class."""
        torch.manual_seed(0)

        gm = torch.fx.symbolic_trace(_SoftmaxNet())
        gm.eval()
        x = torch.randn(5, 4)

        stripped = strip_final_softmax(gm)

        assert torch.allclose(torch.softmax(stripped(x), dim=-1), gm(x), atol=1e-6)
        assert torch.equal(stripped(x).argmin(dim=-1), gm(x).argmin(dim=-1))

    def test_graph_module_removes_functional_softmax(self):
        """A trailing functional softmax (call_function) is detected and
        stripped, leaving the model outputting pre-softmax logits."""
        torch.manual_seed(0)

        gm = torch.fx.symbolic_trace(_FunctionalSoftmaxNet())
        gm.eval()
        x = torch.randn(5, 4)
        assert has_softmax(gm), "Functional softmax should be detected before stripping"

        stripped = strip_final_softmax(gm)

        assert not has_softmax(stripped), "Functional softmax should be stripped"
        assert torch.allclose(torch.softmax(stripped(x), dim=-1), gm(x), atol=1e-6)
        assert torch.equal(stripped(x).argmax(dim=-1), gm(x).argmax(dim=-1))

    def test_graph_module_removes_method_softmax(self):
        """A trailing tensor-method softmax (call_method) is detected and
        stripped, leaving the model outputting pre-softmax logits."""
        torch.manual_seed(0)

        gm = torch.fx.symbolic_trace(_MethodSoftmaxNet())
        gm.eval()
        x = torch.randn(5, 4)
        assert has_softmax(gm), "Method softmax should be detected before stripping"

        stripped = strip_final_softmax(gm)

        assert not has_softmax(stripped), "Method softmax should be stripped"
        assert torch.allclose(torch.softmax(stripped(x), dim=-1), gm(x), atol=1e-6)
        assert torch.equal(stripped(x).argmax(dim=-1), gm(x).argmax(dim=-1))


class TestStripFinalSoftmaxEdgeCases:
    """Edge case tests for strip_final_softmax."""

    def test_no_softmax_is_noop(self):
        """A model without a trailing softmax is returned unchanged in value
        as a new object."""
        torch.manual_seed(0)

        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
        model.eval()
        x = torch.randn(5, 4)

        stripped = strip_final_softmax(model)

        assert not has_softmax(stripped)
        assert stripped is not model, "strip_final_softmax should return a new object"
        assert torch.allclose(stripped(x), model(x), atol=1e-6)

    def test_original_model_unchanged(self):
        """The original model still contains its softmax after stripping."""
        torch.manual_seed(0)

        model = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3), nn.Softmax(dim=-1)
        )
        model.eval()

        _ = strip_final_softmax(model)

        assert has_softmax(model), "Original model should be left untouched"

    def test_idempotent(self):
        """Stripping an already-stripped model is a no-op."""
        torch.manual_seed(0)

        gm = torch.fx.symbolic_trace(_SoftmaxNet())
        gm.eval()
        x = torch.randn(5, 4)

        once = strip_final_softmax(gm)
        twice = strip_final_softmax(once)

        assert not has_softmax(twice)
        assert torch.allclose(twice(x), once(x), atol=1e-6)

    def test_non_trailing_softmax_kept(self):
        """A softmax that is not the final layer is not removed."""
        torch.manual_seed(0)

        model = nn.Sequential(
            nn.Linear(4, 8), nn.Softmax(dim=-1), nn.Linear(8, 3)
        )
        model.eval()

        stripped = strip_final_softmax(model)

        assert has_softmax(stripped), "Non-trailing Softmax should be kept"


class TestHasSoftmax:
    """Tests for the has_softmax helper."""

    def test_model_with_softmax(self):
        model = nn.Sequential(nn.Linear(10, 10), nn.Softmax(dim=-1))
        assert has_softmax(model) is True

    def test_model_without_softmax(self):
        model = nn.Sequential(nn.Linear(10, 10), nn.ReLU())
        assert has_softmax(model) is False

    def test_nested_softmax(self):
        model = nn.Sequential(
            nn.Sequential(nn.Linear(10, 8), nn.Softmax(dim=-1)),
            nn.ReLU(),
        )
        assert has_softmax(model) is True

    def test_no_functional_softmax_in_graph_module(self):
        """A GraphModule without any softmax reports False."""
        gm = torch.fx.symbolic_trace(
            nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
        )
        assert has_softmax(gm) is False


def _load_onnx_softmax_model(opset, op="Softmax"):
    """Build a tiny Gemm -> {Softmax|LogSoftmax} ONNX model at the given opset
    and load it through n2v's real load_onnx path.

    onnx2torch converts an ONNX Softmax/LogSoftmax at opset <= 11 to its
    OnnxSoftmaxV1V11 wrapper (not an nn.Softmax); opset >= 13 maps Softmax to
    nn.Softmax. Skips if onnx / onnx2torch are unavailable.
    """
    import os
    import tempfile

    import onnx
    pytest.importorskip("onnx2torch")
    import numpy as np
    from onnx import TensorProto, helper

    from n2v.utils.model_loader import load_onnx

    rng = np.random.RandomState(0)
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    W = helper.make_tensor(
        "W", TensorProto.FLOAT, [4, 4], rng.randn(4, 4).astype(np.float32).flatten()
    )
    B = helper.make_tensor("B", TensorProto.FLOAT, [4], rng.randn(4).astype(np.float32))
    nodes = [
        helper.make_node("Gemm", ["X", "W", "B"], ["H"]),
        helper.make_node(op, ["H"], ["Y"], axis=1),
    ]
    graph = helper.make_graph(nodes, "g", [X], [Y], initializer=[W, B])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 7

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        onnx.save(model, f.name)
        path = f.name
    try:
        return load_onnx(path)
    finally:
        os.unlink(path)


class TestStripFinalSoftmaxOnnxWrapper:
    """strip_final_softmax / has_softmax cover onnx2torch's OnnxSoftmaxV1V11,
    the module an ONNX Softmax at opset <= 11 converts to. It is not an
    nn.Softmax subclass, so the plain isinstance check used to miss it.

    Exercised end-to-end through the real load_onnx -> onnx2torch path."""

    def test_graph_module_strips_opset11_softmax(self):
        """A real opset-11 ONNX Softmax (an OnnxSoftmaxV1V11 call_module in the
        onnx2torch GraphModule) is detected and stripped down to logits."""
        gm = _load_onnx_softmax_model(11, "Softmax")
        x = torch.randn(5, 4)
        assert has_softmax(gm) is True

        stripped = strip_final_softmax(gm)

        assert has_softmax(stripped) is False
        assert torch.allclose(torch.softmax(stripped(x), dim=-1), gm(x), atol=1e-5)
        assert torch.equal(stripped(x).argmax(-1), gm(x).argmax(-1))

    def test_graph_module_keeps_opset11_logsoftmax(self):
        """A real opset-11 ONNX LogSoftmax is not a plain softmax; left as-is."""
        gm = _load_onnx_softmax_model(11, "LogSoftmax")
        x = torch.randn(5, 4)
        assert has_softmax(gm) is False

        stripped = strip_final_softmax(gm)

        assert torch.allclose(stripped(x), gm(x), atol=1e-6)


def _build_opset9_upsample_model(path):
    """Write a tiny opset-9 model that fails to convert the way the upsample
    cGANs do, and return its onnxruntime reference outputs.

    The deprecated opset-9 Upsample op has no onnx2torch converter, so the
    loader upgrades the model to a modern opset. onnx.version_converter
    rewrites Upsample -> Resize but emits empty-named Constant nodes whose
    onnx2torch-generated names ("Constant", "Constant_1", ...) collide with
    the graph's explicitly-named Constant_1; the dropped node then surfaces
    as RuntimeError("Got unexpected input value type (ValueType.UNKNOWN)").
    The Reshape fed by an explicit Constant_1 and the Upsample fed by a
    Constant scales node together reproduce that collision.
    """
    import numpy as np
    from onnx import TensorProto, helper

    rng = np.random.RandomState(0)
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 2, 4])
    W = helper.make_tensor(
        "W", TensorProto.FLOAT, [4, 4], rng.randn(4, 4).astype(np.float32).flatten()
    )
    B = helper.make_tensor("B", TensorProto.FLOAT, [4], rng.randn(4).astype(np.float32))
    shape_const = helper.make_node(
        "Constant", [], ["shp"], name="Constant_1",
        value=helper.make_tensor(
            "v", TensorProto.INT64, [4], np.array([1, 1, 1, 4], np.int64)),
    )
    scales_const = helper.make_node(
        "Constant", [], ["scales"], name="Constant",
        value=helper.make_tensor(
            "s", TensorProto.FLOAT, [4], np.array([1, 1, 2, 1], np.float32)),
    )
    nodes = [
        helper.make_node("Gemm", ["X", "W", "B"], ["H"]),
        shape_const,
        scales_const,
        helper.make_node("Reshape", ["H", "shp"], ["R"]),
        helper.make_node("Upsample", ["R", "scales"], ["Y"], mode="nearest"),
    ]
    graph = helper.make_graph(nodes, "g", [X], [Y], initializer=[W, B])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])
    model.ir_version = 6

    import onnx
    onnx.save(model, path)


class TestOpset9UpsampleLoadShim:
    """The opset-upgrade shim in load_onnx recovers the upsample cGANs
    (cgan_2023 / cgan2026), whose opset-9 Upsample op leaves a node-name
    collision after onnx.version_converter rewrites it to Resize. Exercised
    end-to-end through the real load_onnx -> onnx2torch path. (Issue #48)"""

    def test_loads_and_matches_onnxruntime(self, tmp_path):
        import warnings

        import onnxruntime as ort
        pytest.importorskip("onnx2torch")
        pytest.importorskip("onnxsim")
        import numpy as np

        from n2v.utils.model_loader import load_onnx

        path = str(tmp_path / "upsample9.onnx")
        _build_opset9_upsample_model(path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = load_onnx(path)

        x = np.random.RandomState(1).randn(1, 4).astype(np.float32)
        sess = ort.InferenceSession(path)
        ref = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        with torch.no_grad():
            out = model(torch.from_numpy(x)).numpy()

        assert out.shape == ref.shape
        assert np.allclose(out, ref, atol=1e-5)

    def test_upgradeable_conversion_error_discriminates(self):
        from n2v.utils.model_loader import _is_upgradeable_conversion_error

        assert _is_upgradeable_conversion_error(
            NotImplementedError("Converter is not implemented (Upsample, version=9)"))
        assert _is_upgradeable_conversion_error(
            RuntimeError("Got unexpected input value type (ValueType.UNKNOWN)"))
        # An unrelated failure must propagate, not trigger an opset upgrade.
        assert not _is_upgradeable_conversion_error(RuntimeError("some other error"))


# --------------------------------------------------------------------------- #
# has_softmax on every form, and the state that stripping leaves.             #
# --------------------------------------------------------------------------- #


def _traced_call(form):
    """A traced module whose forward is ``form(x)``."""
    class _Net(nn.Module):
        def forward(self, x):
            return form(x)
    return torch.fx.symbolic_trace(_Net())


class TestHasSoftmaxForms:
    """has_softmax on every form of a softmax and of a log-softmax."""

    def test_every_softmax_call_form_is_found(self):
        """``torch.softmax``, ``F.softmax`` with its input by keyword and the
        tensor method ``.softmax`` in a traced graph count as softmax.
        Catches a call form that is not recognized (the method form, a match
        on the function object instead of its name)."""
        forms = [lambda z: torch.softmax(z, -1),
                 lambda z: torch.nn.functional.softmax(input=z, dim=-1),
                 lambda z: z.softmax(-1)]
        for form in forms:
            assert has_softmax(_traced_call(form)) is True

    def test_log_softmax_forms_are_not_softmax(self):
        """A LogSoftmax is not a plain softmax in any form: an nn.LogSoftmax
        in a Sequential or a traced graph, ``F.log_softmax`` and the tensor
        method ``.log_softmax``. Catches a LogSoftmax module accepted as a
        softmax and a call matched by a name that contains 'softmax'
        (stripping either would turn log-probabilities into logits)."""
        forms = [lambda z: torch.nn.functional.log_softmax(z, -1),
                 lambda z: z.log_softmax(-1)]
        models = [nn.Sequential(nn.Linear(3, 3), nn.LogSoftmax(dim=-1)),
                  torch.fx.symbolic_trace(
                      nn.Sequential(nn.Linear(3, 3), nn.LogSoftmax(dim=-1)))]
        models += [_traced_call(form) for form in forms]
        for model in models:
            assert has_softmax(model) is False, model


class TestStripFinalSoftmaxState:
    """strip_final_softmax works on a copy and returns it in eval mode."""

    def test_result_is_in_eval_mode_and_the_caller_keeps_its_mode(self):
        """From a Sequential with a Dropout and a trailing softmax in training
        mode, and from a traced GraphModule in training mode, every module of
        the result is in eval mode (the docstring promises it), while the
        caller's model stays in training mode with its softmax. Catches the
        final eval() left out (the rebuilt Sequential comes back in training
        mode) and a stripping that works on the caller's model."""
        for model in (nn.Sequential(nn.Linear(4, 6), nn.Dropout(0.5),
                                    nn.Linear(6, 3), nn.Softmax(dim=-1)),
                      torch.fx.symbolic_trace(_SoftmaxNet())):
            model.train()
            stripped = strip_final_softmax(model)
            training = [n or "<root>" for n, m in stripped.named_modules()
                        if m.training]
            assert not training, f"modules in training mode: {training}"
            assert all(m.training for m in model.modules())
            assert has_softmax(model)

    def test_trailing_softmax_with_a_second_user_is_stripped(self):
        """A traced module whose trailing softmax output also feeds an unused
        ``.sum()``: the output node reads the softmax, so it is a trailing
        softmax and the stripped model must return exactly the logits, not
        crash (a model returned with its softmax would be verified for
        probabilities where logits are specified). The neighbour without the
        second user is
        ``TestStripFinalSoftmax::test_graph_module_removes_softmax``."""
        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 3)
                self.sm = nn.Softmax(dim=-1)

            def forward(self, x):
                p = self.sm(self.fc(x))
                _ = p.sum()
                return p

        net = _Net().eval()
        gm = torch.fx.symbolic_trace(net)
        x = torch.randn(5, 4)
        with torch.no_grad():
            got = strip_final_softmax(gm)(x)
            assert torch.equal(got, net.fc(x))

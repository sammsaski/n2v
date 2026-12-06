"""The exception types of ``n2v.errors``.

The promise: one ``except N2VError`` catches every deliberate error of n2v, and each type is still
caught by the built-in exception that code written against earlier versions names
(``NotImplementedError`` for an unsupported operation, ``ValueError`` for a specification or a model
that cannot be used).
"""
import pytest

from n2v.errors import ModelError, N2VError, SpecError, UnsupportedError
from n2v.utils.vnnlib2 import VNNLibParseError, load_vnnlib_v2


@pytest.mark.parametrize("error, builtin", [
    (UnsupportedError, NotImplementedError),
    (SpecError, ValueError),
    (ModelError, ValueError),
])
def test_each_error_type_is_an_n2v_error_and_its_builtin(error, builtin):
    """Catches a type detached from ``N2VError`` or from the built-in that callers catch today."""
    assert issubclass(error, N2VError) and issubclass(error, builtin)
    with pytest.raises(builtin, match="the message"):
        raise error("the message")
    with pytest.raises(N2VError, match="the message"):
        raise error("the message")


def test_the_error_types_are_distinct():
    """An unsupported operation is neither a bad specification nor a bad model, and the reverse:
    a handler of one kind must not swallow another. ``N2VError`` itself is none of the built-ins.
    Catches a type made a subclass of another to save a line."""
    kinds = [UnsupportedError, SpecError, ModelError]
    for a in kinds:
        for b in kinds:
            assert (a is b) == issubclass(a, b)
    assert not issubclass(UnsupportedError, ValueError)
    assert not issubclass(SpecError, NotImplementedError) and not issubclass(ModelError, NotImplementedError)
    assert not issubclass(N2VError, (ValueError, NotImplementedError))


# A VNN-LIB 2.0 text whose assertion names a tensor that no declaration has.
_UNDECLARED_NAME = """(vnnlib-version <2.0>)
(declare-network N
    (declare-input X float32 [1, 1])
    (declare-output Y float32 [1, 1])
)
(assert (>= X[0,0] 0.0))
(assert (<= X[0,0] 1.0))
(assert (>= Z[0,0] 0.5))
"""


@pytest.mark.parametrize("caught_as", [SpecError, N2VError, VNNLibParseError, ValueError])
def test_a_vnnlib_parse_error_is_a_spec_error_and_still_a_value_error(caught_as):
    """The 2.0 reader refuses a text outside its fragment with ``VNNLibParseError``. That error is
    caught under its own name, as ``SpecError``, as ``N2VError``, and as ``ValueError`` as before.
    Catches the parse error detached from either side."""
    with pytest.raises(caught_as) as refusal:
        load_vnnlib_v2("undeclared.vnnlib", text=_UNDECLARED_NAME)
    assert type(refusal.value) is VNNLibParseError

"""Exception types of n2v.

:class:`N2VError` is the base class of the errors that n2v raises on purpose. Each
subclass also derives from the built-in exception for the same situation, so code
that catches ``ValueError`` or ``NotImplementedError`` catches it too.
"""


class N2VError(Exception):
    """Base class of the errors that n2v raises on purpose."""


class UnsupportedError(N2VError, NotImplementedError):
    """The requested operation has no rule in n2v.

    Example: a layer that cannot be reached with the given set type and method.
    The message names the operation, the set type, the method and, where one
    exists, the alternative. n2v raises this error; it does not fall back to
    another method without saying so.
    """


class SpecError(N2VError, ValueError):
    """A specification that n2v cannot read, or that states no valid property.

    The message names the file and the construct.
    """


class ModelError(N2VError, ValueError):
    """A model that n2v cannot analyze faithfully."""

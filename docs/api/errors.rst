Errors
======

The errors that n2v raises on purpose. N2VError is the base class. Each of the other classes also derives from the built-in exception of the same situation, so code that catches NotImplementedError or ValueError catches them too. UnsupportedError is exported by `import n2v`; the others are in the modules n2v.errors and n2v.utils.vnnlib2.

.. autoexception:: n2v.UnsupportedError

.. autoexception:: n2v.errors.N2VError

.. autoexception:: n2v.errors.SpecError

.. autoexception:: n2v.errors.ModelError

.. autoexception:: n2v.utils.vnnlib2.VNNLibParseError

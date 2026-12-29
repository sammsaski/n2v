# Reachability

These guides run `n2v.reach`: they choose its set type and method, handle layers without an exact rule, check a network before a run and read what a run reports.

- [How to choose a set type and a method](choose-a-set-type-and-a-method.md): a table for the choice, with what `n2v.check_support` reports and runs measured on a small and on a deeper network.
- [How to accept an approximation at one layer](accept-an-approximation-at-one-layer.md): the refusal of `'exact'`, the two kinds of key of `layer_methods`, and what the result then states.
- [How to check support before a run](check-support-before-a-run.md): `n2v.check_support` and how to read its report.
- [How to verify a network with a neural ODE](verify-a-neural-ode.md): the layer `n2v.nn.NeuralODE`, its sets at every time, and what to do when they are wide.
- [How to read the record of a run](read-the-record-of-a-run.md): every line and column of the printed record, and the same facts from the `ReachResult`.
- [How to bound the outputs from the command line](bound-the-outputs-from-the-command-line.md): run the `n2v reach` command over the input regions of a property.

```{toctree}
:hidden:

choose-a-set-type-and-a-method
accept-an-approximation-at-one-layer
check-support-before-a-run
verify-a-neural-ode
read-the-record-of-a-run
bound-the-outputs-from-the-command-line
```

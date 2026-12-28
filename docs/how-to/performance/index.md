# Performance

The guides of this group are about the time of a run, namely the choice of the solver of linear programs, and work in parallel.

- [How to choose an LP solver](choose-an-lp-solver.md): name the solver for a process, a block of code or one run, and see what the choice changes.
- [How to run in parallel](run-in-parallel.md): send the stars of the exact method to worker processes, and solve the bounds of a star on threads.

On graph and convolutional networks n2v also keeps the linear programs small. This needs no setting: see [Cone linear programs](../../overview/cone-linear-programs.md).

```{toctree}
:hidden:

choose-an-lp-solver
run-in-parallel
```

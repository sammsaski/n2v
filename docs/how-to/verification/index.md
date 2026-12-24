# Verification

The guides of this group turn a network and a specification into a verdict: `SAT`, `UNSAT` or `UNKNOWN`.

- [How to verify a specification](verify-a-specification.md): run `n2v.verify` with the default stages or with chosen ones, and read the result.
- [How to search for a counterexample](search-for-a-counterexample.md): run `n2v.falsify`, choose its attacks and set their budget.
- [How to read an `UNKNOWN`](read-an-unknown.md): find out why no stage decided, and what to try next.
- [How to verify a Kolmogorov-Arnold network](verify-a-kan.md): load a KAN, choose among star sets, CROWN bounds and a MILP, and compute its reachable sets.
- [How to verify a neural barrier function](verify-a-neural-barrier-function.md): prove or refute that a network keeps a controlled system safe.

```{toctree}
:hidden:

verify-a-specification
search-for-a-counterexample
read-an-unknown
verify-a-kan
verify-a-neural-barrier-function
```

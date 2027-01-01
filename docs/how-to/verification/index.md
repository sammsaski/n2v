# Verification

The guides of this group turn a network and a specification into a verdict: `SAT`, `UNSAT` or `UNKNOWN`.

- [How to verify a specification](verify-a-specification.md): run `n2v.verify` with the default stages or with chosen ones, and read the result.
- [How to verify from the command line](verify-from-the-command-line.md): run the `n2v` command on a VNN-LIB query, and read its output.
- [How to verify a list of questions](verify-a-list-of-questions.md): run the `n2v batch` command on an `instances.csv` of VNN-COMP or on a list of your own.
- [How to search for a counterexample](search-for-a-counterexample.md): run `n2v.falsify`, choose its attacks and set their budget.
- [How to verify an image under rotation, blur, light or a patch](verify-a-perturbed-image.md): prove that a class stays for every angle, blur or position of a patch.
- [How to read an `UNKNOWN`](read-an-unknown.md): find out why no stage decided, and what to try next.
- [How to verify a Kolmogorov-Arnold network](verify-a-kan.md): load a KAN, choose among star sets, CROWN bounds and a MILP, and compute its reachable sets.
- [How to verify a neural barrier function](verify-a-neural-barrier-function.md): prove or refute that a network keeps a controlled system safe.

```{toctree}
:hidden:

verify-a-specification
verify-from-the-command-line
verify-a-list-of-questions
search-for-a-counterexample
verify-a-perturbed-image
read-an-unknown
verify-a-kan
verify-a-neural-barrier-function
```

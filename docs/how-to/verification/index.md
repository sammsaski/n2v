# Verification

The guides of this group turn a network and a specification into a verdict: `SAT`, `UNSAT` or `UNKNOWN`.

- [How to verify a specification](verify-a-specification.md): run `n2v.verify` with the default stages or with chosen ones, and read the result.
- [How to verify from the command line](verify-from-the-command-line.md): run the `n2v` command on a VNN-LIB query, and read its output.
- [How to search for a counterexample](search-for-a-counterexample.md): run `n2v.falsify`, choose its attacks and set their budget.
- [How to read an `UNKNOWN`](read-an-unknown.md): find out why no stage decided, and what to try next.

```{toctree}
:hidden:

verify-a-specification
verify-from-the-command-line
search-for-a-counterexample
read-an-unknown
```

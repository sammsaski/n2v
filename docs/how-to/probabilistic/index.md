# Probabilistic reachability

The guides of this group compute a box that holds most outputs of a model with a stated coverage and confidence, from samples of the model alone.

- [How to bound a black-box model](bound-a-black-box-model.md): run `n2v.conformal_reach` on a function that n2v can only call, and read the statement of the box.
- [How to choose the surrogate and the sample sizes](choose-the-surrogate-and-the-sample-sizes.md): set the fields of `ConformalReachConfig` and see what each one trades.

```{toctree}
:hidden:

bound-a-black-box-model
choose-the-surrogate-and-the-sample-sizes
```

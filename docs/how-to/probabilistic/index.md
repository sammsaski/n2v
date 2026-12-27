# Probabilistic reachability

The guides of this group make statements about most outputs of a model with a stated confidence, from samples of the model alone.

- [How to bound a black-box model](bound-a-black-box-model.md): run `n2v.conformal_reach` on a function that n2v can only call, and read the statement of the box.
- [How to certify a property from samples](certify-a-property-from-samples.md): bound how often a random input violates a property, with `n2v.clopper_pearson_verify`, and certify a box of outputs.
- [How to join proofs and samples](join-proofs-and-samples.md): bound the share of inputs that a small change can break, with `n2v.verify_samples`.
- [How to choose the surrogate and the sample sizes](choose-the-surrogate-and-the-sample-sizes.md): set the fields of `ConformalReachConfig` and see what each one trades.

```{toctree}
:hidden:

bound-a-black-box-model
certify-a-property-from-samples
join-proofs-and-samples
choose-the-surrogate-and-the-sample-sizes
```

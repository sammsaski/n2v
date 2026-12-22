# Neural CBF Verification

Proves or refutes the conditions of control barrier functions represented by
neural networks.

```bash
python examples/NeuralCBF/verify_cbf.py       # inverted pendulum, KAN and tanh barriers
python examples/NeuralCBF/benchmark_cbf.py    # 3 plants x 5 architectures
```

`verify_cbf.py` first checks a trained KAN barrier certificate with a KAN
controller. The cubic version is verified. The piecewise-linear version meets both
sign conditions, but its derivative condition is refuted with a counterexample.
It then verifies a small tanh barrier, with a controller in the loop and for the
best admissible input.

`benchmark_cbf.py` fits tanh, SiLU, ReLU and KAN networks to the same quadratic
barrier for each plant in `systems.py`, passes all of them to the same `verify_cbf`
call, and checks every verdict independently.

Verdict, seconds and boxes (one thread):

| Plant | Input | tanh | silu | relu | kan-cubic | kan-pwl |
|---|---|---|---|---|---|---|
| pendulum | controller | verified, 0.14 s, 1253 | verified, 0.15 s, 1623 | verified, 0.16 s, 1159 | verified, 0.78 s, 1189 | falsified, 0.29 s, 78 |
| pendulum | best admissible | verified, 0.13 s, 414 | verified, 0.14 s, 590 | verified, 0.19 s, 382 | verified, 0.68 s, 374 | falsified, 0.24 s, 63 |
| van-der-pol | none | verified, 0.12 s, 880 | verified, 0.12 s, 894 | falsified, 0.13 s, 720 | verified, 0.54 s, 702 | falsified, 0.23 s, 65 |
| rigid-body | controller | verified, 0.28 s, 4079 | verified, 0.35 s, 5869 | verified, 0.34 s, 3567 | verified, 0.96 s, 1565 | verified, 0.50 s, 2261 |
| rigid-body | best admissible | verified, 0.26 s, 1314 | verified, 0.33 s, 1860 | verified, 0.30 s, 1100 | verified, 0.78 s, 236 | verified, 0.48 s, 370 |

Every refuted barrier fails only the derivative condition.

Fitting is ordinary regression and gives no guarantee, so refuted networks are
expected: finding them is what the verifier is for.

Guide: [docs/user-guide/neural-cbf.md](../../docs/user-guide/neural-cbf.md).
Theory: [docs/theory/neural-cbf.md](../../docs/theory/neural-cbf.md).

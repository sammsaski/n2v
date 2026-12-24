# Neural CBF Verification

Proves or refutes the conditions of control barrier functions represented by
neural networks.

```bash
python examples/NeuralCBF/verify_cbf.py       # inverted pendulum, KAN and tanh barriers
python examples/NeuralCBF/benchmark_cbf.py    # 3 plants x 5 architectures
python examples/NeuralCBF/benchmark_cbf.py --systems double-pendulum \
    --barriers tanh silu kan-cubic --bounds crown interval --timeout 120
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
| pendulum | controller | verified, 0.18 s, 395 | verified, 0.16 s, 399 | verified, 0.13 s, 331 | verified, 0.61 s, 345 | falsified, 0.24 s, 64 |
| pendulum | best admissible | verified, 0.16 s, 294 | verified, 0.15 s, 286 | verified, 0.15 s, 280 | verified, 0.61 s, 252 | falsified, 0.19 s, 49 |
| van-der-pol | none | verified, 0.16 s, 222 | verified, 0.17 s, 214 | falsified, 0.13 s, 408 | verified, 0.53 s, 170 | falsified, 0.26 s, 39 |
| rigid-body | controller | verified, 0.27 s, 855 | verified, 0.30 s, 1159 | verified, 0.34 s, 1331 | verified, 0.89 s, 333 | verified, 0.64 s, 561 |
| rigid-body | best admissible | verified, 0.22 s, 412 | verified, 0.26 s, 588 | verified, 0.28 s, 598 | verified, 0.71 s, 120 | verified, 0.48 s, 842 |

Every refuted barrier fails only the derivative condition.

With four states, the choice of bounds matters. For two coupled pendulums, this is the
verdict on the derivative condition, with the seconds and boxes for all conditions and
a limit of 120 s and 1,000,000 boxes:

| Barrier | Input | `bounds='crown'` | `bounds='interval'` |
|---|---|---|---|
| silu | controller | verified, 16 s, 38367 | unknown, 55 s, 1023999 |
| silu | best admissible | verified, 10 s, 26728 | verified, 11 s, 115414 |
| kan-cubic | controller | verified, 52 s, 52229 | unknown, 121 s, 823768 |
| kan-cubic | best admissible | verified, 15 s, 30974 | verified, 13 s, 87892 |
| tanh | controller | verified, 19 s, 70009 | unknown, 61 s, 1022149 |
| tanh | best admissible | verified, 17 s, 53114 | verified, 10 s, 164716 |

The tanh barrier meets the derivative condition but is refuted on the unsafe set.

Fitting is ordinary regression and gives no guarantee, so refuted networks are
expected: finding them is what the verifier is for.

Guide: [How to verify a neural barrier function](../../docs/how-to/verification/verify-a-neural-barrier-function.md).
Method: [Neural barrier functions](../../docs/overview/neural-barrier-functions.md).

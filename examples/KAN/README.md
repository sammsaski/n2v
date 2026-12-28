# KAN Verification

Verification of Kolmogorov-Arnold networks (KANs), whose edges carry learned
B-splines. The networks and queries used here are bundled in
`tests/fixtures/kan/`.

```bash
python examples/KAN/verify_kan.py                 # a tour in a few lines
python examples/KAN/benchmark_kan.py --step 6     # quick benchmark
python examples/KAN/benchmark_kan.py              # all queries
```

`benchmark_kan.py` runs every method on seven trained networks and compares each
verdict with that of an independent implementation. It exits with an error if
one contradicts it.

Queries decided, and mean seconds per query (one thread; about 0.1 s of it is the
search for counterexamples that every method starts with):

| Network (queries) | ibp | crown | alpha-crown | beta-crown | star-approx | star-split | star-exact | milp |
|---|---|---|---|---|---|---|---|---|
| e1-annulus-pwl (60) | 41 / 0.08 s | 45 / 0.08 s | 49 / 0.12 s | 60 / 0.14 s | 46 / 0.09 s | – | 60 / 0.15 s | 60 / 0.10 s |
| e1-annulus-cubic (60) | 57 / 0.14 s | 60 / 0.14 s | 60 / 0.17 s | 60 / 0.17 s | 60 / 0.15 s | 60 / 0.34 s | – | – |
| cs5-moons-pwl (60) | 51 / 0.12 s | 56 / 0.12 s | 60 / 0.17 s | 60 / 0.17 s | 58 / 0.13 s | – | 60 / 0.29 s | 60 / 0.16 s |
| cs1-barrier-pwl (65) | 60 / 0.12 s | 63 / 0.12 s | 64 / 0.18 s | 65 / 0.17 s | 64 / 0.13 s | – | 65 / 0.19 s | 65 / 0.14 s |
| cs1-barrier-cubic (65) | 59 / 0.18 s | 65 / 0.18 s | 65 / 0.24 s | 65 / 0.23 s | 65 / 0.20 s | 65 / 0.24 s | – | – |
| cs1-ctrl-pwl (64) | 63 / 0.12 s | 64 / 0.12 s | 64 / 0.19 s | 64 / 0.19 s | 64 / 0.14 s | – | 64 / 0.93 s | 64 / 0.18 s |
| cs1-ctrl-cubic (64) | 63 / 0.19 s | 64 / 0.19 s | 64 / 0.25 s | 64 / 0.25 s | 64 / 0.21 s | 64 / 0.29 s | – | – |

No verdict on the 438 queries contradicts the reference. The exact star method
needs 9 stars for a `[2, n_out]` layer with 2, 8, 32 or 128 outputs alike.

Guide: [How to verify a Kolmogorov-Arnold network](../../docs/how-to/verification/verify-a-kan.md).
Method: [Kolmogorov-Arnold networks](../../docs/overview/kolmogorov-arnold-networks.md).

Reference: Ben Wooding and Taylor T. Johnson, "Formal Verification of
Kolmogorov-Arnold Networks", ICLR 2027.

# How to bound the outputs from the command line

The command `n2v reach` prints a lower and an upper bound of every output of a network, over the input regions of a property. This guide runs it on one network of the ACAS Xu benchmark.

```bash
n2v reach examples/tutorial/data/acasxu/prop_3.vnnlib \
    --network examples/tutorial/data/acasxu/ACASXU_run2a_1_5_batch_2000.onnx
```

```text
region 1 of 1: approx, 1 set, 0.2 s
        lower    upper
Y_0  -3.54302   10.412
Y_1  -5.75659  11.2165
Y_2  -4.69894  11.4901
Y_3  -5.31723   15.761
Y_4  -4.23032  15.1104
```

The bounds hold for every input of the region. The printed decimals are rounded outward, so they are bounds too. The command reads only the inputs of the property. Its unsafe outputs play no part.

A property can have several input regions, and each one gets its own table.

## Options

| Option | Meaning |
|---|---|
| `--method exact` | Compute the reachable set itself. The bounds are the tightest ones, up to about 1e-7, and the run can take much longer. |
| `--workers N` | The number of cores of the exact method. |
| `--timeout SECONDS` | Stop after this time, without a result. |
| `--out FILE` | Write the bounds to a CSV file as well, with every digit. |

## Related pages

- [How to choose a set type and a method](choose-a-set-type-and-a-method.md): the same computation in Python with `n2v.reach`, which also returns the sets and not only their bounds.
- [How to verify from the command line](../verification/verify-from-the-command-line.md) and [How to verify a list of questions](../verification/verify-a-list-of-questions.md).

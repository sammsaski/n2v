# Case Studies: Vision, Speech, Depth, Spiking

Four networks, one call. Each study perturbs an input with uniform noise and uses
`scenario_verify` to bound the probability that a property fails:

```python
result = scenario_verify(model, Box(x - eps, x + eps), violates, n_samples=2000, tau=0.01)
print(result.verdict, "bound", result.epsilon_total)
```

| Case | Network | Input | Property under noise |
|---|---|---|---|
| `vision` | CNN, trained here | handwritten digits from scikit-learn | the class does not change |
| `speech` | [Silero VAD](https://github.com/snakers4/silero-vad), pretrained and recurrent | 0.5 s audiobook clips | speech is still detected |
| `depth` | encoder-decoder, trained here | synthetic scenes | the distance ahead changes by at most 10% |
| `spiking` | leaky integrate-and-fire neurons, 20 time steps, trained here | handwritten digits | the class does not change |

## Run

```bash
pip install scikit-learn
pip install silero-vad onnxruntime                # only for speech
python examples/CaseStudies/case_studies.py       # or: case_studies.py depth --quick
```

## Results

2,000 draws per input, ten inputs, tolerance 1%, confidence 1 - 1e-6, one CPU thread:

| Case | Noise | Certified | Median bound | Seconds per input | Exceeded | Proved by star sets |
|---|---|---|---|---|---|---|
| `vision` | 0.02 | 10/10 | 0.83% | 0.01 | 0 | 9/10 |
| `vision` | 0.1 | 9/10 | 0.83% | 0.01 | 0 | 0/10 |
| `vision` | 0.2 | 5/10 | 1.05% | 0.01 | 0 | 0/10 |
| `speech` | 0.02 | 10/10 | 0.83% | 4.42 | 0 |  |
| `speech` | 0.05 | 9/10 | 0.83% | 4.57 | 0 |  |
| `speech` | 0.1 | 7/10 | 0.83% | 4.49 | 0 |  |
| `depth` | 0.1 | 10/10 | 0.83% | 0.29 | 0 |  |
| `depth` | 0.2 | 10/10 | 0.83% | 0.29 | 0 |  |
| `depth` | 0.4 | 0/10 | 1.84% | 0.27 | 0 |  |
| `spiking` | 0.02 | 10/10 | 0.83% | 0.08 | 0 |  |
| `spiking` | 0.1 | 8/10 | 0.83% | 0.07 | 0 |  |
| `spiking` | 0.2 | 5/10 | 1.03% | 0.08 | 0 |  |

"Certified" counts the inputs whose bound is at most the tolerance. A few draws may
violate the property even then. The verdict is `SAT` in that case and comes with the
input that was found.

"Exceeded" counts certificates whose bound was exceeded by the violation rate on 2,000
fresh draws. For `depth`, the script also prints an interval for the distance ahead from
`scenario_reach`.

## What the certificates mean

- They are about random noise from the given distribution, not about the worst case. The
  last column shows the difference: star sets prove the property for *every* noise
  vector, and succeed only for much smaller noise.
- They hold for one input at a time.
- A bound above the tolerance is an abstention, not a proof that the property fails.
- The networks are small, and the depth scenes are synthetic. The studies show how to set
  up a verification, not how good the models are.

## Use your own network

`scenario_verify` takes any function from a batch of inputs to a batch of outputs, so
the network may be recurrent, non-differentiable or behind an API. Each output must
depend only on its own input. Copy one of the `Case` builders in `case_studies.py` and
replace `model` and `violates`.

## Data

`data/speech_clips.npz` holds ten clips of a LibriVox recording of *Sense and
Sensibility*, which is in the public domain. They were cut from the test data of
PocketSphinx.

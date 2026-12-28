"""
Four case studies for probabilistic verification: vision, speech, depth, spiking.

Each study takes a network, a few inputs, and a property. Noise is drawn uniformly
from an L-infinity ball around the input, and n2v bounds the probability that the
property fails:

    vision   CNN on scikit-learn's digits; the class must not change.
    speech   pretrained Silero voice detector on audiobook clips; speech must still
             be detected. Needs `pip install silero-vad onnxruntime`.
    depth    encoder-decoder on synthetic scenes; the distance to the nearest object
             ahead must stay within 10 %.
    spiking  leaky integrate-and-fire network on the digits; the class must not change.

The verifier sees the networks only as functions, so the recurrent detector and the
non-differentiable spikes need no special treatment. The vision, depth and spiking
networks are trained here, which takes a few seconds each.

    python examples/CaseStudies/case_studies.py                 # all, about three minutes
    python examples/CaseStudies/case_studies.py spiking --quick
"""

import argparse
import importlib.util
import time
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from n2v.probabilistic import scenario_reach, scenario_verify
from n2v.sets import Box, HalfSpace

TAU = 0.01      # tolerated probability of a violation
BETA = 1e-6     # failure probability of a certificate


@dataclass
class Case:
    """A network as a function on batches, and problems (input, violates)."""
    name: str
    model: Callable[[np.ndarray], np.ndarray]
    problems: List[Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]]
    noise: Sequence[float]
    network: Optional[nn.Module] = None
    labels: Optional[np.ndarray] = None
    output: Optional[Callable[[np.ndarray], np.ndarray]] = None


@dataclass
class Row:
    """The result for one input at one noise level."""
    case: str
    noise: float
    verdict: str                        # 'SAT' if a draw violates the property
    bound: float                        # on the violation probability
    seconds: float
    fresh_rate: Optional[float]         # violation rate on draws that were not used

    @property
    def certified(self) -> bool:
        """Whether violations are as rare as tolerated, also when a draw is one."""
        return self.bound <= TAU


def certify(case, noise=None, n_inputs=None, n_samples=2000, fresh=0) -> List[Row]:
    """Certify every input of a case at every noise level."""
    rows = []
    for eps in case.noise if noise is None else noise:
        for i, (x, violates) in enumerate(case.problems[:n_inputs]):
            t = time.time()
            result = scenario_verify(case.model, Box(x - eps, x + eps), violates,
                                     n_samples=n_samples, batch_size=500, beta=BETA, tau=TAU,
                                     seed=i)
            t = time.time() - t
            rate = None
            if fresh:
                rng = np.random.default_rng(10_000 + i)
                bad = 0
                for start in range(0, fresh, 500):
                    size = min(500, fresh - start)
                    draws = x + rng.uniform(-eps, eps, (size, x.size))
                    bad += np.count_nonzero(violates(case.model(draws.astype(np.float32))))
                rate = bad / fresh
            rows.append(Row(case.name, eps, result.verdict, result.epsilon_total, t, rate))
    return rows


def reach_interval(case, i, eps, n_samples=2000):
    """Interval of a scalar output under noise, and the probability of leaving it."""
    x = case.problems[i][0]
    box = scenario_reach(case.output, Box(x - eps, x + eps), n_samples=n_samples,
                         beta=BETA, seed=i)
    return float(box.lb.item()), float(box.ub.item()), box.epsilon


# ------------------------------------------------------------------ networks

def _numpy(net):
    """The network as a function on NumPy batches."""
    def run(x):
        with torch.no_grad():
            return net(torch.from_numpy(x)).numpy()
    return run


def _train(net, x, y, loss, epochs, lr=3e-3):
    """Train with Adam on batches of 64, reproducibly."""
    torch.manual_seed(0)
    opt = torch.optim.Adam(net.parameters(), lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            loss(net(x[idx]), y[idx]).backward()
            opt.step()
    return net.eval()


def _digits():
    """The 8 x 8 digits that ship with scikit-learn, as training and test sets."""
    from sklearn.datasets import load_digits
    x, y = load_digits(return_X_y=True)
    x = torch.tensor(x / 16, dtype=torch.float32)
    return x[:1400], torch.tensor(y[:1400]), x[1400:], y[1400:]


def _classification(name, net, epochs, noise):
    """Train a digit classifier. Its problems are the first ten test images that it classifies
    correctly.
    """
    x, y, x_test, y_test = _digits()
    _train(net, x, y, F.cross_entropy, epochs)
    model = _numpy(net)
    correct = np.flatnonzero(model(x_test.numpy()).argmax(1) == y_test)
    print(f'{name}: test accuracy {len(correct) / len(y_test):.1%}')
    pick = correct[:10]
    problems = [(x_test[i].numpy(), lambda out, c=y_test[i]: out.argmax(1) != c) for i in pick]
    return Case(name, model, problems, noise, net, y_test[pick])


def vision(quick=False) -> Case:
    """A convolutional network that reads digits. It is small enough to compare with star sets."""
    torch.manual_seed(0)
    cnn = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                        nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU(),
                        nn.Flatten(), nn.Linear(128, 10))
    case = _classification('vision', nn.Sequential(nn.Unflatten(1, (1, 8, 8)), cnn),
                           5 if quick else 20, (0.02, 0.1, 0.2))
    case.network = cnn            # on images, for the comparison with star sets
    return case


class _Spike(torch.autograd.Function):
    """Step function, with a smooth surrogate for its derivative in training."""

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors
        return g / (1 + 5 * v.abs()) ** 2


class SpikingNet(nn.Module):
    """Two layers of leaky integrate-and-fire neurons; the output counts spikes."""

    def __init__(self, sizes=(64, 100, 10), steps=20, decay=0.9):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(*sizes[:2]), nn.Linear(*sizes[1:])
        self.steps, self.decay = steps, decay

    def spikes(self, x):
        """Output spikes, steps x batch x classes."""
        # The input is a constant current. v1 and v2 are the membrane potentials of the two layers,
        # and a neuron spikes above 1.
        current = self.fc1(x)
        v1, v2, out = torch.zeros_like(current), 0.0, []
        for _ in range(self.steps):
            v1 = self.decay * v1 + current
            s1 = _Spike.apply(v1 - 1)
            v1 = v1 - s1                          # reset by subtraction
            v2 = self.decay * v2 + self.fc2(s1)
            s2 = _Spike.apply(v2 - 1)
            v2 = v2 - s2
            out.append(s2)
        return torch.stack(out).detach() if not self.training else torch.stack(out)

    def forward(self, x):
        return self.spikes(x).sum(0)


def spiking(quick=False) -> Case:
    """A spiking network that reads digits. Its step functions have no useful gradient, but sampling
    only needs outputs.
    """
    torch.manual_seed(0)
    return _classification('spiking', SpikingNet(), 5 if quick else 15, (0.02, 0.1, 0.2))


def _scenes(n, seed):
    """Shaded 24 x 24 views of a floor with two boxes, and their depth in metres."""
    rng = np.random.default_rng(seed)
    row = np.arange(24)[None, :, None]
    # The floor below the horizon (row 11) comes closer towards the bottom of the image. The rest is
    # a wall 10 m away.
    depth = np.broadcast_to(np.where(row > 11, 12 / np.maximum(row - 11, 1.2), 10.0),
                            (n, 24, 24)).copy()
    shade = np.broadcast_to(np.where(row > 11, 0.35, 0.9), (n, 24, 24)).copy()
    for _ in range(2):
        d = rng.uniform(1.5, 8, n); left = rng.integers(0, 18, n)
        # A box stands on the floor at distance d, so d fixes its lower edge and its size.
        bottom = np.clip(11 + 12 / d, 12, 23); size = 14 / d
        r, c = np.arange(24)[None, :, None], np.arange(24)[None, None, :]
        inside = ((r <= bottom[:, None, None]) & (r > (bottom - size)[:, None, None])
                  & (c >= left[:, None, None]) & (c < (left + size)[:, None, None])
                  & (d[:, None, None] < depth))
        depth = np.where(inside, d[:, None, None], depth)
        shade = np.where(inside, 0.8 / (1 + 0.25 * d[:, None, None]), shade)
    return shade.reshape(n, -1).astype(np.float32), depth.reshape(n, -1).astype(np.float32)


def _ahead(log_depth):
    """Distance to the nearest point in the 8 x 8 window ahead."""
    window = log_depth.reshape(-1, 24, 24)[:, 8:16, 8:16]
    return np.exp(window.reshape(len(window), -1).min(1, keepdims=True))


def depth(quick=False) -> Case:
    """A network that estimates depth from one image. The nearest distance ahead must stay within 10 %
    of the estimate without noise.
    """
    torch.manual_seed(0)
    net = nn.Sequential(nn.Unflatten(1, (1, 24, 24)),
                        nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
                        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                        nn.Flatten(), nn.Linear(32 * 36, 32 * 36), nn.ReLU(),
                        nn.Unflatten(1, (32, 6, 6)),
                        nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                        nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Flatten())
    x, d = _scenes(1000 if quick else 4000, seed=1)
    _train(net, torch.from_numpy(x), torch.from_numpy(np.log(d)), F.l1_loss,
           5 if quick else 15, lr=1e-3)
    model = _numpy(net)
    x_test, d_test = _scenes(200, seed=2)
    error = np.abs(np.exp(model(x_test)) - d_test) / d_test
    print(f'depth: mean relative error {error.mean():.1%}')
    problems = []
    for xi in x_test[:10]:
        nominal = _ahead(model(xi[None])).item()
        problems.append((xi, lambda out, z=nominal: np.abs(_ahead(out)[:, 0] - z) > 0.1 * z))
    return Case('depth', model, problems, (0.1, 0.2, 0.4), net,
                output=lambda x: _ahead(model(x)))


def speech_available() -> bool:
    return all(importlib.util.find_spec(m) for m in ('silero_vad', 'onnxruntime'))


def speech(quick=False) -> Case:
    """The pretrained Silero voice detector, run as an ONNX file. Noise must not hide the speech in a
    clip.
    """
    import onnxruntime
    folder = Path(importlib.util.find_spec('silero_vad').origin).parent
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1          # faster than more, for a network this small
    session = onnxruntime.InferenceSession(str(folder / 'data' / 'silero_vad.onnx'), options,
                                           providers=['CPUExecutionProvider'])

    def model(x):
        """Speech probability in every 32 ms frame. The state is reset per clip."""
        state = np.zeros((2, len(x), 128), np.float32)
        context, out = np.zeros((len(x), 64), np.float32), []
        for frame in np.split(x, x.shape[1] // 512, axis=1):
            p, state = session.run(None, {'input': np.concatenate([context, frame], 1),
                                          'state': state, 'sr': np.array(16000)})
            # The network reads each frame together with the last 64 samples of the one before.
            context = frame[:, -64:]
            out.append(p[:, 0])
        return np.stack(out, 1)

    clips = np.load(Path(__file__).parent / 'data' / 'speech_clips.npz')['clips']
    clips = (clips / 32768).astype(np.float32)
    detected = model(clips).mean(1) >= 0.5
    print(f'speech: detected in {detected.sum()} of {len(clips)} clips without noise')
    return Case('speech', model, [(c, lambda out: out.mean(1) < 0.5) for c in clips[detected]],
                (0.02, 0.05, 0.1))


CASES = {'vision': vision, 'speech': speech, 'depth': depth, 'spiking': spiking}


def robust_by_star(net, x, label, eps) -> bool:
    """Sound check with star sets: True means that no input in the ball changes the class."""
    from n2v import NeuralNetwork, Spec, verify
    # a list of half-spaces is their union: some other class scores at least as high
    others = [HalfSpace(np.eye(10)[[label]] - np.eye(10)[[j]], np.zeros(1))
              for j in range(10) if j != label]
    result = verify(NeuralNetwork(net, input_size=(1, 8, 8)), Spec.from_box(x - eps, x + eps, others),
                    methods='approx')
    return result.verdict == 'UNSAT'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('cases', nargs='*', help=f'subset of {list(CASES)}')
    parser.add_argument('--quick', action='store_true', help='less training, no check with fresh draws')
    args = parser.parse_args()
    names = args.cases or list(CASES)
    n, fresh = 2000, 0 if args.quick else 2000
    rows = []
    for name in names:
        if name == 'speech' and not speech_available():
            print('speech: skipped, needs `pip install silero-vad onnxruntime`')
            continue
        case = CASES[name](args.quick)
        found = certify(case, n_samples=n, fresh=fresh)
        for eps in case.noise:
            r = [q for q in found if q.noise == eps]
            star = ''
            if name == 'vision':
                star = sum(robust_by_star(case.network, x, c, eps)
                           for (x, _), c in zip(case.problems, case.labels))
            rows.append((name, eps, sum(q.certified for q in r), len(r),
                         np.median([q.bound for q in r]), np.mean([q.seconds for q in r]),
                         sum(q.fresh_rate > q.bound for q in r) if fresh else "n/a", star))
        if case.output:
            for eps in case.noise:
                lo, hi, bound = reach_interval(case, 0, eps, n)
                low = Decimal(lo).quantize(Decimal('0.01'), rounding=ROUND_FLOOR)
                high = Decimal(hi).quantize(Decimal('0.01'), rounding=ROUND_CEILING)
                with localcontext() as ctx:
                    ctx.rounding = ROUND_FLOOR
                    coverage = 1 - Decimal(bound)
                    print(f'  noise {eps}: distance ahead in [{low}, {high}] m '
                          f'with probability at least {coverage:.2%} '
                          f'(confidence 1 - {BETA:g} per interval)')
    print(f'\n{n} draws per input, tolerance {TAU:.0%}, confidence 1 - {BETA:g}')
    print(f'{"case":<9}{"noise":>7}{"certified":>11}{"median bound":>14}{"s/input":>9}'
          f'{"exceeded":>10}{"star sets":>11}')
    for name, eps, ok, total, bound, sec, wrong, star in rows:
        print(f'{name:<9}{eps:>7}{f"{ok}/{total}":>11}{bound:>14.2%}{sec:>9.2f}{wrong:>10}{star:>11}')


if __name__ == '__main__':
    main()

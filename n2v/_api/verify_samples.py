"""verify_samples: `verify` on the property of every random draw, and what the verdicts say about the population."""

import dataclasses
import warnings
from typing import Any, Callable, Sequence, Tuple, Union

import numpy as np

from n2v._api.verify import Method, _configs, verify
from n2v.probabilistic.joined import JoinedCertificate, SampledDraw, certify_verdicts
from n2v.results import Counterexample
from n2v.sets.halfspace import HalfSpace
from n2v.specs.types import Spec


def _unsafe_in_exact_arithmetic(model, spec: Spec, found: Counterexample) -> bool:
    """Whether the output at a counterexample is proved to be unsafe for the
    real-valued function of the network, the one that an UNSAT is about.

    The network confirmed the counterexample in its own number type, where
    rounding can move an output across the edge of the unsafe set. So `verify`
    has to prove the opposite property on the box that is this one input. In
    every group of the unsafe set, the HalfSpace that holds the output by the
    largest margin is chosen, and every row of it must hold strictly. That
    covers a strict comparison as well as a closed one.
    """
    y = np.asarray(found.y, dtype=np.float64).reshape(-1)
    for group in spec.regions[found.region].unsafe:
        inside = max(group, key=lambda h: float(np.min(h.g.reshape(-1) - h.G @ y)))
        opposite = [HalfSpace(-row, [-bound]) for row, bound in zip(inside.G, inside.g.reshape(-1))]
        if verify(model, Spec.from_box(found.x, found.x, opposite), methods='approx').verdict != 'UNSAT':
            return False
    return True


def verify_samples(draws: Sequence[Any], case: Callable[[Any], Tuple[Any, Spec]], *,
                   methods: Union[Method, Sequence[Method]] = ('falsify', 'approx'),
                   beta: float = 1e-3, seed: int = 0) -> JoinedCertificate:
    """
    Bound the share of a population of inputs that can be broken.

    Each draw gets a property of its own, for example "no change of this image
    by at most eps changes its class", and `verify` decides it. Draws with a
    proof bound the share from above, and draws with a counterexample bound it
    from below (see :mod:`n2v.probabilistic.joined`).

    Args:
        draws: Independent draws from the population, with replacement: an
            array with one draw per row, or any other sequence. The guarantee
            is about the distribution that they come from. Their number must
            not depend on results that you have already seen.
        case: Maps a draw to `(model, spec)`, as `verify` takes them. `spec` is
            a Spec, and its input box holds the changes to rule out. The
            model can be the same for every draw or built for each one.
        methods: The methods of `verify`, in their order.
        beta: The probability that the range misses the share is at most this.
        seed: The seed of the search for counterexamples.

    Returns:
        A JoinedCertificate. A draw counts as broken only when its
        counterexample is unsafe in exact arithmetic too, which is proved with
        a reach set of that one input. A draw on which anything raises an
        exception counts as open: it stays in the count, its message is in
        `draws`, and one warning says how many there were.

    Raises:
        TypeError: `draws` has no length.
        ValueError: No draws, an unknown method, or a `beta` outside (0, 1).

    Example:
        >>> picked = rng.integers(len(images), size=200)
        >>> result = n2v.verify_samples(images[picked], lambda x: (net, Spec.from_box(x - eps, x + eps, unsafe)))
        >>> result.lower, result.upper
    """
    if not hasattr(draws, '__len__') or not hasattr(draws, '__getitem__'):
        raise TypeError(f"draws must be a sequence, so that their number is fixed before the first one is "
                        f"looked at, got {type(draws).__name__}")
    if len(draws) == 0:
        raise ValueError("draws is empty. The bounds need at least one draw")
    _configs(methods)
    certify_verdicts(['UNKNOWN'], beta)         # refuses a wrong beta before the work
    outcomes, failed = [], 0
    for index in range(len(draws)):
        try:
            outcomes.append(_decide(*case(draws[index]), methods, seed))
        except Exception as error:              # leaving this draw out would make the bounds wrong
            failed += 1
            outcomes.append(SampledDraw('UNKNOWN', f"{type(error).__name__}: {error}"))
    if failed:
        first = next(outcome.note for outcome in outcomes if outcome.verdict == 'UNKNOWN' and outcome.result is None)
        warnings.warn(f"{failed} of {len(draws)} draws ended with an error and count as open. The first: {first}",
                      stacklevel=2)
    certificate = certify_verdicts([outcome.verdict for outcome in outcomes], beta)
    return dataclasses.replace(certificate, draws=tuple(outcomes))


def _decide(model, spec, methods, seed) -> SampledDraw:
    if not isinstance(spec, Spec):
        raise TypeError(f"case must return (model, Spec), got a {type(spec).__name__} as the property")
    result = verify(model, spec, methods=methods, seed=seed)
    if result.verdict == 'SAT' and not _unsafe_in_exact_arithmetic(model, spec, result.counterexample):
        return SampledDraw('UNKNOWN', "a counterexample that is not proved to be one in exact arithmetic", result)
    return SampledDraw(result.verdict, result.reason, result)

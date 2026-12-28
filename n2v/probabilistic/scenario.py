"""
Scenario-approach probabilistic verification.

The scenario approach bounds the risk of a decision that was made from random
samples. The more samples the decision really depends on (its *complexity* k),
the larger the bound. With ``eps = scenario_upper(k, N, beta)``,

    P[ risk > eps ] <= beta

for every model and input distribution, where ``1 - eps`` is the root in (0, 1) of

    beta/N * sum_{i=k}^{N-1} C(i, k) t^(i-k) = C(N, k) t^(N-k).

  * :func:`scenario_reach` fits the smallest box around all output samples and
    certifies it with the same samples (also ``net.reach(box, method='scenario')``).
  * :func:`scenario_verify` certifies a specification at one input region, where
    the complexity is the number of violating draws.

For a fixed specification the violation count is binomial and
:func:`~n2v.probabilistic.clopper_pearson_verify` gives a slightly smaller bound.
The scenario bound also covers sets that are chosen from the samples, which
Clopper-Pearson does not.

References: Campi and Garatti, "Wait-and-judge scenario optimization",
Mathematical Programming, 2018; Garatti and Campi, "Non-convex scenario
optimization", Mathematical Programming, 2025.
"""

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, localcontext
from typing import TYPE_CHECKING, Callable, List, Optional, Union

import numpy as np
import torch.nn as nn
from scipy.optimize import brentq
from scipy.special import gammaln

from n2v.probabilistic.clopper_pearson import (
    _BATCH_DEPENDENT,
    _ORACLE_CHECK_DRAWS,
    _SCENARIO_STREAM,
    ClopperPearsonConfig,
    Sampler,
    _as_callable,
    _box_outputs,
    _check_counts,
    _max_violations,
    _min_samples,
    _resolve,
    _stream,
    _uniform,
    _verify,
)
from n2v.probabilistic.conformal_reach import _batched_inference
from n2v.sets.box import Box
from n2v.sets.probabilistic_box import ProbabilisticBox

if TYPE_CHECKING:
    from n2v.utils.verify_specification import VerificationResult


def _above_root(k, n, beta, eps):
    """Prove beta * P[X > k] / (eps * P[X = k]) >= n for X ~ Bin(n, eps).

    This is the scenario equation divided by its positive right side.
    Sum positive mass ratios from k+1 up, rounding every term down.
    """
    with localcontext() as ctx:
        ctx.prec = 1100
        p = Decimal.from_float(float(eps))
        q = 1 - p
        ctx.prec, ctx.rounding = 40, ROUND_FLOOR
        odds = p / q
        term = Decimal.from_float(float(beta)) * (n - k) / (k + 1) / q
        total = term
        for i in range(k + 2, n + 1):
            if total >= n:
                return True
            term = term * (n - i + 1) * odds / i
            if total + term == total:
                break
            total += term
        return total >= n


def _solve(k: int, n: int, beta: float) -> float:
    """The root ``eps`` of the equation in the module docstring, for one complexity ``k``."""
    if k == n:
        return 1.0
    # sum_{i=k}^{n-1} C(i,k) t^(i-k) = eps^-(k+1) * BetaCDF(eps; k+1, n-k) with t = 1 - eps,
    # so the equation is solved in logarithms with O(1) work per step.
    from scipy.stats import beta as _beta_dist  # here, because it takes long to load

    log_binom = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)

    def g(eps):
        if eps == 0:
            return np.log(beta)
        return (np.log(beta) - np.log(n) - (k + 1) * np.log(eps) + _beta_dist.logcdf(eps, k + 1, n - k)
                - log_binom - (n - k) * np.log1p(-eps))

    lo, hi = k / n, np.nextafter(1., 0.)
    if g(hi) <= 0:
        return 1.0
    eps = float(brentq(g, lo, hi, xtol=1e-30, rtol=1e-14))
    step = np.spacing(eps)
    while eps < 1 and not _above_root(k, int(n), beta, eps):
        eps += step
        step *= 2
    return min(1.0, eps)


def scenario_upper(k, n: int, beta: float):
    """Scenario (wait-and-judge) upper bound on the risk of a decision.

    Args:
        k: Complexity: the number of samples the decision depends on. For a fixed
            specification this is the number of violating draws. Scalar or array.
        n: Number of i.i.d. samples.
        beta: Failure probability of the bound.

    Returns:
        ``eps`` such that the risk exceeds it with probability at most ``beta``.
        A complexity that is overestimated still gives a valid bound.
    """
    k_arr = _check_counts(k, n, beta)
    eps = np.vectorize(lambda j: _solve(int(j), n, beta), otypes=[float])(k_arr)
    return float(eps) if np.ndim(k) == 0 else eps


def scenario_max_violations(n: int, beta: float, tau: float) -> Optional[int]:
    """Largest complexity that ``n`` draws still certify at tolerance ``tau``, or
    ``None`` when even zero violations do not."""
    return _max_violations(scenario_upper, n, beta, tau)


def scenario_min_samples(tau: float, beta: float, k: int = 0) -> int:
    """Smallest number of draws that certifies tolerance ``tau`` at complexity ``k``."""
    return _min_samples(scenario_upper, tau, beta, k)


@dataclass(frozen=True)
class ScenarioConfig(ClopperPearsonConfig):
    """Configuration for :func:`scenario_verify`. The fields are those of
    :class:`~n2v.probabilistic.ClopperPearsonConfig`."""


@dataclass(frozen=True)
class ScenarioReachConfig(ClopperPearsonConfig):
    """Configuration for :func:`scenario_reach` and
    ``net.reach(box, method='scenario')``. The fields are those of
    :class:`~n2v.probabilistic.ClopperPearsonConfig`; ``tau`` is unused."""


def scenario_verify(
    model: Union[Callable[[np.ndarray], np.ndarray], nn.Module],
    inputs: Union[Box, Sampler],
    spec,
    config: Optional[ScenarioConfig] = None,
    **kwargs,
) -> "VerificationResult":
    """Bound the probability that a random input violates a specification, and look for a
    counterexample.

    Takes the arguments of :func:`~n2v.probabilistic.clopper_pearson_verify` and
    returns the same :class:`~n2v.utils.verify_specification.VerificationResult`,
    with the scenario bound in place of the exact binomial one in ``epsilon_total``.

    Example:
        >>> result = scenario_verify(model, Box(lb, ub), lambda y: y.argmax(1) != label)
        >>> result.verdict, result.epsilon_total
    """
    return _verify(model, inputs, spec, _resolve(ScenarioConfig, config, kwargs), scenario_upper)


def _support(y: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> List[int]:
    """Indices of samples that span the same bounding box (greedy cover of its
    faces, so their number is an upper bound on the complexity)."""
    on_face = np.concatenate([y == lb, y == ub], axis=1)
    support = []
    while on_face.shape[1]:
        # Keep the sample that touches most of the faces still open, and close those.
        support.append(int(np.argmax(on_face.sum(axis=1))))
        on_face = on_face[:, ~on_face[support[-1]]]
    return support


def _check_single_inputs(model_fn, x, y, lb, ub, support) -> None:
    """Raise if the outputs ``y`` of the draws ``x``, computed in batches, do not speak for single inputs.

    The first draws are evaluated again one at a time. An output that changes by more than rounding shows
    a model that mixes the entries of a batch. One that leaves the box shows a box so tight that rounding
    decides what lies in it, such as the box of a single point. The draws in ``support`` define the box and
    lie on its faces, so their last bits say nothing about a fresh draw and only the others are tested.
    """
    head = y[:_ORACLE_CHECK_DRAWS]
    alone = _box_outputs(_batched_inference(model_fn, x[:_ORACLE_CHECK_DRAWS], 1))
    fresh = ~np.isin(np.arange(len(head)), support)
    if (not np.allclose(alone, head, rtol=1e-3, atol=1e-5 + 1e-3 * np.abs(head).max())
            or not np.all((alone[fresh] >= lb) & (alone[fresh] <= ub))):
        raise RuntimeError(_BATCH_DEPENDENT)


def scenario_reach(
    model: Union[Callable[[np.ndarray], np.ndarray], nn.Module],
    input_box: Box,
    config: Optional[ScenarioReachConfig] = None,
    **kwargs,
) -> ProbabilisticBox:
    """Probabilistic reach set certified by the scenario approach.

    Returns the smallest box that contains all ``N`` output samples. The box
    depends only on the few samples that touch its faces, at most two per output.
    With ``k`` of them, a new output lies in the box with probability at least
    ``1 - scenario_upper(k, N, beta)``, with confidence ``1 - beta``. No draws are
    held out.

    The bound grows with ``k``, and so with the number of outputs. To trade a wider
    box for a higher coverage, use ``margin`` in
    :func:`~n2v.probabilistic.clopper_pearson_reach`.

    Args:
        model: A numpy callable ``y = model(x)`` on batches, or an ``nn.Module``.
        input_box: Input region, sampled uniformly.
        config: :class:`ScenarioReachConfig`, or pass its fields as kwargs.

    Returns:
        A :class:`ProbabilisticBox` with ``m = N`` and ``ell = N - k``.

    Raises:
        ValueError: If every sample supports the box, so nothing is certified, or if an
            output is not finite.
        RuntimeError: If an output that is computed for one input alone leaves the box
            that the batches gave. See ``check_oracle`` in the config.
    """
    config = _resolve(ScenarioReachConfig, config, kwargs)
    if not isinstance(input_box, Box):
        raise TypeError(f"input_box must be a Box, got {type(input_box).__name__}")
    n = config.n_samples
    x = _uniform(input_box, model, config.dtype)(n, _stream(config.seed, _SCENARIO_STREAM))
    model_fn = _as_callable(model)
    y = _box_outputs(_batched_inference(model_fn, x, config.batch_size))
    if not np.all(np.isfinite(y)):
        raise ValueError("the model returned NaN or infinite outputs, so no box contains them; "
                         "use scenario_verify, which counts NaN as a violation")
    lb, ub = y.min(axis=0), y.max(axis=0)
    support = _support(y, lb, ub)
    k = len(support)
    if config.check_oracle:
        _check_single_inputs(model_fn, x, y, lb, ub, support)
    if k == n:
        raise ValueError(f"all {n} samples support the box, so there is nothing to certify; "
                         "increase n_samples or use method='clopper_pearson'")
    return ProbabilisticBox._with_statement(Box(lb, ub), scenario_upper(k, n, config.beta),
                                            1.0 - config.beta, n, n - k)

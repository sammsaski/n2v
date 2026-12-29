"""
Clopper-Pearson probabilistic verification.

Draw N inputs i.i.d., count the k that violate a property, and invert the
binomial tail: with confidence ``1 - beta`` the violation probability is at most

    CP+(k, N, beta) = inf { p : P[Bin(N, p) <= k] <= beta }.

The bound is exact for a binomial count, holds for every model and sampling
distribution, and tolerates violations, so a property that fails on a few draws
still gets a useful bound.

Three entry points:

  * :func:`clopper_pearson_verify` certifies a specification directly.
  * :func:`clopper_pearson_reach` certifies a reach set (also available as
    ``net.reach(box, method='clopper_pearson')``).
  * :func:`certify_violations` certifies a count or a 0/1 vector you already have.

Reference: Wooding and Johnson, "Roger? Probabilistic Certificates for
Safety-Critical ATC Speech Recognition", TMLR, 2026.
"""

import time
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from n2v.probabilistic._draws import check_dtype, draw_type, draw_uniform
from n2v.probabilistic.conformal_reach import _batched_inference
from n2v.sets.box import Box
from n2v.sets.halfspace import HalfSpace
from n2v.sets.probabilistic_box import ProbabilisticBox
from n2v.specs.types import in_unsafe_region, unsafe_groups
from n2v.utils.model_preprocessing import model_number_type, refuse_training_mode

if TYPE_CHECKING:
    from n2v.utils.verify_specification import VerificationResult

Sampler = Callable[[int, np.random.Generator], np.ndarray]
_ORACLE_CHECK_DRAWS = 32
_BATCH_DEPENDENT = (
    "the outcome of a draw changes with the batch it is evaluated in, so it is not a function of "
    "the draw alone and the guarantee does not apply. Put the model in eval mode, set "
    "batch_size=1, or pass check_oracle=False to skip this check")
# Every use of a seed draws from its own stream. Otherwise a set built with a seed
# would be certified with the draws it was built from when the seed is reused.
_VERIFY_STREAM, _TRAINING_STREAM, _CERTIFICATION_STREAM, _SCENARIO_STREAM = 1, 2, 3, 4


# ===================================================================== bounds

def _check_counts(k, n, beta):
    if not (n >= 1 and n == np.floor(n) and np.isfinite(n)):
        raise ValueError(f"n must be a whole number >= 1, got {n}")
    if int(n) >= 2**53:
        raise ValueError("n must be below 2**53 for exact beta parameters")
    # NumPy otherwise rounds n to the precision of k during n - k.
    k_arr = np.asarray(k, dtype=np.float64)
    if np.any(k_arr != np.floor(k_arr)) or np.any(k_arr < 0) or np.any(k_arr > int(n)):
        raise ValueError(f"k must be an integer in [0, {n}], got {k}")
    if not 0.0 < beta < 1.0:
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    return k_arr.astype(np.int64)


def _check_tau(tau):
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must be in (0, 1), got {tau}")


def clopper_pearson_upper(k, n: int, beta: float):
    """Upper confidence limit ``CP+(k, n, beta)`` on a violation probability.

    With ``k`` violations in ``n`` i.i.d. draws, the violation probability
    exceeds the returned value with probability at most ``beta``.

    Args:
        k: Violation count, or an array of counts.
        n: Number of draws.
        beta: Allowed failure probability of the bound, in ``(0, 1)``.

    Returns:
        The ``1 - beta`` quantile of ``Beta(k + 1, n - k)``, and 1 when ``k == n``.

    Example:
        >>> round(clopper_pearson_upper(0, 1000, 1e-6), 4)
        0.0137
    """
    from scipy.stats import beta as _beta_dist  # here, because it takes long to load
    k = _check_counts(k, n, beta)
    n = int(n)
    out = np.where(k == n, 1.0, _beta_dist.isf(beta, k + 1, np.maximum(n - k, 1)))
    return float(out) if out.ndim == 0 else out


def clopper_pearson_lower(k, n: int, beta: float):
    """Lower confidence limit: the violation probability is below it with
    probability at most ``beta``. See :func:`clopper_pearson_upper`."""
    from scipy.stats import beta as _beta_dist  # here, because it takes long to load
    k = _check_counts(k, n, beta)
    n = int(n)
    out = np.where(k == 0, 0.0, _beta_dist.ppf(beta, np.maximum(k, 1), n - k + 1))
    return float(out) if out.ndim == 0 else out


def _max_violations(bound, n, beta, tau):
    """Largest ``k`` with ``bound(k, n, beta) <= tau`` by bisection, as the bound grows with ``k``."""
    _check_tau(tau)
    if bound(0, n, beta) > tau:
        return None
    lo, hi = 0, n                                  # bound(lo) <= tau < bound(hi) = 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if bound(mid, n, beta) <= tau else (lo, mid)
    return lo


def _min_samples(bound, tau, beta, k):
    """Smallest ``n`` with ``bound(k, n, beta) <= tau``: double ``n`` until it holds, then bisect."""
    _check_tau(tau)
    lo, hi = k, k + 1                              # lo fails, hi is the candidate
    while bound(k, hi, beta) > tau:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if bound(k, mid, beta) <= tau else (mid, hi)
    return hi


def max_violations(n: int, beta: float, tau: float) -> Optional[int]:
    """Largest violation count that still certifies a rate of at most ``tau``.

    Returns ``None`` when ``n`` draws cannot certify ``tau`` even without a
    violation; :func:`min_samples` gives the number of draws needed.

    Example:
        >>> max_violations(1000, 1e-6, 0.05)
        20
    """
    return _max_violations(clopper_pearson_upper, n, beta, tau)


def min_samples(tau: float, beta: float, k: int = 0) -> int:
    """Fewest draws for which ``k`` violations certify a rate of at most ``tau``."""
    return _min_samples(clopper_pearson_upper, tau, beta, k)


# =============================================================== certificates

@dataclass(frozen=True)
class ViolationCertificate:
    """What a count of violations certifies, see :func:`certify_violations`.

    Attributes:
        n_violations: Number of violating draws ``k``.
        n_samples: Number of draws ``N``.
        beta: Failure probability of the certificate.
        tau: Tolerated violation rate.
        violation_bound: ``CP+(k, N, beta)``; the violation probability is at
            most this value with confidence ``1 - beta``.
    """
    n_violations: int
    n_samples: int
    beta: float
    tau: float
    violation_bound: float

    @property
    def certified(self) -> bool:
        """True when the bound is within the tolerance. False is an abstention,
        not a proof that the property fails."""
        return self.violation_bound <= self.tau

    @property
    def confidence(self) -> float:
        return 1.0 - self.beta

    @property
    def empirical_rate(self) -> float:
        return self.n_violations / self.n_samples

    def get_guarantee_string(self) -> str:
        """One-sentence reading of the certificate."""
        # Rounding either failure probability down would strengthen the claim.
        risk = Decimal.from_float(float(self.violation_bound))
        digits = max(2, -1 - risk.adjusted())
        with localcontext() as ctx:
            ctx.rounding = ROUND_CEILING
            # float() prints the shortest text that reads back as the same number.
            return (f"With confidence 1 - {float(self.beta)}, the violation probability is at most "
                    f"{risk:.{digits}%} ({self.n_violations} of {self.n_samples} draws violated)")


def certify_violations(violations, n: Optional[int] = None, beta: float = 1e-6,
                       tau: float = 0.05) -> ViolationCertificate:
    """Certificate from outcomes that are already available.

    Args:
        violations: A 0/1 vector with one entry per draw, or the violation count
            (then ``n`` is required).
        n: Number of draws, when ``violations`` is a count.
        beta: Failure probability of the certificate.
        tau: Tolerated violation rate.

    The draws must be i.i.d., and must not have been used to pick the property.
    To certify K properties jointly at level ``beta``, pass ``beta / K`` to each.
    """
    _check_tau(tau)
    if n is None:
        g = np.asarray(violations)
        if g.ndim != 1:
            raise ValueError(f"violations must be a vector with one entry per draw, got shape "
                             f"{g.shape}; certify each property on its own")
        if not np.all((g == 0) | (g == 1)):
            raise ValueError("violations must be a 0/1 vector; pass n with a count")
        violations, n = int(np.count_nonzero(g)), g.size
    bound = clopper_pearson_upper(violations, n, beta)
    return ViolationCertificate(int(violations), int(n), beta, tau, bound)


class NestedBounds(NamedTuple):
    """Joint bounds for a pair of nested specifications, see
    :func:`nested_violation_bounds`."""
    loose: float
    gap: float
    confidence: float


def nested_violation_bounds(k_strict: int, k_loose: int, n: int, beta: float) -> NestedBounds:
    """Bound a loose specification and its gap to a stricter one from one sample.

    When every violation of the loose specification also violates the strict one,
    the difference of the counts is itself binomial. ``loose`` bounds the loose
    violation probability, ``gap`` the probability of violating only the strict
    specification, and both hold together with confidence ``1 - 2 * beta``.
    """
    if k_loose > k_strict:
        raise ValueError(
            f"the specifications are not nested: k_loose={k_loose} > k_strict={k_strict}")
    return NestedBounds(clopper_pearson_upper(k_loose, n, beta),
                        clopper_pearson_upper(k_strict - k_loose, n, beta), 1.0 - 2.0 * beta)


def audited_violation_bound(k_strict: int, k_loose: int, n: int, beta: float,
                            rho_fp: float) -> float:
    """Bound the true violation probability when the loose check is imperfect.

    A loose (e.g. semantic) check can forgive a draw that is a real violation.
    If an audit shows that at most a fraction ``rho_fp`` of the forgiven draws
    are, the true violation probability is at most ``loose + rho_fp * gap`` with
    confidence ``1 - 2 * beta``. The audit must be representative of the draws.

    ``rho_fp`` is taken as known. If it is estimated from an audited sample, the
    confidence does not cover the error of that estimate: pass an upper limit such
    as :func:`clopper_pearson_upper` of the audit, and add its ``beta`` to the
    failure probability.
    """
    if not 0.0 <= rho_fp <= 1.0:
        raise ValueError(f"rho_fp must be in [0, 1], got {rho_fp}")
    b = nested_violation_bounds(k_strict, k_loose, n, beta)
    return min(1.0, b.loose + rho_fp * b.gap)


# ==================================================================== configs

@dataclass(frozen=True)
class ClopperPearsonConfig:
    """Configuration for :func:`clopper_pearson_verify`.

    Attributes:
        n_samples: Number of i.i.d. draws ``N``. Default ``1000``.
        beta: Failure probability of the certificate. Default ``1e-6``.
        tau: Tolerated violation rate. The answer is ``'UNSAT'`` only if the bound
            is at most this. Default ``0.05``.
        batch_size: Inference batch size. Default ``100``.
        seed: Seed for the draws; NumPy's global state is never touched. Running
            again with new seeds until a certificate appears weakens it: for up to
            ``R`` attempts, use ``beta / R``.
        check_oracle: Evaluate a few draws again one at a time and raise if a
            decision changes. The counts are binomial only when each outcome
            depends on its own draw alone. Default ``True``.
        dtype: Number type of the draws for a model that is a function, ``'float32'``
            or ``'float64'``. ``None`` (the default) means float32. A PyTorch module
            always receives its own type. A box that is too narrow for the type is
            refused, because the draws could not be spread evenly over it.
    """
    n_samples: int = 1000
    beta: float = 1e-6
    tau: float = 0.05
    batch_size: int = 100
    seed: Optional[int] = None
    check_oracle: bool = True
    dtype: Optional[str] = None

    def __post_init__(self):
        name = type(self).__name__
        check_dtype(self.dtype, name)
        for field in ('n_samples', 'batch_size'):
            if getattr(self, field) < 1:
                raise ValueError(f"{name}.{field} must be >= 1, got {getattr(self, field)}")
        for field in ('beta', 'tau'):
            if not 0.0 < getattr(self, field) < 1.0:
                raise ValueError(f"{name}.{field} must be in (0, 1), got {getattr(self, field)}")


@dataclass(frozen=True)
class ClopperPearsonReachConfig(ClopperPearsonConfig):
    """Configuration for :func:`clopper_pearson_reach` and
    ``net.reach(box, method='clopper_pearson')``.

    Adds to :class:`ClopperPearsonConfig` (``tau`` is unused for reach sets):

    Attributes:
        training_samples: Draws used to build the candidate box, separate from
            the ``n_samples`` that certify it. Default ``1000``.
        margin: Relative widening of the candidate box on each side. Default ``0``.
        candidate: Box to certify instead of one built from training draws. It
            must not depend on the certification draws.
    """
    training_samples: int = 1000
    margin: float = 0.0
    candidate: Optional[Box] = None

    def __post_init__(self):
        super().__post_init__()
        if self.training_samples < 1:
            raise ValueError("ClopperPearsonReachConfig.training_samples must be >= 1, "
                             f"got {self.training_samples}")
        if self.margin < 0:
            raise ValueError(f"ClopperPearsonReachConfig.margin must be >= 0, got {self.margin}")


# =============================================================== entry points

def _resolve(cls, config, kwargs):
    if config is None:
        return cls(**kwargs)
    if kwargs:
        raise TypeError(f"pass either config= or {cls.__name__} kwargs, not both "
                        f"(got kwargs={list(kwargs)})")
    return config


def _stream(seed, stream: int) -> np.random.Generator:
    return np.random.default_rng(None if seed is None else [seed, stream])


def _as_callable(model):
    """NumPy view of a model. An ``nn.Module`` runs on its own device and in its
    own number type, and one in training mode is refused."""
    if not isinstance(model, nn.Module):
        return model
    refuse_training_mode(model)
    tensors = [*model.parameters(), *model.buffers()]
    device, dtype = tensors[0].device if tensors else 'cpu', model_number_type(model)

    def fn(x):
        with torch.no_grad():
            return model(torch.as_tensor(x, dtype=dtype, device=device)).detach().cpu().numpy()
    return fn


def _uniform(box: Box, model, dtype=None) -> Sampler:
    dtype = draw_type(model, dtype)
    return lambda n, rng: draw_uniform(box, n, rng, dtype)


def _unsafe_indicator(spec) -> Callable[[np.ndarray], np.ndarray]:
    """0/1 indicator over a batch of outputs; ``spec`` is an unsafe region in any
    form :func:`n2v.utils.verify_specification.verify_specification` accepts."""
    if callable(spec):
        return spec
    groups = unsafe_groups(spec)

    def inside(hs: HalfSpace, y):
        if y.shape[1] != hs.dim:
            raise ValueError("output dimension does not match the half-space")
        finite = np.isfinite(y).all(axis=1)
        values = y[finite]
        result = np.ones(len(values), dtype=bool)
        for row, bound, strict in zip(hs.G, hs.g[:, 0], hs.strict):
            # Enclose each product and partial sum, including integer conversion.
            lo = hi = np.zeros(len(values))
            cols = np.flatnonzero(row)
            with np.errstate(over='ignore', invalid='ignore', under='ignore'):
                for j in cols:
                    x = values[:, j].astype(np.float64)
                    a = row[j]
                    if not np.issubdtype(y.dtype, np.floating) or y.itemsize > 8:
                        lower = np.nextafter(x, -np.copysign(np.inf, a))
                        upper = np.nextafter(x, np.copysign(np.inf, a))
                    else:
                        lower = upper = x
                    lo = np.nextafter(lo + np.nextafter(a * lower, -np.inf), -np.inf)
                    hi = np.nextafter(hi + np.nextafter(a * upper, np.inf), np.inf)
            holds = hi < bound if strict else hi <= bound
            fails = lo >= bound if strict else lo > bound
            for i in np.flatnonzero(result & ~(holds | fails)):
                total = sum(Fraction(row[j]) * Fraction(values[i, j].item()) for j in cols)
                holds[i] = total < bound if strict else total <= bound
            result &= holds
        flags = ~finite
        flags[finite] = result
        return flags

    return lambda y: np.all([np.any([inside(h, y) for h in g], axis=0) for g in groups], axis=0)


def _as_flags(violates, y):
    """One violation flag per draw, from what the specification returned for the outputs ``y``."""
    g = np.asarray(violates(y))
    if g.shape != (y.shape[0],):
        raise ValueError(f"the specification must return one value per draw, "
                         f"got shape {g.shape} for {y.shape[0]} draws")
    g = g.astype(bool)
    if np.issubdtype(y.dtype, np.floating):
        g |= np.isnan(y).any(axis=1)               # an undefined output is a violation
    return g


def _count(model_fn, violates, x, config):
    """Violation flags of the draws ``x``.

    The bounds need draws whose outcomes are independent. A model that mixes the entries of a batch,
    such as one with batch normalization in training mode, breaks this. The first draws are
    therefore evaluated again one by one, and a different flag is an error.
    """
    g = _as_flags(violates, _batched_inference(model_fn, x, config.batch_size))
    if config.check_oracle:
        head = x[:_ORACLE_CHECK_DRAWS]
        again = _as_flags(violates, _batched_inference(model_fn, head, 1))
        if np.any(again != g[:head.shape[0]]):
            raise RuntimeError(_BATCH_DEPENDENT)
    return g


def _counterexample(model_fn, spec, x, candidates):
    """The first candidate draw that violates ``spec`` when it is evaluated alone, with its output,
    or ``(None, None)``.

    The flags that are counted come from batches and take every doubtful output for a violation.
    That is safe for the bound but proves nothing about one input, so each candidate runs again
    alone and is tested as everywhere in n2v: strict rows are strict, and NaN is in no unsafe set.
    """
    if callable(spec):
        def violates(y):
            return bool(np.asarray(spec(y)).reshape(-1)[0])
    else:
        groups = unsafe_groups(spec)

        def violates(y):
            with np.errstate(invalid='ignore'):
                return in_unsafe_region(y[0], groups)
    for i in candidates:
        draw = x[i:i + 1].copy()                       # a model that works in place changes its input
        y = _batched_inference(model_fn, x[i:i + 1], 1)
        if violates(y):
            return draw[0], y[0].copy()
    return None, None


def _verify(model, inputs, spec, config, bound) -> "VerificationResult":
    """Draw, count, apply ``bound(k, n, beta)`` and look for a counterexample among the violating
    draws. Shared by the Clopper-Pearson and the scenario method.
    """
    # verify_specification imports the sets of this package, so it is imported here and not at the top.
    from n2v.utils.verify_specification import VerificationResult

    started = time.perf_counter()
    sampler = _uniform(inputs, model, config.dtype) if isinstance(inputs, Box) else inputs
    x = np.asarray(sampler(config.n_samples, _stream(config.seed, _VERIFY_STREAM)))
    if isinstance(model, nn.Module):
        x = x.astype(draw_type(model), copy=False)     # so a counterexample is what the model saw
    if x.shape[:1] != (config.n_samples,):
        raise ValueError(f"the sampler must return {config.n_samples} draws, got shape {x.shape}")
    model_fn = _as_callable(model)
    violating = _count(model_fn, _unsafe_indicator(spec), x, config)
    limit = bound(int(violating.sum()), config.n_samples, config.beta)
    candidates = violating
    if isinstance(inputs, Box):
        # Rounding to the type of the model can move a draw out of the box. It counts, but an input
        # outside the box refutes nothing about the box.
        exact = x.astype(np.float64)
        candidates = violating & np.all((exact >= inputs.lb.reshape(-1)) & (exact <= inputs.ub.reshape(-1)), axis=1)
    witness, output = _counterexample(model_fn, spec, x, np.flatnonzero(candidates))
    if witness is not None:
        verdict = 'SAT'
    elif not violating.any() and limit <= config.tau:
        verdict = 'UNSAT'
    else:
        verdict = 'UNKNOWN'
    return VerificationResult(
        verdict, epsilon_total=limit, delta_total=1.0 - config.beta, n_samples_used=config.n_samples,
        counterexample_x=witness, counterexample_y=output, total_time_s=time.perf_counter() - started)


def clopper_pearson_verify(
    model: Union[Callable[[np.ndarray], np.ndarray], nn.Module],
    inputs: Union[Box, Sampler],
    spec,
    config: Optional[ClopperPearsonConfig] = None,
    **kwargs,
) -> "VerificationResult":
    """Bound the probability that a random input violates a specification, and look for a
    counterexample.

    Args:
        model: A numpy callable ``y = model(x)`` on batches, or an ``nn.Module``,
            which must be in eval mode. NaN outputs count as violations.
        inputs: A :class:`Box` (sampled uniformly) or a sampler
            ``sampler(n, rng) -> (n, ...)`` for any other input distribution.
        spec: The unsafe region, as for :func:`verify_specification` (a
            ``HalfSpace``, a list of them, or a VNN-LIB property), or a function
            that maps a batch of outputs to one violation flag per draw.
        config: :class:`ClopperPearsonConfig`, or pass its fields as kwargs.

    Returns:
        A :class:`~n2v.utils.verify_specification.VerificationResult`. Its ``verdict`` is

        * ``'SAT'`` when a draw violates the specification, also when it is evaluated alone.
          ``counterexample_x`` and ``counterexample_y`` hold the input and its output.
        * ``'UNSAT'`` when no draw does and the bound is at most ``tau``. This is a probabilistic
          statement and no proof for every input.
        * ``'UNKNOWN'`` otherwise.

        For every verdict the violation probability is at most ``epsilon_total``, with confidence
        ``delta_total = 1 - beta``, from ``n_samples_used`` draws. To accept a property that fails
        on a few inputs, compare ``epsilon_total`` with the rate you tolerate.

    Example:
        >>> result = clopper_pearson_verify(model, Box(lb, ub),
        ...                                 lambda y: y.argmax(1) != label)
        >>> result.verdict, result.epsilon_total
    """
    return _verify(model, inputs, spec, _resolve(ClopperPearsonConfig, config, kwargs),
                   clopper_pearson_upper)


def _box_outputs(y):
    """Convert only when a float64 box can represent the observed values."""
    if y.dtype.kind not in "biuf":
        raise TypeError("box outputs must be real numbers")
    values = y.astype(np.float64, copy=False)
    if y.dtype.itemsize > 8 or (y.dtype.kind in "iu" and y.dtype.itemsize == 8):
        # A mixed int64/float64 comparison would round both operands.
        with np.errstate(invalid="ignore"):
            if not np.array_equal(values.astype(y.dtype), y, equal_nan=True):
                raise ValueError("box outputs must be exactly representable in float64")
    return values


def clopper_pearson_reach(
    model: Union[Callable[[np.ndarray], np.ndarray], nn.Module],
    input_box: Box,
    config: Optional[ClopperPearsonReachConfig] = None,
    **kwargs,
) -> ProbabilisticBox:
    """Probabilistic reach set certified by the Clopper-Pearson bound.

    A candidate output box is built from training draws (or given). Fresh draws
    then count how many outputs leave it. With ``k`` of ``N`` outside, a new
    output lies in the box with probability at least ``1 - CP+(k, N, beta)``,
    with confidence ``1 - beta``.

    This is the same guarantee that :func:`conformal_reach` gives, read in the
    other direction: ``m = N`` and ``ell = N - k``, where the confidence is
    fixed first and the coverage follows. The result is therefore the same type.

    Args:
        model: A numpy callable ``y = model(x)`` on batches, or an ``nn.Module``.
        input_box: Input region, sampled uniformly.
        config: :class:`ClopperPearsonReachConfig`, or pass its fields as kwargs.

    Returns:
        A :class:`ProbabilisticBox` with ``epsilon = CP+(k, N, beta)``.

    Raises:
        ValueError: If every certification output leaves the candidate box, in
            which case nothing can be certified.
    """
    config = _resolve(ClopperPearsonReachConfig, config, kwargs)
    if not isinstance(input_box, Box):
        raise TypeError(f"input_box must be a Box, got {type(input_box).__name__}")
    sampler, n = _uniform(input_box, model, config.dtype), config.n_samples

    model_fn = _as_callable(model)
    if config.candidate is not None:
        lb, ub = config.candidate.lb.reshape(-1), config.candidate.ub.reshape(-1)
    else:
        x = sampler(config.training_samples, _stream(config.seed, _TRAINING_STREAM))
        # The training draws only shape the box. They play no part in the guarantee.
        y = _box_outputs(_batched_inference(model_fn, x, config.batch_size))
        lb, ub = y.min(axis=0), y.max(axis=0)
        pad = config.margin * (ub - lb)
        lb, ub = lb - pad, ub + pad
    # These draws have a random stream of their own. The bound holds only for a box that was fixed
    # before they were drawn.
    def outside_box(y):
        if y.shape[1] != lb.size:
            raise ValueError(f"candidate dimension {lb.size} does not match output width {y.shape[1]}")
        y = _box_outputs(y)
        return ~np.all((y >= lb) & (y <= ub), axis=1)

    outside = _count(model_fn, outside_box,
                     sampler(n, _stream(config.seed, _CERTIFICATION_STREAM)), config)
    k = int(outside.sum())
    if k == n:
        raise ValueError("every certification output lies outside the candidate box, so there "
                         "is nothing to certify; use more training_samples or a larger margin")
    return ProbabilisticBox(lb, ub, m=n, ell=n - k,
                            epsilon=clopper_pearson_upper(k, n, config.beta))

"""
Probabilistic verification module for n2v.

Provides four model-agnostic probabilistic reachability methods:

  * ``conformal_reach`` — surrogate-based reach (renamed from the legacy
    ``verify`` at the post-NeurIPS cleanup refactor). Returns a
    :class:`ProbabilisticBox`.
  * ``flow_reach`` — flow-matching-based reach. Returns a
    :class:`ProbabilisticSet`.
  * ``clopper_pearson_reach`` — candidate box certified by the exact binomial
    (Clopper-Pearson) bound. Returns a :class:`ProbabilisticBox`. Its companion
    ``clopper_pearson_verify`` checks a specification directly.
  * ``scenario_reach`` — smallest box around all samples, certified by the
    scenario approach without held-out draws. Returns a
    :class:`ProbabilisticBox`. Its companion is ``scenario_verify``.

``certify_verdicts`` joins proofs and counterexamples on random draws into bounds
on the share of a population that can be broken. ``n2v.verify_samples`` runs both.

All accept any callable ``y = model(x)`` (PyTorch ``nn.Module``,
TensorFlow, JAX, ONNX session, ...) and are also dispatched via
:meth:`NeuralNetwork.reach` (``method='conformal'``,
``method='flow_matching'``, ``method='clopper_pearson'`` and
``method='scenario'``).

Example:
    >>> from n2v.probabilistic import conformal_reach, ConformalReachConfig
    >>> from n2v.sets import Box
    >>>
    >>> result = conformal_reach(
    ...     my_model, Box(lb, ub),
    ...     ConformalReachConfig(m=8000, epsilon=0.001),
    ... )
    >>> print(f"Coverage: {result.coverage}, Confidence: {result.confidence}")
"""

from n2v.probabilistic.conformal_reach import (
    ConformalReachConfig,
    conformal_reach,
)
from n2v.probabilistic.clopper_pearson import (
    audited_violation_bound,
    certify_violations,
    clopper_pearson_lower,
    clopper_pearson_reach,
    clopper_pearson_upper,
    clopper_pearson_verify,
    ClopperPearsonConfig,
    ClopperPearsonReachConfig,
    max_violations,
    min_samples,
    nested_violation_bounds,
    ViolationCertificate,
)
from n2v.probabilistic.joined import JoinedCertificate, SampledDraw, certify_verdicts
from n2v.probabilistic.flow.reach import FlowReachConfig, flow_reach
from n2v.probabilistic.flow.sets import ProbabilisticSet
from n2v.probabilistic.scenario import (
    scenario_max_violations,
    scenario_min_samples,
    scenario_reach,
    scenario_upper,
    scenario_verify,
    ScenarioConfig,
    ScenarioReachConfig,
)
from n2v.sets.probabilistic_box import ProbabilisticBox
from n2v.probabilistic.conformal import (
    ConformalGuarantee,
    compute_confidence,
    compute_normalization,
    compute_nonconformity_scores,
    compute_threshold,
    compute_inflation,
    conformal_inference,
)

__all__ = [
    'conformal_reach',
    'ConformalReachConfig',
    'flow_reach',
    'FlowReachConfig',
    'clopper_pearson_reach',
    'ClopperPearsonReachConfig',
    'clopper_pearson_verify',
    'ClopperPearsonConfig',
    'ViolationCertificate',
    'certify_violations',
    'clopper_pearson_upper',
    'clopper_pearson_lower',
    'max_violations',
    'min_samples',
    'nested_violation_bounds',
    'audited_violation_bound',
    'scenario_reach',
    'ScenarioReachConfig',
    'scenario_verify',
    'ScenarioConfig',
    'scenario_upper',
    'scenario_max_violations',
    'scenario_min_samples',
    'certify_verdicts',
    'JoinedCertificate',
    'SampledDraw',
    'ProbabilisticSet',
    'ProbabilisticBox',
    'ConformalGuarantee',
    'compute_confidence',
    'compute_normalization',
    'compute_nonconformity_scores',
    'compute_threshold',
    'compute_inflation',
    'conformal_inference',
]

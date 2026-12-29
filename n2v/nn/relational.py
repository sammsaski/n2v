"""
Relational (multi-network) reachability and verification.

VNN-COMP relational benchmarks (isomorphic_acasxu, monotonic_acasxu)
declare TWO networks f and g over a JOINT, coupled input space and assert
a property over the JOINT output [Y_f; Y_g]. The parser
(`_load_relational`) lowers a spec to:

    spec['networks']       : [{name, input_offset, input_size,
                               output_offset, output_size, relation}, ...]
    spec['lb'], spec['ub'] : joint input box over [X_f; X_g]
    spec['input_coupling'] : HalfSpace  G_in . x_in <= h_in   (equalities
                             appear as +/- row pairs; inequalities single)
    spec['prop']           : list[{'Hg': HalfSpace|list}] unsafe regions
                             over the joint output [Y_f; Y_g]

Engine — self-composition (product construction) with a prefix-aligned
predicate join:

  1. Build ONE joint input Star over the coupled input (x = alpha; the
     box gives the predicate bounds, the coupling is carried as the star's
     C/d, and an end of the box that is not finite is replaced by a proven
     bound from the coupling).
  2. Slice the network sub-inputs x_f, x_g as sub-stars that SHARE the
     joint predicate vector and coupling.
  3. Reach f on x_f and g on x_g independently. When a network's reach is
     known to keep the input predicates as an aligned prefix (every node is
     a Linear, ReLU or Identity module; see
     `n2v.utils.verify_nonlinear.network_keeps_input_predicates`), its
     output star lives over [shared input predicates | its own appended
     ReLU predicates]. Otherwise every predicate of its output star is its
     own: a kernel such as softmax re-encodes its output with
     Star.fresh_from_bounds, and reading those fresh predicates as the input
     would invent an input-output correlation (a false UNSAT).
  4. Join into one joint output star [Y_f; Y_g] over
     [input | f's own | g's own] predicates. The input predicates take
     their bounds and coupling C/d from the joint input star; a network
     with a shared prefix keeps it IDENTIFIED with them, which preserves
     the input coupling exactly — the property of relational verification
     that a plain block-diagonal join would destroy.
  5. Check the joint output star against the unsafe `prop` with the same
     `verify_specification` used for single-network specs.

Soundness of the join: for any concrete coupled input (alpha_in) there
exist own assignments alpha_f, alpha_g realizing f and g's relaxations
(for a shared network over [alpha_in; alpha_f], otherwise over alpha_f
alone), so [f(x_f); g(x_g)] is realized at [alpha_in; alpha_f; alpha_g],
which satisfies the joint constraints.
"""

import logging
from fractions import Fraction

import numpy as np
import torch

from n2v._budget import check_time
from n2v.errors import UnsupportedError
from n2v.results import ProvenEmpty
from n2v.sets import Star
from n2v.nn import NeuralNetwork
from n2v.specs.types import in_unsafe_region, unsafe_groups
from n2v.utils.model_preprocessing import model_number_type
from n2v.utils.onnx_validate import check_witness
from n2v.utils.verify_nonlinear import network_keeps_input_predicates
from n2v.utils.verify_specification import verify_specification

logger = logging.getLogger(__name__)


def _two_networks(spec):
    """The declarations of the two networks of a property."""
    networks = spec['networks']
    if len(networks) != 2:
        raise UnsupportedError(
            f"the two-network check reads a property of two networks, and this one declares "
            f"{len(networks)}")
    return networks


def _checked_output_size(network, size: int) -> None:
    """Refuse a model whose output size is not the declared one: its outputs
    would be read at the places of another network."""
    if size != network['output_size']:
        raise ValueError(
            f"the model given for network {network['name']!r} has {size} outputs and the "
            f"property declares {network['output_size']}")


def build_joint_input_star(spec):
    """The joint input Star over [X_f; X_g], one predicate variable per
    input entry: the box gives the predicate bounds and the coupling the
    rows. An end of the box that is not finite is replaced by a proven bound
    from the coupling (`Star.with_finite_predicate_box`).

    Returns:
        `(star, empty)`. `empty` is True only with a proof that no input
        satisfies the box and the coupling, and the star is then as the
        property states it.

    Raises:
        ValueError: An input entry is bounded neither by the box nor by the
            coupling, or no finite bound of it could be proven.
    """
    lb = np.asarray(spec['lb'], dtype=np.float64).reshape(-1, 1)
    ub = np.asarray(spec['ub'], dtype=np.float64).reshape(-1, 1)
    n = lb.size
    coupling = spec.get('input_coupling')
    C, d = np.zeros((0, n)), np.zeros((0, 1))
    if coupling is not None:
        C = np.asarray(coupling.G, dtype=np.float64).reshape(-1, n)
        d = np.asarray(coupling.g, dtype=np.float64).reshape(-1, 1)
    V = np.hstack([np.zeros((n, 1)), np.eye(n)])            # x = alpha
    return Star(V, C, d, lb, ub).with_finite_predicate_box()


def _slice_star(star, r0, r1):
    """Sub-star over rows [r0:r1) of the basis — same predicate system."""
    return Star._trusted(star.V[r0:r1, :].copy(), star.C, star.d,
                         star.predicate_lb, star.predicate_ub,
                         rounding_radius=star.rounding_radius[r0:r1])


def _prefix_matches(Y, S):
    """True iff output star ``Y`` has at least ``S.num_generators`` predicates and its
    first ``S.num_generators`` predicate bounds equal the joint input star's. This is
    necessary for a shared input prefix but proves nothing on its own: a
    star rebuilt from bounds (``Star.from_bounds`` gives every box the same
    ``[-1, 1]`` predicates) can have the same bounds without sharing the
    input's variables."""
    n_in = S.num_generators
    if Y.num_generators < n_in or Y.predicate_lb is None or Y.predicate_ub is None:
        return False
    ylb = np.asarray(Y.predicate_lb, dtype=np.float64).ravel()[:n_in]
    yub = np.asarray(Y.predicate_ub, dtype=np.float64).ravel()[:n_in]
    return bool(np.allclose(ylb, S.predicate_lb.ravel())
                and np.allclose(yub, S.predicate_ub.ravel()))


def _own_parts(Y, n_in, shared):
    """Split output star ``Y`` into its input part and its own part.

    With ``shared`` the first ``n_in`` predicates of ``Y`` are the joint
    input predicates; otherwise every predicate of ``Y`` is its own and the
    input columns are zero. Returns ``(center, V_in, V_own, C_in, C_own, d,
    lb_own, ub_own)``."""
    k = n_in if shared else 0
    C = (np.asarray(Y.C, dtype=np.float64).reshape(-1, Y.num_generators)
         if np.asarray(Y.C).size else np.zeros((0, Y.num_generators)))
    d = (np.asarray(Y.d, dtype=np.float64).reshape(-1, 1)
         if np.asarray(Y.d).size else np.zeros((0, 1)))
    V = np.asarray(Y.V, dtype=np.float64)
    if shared:
        V_in, C_in = V[:, 1:1 + k], C[:, :k]
    else:
        V_in, C_in = np.zeros((Y.dim, n_in)), np.zeros((C.shape[0], n_in))
    lb = np.asarray(Y.predicate_lb, dtype=np.float64).reshape(-1, 1)
    ub = np.asarray(Y.predicate_ub, dtype=np.float64).reshape(-1, 1)
    return V[:, :1], V_in, V[:, 1 + k:], C_in, C[:, k:], d, lb[k:], ub[k:]


def _relational_join(Yf, Yg, S, shared_f, shared_g):
    """Join Y_f and Y_g into one star [Y_f; Y_g] over
    [in(n_in) | f_own | g_own].

    ``in`` are the joint input predicates, with the bounds and coupling C/d
    of the joint input star ``S``. A network flagged ``shared_*`` has its
    first ``n_in`` predicates identified with ``in``; the caller must know
    its reach kept them as an aligned prefix. Every other predicate of an
    output star is appended as that network's own. The joint star keeps the
    rounding radius of each output star for its entries."""
    n_in = S.num_generators
    for Y, shared in ((Yf, shared_f), (Yg, shared_g)):
        if shared and Y.num_generators < n_in:
            raise ValueError("output star has fewer predicates than the input")
    cf, Vf_in, Vf_own, Cf_in, Cf_own, df_d, flb, fub = \
        _own_parts(Yf, n_in, shared_f)
    cg, Vg_in, Vg_own, Cg_in, Cg_own, dg_d, glb, gub = \
        _own_parts(Yg, n_in, shared_g)
    a, b = Vf_own.shape[1], Vg_own.shape[1]
    df, dg = Yf.dim, Yg.dim

    # V: Y_f rows get [center | in | f_own | 0(b)]; Y_g rows get
    # [center | in | 0(a) | g_own]
    V = np.vstack([np.hstack([cf, Vf_in, Vf_own, np.zeros((df, b))]),
                   np.hstack([cg, Vg_in, np.zeros((dg, a)), Vg_own])])

    # C: the input coupling, then f's rows, then g's rows. A shared network
    # already carries the coupling rows; repeating them is harmless.
    CS = (np.asarray(S.C, dtype=np.float64).reshape(-1, n_in)
          if np.asarray(S.C).size else np.zeros((0, n_in)))
    dS = (np.asarray(S.d, dtype=np.float64).reshape(-1, 1)
          if np.asarray(S.d).size else np.zeros((0, 1)))
    C = np.vstack([
        np.hstack([CS, np.zeros((CS.shape[0], a + b))]),
        np.hstack([Cf_in, Cf_own, np.zeros((Cf_own.shape[0], b))]),
        np.hstack([Cg_in, np.zeros((Cg_own.shape[0], a)), Cg_own])])
    d = np.vstack([dS, df_d, dg_d])

    # predicate bounds: input (from S), then f_own, then g_own
    plb = np.vstack([S.predicate_lb.reshape(-1, 1), flb, glb])
    pub = np.vstack([S.predicate_ub.reshape(-1, 1), fub, gub])
    return Star._trusted(V, C, d, plb, pub, rounding_radius=np.concatenate(
        [Yf.rounding_radius, Yg.rounding_radius]))


def _handle(model) -> NeuralNetwork:
    return model if isinstance(model, NeuralNetwork) else NeuralNetwork(model)


def _reach_star(model, network, S, method, kwargs):
    """The one output Star of a network on its slice of the joint input
    star, or the ProvenEmpty of the reach."""
    start, size = network['input_offset'], network['input_size']
    sets = _handle(model).reach(_slice_star(S, start, start + size), method=method, **kwargs)
    if isinstance(sets, ProvenEmpty):
        return sets
    if len(sets) != 1 or type(sets[0]) is not Star:
        raise UnsupportedError(
            f"the two-network check joins one Star per network, and the reach of "
            f"{network['name']!r} with method={method!r} returned {len(sets)} sets. "
            f"Use method='approx'")
    _checked_output_size(network, sets[0].dim)
    return sets[0]


def relational_reach(model_f, model_g, spec, method='approx', **kwargs):
    """The joint output Star [Y_f; Y_g] over the coupled input, or a
    ProvenEmpty where no input satisfies the box and the coupling. A model
    is a torch module or a NeuralNetwork, whose input size is used.

    Raises:
        UnsupportedError: The property declares other than two networks, or
            the reach of a network does not return one Star.
        ValueError: A model's output size is not the declared one, or the
            joint input set has no proven finite box.
    """
    nf, ng = _two_networks(spec)
    S, empty = build_joint_input_star(spec)
    if empty:
        return ProvenEmpty()
    Yf = _reach_star(model_f, nf, S, method, kwargs)
    Yg = _reach_star(model_g, ng, S, method, kwargs)
    if isinstance(Yf, ProvenEmpty) or isinstance(Yg, ProvenEmpty):
        return ProvenEmpty()
    # Identify an output star's prefix with the input predicates only when
    # the network's kernels are known to keep it; equal bounds alone would
    # accept a star rebuilt from bounds.
    shared_f = network_keeps_input_predicates(model_f) \
        and _prefix_matches(Yf, S)
    shared_g = network_keeps_input_predicates(model_g) \
        and _prefix_matches(Yg, S)
    if not (shared_f and shared_g):
        logger.debug("relational reach: input predicates shared by f=%s, "
                     "g=%s", shared_f, shared_g)
    return _relational_join(Yf, Yg, S, shared_f, shared_g)


def verify_relational(model_f, model_g, spec, method='approx', **kwargs):
    """Sound relational verification: UNSAT (safe) / UNKNOWN. SAT comes
    from the falsifier lane."""
    joint = relational_reach(model_f, model_g, spec, method=method, **kwargs)
    return verify_specification(joint if isinstance(joint, ProvenEmpty) else [joint],
                                spec['prop'])


# ---------------------------------------------------------------------------
# Falsification over the coupled input (counterexample search -> SAT)
# ---------------------------------------------------------------------------

def _is_unsafe(y, prop, margin=0.0):
    """Whether the joint output y is in the unsafe set of the property.
    ``margin`` requires the point to be inside by that much
    (G y <= g - margin)."""
    return in_unsafe_region(y, unsafe_groups(prop), tol=-margin)


def _sample_coupled(spec, plb, pub, rng):
    """Draw a joint input satisfying box + coupling. X_f is sampled from
    its box; each later coord is tightened by every coupling row that
    references it given the already-set coords (handles the
    equality/inequality couplings in the acasxu relational specs)."""
    n = plb.size
    nf = spec['networks'][0]['input_size']
    coup = spec.get('input_coupling')
    x = np.zeros(n)
    x[:nf] = rng.uniform(plb[:nf], pub[:nf])
    G = (np.asarray(coup.G, dtype=np.float64).reshape(-1, n)
         if coup is not None and np.asarray(coup.G).size else np.zeros((0, n)))
    hvec = (np.asarray(coup.g, dtype=np.float64).flatten()
            if coup is not None and np.asarray(coup.g).size else np.zeros(0))
    for i in range(nf, n):
        lo, hi = plb[i], pub[i]
        for row, rhs in zip(G, hvec):
            if row[i] == 0.0:
                continue
            others = row.copy(); others[i] = 0.0
            bound = (rhs - others @ x) / row[i]
            if row[i] > 0.0:
                hi = min(hi, bound)
            else:
                lo = max(lo, bound)
        x[i] = rng.uniform(lo, hi) if hi > lo else lo
    return x


def coupling_holds(coupling, x) -> bool:
    """Whether the point satisfies every coupling row (a strict row
    strictly), decided in exact arithmetic."""
    if coupling is None:
        return True
    point = [Fraction(float(v)) for v in x]
    for row, bound, strict in zip(coupling.G, coupling.g.ravel(), coupling.strict):
        total = sum(Fraction(float(c)) * p for c, p in zip(row, point) if c != 0.0)
        if total > Fraction(float(bound)) or (strict and total == Fraction(float(bound))):
            return False
    return True


def _fed_shape(handle, network):
    """The shape in which one input of a network is fed to its model: the
    input size of the handle after a first axis of 1, else the shape an ONNX
    file declares, an open axis as 1, else one row.

    Raises:
        ValueError: The model declares another number of entries than the
            property.
    """
    size = network['input_size']
    if handle.input_size is not None:
        declared = (1, *handle.input_size)
    else:
        declared = getattr(handle.model, 'meta', {}).get('onnx_input_shape')
    if declared is None:
        return (1, size)
    shape = tuple(1 if d is None else int(d) for d in declared)
    if int(np.prod(shape)) != size:
        raise ValueError(
            f"the model given for network {network['name']!r} declares the input "
            f"{tuple(declared)} and the property declares {size} entries")
    return shape


def falsify_relational(model_f, model_g, spec, n_samples=500, seed=42,
                       margin=1e-6, box='as_written'):
    """Search for a joint input of the query whose joint output is unsafe
    by `margin`.

    A candidate is drawn from the box and the coupling and run through the
    two models in their own number type. It is returned only when
    `check_witness` accepts it under the box rule `box` and the point that
    was fed satisfies every coupling row in exact arithmetic. Returns
    `(x_joint, y_joint)`, else None. A model is a torch module or a
    NeuralNetwork, whose input size is used.

    Raises:
        UnsupportedError: The property declares other than two networks, or
            the two models run in different number types.
        ValueError: A model's input or output size is not the declared one,
            or the joint input set has no proven finite box.
    """
    net_f, net_g = _two_networks(spec)
    S, empty = build_joint_input_star(spec)
    if empty:
        return None
    plb = S.predicate_lb.flatten()
    pub = S.predicate_ub.flatten()
    nf, ng = net_f['input_size'], net_g['input_size']
    handle_f, handle_g = _handle(model_f), _handle(model_g)
    model_f, model_g = handle_f.model, handle_g.model
    dtype = model_number_type(model_f)
    if model_number_type(model_g) != dtype:
        raise UnsupportedError(
            f"falsify_relational needs two models of one number type, got {dtype} "
            f"and {model_number_type(model_g)}")
    np_type = torch.zeros((), dtype=dtype).numpy().dtype.type
    groups = unsafe_groups(spec['prop'])
    kept = spec if spec.get('assertions') is not None else None
    coupling = spec.get('input_coupling')

    shape_f, shape_g = _fed_shape(handle_f, net_f), _fed_shape(handle_g, net_g)

    def forward(fed):
        with torch.no_grad():
            yf = model_f(torch.as_tensor(fed[:nf], dtype=dtype).reshape(shape_f))
            yg = model_g(torch.as_tensor(fed[nf:nf + ng], dtype=dtype).reshape(shape_g))
        _checked_output_size(net_f, yf.numel())
        _checked_output_size(net_g, yg.numel())
        return np.concatenate([yf.numpy().ravel(), yg.numpy().ravel()])

    rng = np.random.default_rng(seed)
    for _ in range(n_samples):
        check_time()
        x = _sample_coupled(spec, plb, pub, rng)
        if not _is_unsafe(forward(x.astype(np_type)), spec['prop'], margin=margin):
            continue
        checked = check_witness(forward, x, spec['lb'], spec['ub'], groups,
                                assertions=kept, input_type=np_type, box=box)
        if checked is not None and coupling_holds(coupling, checked[0].astype(np_type)):
            return checked
    return None


def solve_relational(model_f, model_g, spec, method='approx',
                     n_rand=500, seed=42, box='as_written', **kwargs):
    """Full relational verdict: falsify (SAT) then sound reach
    (UNSAT/UNKNOWN). Returns (verdict, counterexample_or_None). `box` is
    the box rule of `check_witness` for the counterexample."""
    cex = falsify_relational(model_f, model_g, spec,
                             n_samples=n_rand, seed=seed, box=box)
    if cex is not None:
        return 'sat', cex
    res = verify_relational(model_f, model_g, spec, method=method, **kwargs)
    return ('unsat' if res.verdict == 'UNSAT' else 'unknown'), None

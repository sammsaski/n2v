"""
Star set representation.

Represents a star set: x = c + sum_{i=1}^n alpha_i * v_i
                       = V * [1, alpha_1, ..., alpha_n]^T
                       subject to C*alpha <= d

Translated from MATLAB NNV Star.m
"""

import copy
import itertools
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple, Union, TYPE_CHECKING

import numpy as np

# n2v.sets.box and n2v.sets.image_star import this module, so it cannot
# import them at the top. They are imported here for the type hints only,
# and inside the three methods that build a Box or an ImageStar.
if TYPE_CHECKING:
    from n2v.sets.box import Box
    from n2v.sets.image_star import ImageStar

from n2v.sets._membership import independent_generators, points_as_rows, proven_outside
from n2v.sets._predicate_box import (NoFiniteBox, box_cut_by_single_entry_rows,
                                     finite_predicate_box)
from n2v.sets._rounding import (AffineMapRounding, abs_times, abs_times_stacked,
                                radius_after_sum, sum_rounding_error, widened)
from n2v.sets.base import ReachableSet, affine_operands, float64_copy, next_token
from n2v.sets.volume import VolumeEstimate, star_volume

# Import utility modules
from n2v.utils import lpsolver
from n2v.utils.lpsolver import (LPBound, LPFailure, solve_lp, check_feasibility, solve_lp_batch,
                                 _bound_lp_solver, _outward_lp_ranges)
from n2v.utils.ns_certificate import outward_interval_bounds as _outward_bounds
from n2v.utils.ns_certificate import (_add_dir, _add_dir_scalar, outward_spec_rows,
                                      rounded_sum_error)

from n2v.config import get_n_workers, resolve_lp_solver, should_use_parallel

# Profiler hooks (no-op when profiling is disabled)
from n2v.profiling import region, count, is_enabled, OPERATION

logger = logging.getLogger(__name__)

# Star.sample draws 2 n predicate points per round, so 100 n at most.
_SAMPLE_ROUNDS = 50

# Counter behind the predicate tags (fresh_predicate_tag).
_FRESH_TAGS = itertools.count()


def fresh_predicate_tag() -> float:
    """A float in ``[1, 2)`` that no other call in this process returns.

    It is the upper bound of the box ``[0, t]`` of an unused predicate
    variable that marks a block of predicate variables as new (see
    ``Star.fresh_from_bounds`` and ``n2v.nn.reach._tag_new_predicates``):
    two systems holding different tags are never identical, nor a prefix of
    one another. The process id and a counter sit in the mantissa, so ``t``
    is exact and unique for 2^30 calls per process.
    """
    return 1.0 + ((os.getpid() % (1 << 22)) * (1 << 30)
                  + next(_FRESH_TAGS) % (1 << 30)) * 2.0 ** -52


class Star(ReachableSet):
    """
    Star set class.

    A Star set is defined by:
        x = V * [1, alpha]^T, where V = [c, v1, v2, ..., vn]
        subject to: C * alpha <= d

    Attributes:
        V: Basic matrix [c v1 v2 ... vn] (dim, nVar+1)
        C: Constraint matrix (nConstr, nVar)
        d: Constraint vector (nConstr, 1)
        dim: Dimension of the star set
        nVar: Number of predicate variables
        center: The center, a vector of dim entries (a view of column 0 of V)
        generators: The generators, (dim, nVar) (a view of the other columns)
        predicate_lb: Lower bounds of predicate variables
        predicate_ub: Upper bounds of predicate variables
        state_lb: Lower bounds of state variables
        state_ub: Upper bounds of state variables
        rounding_radius: One number per entry: how far rounding in the
            operations behind this star may have moved a point (0 for a star
            built by the public constructor)
        token: The provenance token, an integer that marks the predicate
            system this star is written over. Two stars with the same token
            have the same predicate variables, with the same rows and the
            same box. An affine map and a change of shape keep the token;
            a cut, a sum, a hull and every new star get a new one.
        relax_meta: Per-neuron triangle-relaxation metadata (optional; set by the
            refinement reach, ``None`` otherwise). Pure data, no geometric effect.
        fixed: Refinement-search provenance -- the fixed neuron phases that
            produced this star (set by ``n2v.refine``; ``None`` otherwise).
        bound_mode: Refinement-search provenance -- the bound mode the reach used
            ("box"|"lp_cpu"|"dual_gpu"; set by ``n2v.refine``; ``None`` otherwise).
    """

    def __init__(
        self,
        V: np.ndarray,
        C: Optional[np.ndarray] = None,
        d: Optional[np.ndarray] = None,
        predicate_lb: Optional[np.ndarray] = None,
        predicate_ub: Optional[np.ndarray] = None,
        state_lb: Optional[np.ndarray] = None,
        state_ub: Optional[np.ndarray] = None,
        relax_meta: Optional[list] = None,
    ):
        """
        Build a star from the caller's arrays.

        The arrays are checked and stored as float64 copies, so the star does
        not change when the caller changes an array afterwards. The star gets
        a rounding radius of zero and a new provenance token.

        Args:
            V: Basic matrix [c v1 v2 ... vn], (dim, n + 1)
            C: Constraint matrix, (rows, n); none means no rows
            d: Constraint vector, one entry per row of C
            predicate_lb: Predicate variable lower bounds, n entries
            predicate_ub: Predicate variable upper bounds, n entries
            state_lb: State variable lower bounds
            state_ub: State variable upper bounds
            relax_meta: Optional per-neuron relaxation metadata describing this
                star's own triangle-relaxed predicate variables (a list of
                ``n2v.refine.types.NeuronMeta``). Set by the refinement reach so
                the refine set-operations (split/tighten) are self-describing;
                ``None`` for ordinary geometric stars. Pure data — it never
                affects the geometry or any geometric operation.

        Raises:
            TypeError: an array cannot be read as numbers.
            ValueError: an array holds NaN, V or C holds an infinite entry,
                or the shapes do not fit each other.
        """
        V = float64_copy("V", V, finite=True)
        if V.ndim != 2 or V.shape[1] == 0:
            raise ValueError(
                f"V must be a matrix whose first column is the center, got shape {V.shape}")
        n = V.shape[1] - 1
        C = np.zeros((0, n)) if C is None else float64_copy("C", C, finite=True)
        d = np.zeros((0, 1)) if d is None else float64_copy("d", d)

        # No constraint rows (C omitted or empty): store a (0, n) matrix so
        # rows can be stacked onto it (intersect_half_space, ReLU splits). A
        # point star's (k, 0) C with live rows in d is kept as given.
        if C.size == 0 and (C.ndim != 2 or C.shape[0] == 0):
            C = np.zeros((0, n))
        if d.size == 0:
            d = np.zeros((0, 1))
        elif d.ndim == 1:
            d = d.reshape(-1, 1)

        if C.ndim != 2 or C.shape[1] != n:
            raise ValueError(
                f"Inconsistency between basic matrix (cols={V.shape[1]}) "
                f"and constraint matrix (shape={C.shape}). Expected mV = mC + 1"
            )
        if d.ndim != 2 or d.shape[1] != 1:
            raise ValueError("Constraint vector should have one column")
        if C.shape[0] != d.shape[0]:
            raise ValueError(
                f"Inconsistency between constraint matrix (rows={C.shape[0]}) "
                f"and constraint vector (rows={d.shape[0]})"
            )

        if predicate_lb is not None:
            predicate_lb = float64_copy("predicate_lb", predicate_lb).reshape(-1, 1)
            if predicate_lb.shape[0] != n:
                raise ValueError(f"Predicate lb size {predicate_lb.shape[0]} doesn't match nVar {n}")
        if predicate_ub is not None:
            predicate_ub = float64_copy("predicate_ub", predicate_ub).reshape(-1, 1)
            if predicate_ub.shape[0] != n:
                raise ValueError(f"Predicate ub size {predicate_ub.shape[0]} doesn't match nVar {n}")

        # The state bounds are a cache of the range queries, not part of the set.
        if state_lb is not None:
            state_lb = np.asarray(state_lb, dtype=np.float64).reshape(-1, 1)
            if state_lb.shape[0] != V.shape[0]:
                raise ValueError(f"State lb size doesn't match dimension {V.shape[0]}")
        if state_ub is not None:
            state_ub = np.asarray(state_ub, dtype=np.float64).reshape(-1, 1)
            if state_ub.shape[0] != V.shape[0]:
                raise ValueError(f"State ub size doesn't match dimension {V.shape[0]}")

        self._store(V, C, d, predicate_lb, predicate_ub,
                    rounding_radius=np.zeros(V.shape[0]), token=next_token(),
                    state_lb=state_lb, state_ub=state_ub, relax_meta=relax_meta)

    @classmethod
    def _trusted(cls, V: np.ndarray, C: np.ndarray, d: np.ndarray,
                 predicate_lb: Optional[np.ndarray], predicate_ub: Optional[np.ndarray], *,
                 rounding_radius: np.ndarray, token: int,
                 state_lb: Optional[np.ndarray] = None, state_ub: Optional[np.ndarray] = None,
                 relax_meta: Optional[list] = None) -> 'Star':
        """A star over these very arrays: no check and no copy.

        For library code whose arrays are its own, float64 and consistent:
        V (dim, n + 1), C (rows, n), d (rows, 1), each predicate bound (n, 1)
        or None. The rounding radius (dim entries) and the provenance token
        are required, so that no caller drops them.
        """
        star = object.__new__(cls)
        star._store(V, C, d, predicate_lb, predicate_ub,
                    rounding_radius=rounding_radius, token=token,
                    state_lb=state_lb, state_ub=state_ub, relax_meta=relax_meta)
        return star

    def _store(self, V, C, d, predicate_lb, predicate_ub, *, rounding_radius, token,
               state_lb=None, state_ub=None, relax_meta=None) -> None:
        """Set every attribute of a star. Both constructors end here."""
        self.V = V
        self.C = C
        self.d = d
        self.dim = V.shape[0]
        self.nVar = C.shape[1]
        self.predicate_lb = predicate_lb
        self.predicate_ub = predicate_ub
        self.state_lb = state_lb
        self.state_ub = state_ub
        self.rounding_radius = rounding_radius
        self.token = token
        # What the refinement search keeps on a star. Data only: no geometric
        # operation reads it, and all of it is None unless n2v.refine sets it.
        self.relax_meta = relax_meta
        self.fixed = None
        self.bound_mode = None
        self.checkpoints = None
        self.relu_bounds = None
        self.relu_duals = None

    @property
    def center(self) -> np.ndarray:
        """The center, a vector of dim entries (a view of column 0 of V)."""
        return self.V[:, 0]

    @property
    def generators(self) -> np.ndarray:
        """The generators, (dim, nVar) (a view of the other columns of V)."""
        return self.V[:, 1:]

    def __repr__(self) -> str:
        """Return string representation of the Star set."""
        return f"Star(dim={self.dim}, nVar={self.nVar}, nConstraints={self.C.shape[0]})"

    @classmethod
    def from_bounds(cls, lb: np.ndarray, ub: np.ndarray) -> 'Star':
        """
        Create Star from lower and upper bounds.

        Args:
            lb: Lower bound vector
            ub: Upper bound vector

        Returns:
            Star object

        Raises:
            ValueError: a bound holds NaN or is infinite, or a lower bound
                lies above its upper bound (and the refusals of Box).
        """
        # Inside the method: n2v.sets.box imports this module.
        from n2v.sets.box import Box
        box = Box(float64_copy("lb", lb, finite=True), float64_copy("ub", ub, finite=True))
        return box.to_star()

    @classmethod
    def fresh_from_bounds(cls, lb: np.ndarray, ub: np.ndarray) -> 'Star':
        """Box star over NEW predicate variables, for an op that re-encodes
        its output from bounds (softmax, attention, bilinear products).

        ``from_bounds`` gives every box with the same number of nonzero
        widths the same predicate system (``alpha in [-1, 1]^k``, rows
        ``+-I``). The graph reach reads identical systems as the same
        predicate variables (``n2v.nn.reach._same_predicate_system``), so a
        re-encoded output met the input star, or another re-encoded output,
        as if correlated with it: ``Softmax(X) - X`` came out a false UNSAT.
        This star leads with one unused predicate variable whose box
        ``[0, t]`` holds a tag ``t`` unique to this call (process id and a
        counter, exact in the mantissa of ``t`` in ``[1, 2)``). Its system is
        then never identical to, nor a prefix of, a system built elsewhere,
        while stars derived from it keep the variable and still match it.
        """
        base = cls.from_bounds(lb, ub)
        tag = fresh_predicate_tag()
        V = np.hstack([base.V[:, :1], np.zeros((base.dim, 1)), base.V[:, 1:]])
        C = np.hstack([np.zeros((base.C.shape[0], 1)), base.C])
        plb = np.vstack([[[0.0]], base.predicate_lb])
        pub = np.vstack([[[tag]], base.predicate_ub])
        return cls(V, C, base.d, plb, pub)

    # ======================== Affine Transformations ========================

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'Star':
        """
        The image of the star under x -> W x + b.

        The new center W c + b and the new generators W V are computed in
        float64. The rounding of that computation is bounded and added to
        the rounding radius (n2v.sets._rounding), so the result with its
        radius holds the exact image. The predicate system is unchanged and
        shared with this star, so the result keeps the provenance token.

        The bound needs the largest size of each predicate variable. A star
        with a finite predicate box has it at hand. A star without one pays
        LP solves for it at every map; with_finite_predicate_box() once,
        before the maps, avoids that.

        Args:
            W: Mapping matrix (m, dim), or one row of dim entries
            b: Mapping vector with one entry per row of W, optional

        Returns:
            New Star of dimension m

        Raises:
            ValueError: W is not a matrix with dim columns, b does not have
                one entry per row of W, W or b holds NaN or an infinite
                entry, or an entry of the image overflows.
        """
        return Star._affine_map_each([self], W, b)[0]

    @classmethod
    def _affine_map_each(cls, stars: List['Star'], W: np.ndarray,
                         b: Optional[np.ndarray] = None) -> List['Star']:
        """The image of every star of a list under the one map x -> W x + b,
        each what affine_map returns for it.

        W and b are checked once, against the dimension of the first star,
        and the parts of the rounding radius that depend only on them are
        computed once. Then each star is mapped in turn, and a refusal for
        one star ends the call. For library code that maps the stars of a
        layer, like _trusted.

        Args:
            stars: The stars, all of one dimension
            W: Mapping matrix (m, dim), or one row of dim entries
            b: Mapping vector with one entry per row of W, optional

        Returns:
            One new Star of dimension m per star, in the order of the list

        Raises:
            ValueError: as affine_map, and a star whose dimension is not
                that of the first star (the message gives its position).
        """
        if not stars:
            return []
        W, b = affine_operands(W, b, stars[0].dim, finite=True)
        rounding = AffineMapRounding(W, b)
        new_Vs = []
        for position, star in enumerate(stars):
            if star.dim != W.shape[1]:
                raise ValueError(
                    f"The star at position {position} of the list has dimension {star.dim}, "
                    f"but W has {W.shape[1]} columns")
            with region("affine_map", OPERATION), np.errstate(over='ignore', invalid='ignore'):
                new_V = W @ star.V
                # FLOPs of the (m,n)@(n,p+1) matmul: 2 mul-adds per output element.
                # Guarded (like the conv sites) so the disabled path pays nothing.
                if is_enabled():
                    count("flops", 2 * W.shape[0] * W.shape[1] * star.V.shape[1])
                if b is not None:
                    new_V[:, 0] += b
            if not np.all(np.isfinite(new_V)):
                raise ValueError("The image of the star under this map has an entry that overflows")
            new_Vs.append(new_V)
        # The radii of all images in one pass: a layer maps many small stars.
        magnitudes, weights = Star._term_magnitudes(stars)
        radii = rounding.radius_each(magnitudes, weights,
                                     np.column_stack([star.rounding_radius for star in stars]))
        return [Star._trusted(new_V, star.C, star.d, star.predicate_lb, star.predicate_ub,
                              rounding_radius=radii[:, j].copy(), token=star.token)
                for j, (star, new_V) in enumerate(zip(stars, new_Vs))]

    @staticmethod
    def _term_magnitudes(stars: List['Star']) -> Tuple[np.ndarray, np.ndarray]:
        """_term_magnitude() of every star of a list of one dimension, as
        (T, weights): column j of T and weights[j] belong to star j. Stars
        with the same number of predicate variables and a finite reach of
        each share one pass."""
        T = np.empty((stars[0].dim, len(stars)))
        weights = np.ones(len(stars))
        solver = resolve_lp_solver(None)
        reaches, groups = {}, {}
        for j, star in enumerate(stars):
            if star.nVar == 0:
                T[:, j] = np.abs(star.V[:, 0])
                continue
            lb, ub, _, _ = star._box_for_bounds(solver)
            reach = np.maximum(np.abs(lb), np.abs(ub))
            if not np.all(np.isfinite(reach)):
                T[:, j], weights[j] = star._term_magnitude()
                continue
            reaches[j] = reach
            weights[j] = 1.0 + float(np.sum(reach))
            groups.setdefault(star.nVar, []).append(j)
        for members in groups.values():
            V = np.stack([stars[j].V for j in members])
            reach = np.stack([reaches[j] for j in members])
            T[:, members] = abs_times_stacked(V[:, :, 1:], reach, np.abs(V[:, :, 0])).T
        return T, weights

    def _term_magnitude(self) -> Tuple[np.ndarray, float]:
        """What the rounding of an operation on this star scales with, as
        (T, weight): T_i is |c_i| + sum_j |V_ij| max|a_j| and weight is
        1 + sum_j max|a_j|, over the predicate box that bounds() solves on.

        T_i is +inf where a predicate variable without a finite bound has a
        generator in row i. Such a variable is left out of weight: a row it
        does not enter loses nothing to it.
        """
        center = np.abs(self.V[:, 0])
        if self.nVar == 0:
            return center, 1.0
        lb, ub, _, _ = self._box_for_bounds(resolve_lp_solver(None))
        reach = np.maximum(np.abs(lb), np.abs(ub))
        magnitude = abs_times(self.V[:, 1:], reach, plus=center)
        return magnitude, 1.0 + float(np.sum(reach[np.isfinite(reach)]))

    # ======================== Set Operations ========================

    def minkowski_sum(self, other: 'Star') -> 'Star':
        """
        The Minkowski sum with another star: every x + y with x in this star
        and y in the other.

        The predicate variables of the two stars stay apart: those of this
        star come first, then those of the other, each with its own rows and
        its own predicate box. A star without a predicate bound on one side
        gets an infinite bound there for its own variables, and the other
        star keeps its bounds. The two centers are added in float64; the
        rounding of that addition and the radii of both stars make the
        rounding radius of the result (n2v.sets._rounding).

        Args:
            other: Another Star of the same dimension

        Returns:
            New Star with nVar + other.nVar predicate variables

        Raises:
            TypeError: `other` is not a Star.
            ValueError: the dimensions differ, or the sum of the centers
                overflows.
        """
        if not isinstance(other, Star):
            raise TypeError("Can only compute Minkowski sum with another Star")
        if self.dim != other.dim:
            raise ValueError(f"Dimension mismatch: {self.dim} vs {other.dim}")

        with np.errstate(over='ignore', invalid='ignore'):
            new_c = self.V[:, 0:1] + other.V[:, 0:1]
        if not np.all(np.isfinite(new_c)):
            raise ValueError("The sum of the two centers overflows")
        new_V = np.hstack([new_c, self.V[:, 1:], other.V[:, 1:]])

        # The rows of each star, over its own variables.
        n1, rows1 = self.nVar, self.C.shape[0]
        new_C = np.zeros((rows1 + other.C.shape[0], n1 + other.nVar))
        new_C[:rows1, :n1] = self.C
        new_C[rows1:, n1:] = other.C
        new_d = np.vstack([self.d, other.d])

        def side(name: str, missing: float) -> Optional[np.ndarray]:
            """One side of the predicate box of the sum; None when neither star has it."""
            parts = [getattr(star, name) for star in (self, other)]
            if all(part is None for part in parts):
                return None
            return np.vstack([np.full((star.nVar, 1), missing) if part is None else part
                              for star, part in zip((self, other), parts)])

        radius = radius_after_sum(self.V[:, 0], other.V[:, 0],
                                  self.rounding_radius, other.rounding_radius)
        return Star._trusted(new_V, new_C, new_d, side("predicate_lb", -np.inf),
                             side("predicate_ub", np.inf),
                             rounding_radius=radius, token=next_token())

    def intersect_half_space(self, H: np.ndarray, g: np.ndarray) -> 'Star':
        """
        The star cut by the half-spaces H x <= g.

        The rows are written over the predicate variables,
        (H V) a <= g - H c, and rounded outward, so the result holds every
        point of the star that satisfies them. A star with a rounding radius
        r is cut by H x <= g + |H| r: a point of the exact set that satisfies
        the rows can sit r away from its stored point (n2v.sets._rounding).

        Args:
            H: Half-space matrix, (rows, dim), or one row of dim entries
            g: Half-space vector, one entry per row

        Returns:
            New Star with the rows added; the generators are shared with
            this star.

        Raises:
            ValueError: H does not have dim columns, or g does not have one
                entry per row of H.
        """
        H = np.atleast_2d(np.asarray(H, dtype=np.float64))
        g = np.asarray(g, dtype=np.float64).reshape(-1, 1)
        if H.ndim != 2 or H.shape[1] != self.dim:
            raise ValueError(
                f"H must be a matrix with {self.dim} columns, got an array of shape {H.shape}")
        if H.shape[0] != g.shape[0]:
            raise ValueError(f"H has {H.shape[0]} rows but g has {g.shape[0]} entries")
        if np.any(self.rounding_radius):
            g = _add_dir(g, abs_times(H, self.rounding_radius).reshape(-1, 1), 1.0)
        # SOUNDNESS: these rows are rounded products; the bound is inflated
        # outward so the intersection CONTAINS the true one -- a set touching
        # the halfspace at exact margin 0 must not round into "empty" (a
        # rigorous emptiness certificate would then prove the wrong system).
        H_alpha, g_alpha = outward_spec_rows(H, g, self.V,
                                             self.predicate_lb, self.predicate_ub)
        new_C = np.vstack([self.C, H_alpha])
        new_d = np.vstack([self.d, g_alpha.reshape(-1, 1)])
        return Star._trusted(self.V, new_C, new_d, self.predicate_lb, self.predicate_ub,
                             rounding_radius=self.rounding_radius, token=next_token())

    def convex_hull(self, other: 'Star') -> 'Star':
        """
        Compute over-approximation of convex hull with another Star.

        The result is ``c2 + G1 b1 + G2 b2 + (c1 - c2) lam`` over
        ``lam in [0, 1]``, with each operand's constraints scaled by its
        weight: ``C1 b1 <= lam d1`` and ``C2 b2 <= (1 - lam) d2`` (and the
        same for the predicate boxes). At ``lam = 1`` it contains ``self``
        (with ``b2 = 0``), at ``lam = 0`` it contains ``other``, and in
        between their convex combinations. It does not need 0 to be a
        feasible predicate point of either operand, as a midpoint form with
        both operands' generators free at once does. Every coefficient is an
        operand's own value, except ``c1 - c2``, which is rounded: a
        coordinate where that subtraction is inexact gets a slack predicate
        variable ``s`` in ``[-lam, lam]`` whose generator bounds the rounding
        error (``_add_dir``), so the containment holds exactly. The predicate
        variables are ``[b1, b2, lam, s]``. Constraint rows with a non-finite
        ``d`` are dropped, which only enlarges the set. When both operands
        have a predicate box, the result has the box these rows imply. The
        rounding radius of the result is the larger one of the two operands,
        entry by entry.

        Args:
            other: Another Star object

        Returns:
            New Star over-approximating the convex hull

        Raises:
            ValueError: the difference of the centers overflows.
        """
        if not isinstance(other, Star):
            raise TypeError("Can only compute convex hull with another Star")
        if self.dim != other.dim:
            raise ValueError(f"Dimension mismatch: {self.dim} vs {other.dim}")

        c1 = self.V[:, 0]
        c2 = other.V[:, 0]
        with np.errstate(over='ignore', invalid='ignore'):
            diff = c1 - c2
        if not np.all(np.isfinite(diff)):
            raise ValueError("convex_hull: the difference of the centers is "
                             "not finite")
        # Rigorous bound on |(c1 - c2) - diff| per coordinate.
        err = sum_rounding_error(c1, -c2)
        slack = np.flatnonzero(err > 0)
        E = np.zeros((self.dim, slack.size))
        E[slack, np.arange(slack.size)] = err[slack]

        n1, n2, k = self.nVar, other.nVar, slack.size
        new_V = np.hstack([c2.reshape(-1, 1), self.V[:, 1:], other.V[:, 1:],
                           diff.reshape(-1, 1), E])

        # Predicate variables: [b1 (n1), b2 (n2), lam, s (k)].
        def block(A1, A2, a_lam, A_s):
            return np.hstack([A1, A2, a_lam.reshape(-1, 1), A_s])

        rows, rhs = [], []
        # C1 b1 - d1 lam <= 0
        d1 = self.d.reshape(-1)
        keep = np.isfinite(d1)
        m = int(keep.sum())
        rows.append(block(self.C[keep], np.zeros((m, n2)), -d1[keep],
                          np.zeros((m, k))))
        rhs.append(np.zeros(m))
        # C2 b2 + d2 lam <= d2
        d2 = other.d.reshape(-1)
        keep = np.isfinite(d2)
        m = int(keep.sum())
        rows.append(block(np.zeros((m, n1)), other.C[keep], d2[keep],
                          np.zeros((m, k))))
        rhs.append(d2[keep])
        # Predicate boxes: lb1 lam <= b1 <= ub1 lam and
        # lb2 (1 - lam) <= b2 <= ub2 (1 - lam), finite entries only.
        for star, first in ((self, True), (other, False)):
            for bnd, sign in ((star.predicate_ub, 1.0), (star.predicate_lb, -1.0)):
                if bnd is None:
                    continue
                bnd = bnd.reshape(-1)
                idx = np.flatnonzero(np.isfinite(bnd))
                m = idx.size
                B = np.zeros((m, star.nVar))
                B[np.arange(m), idx] = sign
                zeros = np.zeros((m, n2 if first else n1))
                if first:
                    rows.append(block(B, zeros, -sign * bnd[idx],
                                      np.zeros((m, k))))
                    rhs.append(np.zeros(m))
                else:
                    rows.append(block(zeros, B, sign * bnd[idx],
                                      np.zeros((m, k))))
                    rhs.append(sign * bnd[idx])
        # 0 <= lam <= 1 and -lam <= s <= lam
        rows.append(block(np.zeros((2, n1)), np.zeros((2, n2)),
                          np.array([1.0, -1.0]), np.zeros((2, k))))
        rhs.append(np.array([1.0, 0.0]))
        eye = np.eye(k)
        rows.append(block(np.zeros((2 * k, n1)), np.zeros((2 * k, n2)),
                          -np.ones(2 * k), np.vstack([eye, -eye])))
        rhs.append(np.zeros(2 * k))

        new_C = np.vstack(rows)
        new_d = np.concatenate(rhs).reshape(-1, 1)

        pred_lb = pred_ub = None
        if all(s.predicate_lb is not None and s.predicate_ub is not None
               for s in (self, other)):
            pred_lb = np.concatenate([
                np.minimum(self.predicate_lb.reshape(-1), 0.0),
                np.minimum(other.predicate_lb.reshape(-1), 0.0),
                [0.0], -np.ones(k)]).reshape(-1, 1)
            pred_ub = np.concatenate([
                np.maximum(self.predicate_ub.reshape(-1), 0.0),
                np.maximum(other.predicate_ub.reshape(-1), 0.0),
                [1.0], np.ones(k)]).reshape(-1, 1)

        radius = np.maximum(self.rounding_radius, other.rounding_radius)
        return Star._trusted(new_V, new_C, new_d, pred_lb, pred_ub,
                             rounding_radius=radius, token=next_token())

    # ======================== Bounds Computation ========================

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every entry, by LP.

        Each bound is the optimum of the entry over the predicate system, as
        the certified query of the LP layer returns it (lpsolver.lp_bounds):
        moved outward to the value that the solver's multipliers prove, where
        they prove one, and then by the safety margin 1e-7 (1 + |value|). So
        every point of the star lies inside the bounds, and a bound lies
        outside the exact range by about that margin. Where the interval
        estimate (estimate_bounds) is tighter, it is returned. Both sides
        are then moved outward by the rounding radius of the star, so the
        bounds hold the exact set that the star was computed for.

        A star without a finite predicate box gets one first: a row with a
        single entry is a side of the box, and the sides that are still
        infinite are computed and proven as with_finite_predicate_box does.
        Where no finite box can be proven, only what is proven is returned.
        An optimum counts only with its proof, and every other bound is the
        interval estimate, which is infinite where the entry depends on an
        unbounded variable. Without a finite box a solver can report an
        optimum for an LP that has none, so its word is not enough there.

        A side whose LP gives no optimum is the interval estimate.

        For an empty star every pair of bounds is true. No error is raised,
        and the bounds do not say that the star is empty: is_empty does.

        Args:
            lp_solver: The solver of the caller's choice; None is the one set
                with n2v.set_lp_solver. The LPs run on HiGHS whatever it is,
                since the proof needs the solver's multipliers.

        Returns:
            (lb, ub): two new vectors of dim entries.
        """
        center = self.V[:, 0]
        if self.nVar == 0:
            return widened(center.copy(), center.copy(), self.rounding_radius)
        solver = resolve_lp_solver(lp_solver)

        lb, ub, has_finite_box, empty = self._box_for_bounds(solver)
        estimate_lb, estimate_ub = _outward_bounds(center, self.V[:, 1:], lb, ub)
        estimate_lb = np.asarray(estimate_lb, dtype=np.float64).reshape(-1)
        estimate_ub = np.asarray(estimate_ub, dtype=np.float64).reshape(-1)
        if empty:
            return widened(estimate_lb, estimate_ub, self.rounding_radius)

        sides = self._lp_sides(lb, ub, solver)
        lp_lb = np.full(self.dim, -np.inf)
        lp_ub = np.full(self.dim, np.inf)
        no_answer = 0
        for k, side in enumerate(sides):
            if side.status == 'optimal' and (has_finite_box or side.proven):
                (lp_ub if k % 2 else lp_lb)[k // 2] = side.value
            elif side.status in ('failed', 'error'):
                no_answer += 1
        if no_answer:
            logger.warning(
                "%d of the %d bound LPs of a star gave no answer; those bounds are the "
                "interval estimate", no_answer, len(sides))

        # Both are enclosures, so the tighter one of each side holds as well.
        new_lb = np.maximum(lp_lb, estimate_lb)
        new_ub = np.minimum(lp_ub, estimate_ub)
        # Two enclosures of a set with a point cannot miss each other. Where
        # they do, the star is empty or a solve went wrong, and the estimate
        # stands alone.
        crossed = new_lb > new_ub
        return widened(np.where(crossed, estimate_lb, new_lb),
                       np.where(crossed, estimate_ub, new_ub), self.rounding_radius)

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every entry by interval arithmetic
        over the predicate box, with no LP.

        The bounds are rounded outward and moved outward by the rounding
        radius, so every point of the star lies inside them, and every
        point of the exact set that the star was computed for. They ignore
        the constraint rows and are wider than
        bounds() wherever a row cuts the box. Without a finite predicate box
        a bound is infinite where the entry depends on an unbounded variable.

        Returns:
            (lb, ub): two new vectors of dim entries.
        """
        n = self.nVar
        lb = np.full(n, -np.inf) if self.predicate_lb is None else self.predicate_lb.reshape(-1)
        ub = np.full(n, np.inf) if self.predicate_ub is None else self.predicate_ub.reshape(-1)
        lo, hi = _outward_bounds(self.V[:, 0], self.V[:, 1:], lb, ub)
        return widened(np.array(lo, dtype=np.float64).reshape(-1),
                       np.array(hi, dtype=np.float64).reshape(-1), self.rounding_radius)

    def _box_for_bounds(self, lp_solver: str) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
        """The predicate box that bounds() solves over, as
        (lb, ub, has_finite_box, empty).

        The star's own box where it is finite. Otherwise that box cut by the
        rows with a single entry, which state sides of the box exactly. If
        sides are still infinite, they are computed and proven
        (_predicate_box.finite_predicate_box). Where no finite box can be
        proven, the cut box is returned with its infinite sides, and
        has_finite_box is False. empty is True when the star is proven
        empty; the box is then the star's own.
        """
        n = self.nVar
        lb = np.full(n, -np.inf) if self.predicate_lb is None else self.predicate_lb.reshape(-1)
        ub = np.full(n, np.inf) if self.predicate_ub is None else self.predicate_ub.reshape(-1)
        if self._has_finite_predicate_box():
            return lb, ub, True, False
        rhs = self.d.reshape(-1)
        cut_lb, cut_ub = box_cut_by_single_entry_rows(self.C, rhs, lb, ub)
        if np.any(cut_lb > cut_ub):
            return lb, ub, False, True
        try:
            new_lb, new_ub, empty = finite_predicate_box(
                self.C, rhs, cut_lb, cut_ub, lp_solver=_bound_lp_solver(lp_solver))
        except (NoFiniteBox, LPFailure) as refusal:
            logger.debug("bounds of a star without a finite predicate box: %s", refusal)
            return cut_lb, cut_ub, False, False
        if empty:
            return lb, ub, False, True
        return new_lb, new_ub, True, False

    def _lp_sides(self, lb: np.ndarray, ub: np.ndarray, lp_solver: str) -> List[LPBound]:
        """lpsolver.lp_bounds for the lower and then the upper side of every
        entry, over the constraint rows and the box [lb, ub].

        One call, or one call per group of entries on threads when the
        settings of n2v.set_parallel say so: a solve releases the
        interpreter lock, and each call builds its own model.
        """
        rows = self.C if self.C.shape[0] else None
        rhs = self.d.reshape(-1) if self.C.shape[0] else None
        center, generators = self.V[:, 0], self.V[:, 1:]

        def solve(entries: np.ndarray) -> List[LPBound]:
            objectives = [generators[i] for i in entries for _ in (0, 1)]
            return lpsolver.lp_bounds(objectives, rows, rhs, lb, ub, [True, False] * len(entries),
                                      lp_solver, np.repeat(center[entries], 2))

        entries = np.arange(self.dim)
        n_workers = get_n_workers(self.dim) if should_use_parallel(self.dim) else 1
        n_workers = min(n_workers, self.dim)
        if n_workers <= 1:
            return solve(entries)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            groups = list(pool.map(solve, np.array_split(entries, n_workers)))
        return [side for group in groups for side in group]

    def get_box(self, lp_solver: Optional[str] = None) -> 'Box':
        """
        The bounding box of the star, as a Box: the LP ranges of the stored
        arrays (get_ranges), moved outward by the rounding radius, since a
        box carries none.

        Args:
            lp_solver: LP solver to use ('highs', 'SCS', etc.), or None
                for the solver that is set

        Returns:
            Box object
        """
        # Inside the method: n2v.sets.box imports this module.
        from n2v.sets.box import Box
        solver = resolve_lp_solver(lp_solver)
        lb, ub = self.get_ranges(lp_solver=solver)
        return Box(*widened(lb, ub, self.rounding_radius.reshape(lb.shape)))

    def get_range(self, index: int, lp_solver: Optional[str] = None) -> Tuple[float, float]:
        """
        Compute exact range at specific dimension using LP.

        Args:
            index: Dimension index (0-based)
            lp_solver: LP solver to use

        Returns:
            Tuple of (min, max) values
        """
        if index < 0 or index >= self.dim:
            raise ValueError(f"Invalid index {index}, dimension is {self.dim}")

        if self.nVar == 0:
            if self._is_cut_off_point():
                return None, None
            return self.V[index, 0], self.V[index, 0]

        solver = resolve_lp_solver(lp_solver)
        f = self.V[index, 1:].flatten()
        results = self._solve_lp_batch(
            [f, f], [True, False], solver,
        )

        xmin_val, xmax_val = results[0], results[1]
        if xmin_val is None or xmax_val is None:
            return None, None

        # SOUNDNESS: the sum with the center is rounded outward. Rounded to
        # nearest it can land inside the exact range.
        return (np.float64(_add_dir_scalar(xmin_val, self.V[index, 0], -1.0)),
                np.float64(_add_dir_scalar(xmax_val, self.V[index, 0], 1.0)))

    def get_min(self, index: int, lp_solver: Optional[str] = None) -> Optional[float]:
        """
        Compute exact minimum at specific dimension using LP.

        More efficient than get_range() when only the minimum is needed,
        as it only solves one LP instead of two.

        Args:
            index: Dimension index (0-based)
            lp_solver: LP solver to use

        Returns:
            Minimum value, or None if infeasible
        """
        if index < 0 or index >= self.dim:
            raise ValueError(f"Invalid index {index}, dimension is {self.dim}")

        solver = resolve_lp_solver(lp_solver)
        # Define LP: min f^T * alpha subject to C * alpha <= d
        f = self.V[index, 1:].reshape(-1, 1)

        xmin = self._solve_lp(f, minimize=True, lp_solver=solver)

        if xmin is None:
            return None

        # Add the center, rounded outward (see get_range)
        return np.float64(_add_dir_scalar(xmin, self.V[index, 0], -1.0))

    def get_max(self, index: int, lp_solver: Optional[str] = None) -> Optional[float]:
        """
        Compute exact maximum at specific dimension using LP.

        More efficient than get_range() when only the maximum is needed,
        as it only solves one LP instead of two.

        Args:
            index: Dimension index (0-based)
            lp_solver: LP solver to use

        Returns:
            Maximum value, or None if infeasible
        """
        if index < 0 or index >= self.dim:
            raise ValueError(f"Invalid index {index}, dimension is {self.dim}")

        solver = resolve_lp_solver(lp_solver)
        # Define LP: max f^T * alpha subject to C * alpha <= d
        f = self.V[index, 1:].reshape(-1, 1)

        xmax = self._solve_lp(f, minimize=False, lp_solver=solver)

        if xmax is None:
            return None

        # Add the center, rounded outward (see get_range)
        return np.float64(_add_dir_scalar(xmax, self.V[index, 0], 1.0))

    def get_ranges(self, lp_solver: Optional[str] = None, parallel: bool = None,
                   n_workers: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute exact ranges for all dimensions.

        Args:
            lp_solver: LP solver to use
            parallel: If True, use parallel LP solving. If None, use global config (default: None)
            n_workers: Number of parallel workers. If None, use global config (default: None)

        Returns:
            Tuple of (lb, ub) arrays

        Note:
            Parallel solving is beneficial for high-dimensional outputs (dim > 10).
            For small dimensions, sequential solving is faster due to overhead.

        Example:
            >>> # Use global configuration
            >>> lb, ub = star.get_ranges()

            >>> # Force parallel with 8 workers
            >>> lb, ub = star.get_ranges(parallel=True, n_workers=8)

            >>> # Force sequential
            >>> lb, ub = star.get_ranges(parallel=False)
        """
        solver = resolve_lp_solver(lp_solver)
        # Determine if we should use parallel
        if parallel is None:
            use_parallel = should_use_parallel(self.dim)
        else:
            use_parallel = parallel and self.dim > 1

        # Determine number of workers
        if n_workers is None:
            n_workers = get_n_workers(self.dim)

        if use_parallel:
            return self._get_ranges_parallel(solver, n_workers)

        # Batch path: single solve_lp_batch call for all dimensions
        return self._get_ranges_batch(solver)

    def _get_ranges_parallel(self, lp_solver: Optional[str] = None,
                            n_workers: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute ranges for all dimensions in parallel using ThreadPoolExecutor.

        Args:
            lp_solver: LP solver to use
            n_workers: Number of parallel workers

        Returns:
            Tuple of (lb, ub) arrays
        """
        lb = np.zeros((self.dim, 1))
        ub = np.zeros((self.dim, 1))

        def compute_range(i):
            """Compute range for dimension i."""
            try:
                return i, self.get_range(i, lp_solver)
            except Exception:
                # If LP fails, return None to indicate failure
                return i, (None, None)

        # Use ThreadPoolExecutor for IO-bound LP solving
        # (LP solvers release GIL when calling external libraries)
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            # Submit all tasks
            futures = [executor.submit(compute_range, i) for i in range(self.dim)]

            # Collect results
            failed = []
            for future in futures:
                i, (lb_i, ub_i) = future.result()
                if lb_i is not None and ub_i is not None:
                    lb[i] = lb_i
                    ub[i] = ub_i
                else:
                    failed.append(i)

        if failed:
            # LP failed for these dimensions, use estimates
            lb[failed, 0], ub[failed, 0] = self._estimate_rows(failed)

        return lb, ub

    def _get_ranges_batch(
        self, lp_solver: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute ranges for all dimensions using a single batched LP call.

        Builds all 2*dim objectives and solves them in one solve_lp_batch call.
        When highspy is available, this builds the HiGHS model once.

        Args:
            lp_solver: LP solver to use

        Returns:
            Tuple of (lb, ub) arrays, each shape (dim, 1)
        """
        if self.nVar == 0:
            center = self.V[:, 0:1]
            return center.copy(), center.copy()

        # Build all objectives: min and max for each dimension
        objectives = []
        minimize_flags = []
        for i in range(self.dim):
            f = self.V[i, 1:].flatten()
            objectives.extend([f, f])
            minimize_flags.extend([True, False])

        results = self._solve_lp_batch(
            objectives, minimize_flags, lp_solver,
        )

        lb = np.zeros((self.dim, 1))
        ub = np.zeros((self.dim, 1))

        failed = []
        for i in range(self.dim):
            xmin_val = results[2 * i]
            xmax_val = results[2 * i + 1]
            if xmin_val is None or xmax_val is None:
                failed.append(i)
            else:
                # The center is added with outward rounding (see get_range)
                lb[i] = _add_dir_scalar(xmin_val, self.V[i, 0], -1.0)
                ub[i] = _add_dir_scalar(xmax_val, self.V[i, 0], 1.0)

        if failed:
            # LP failed for these dimensions, use estimates
            lb[failed, 0], ub[failed, 0] = self._estimate_rows(failed)

        return lb, ub

    def estimate_range(self, index: int) -> Tuple[float, float]:
        """
        Fast over-approximate range estimation using predicate bounds.

        Args:
            index: Dimension index (0-based)

        Returns:
            Tuple of (min_estimate, max_estimate)
        """
        if self.predicate_lb is None or self.predicate_ub is None:
            # No predicate box: padded HiGHS LP bounds (see _lp_enclosure).
            lb, ub = self._lp_enclosure([index])
            return float(lb[0]), float(ub[0])

        # SOUNDNESS: round-to-nearest interval arithmetic is not an enclosure;
        # ``outward_interval_bounds`` moves each bound outward by a rigorous
        # bound on its own rounding (and masks 0 * inf for unbounded
        # predicates), so a neuron classification never rests on a bound that
        # sits a few ulps inside the true range.
        lb, ub = _outward_bounds(self.V[index, 0], self.V[index, 1:],
                                 self.predicate_lb, self.predicate_ub)
        return float(lb), float(ub)

    def estimate_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fast over-approximate ranges for all dimensions using vectorized operations.

        Uses matrix operations instead of loops for efficiency.
        Also stores results in state_lb and state_ub for convenience.

        Returns:
            Tuple of (lb, ub) arrays, each shape (dim, 1)
        """
        if self.predicate_lb is None or self.predicate_ub is None:
            # No predicate box: padded HiGHS LP bounds (see _lp_enclosure).
            lb, ub = self._lp_enclosure(np.arange(self.dim))
            return lb.reshape(-1, 1), ub.reshape(-1, 1)

        # SOUNDNESS: the interval sums are round-to-nearest and can land a few
        # ulps INSIDE the true range, which downstream reads as a stable neuron
        # (output zeroed or passed through with no constraint) -- an
        # under-approximation. ``outward_interval_bounds`` makes each bound a
        # rigorous enclosure, charging it only for the rounding of the terms
        # it sums (an exactly computed bound stays exact), masks 0 * inf for
        # unbounded predicates and keeps its temporaries bounded.
        lb, ub = _outward_bounds(self.V[:, 0], self.V[:, 1:],
                                 self.predicate_lb, self.predicate_ub)
        lb = lb.reshape(-1, 1)
        ub = ub.reshape(-1, 1)

        # Store in state attributes for later use
        self.state_lb = lb
        self.state_ub = ub

        return lb, ub

    def _estimate_rows(self, rows) -> Tuple[np.ndarray, np.ndarray]:
        """``estimate_range`` of the dimensions ``rows`` at once, as 1-D
        arrays (one LP batch for a star with no predicate box)."""
        rows = np.asarray(rows, dtype=np.intp).reshape(-1)
        if self.predicate_lb is None or self.predicate_ub is None:
            return self._lp_enclosure(rows)
        lb, ub = _outward_bounds(self.V[rows, 0], self.V[rows, 1:],
                                 self.predicate_lb, self.predicate_ub)
        return np.asarray(lb).reshape(-1), np.asarray(ub).reshape(-1)

    def _lp_enclosure(self, rows) -> Tuple[np.ndarray, np.ndarray]:
        """Rigorous bounds of the dimensions ``rows`` by LP, for a star with
        no predicate box to take interval bounds over.

        Callers of ``estimate_range(s)`` use the result as an enclosure.

        - The predicate box is first made finite
          (`with_finite_predicate_box`). Over a finite box
          ``solve_lp_batch`` certifies each optimum with the NS bound; a
          box-free optimum is only the solver's word, and HiGHS reports a
          finite optimum for an unbounded LP whose unbounded direction has a
          slope below its dual feasibility tolerance (e.g. ``a1 + 1e-9 a2``
          with ``a2 >= 0``).
        - The LPs run on HiGHS whatever the configured default
          (``_bound_lp_solver``).
        - Each optimum is padded by its own magnitude
          (``_outward_lp_ranges``) before the center is added with outward
          rounding (``_add_dir``). When the center cancels a large optimum,
          a pad sized by the sum is far below the optimum's own error.

        A dimension whose generator row is all zero is the constant
        ``V[i, 0]``. Every other bound is infinite when no trustworthy
        finite box exists (an unbounded predicate variable, failed bound
        LPs), when the star is empty, or when its LP returns no optimum:
        never a decided value.

        Returns:
            ``(lb, ub)``, 1-D float64 arrays of length ``len(rows)``.
        """
        rows = np.asarray(rows, dtype=np.intp).reshape(-1)
        center = self.V[rows, 0]
        exact = ~np.any(self.V[rows, 1:] != 0, axis=1)
        lo = np.full(rows.size, -np.inf)
        hi = np.full(rows.size, np.inf)
        solver = _bound_lp_solver(None)
        try:
            star, empty = self.with_finite_predicate_box(lp_solver=solver)
        except (ValueError, LPFailure) as exc:
            logger.debug("Star range bounds without a finite predicate box "
                         "are infinite: %s", exc)
            star, empty = None, False
        if star is not None and not empty:
            objectives = []
            minimize_flags = []
            for i in rows:
                f = star.V[i, 1:].flatten()
                objectives.extend([f, f])
                minimize_flags.extend([True, False])
            results = star._solve_lp_batch(objectives, minimize_flags, solver)
            lo = np.array([-np.inf if v is None else v for v in results[0::2]],
                          dtype=np.float64)
            hi = np.array([np.inf if v is None else v for v in results[1::2]],
                          dtype=np.float64)
            # Pad the optima alone (a zero center column keeps constant rows
            # at 0), then add the center rounded outward.
            gens = np.hstack([np.zeros((rows.size, 1)), star.V[rows, 1:]])
            lo, hi = _outward_lp_ranges(lo, hi, gens)
            lo = _add_dir(lo, center, -1.0)
            hi = _add_dir(hi, center, 1.0)
        return np.where(exact, center, lo), np.where(exact, center, hi)

    def _solve_lp_batch(
        self,
        objectives: List[np.ndarray],
        minimize_flags: List[bool],
        lp_solver: Optional[str] = None,
    ) -> List[Optional[float]]:
        """
        Batch solve LPs sharing this star's constraints.

        Args:
            objectives: List of objective vectors
            minimize_flags: List of booleans (True=minimize)
            lp_solver: Solver to use

        Returns:
            List of optimal objective values (None if infeasible)
        """
        if self.nVar == 0:
            if self._is_cut_off_point():
                return [None] * len(objectives)
            return [0.0] * len(objectives)

        A = self.C if self.C.size > 0 else None
        b = self.d if self.C.size > 0 else None
        lb = self.predicate_lb
        ub = self.predicate_ub

        return solve_lp_batch(
            objectives=objectives, A=A, b=b,
            lb=lb, ub=ub,
            minimize_flags=minimize_flags,
            lp_solver=lp_solver,
        )

    def _solve_lp(
        self, f: np.ndarray, minimize: bool = True,
        lp_solver: Optional[str] = None,
    ) -> Optional[float]:
        """
        Solve LP: min/max f^T * alpha subject to C * alpha <= d and bounds.

        Args:
            f: Objective coefficient vector
            minimize: If True, minimize; else maximize
            lp_solver: Solver to use

        Returns:
            Optimal objective value, or None if infeasible
        """
        if self.nVar == 0:
            return None if self._is_cut_off_point() else 0.0

        # Prepare constraints for solve_lp
        A = self.C if self.C.size > 0 else None
        b = self.d if self.C.size > 0 else None
        lb = self.predicate_lb if self.predicate_lb is not None else None
        ub = self.predicate_ub if self.predicate_ub is not None else None

        # Call centralized LP solver
        x_opt, fval, status, info = solve_lp(
            f=f,
            A=A,
            b=b,
            lb=lb,
            ub=ub,
            lp_solver=lp_solver,
            minimize=minimize
        )

        # Return objective value or None if infeasible
        if status in ['optimal', 'optimal_inaccurate']:
            return fval
        else:
            return None

    def is_empty(self, *, lp_solver: Optional[str] = None) -> bool:
        """Whether the star is shown to have no point.

        True is a proven answer. False means that emptiness is not shown: a
        star that is empty by less than the proof can resolve answers False.
        That is the safe side wherever an empty set is discarded.

        The proof needs a finite predicate box, which
        `with_finite_predicate_box` computes where the star has none and a
        solver calls it infeasible. Where no proof is found, the answer is
        False.

        Args:
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver).

        Raises:
            LPFailure: no solve decided the question.
        """
        if self.nVar == 0:
            return self._is_cut_off_point()
        solver = resolve_lp_solver(lp_solver)
        A = self.C if self.C.size > 0 else None
        b = self.d if self.C.size > 0 else None
        star = self
        if not self._has_finite_predicate_box():
            # Without a finite box "infeasible" is the solver's word. Where it
            # is not even that, there is nothing to prove.
            if check_feasibility(A=A, b=b, lb=self.predicate_lb, ub=self.predicate_ub,
                                 lp_solver=solver):
                return False
            try:
                star, empty = self.with_finite_predicate_box(lp_solver=solver)
            except NoFiniteBox:
                return False
            if empty:
                return True
        return not check_feasibility(A=A, b=b, lb=star.predicate_lb, ub=star.predicate_ub,
                                     lp_solver=solver)

    def _is_cut_off_point(self) -> bool:
        """Whether a star with no predicate variable is empty.

        Such a star is the one point V[:, 0], and each of its rows reads
        0 <= d_i. A row that fails by less than 1e-9 is not read as a proof.
        """
        return bool(np.any(self.d < -1e-9))

    def _has_finite_predicate_box(self) -> bool:
        """Whether every predicate variable has a finite lower and upper bound."""
        return (self.predicate_lb is not None and self.predicate_ub is not None
                and bool(np.all(np.isfinite(self.predicate_lb)))
                and bool(np.all(np.isfinite(self.predicate_ub))))

    def with_finite_predicate_box(self, *, lp_solver: Optional[str] = None) -> Tuple['Star', bool]:
        """This set over a finite predicate box, or the proof that it is empty.

        Interval bounds are undefined where a predicate variable has an
        infinite bound, so reach and the verifiers call this first. A star
        whose predicate box is finite is returned as it is, with no LP.
        Otherwise each infinite side is computed by LP over the rows and the
        box, and the new box is proven to hold every predicate point before
        it is returned (`n2v.sets._predicate_box`). The new star is the same
        set: it shares the arrays of this one and keeps all its attributes.

        Args:
            lp_solver: The solver of the second solve of each side (None is
                the one set with n2v.set_lp_solver). The first solve and the
                proof run on HiGHS.

        Returns:
            `(star, empty)`. `empty` is True only with a proof that the set
            has no point, and the star is then this one.

        Raises:
            ValueError: no proven finite box exists (a predicate variable is
                unbounded, the LPs gave no answer, or they call the set
                infeasible and emptiness is not proven), or the box or the
                rows hold NaN.
        """
        n = self.nVar
        lb = np.full(n, -np.inf) if self.predicate_lb is None else self.predicate_lb.reshape(-1)
        ub = np.full(n, np.inf) if self.predicate_ub is None else self.predicate_ub.reshape(-1)
        new_lb, new_ub, empty = finite_predicate_box(self.C, self.d.reshape(-1), lb, ub,
                                                     lp_solver=lp_solver)
        if empty or (new_lb is lb and new_ub is ub):
            return self, empty
        star = copy.copy(self)
        star.predicate_lb = new_lb.reshape(-1, 1)
        star.predicate_ub = new_ub.reshape(-1, 1)
        return star, False

    def contains(self, points: np.ndarray, *, tol: float = 0.0,
                 lp_solver: Optional[str] = None) -> Union[bool, np.ndarray]:
        """
        Whether points lie in the star.

        A point of the star is never rejected: False is answered only with a
        proof that the point is outside. A point outside is accepted when it
        is too close to the star for a proof: within rounding for a star
        with independent generators, within the accuracy of the LP solver
        for any other star. A point with a NaN or an infinite entry is not a
        member.

        With `tol` above zero the question is whether some point of the star
        is within `tol` of the point in every entry. A star with a rounding
        radius also accepts a point within that radius: such a point can
        belong to the exact set that the star was computed for.

        Args:
            points: One point (dim entries, as a vector or a column), or
                several points as rows, (N, dim)
            tol: How far outside a point may lie and still be accepted;
                0 by default
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver)

        Returns:
            A bool for one point; an array of N bools for N rows.

        Raises:
            ValueError: the points do not have dim entries each, or tol is
                negative, infinite or NaN.
            LPFailure: no solve decided a point.
        """
        if not 0 <= tol < np.inf:
            raise ValueError(f"tol must be a finite number that is not negative, got {tol!r}")
        rows, one_point = points_as_rows(points, self.dim, "star")
        inside = np.zeros(rows.shape[0], dtype=bool)
        finite = np.flatnonzero(np.all(np.isfinite(rows), axis=1))
        if finite.size:
            # What a point may be away from the stored set, per entry.
            slack = _add_dir(self.rounding_radius, float(tol), 1.0)
            inside[finite] = self._members(rows[finite], slack, resolve_lp_solver(lp_solver))
        return bool(inside[0]) if one_point else inside

    def _members(self, rows: np.ndarray, slack: np.ndarray, lp_solver: str) -> np.ndarray:
        """`contains` for finite points given as rows; `slack` is how far a
        point may be from the star in each entry."""
        if self.nVar == 0:
            if self._is_cut_off_point():
                return np.zeros(rows.shape[0], dtype=bool)
            center = self.V[:, 0]
            # Rounded toward the center, so nothing farther out than the slack is accepted.
            return np.all((rows >= _add_dir(center, -slack, 1.0))
                          & (rows <= _add_dir(center, slack, -1.0)), axis=1)
        star = self
        undecided = np.ones(rows.shape[0], dtype=bool)
        if not self._has_finite_predicate_box():
            try:
                star, empty = self.with_finite_predicate_box(lp_solver=lp_solver)
            except NoFiniteBox:
                star = None
            else:
                if empty:
                    return np.zeros(rows.shape[0], dtype=bool)
        if star is None:
            star = self
        else:
            outside = proven_outside(star.V, star.C, star.d.reshape(-1),
                                     star.predicate_lb.reshape(-1), star.predicate_ub.reshape(-1),
                                     rows, slack)
            if outside is not None:
                undecided = ~outside
                if not np.any(slack) and independent_generators(star.V[:, 1:]):
                    return undecided
        members = np.zeros(rows.shape[0], dtype=bool)
        for i in np.flatnonzero(undecided):
            members[i] = star._has_point_within(rows[i], slack, lp_solver)
        return members

    def _has_point_within(self, point: np.ndarray, slack: np.ndarray, lp_solver: str) -> bool:
        """Whether the star may hold a point within the slack of `point` in
        every entry. False is a proof that it holds none.

        The question is the emptiness of this star cut by the rows
        point - slack <= c + G a <= point + slack. Their right-hand sides
        are rounded outward, so the cut loses no predicate point. An entry
        with an infinite slack asks nothing and has no row.
        """
        asked = np.isfinite(slack)
        center, G = self.V[asked, 0], self.V[asked, 1:]
        upper = _add_dir(_add_dir(point[asked], slack[asked], 1.0), -center, 1.0)
        lower = _add_dir(_add_dir(-point[asked], slack[asked], 1.0), center, 1.0)
        cut = Star._trusted(
            self.V, np.vstack([self.C, G, -G]),
            np.concatenate([self.d.reshape(-1), upper, lower]).reshape(-1, 1),
            self.predicate_lb, self.predicate_ub,
            rounding_radius=self.rounding_radius, token=next_token())
        return not cut.is_empty(lp_solver=lp_solver)

    # ======================== Conversion Methods ========================

    def to_star(self) -> 'Star':
        """The star itself: every sound set type converts to a star."""
        return self

    def to_image_star(self, height: int, width: int, num_channels: int) -> 'ImageStar':
        """
        The same set as an image star: the entries are read in the order
        (height, width, channel). The arrays are shared, and the rounding
        radius and the provenance token are kept.

        Args:
            height: Image height
            width: Image width
            num_channels: Number of channels

        Returns:
            ImageStar object
        """
        # Inside the method: n2v.sets.image_star imports this module.
        from n2v.sets.image_star import ImageStar
        if height * width * num_channels != self.dim:
            raise ValueError(
                f"Image dimensions {height}x{width}x{num_channels} = "
                f"{height * width * num_channels} don't match Star dim {self.dim}"
            )

        shape = (height, width, num_channels)
        return ImageStar._trusted(
            self.V.reshape(shape + (self.nVar + 1,)), self.C, self.d,
            self.predicate_lb, self.predicate_ub,
            rounding_radius=self.rounding_radius.reshape(shape), token=self.token)

    # ======================== Utility Methods ========================

    def volume(self, *, method: Optional[str] = None, n_samples: int = 100_000, seed: int = 0,
               confidence: float = 0.99, lp_solver: Optional[str] = None) -> VolumeEstimate:
        """The volume of the star in its own space.

        The options and the result are those of every set type
        (ReachableSet.volume); the algorithm is
        n2v.sets.volume.star_volume.
        """
        return star_volume(self, method, n_samples, seed, confidence, lp_solver=lp_solver)

    def sample(self, n: int, *, seed: Optional[int] = None) -> np.ndarray:
        """
        Draw up to n points of the star.

        Predicate points are drawn uniformly from a box and kept where they
        satisfy every row of C a <= d, until n are kept or 100 n are drawn.
        The box is the predicate box. When the first 2 n draws keep fewer
        than n points, the rows leave little of that box, and the drawing
        goes on in the bounding box of the predicate system, which costs two
        LPs per predicate variable. A star whose predicate system is thin in
        its own bounding box returns fewer than n points, or none (logged as
        a warning).

        The points are not uniform over the star. A kept predicate point
        lies in the predicate box and satisfies the rows in exact
        arithmetic; its point c + V a is computed in float64, so it can miss
        the star by the rounding of that sum.

        Args:
            n: Number of points at most
            seed: Seed of the draw; the same seed gives the same points

        Returns:
            The points as rows, (k, dim) with k <= n.

        Raises:
            ValueError: n is negative, or the star has no finite predicate
                box and none can be proven (with_finite_predicate_box).
        """
        if n < 0:
            raise ValueError(f"The number of points must not be negative, got {n}")
        center, G = self.V[:, 0], self.V[:, 1:]
        if self.nVar == 0:
            return np.tile(center, (0 if self._is_cut_off_point() else n, 1))
        if n == 0:
            return np.zeros((0, self.dim))
        star, empty = self.with_finite_predicate_box()
        lb, ub = star.predicate_lb.reshape(-1), star.predicate_ub.reshape(-1)
        if empty or np.any(lb > ub):
            return np.zeros((0, self.dim))
        rng = np.random.default_rng(seed)
        kept = [self._drawn_predicate_points(lb, ub, 2 * n, rng)]
        found = kept[0].shape[0]
        if found < n:
            lb, ub = self._predicate_bounding_box(lb, ub)
        for _ in range(_SAMPLE_ROUNDS - 1):
            if found >= n:
                break
            kept.append(self._drawn_predicate_points(lb, ub, 2 * n, rng))
            found += kept[-1].shape[0]
        if found == 0:
            logger.warning("Star.sample: none of %d predicate points drawn satisfies the rows; "
                           "no point is returned, and the star can still have points",
                           2 * n * _SAMPLE_ROUNDS)
        return center + np.vstack(kept)[:n] @ G.T

    def _drawn_predicate_points(self, lb: np.ndarray, ub: np.ndarray, count: int,
                                rng: np.random.Generator) -> np.ndarray:
        """Those of `count` uniform draws from the box [lb, ub] that satisfy
        every row of C a <= d, as rows."""
        r = rng.random((count, self.nVar))
        # A weighted mean of the two ends does not overflow where ub - lb
        # would; the clip takes back the last rounding.
        a = np.clip(lb * (1.0 - r) + ub * r, lb, ub)
        if self.C.shape[0] == 0:
            return a
        # A row holds when its value, moved up by the rounding error of the
        # computed sum, is at most d.
        value = a @ self.C.T
        error = rounded_sum_error(np.abs(a) @ np.abs(self.C).T, self.nVar, self.nVar)
        return a[np.all(_add_dir(value, error, 1.0) <= self.d.reshape(-1), axis=1)]

    def _predicate_bounding_box(self, lb: np.ndarray, ub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The part of the box [lb, ub] that the rows C a <= d leave to each
        variable alone: the bounds of the star whose points are its own
        predicate points."""
        if self.C.shape[0] == 0:
            return lb, ub
        identity = np.hstack([np.zeros((self.nVar, 1)), np.eye(self.nVar)])
        predicate_points = Star._trusted(identity, self.C, self.d, lb.reshape(-1, 1), ub.reshape(-1, 1),
                                         rounding_radius=np.zeros(self.nVar), token=next_token())
        tight_lb, tight_ub = predicate_points.bounds()
        tight_lb, tight_ub = np.maximum(lb, tight_lb), np.minimum(ub, tight_ub)
        if np.any(tight_lb > tight_ub):
            return lb, ub
        return tight_lb, tight_ub

    # ======================== Reachability Analysis ========================
    # Note: Reachability analysis should be performed through NeuralNetwork.reach()
    # instead of calling reach() on set objects directly. This maintains proper
    # separation of concerns where sets represent geometric objects and reachability
    # is a neural network operation.
    #
    # Example usage:
    #     from n2v.nn import NeuralNetwork
    #     from n2v.sets import Star
    #     import torch.nn as nn
    #
    #     model = nn.Sequential(nn.Linear(2, 5), nn.ReLU(), nn.Linear(5, 1))
    #     net = NeuralNetwork(model)
    #     input_star = Star.from_bounds(lb, ub)
    #     output_stars = net.reach(input_star, method='exact')

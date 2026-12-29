"""
Falsification: a search for a counterexample of a property on an input box.

`falsify` searches the box `[lb, ub]` for an input whose output lies in the
unsafe set of the property. A method names one attack or a cascade:

- random: uniform samples of the box, screened in batched forwards
- pgd: projected gradient descent on the margin of the unsafe set
- apgd: the same descent with a step that halves on a plateau
  (Croce and Hein 2020)
- square: a gradient-free random search over blocks of coordinates
  (Andriushchenko et al. 2020), for models whose gradient vanishes
- strong: random, then apgd, then square
- attacks joined by `+`, such as random+pgd: those attacks in that order

Every attack runs the model in the model's own number type, and a
counterexample is returned only after `check_witness` accepted it.

The input set is a box. For an input set with further linear constraints
the search can return a point of the box that lies outside the set.

Usage:
    from n2v.utils import falsify

    result, cex = falsify(model, lb, ub, property)
    result, cex = falsify(model, lb, ub, property, method='pgd')
    result, cex = falsify(model, lb, ub, property, method='random+pgd')
"""

import dataclasses
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from n2v._budget import check_time
from n2v.errors import UnsupportedError
from n2v.sets.halfspace import HalfSpace
from n2v.specs.types import in_unsafe_region, unsafe_groups
from n2v.utils.model_preprocessing import model_number_type
from n2v.utils.onnx_validate import check_witness

# Type alias for falsification results
FalsifyResult = Tuple[int, Optional[Tuple[np.ndarray, np.ndarray]]]

# The forms of a property that `unsafe_groups` reads.
Property = Union[dict, List[dict], HalfSpace, List[HalfSpace]]

# The numpy type of each torch type a model can run in.
_NUMPY_TYPES = {torch.float64: np.float64, torch.float32: np.float32,
                torch.float16: np.float16}

# The rows of one batched forward of the random attack.
_CHUNK = 2048


def _detect_model_device(model) -> torch.device:
    """Return the device the model's parameters/buffers live on.

    Falls back to CPU when the model has neither parameters nor
    buffers (e.g. some ONNX-converted graphs hold their constants as
    Python attributes rather than as registered buffers).
    """
    try:
        return next(model.parameters()).device
    except StopIteration:
        try:
            return next(model.buffers()).device
        except StopIteration:
            return torch.device('cpu')


def model_types(model) -> Tuple[torch.dtype, type]:
    """The model's number type as a torch type and as a numpy type. The
    attacks draw their points and build their tensors in it."""
    dtype = model_number_type(model)
    if dtype not in _NUMPY_TYPES:
        raise UnsupportedError(
            f"falsify runs models of the types float64, float32 and float16, got {dtype}")
    return dtype, _NUMPY_TYPES[dtype]


def _checked_box(lb, ub) -> Tuple[np.ndarray, np.ndarray]:
    """The box as float64 arrays. Refused unless the two bounds have one
    shape, every bound is finite and `lb <= ub` holds."""
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    if lb.shape != ub.shape:
        raise ValueError(f"lb and ub must have same shape, got {lb.shape} and {ub.shape}")
    for name, bound in (("lb", lb), ("ub", ub)):
        if not np.all(np.isfinite(bound)):
            at = int(np.flatnonzero(~np.isfinite(bound))[0])
            raise ValueError(f"falsify needs finite bounds, got {name}[{at}] = {bound.flat[at]}")
    if np.any(lb > ub):
        at = int(np.flatnonzero(lb > ub)[0])
        raise ValueError(f"falsify needs lb <= ub, got lb[{at}] = {lb.flat[at]} "
                         f"and ub[{at}] = {ub.flat[at]}")
    return lb, ub


@dataclasses.dataclass
class _Search:
    """What every attack works on: the model with its number type and its
    device, the flat bounds the attack draws from, and the unsafe set."""

    model: torch.nn.Module
    dtype: torch.dtype
    np_type: type
    device: torch.device
    shape: tuple                      # of one input, without the batch axis
    lb: np.ndarray                    # flat, in the model's type
    ub: np.ndarray
    groups: List[List[HalfSpace]]
    alone: bool = False               # the network has refused a batch of several inputs

    def tensor(self, rows) -> torch.Tensor:
        """Flat rows as a batch of inputs in the model's type, on its device."""
        return torch.as_tensor(rows, dtype=self.dtype, device=self.device).reshape(-1, *self.shape)

    def output(self, batch: torch.Tensor) -> torch.Tensor:
        """The model's output for a batch, one flat row per input."""
        check_time()
        # Keep candidate rows intact even for an in-place first layer.
        # clone also preserves the gradient back to the search point.
        out = self.model(batch.clone())
        if not isinstance(out, torch.Tensor):
            raise UnsupportedError(
                f"falsify needs a model that returns one tensor, got a {type(out).__name__}")
        return out.reshape(batch.shape[0], -1)

    def rows(self, X: np.ndarray) -> np.ndarray:
        """The outputs of the flat rows `X`, without a gradient. A converted graph may refuse a batch of several
        inputs, and then they go in one by one."""
        with torch.no_grad():
            if not self.alone:
                try:
                    return self.output(self.tensor(X)).cpu().numpy()
                except UnsupportedError:
                    raise
                except Exception:  # noqa: BLE001 - whatever a graph raises for a shape it does not know
                    if len(X) == 1:
                        raise
            rows = np.concatenate([self.output(self.tensor(row[None])).cpu().numpy() for row in X])
            self.alone = True
            return rows


def _ends(lb: np.ndarray, ub: np.ndarray, np_type: type, box: str) -> Tuple[np.ndarray, np.ndarray]:
    """The least and the greatest input in the type `np_type` that the box rule `box` allows, entry by entry. With
    'as_written' the least can be above the greatest: then no value of the type lies in between."""
    with np.errstate(over='ignore'):
        lo, hi = lb.astype(np_type), ub.astype(np_type)
    if box == 'as_written':
        # The outermost values of the model's type inside [lb, ub].
        lo = np.where(lo < lb, np.nextafter(lo, np_type(np.inf)), lo)
        hi = np.where(hi > ub, np.nextafter(hi, np_type(-np.inf)), hi)
    return lo, hi


def entry_without_a_value(model: torch.nn.Module, lb: np.ndarray, ub: np.ndarray, box: str) -> Optional[int]:
    """The first input entry for which the type of the network has no value that the box rule `box` allows, or None.
    No counterexample exists in such a box, whatever the network computes."""
    lo, hi = _ends(np.ravel(lb), np.ravel(ub), model_types(model)[1], box)
    empty = np.flatnonzero(lo > hi)
    return int(empty[0]) if empty.size else None


def _search(model, lb, ub, property: Property, box: str) -> Optional[_Search]:
    """The setup every attack shares. None when no value of the model's type
    lies in the box, which only the box rule 'as_written' can leave empty."""
    groups = unsafe_groups(property)
    dtype, np_type = model_types(model)
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    if lb.shape != ub.shape:
        raise ValueError(f"lb and ub must have same shape, got {lb.shape} and {ub.shape}")
    lo, hi = _ends(lb.reshape(-1), ub.reshape(-1), np_type, box)
    if np.any(lo > hi):
        return None
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError(
            f"falsify needs bounds that are finite in the model's type {np_type.__name__}")
    model.eval()
    return _Search(model, dtype, np_type, _detect_model_device(model), lb.shape, lo, hi, groups)


def _falsify_random(
    model: torch.nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    property: Property,
    n_samples: int = 500,
    seed: Optional[int] = None,
    box: str = 'as_written',
    **kwargs  # the options of the other attacks of a cascade
) -> FalsifyResult:
    """Search by uniform samples of the box.

    The samples run through the model in batched forwards. A row of a
    batched forward can differ from the batch-1 forward of the same point in
    the last bits, and a converted graph can mishandle a batch, so a row in
    the unsafe set is run again alone and only that output decides.

    Args:
        model: PyTorch neural network model
        lb: Lower bounds of the box (any shape matching the model's input)
        ub: Upper bounds of the box (same shape as lb)
        property: Property specification (unsafe region)
        n_samples: Number of samples (default: 500)
        seed: Seed of the samples. They depend on it alone, not on numpy's
            global state.
        box: The box rule, see `falsify`

    Returns:
        Tuple of (result, counterexample)
    """
    search = _search(model, lb, ub, property, box)
    if search is None:
        return 2, None
    rng = np.random.default_rng(seed)
    samples = rng.uniform(search.lb, search.ub,
                          size=(n_samples, search.lb.size)).astype(search.np_type)
    for start in range(0, n_samples, _CHUNK):
        chunk = samples[start:start + _CHUNK]
        for row, out in zip(chunk, search.rows(chunk)):
            if in_unsafe_region(out, search.groups):
                alone = search.rows(row[None])[0]
                if in_unsafe_region(alone, search.groups):
                    return 0, (row, alone)
    return 2, None


def _descent(search: _Search, step_size: Optional[float], fraction: float):
    """The tensors of a gradient attack: the two bounds, the step of each
    coordinate (`fraction` of that side of the box, or `step_size` for every
    coordinate when it is given) and the rows of the unsafe set."""
    def tensor(array):
        return torch.tensor(array, dtype=search.dtype, device=search.device)

    lo, hi = tensor(search.lb), tensor(search.ub)
    step = fraction * (hi - lo) if step_size is None else torch.full_like(lo, float(step_size))
    rows = [[(tensor(hs.G), tensor(hs.g).flatten()) for hs in group] for group in search.groups]
    return lo, hi, step, rows


def _start(search: _Search, rng) -> torch.Tensor:
    """A uniform point of the box as a flat tensor that takes a gradient."""
    point = rng.uniform(search.lb, search.ub).astype(search.np_type)
    return torch.as_tensor(point, dtype=search.dtype, device=search.device).requires_grad_(True)


def _margin(output: torch.Tensor, rows) -> torch.Tensor:
    """The margin of the unsafe set at one flat output, at most 0 inside it.

    A half-space holds when every row does (the maximum over its rows), a
    group when one of its half-spaces does (the minimum), and the unsafe set
    when every group does (the maximum)."""
    return torch.stack([torch.stack([(G @ output - g).max() for G, g in group]).min()
                        for group in rows]).max()


def _evaluate(search: _Search, x: torch.Tensor, rows):
    """The margin at the flat point `x`, and `(x, y)` when the model's
    output `y` at `x` lies in the unsafe set (None otherwise). The margin is
    computed in the model's type and only steers the descent."""
    output = search.output(x.reshape(1, *search.shape))[0]
    y = output.detach().cpu().numpy()
    hit = (x.detach().cpu().numpy(), y) if in_unsafe_region(y, search.groups) else None
    return _margin(output.to(search.dtype), rows), hit      # an output can be of an integer type


def _step(x: torch.Tensor, margin: torch.Tensor, step, lo, hi) -> torch.Tensor:
    """One signed gradient step down the margin, projected onto the box. The
    gradient is taken with respect to `x` alone, so no parameter of the
    model receives one. Without a gradient the point stays."""
    if not margin.requires_grad:
        return x
    grad, = torch.autograd.grad(margin, x, allow_unused=True)
    if grad is None:
        return x
    return torch.clamp(x.detach() - step * grad.sign(), lo, hi).requires_grad_(True)


def _falsify_pgd(
    model: torch.nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    property: Property,
    n_restarts: int = 10,
    n_steps: int = 50,
    step_size: Optional[float] = None,
    seed: Optional[int] = None,
    box: str = 'as_written',
    **kwargs  # the options of the other attacks of a cascade
) -> FalsifyResult:
    """Search by Projected Gradient Descent (PGD) on the margin of the unsafe set.

    Each restart starts at a uniform point of the box, takes `n_steps`
    signed gradient steps, each projected onto the box, and evaluates every
    point it reaches, the last one included.

    Args:
        model: PyTorch neural network model
        lb: Lower bounds of the box (any shape matching the model's input)
        ub: Upper bounds of the box (same shape as lb)
        property: Property specification (unsafe region)
        n_restarts: Number of start points (default: 10)
        n_steps: Number of steps per restart (default: 50)
        step_size: One step for every coordinate. By default the step of a
            coordinate is 1 % of that side of the box.
        seed: Seed of the start points
        box: The box rule, see `falsify`

    Returns:
        Tuple of (result, counterexample)
    """
    search = _search(model, lb, ub, property, box)
    if search is None:
        return 2, None
    rng = np.random.default_rng(seed)
    lo, hi, step, rows = _descent(search, step_size, 0.01)
    for _ in range(n_restarts):
        x = _start(search, rng)
        for _ in range(n_steps):
            margin, hit = _evaluate(search, x, rows)
            if hit is not None:
                return 0, hit
            x = _step(x, margin, step, lo, hi)
        with torch.no_grad():
            _, hit = _evaluate(search, x, rows)
        if hit is not None:
            return 0, hit
    return 2, None


def _falsify_apgd(
    model: torch.nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    property: Property,
    n_restarts: int = 10,
    n_steps: int = 50,
    step_size: Optional[float] = None,
    seed: Optional[int] = None,
    box: str = 'as_written',
    **kwargs,  # the options of the other attacks of a cascade
) -> FalsifyResult:
    """Auto-PGD (Croce & Hein 2020). PGD with a step that halves when the
    margin has not improved over a window of steps, and that then goes on
    from the best point so far. Every point it reaches is evaluated, the
    last one included.

    Args:
        model: PyTorch neural network model
        lb: Lower bounds of the box (any shape matching the model's input)
        ub: Upper bounds of the box (same shape as lb)
        property: Property specification (unsafe region)
        n_restarts: Number of start points (default: 10)
        n_steps: Number of steps per restart (default: 50)
        step_size: The first step, one for every coordinate. By default the
            first step of a coordinate is 5 % of that side of the box.
        seed: Seed of the start points
        box: The box rule, see `falsify`

    Returns:
        (result, counterexample) where result=0 means SAT found,
        result=2 means unknown, and counterexample is (x, y) or None.
    """
    search = _search(model, lb, ub, property, box)
    if search is None:
        return 2, None
    rng = np.random.default_rng(seed)
    lo, hi, first_step, rows = _descent(search, step_size, 0.05)
    window = max(5, n_steps // 5)
    for _ in range(n_restarts):
        x = _start(search, rng)
        best, best_x, step, stale = float('inf'), x.detach(), first_step, 0
        for _ in range(n_steps):
            margin, hit = _evaluate(search, x, rows)
            if hit is not None:
                return 0, hit
            if margin.item() < best - 1e-9:
                best, best_x, stale = margin.item(), x.detach(), 0
            else:
                stale += 1
                if stale >= window:
                    step, stale = step * 0.5, 0
                    x = best_x.clone().requires_grad_(True)
                    continue
            x = _step(x, margin, step, lo, hi)
        with torch.no_grad():
            _, hit = _evaluate(search, x, rows)
        if hit is not None:
            return 0, hit
    return 2, None


def _build_group_arrays(groups: List[List[HalfSpace]]):
    """Precompute (G, g) numpy arrays per halfspace for batched margin evaluation."""
    return [[(np.asarray(hs.G, dtype=np.float32),
              np.asarray(hs.g, dtype=np.float32).flatten()) for hs in group]
            for group in groups]


def _batch_total_margin(outs: np.ndarray, group_arrays) -> np.ndarray:
    """Vectorized AND-of-OR unsafe-region margin for a batch of outputs.

    ``outs``: (N, out_dim). Returns (N,) where a value <= 0 means the point lies in
    the unsafe region (a counterexample). Mirrors ``in_unsafe_region``:
    AND across groups (max), OR within a group (min over halfspaces), all rows of a
    halfspace must hold (max over rows of ``G @ y - g``), with no tolerance. The
    margins are computed in float32, so the ``<= 0`` test only screens candidates;
    a hit is confirmed with ``in_unsafe_region``.
    """
    group_margins = []
    for group in group_arrays:
        hs_margins = [(outs @ G.T - g).max(axis=1) for G, g in group]  # each (N,)
        group_margins.append(np.min(np.stack(hs_margins, axis=1), axis=1))  # OR -> min
    # Zero tolerance: a SAT claim requires the exact output inside the CLOSED
    # unsafe region, matching every other SAT exit and the zero-tolerance
    # competition replay (a +1e-8 slack accepted non-replaying witnesses).
    return np.max(np.stack(group_margins, axis=1), axis=1)  # AND -> max


def _falsify_square(
    model: torch.nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    property: Property,
    n_iters: int = 8000,
    batch: int = 256,
    p_init: float = 0.3,
    seed: Optional[int] = None,
    box: str = 'as_written',
    **kwargs,  # the options of the other attacks of a cascade
) -> FalsifyResult:
    """Gradient-free Square-style attack (Andriushchenko et al. 2020, adapted to
    VNN-LIB AND-of-OR losses). Self-contained — NO external deps.

    Random search that perturbs random coordinate blocks to the input-box extremes
    (where L-inf adversarial points concentrate) and greedily keeps improvements,
    evaluated in batches. Uses NO gradients, so it attacks models where PGD/APGD
    fail because gradients vanish (e.g. Sign/binarized activations like
    traffic_signs). Every returned counterexample is re-run at batch size 1 and
    verified against the canonical ``in_unsafe_region`` check on that
    output, so a SAT result is always sound.

    Args:
        n_iters: max model evaluations (across the batched search).
        batch: candidates evaluated per iteration (one batched forward).
        p_init: initial fraction of coordinates perturbed per candidate (decays).
        seed: RNG seed (order-independent via a dedicated Generator).
        box: The box rule, see `falsify`
    """
    search = _search(model, lb, ub, property, box)
    if search is None:
        return 2, None
    rng = np.random.default_rng(seed)
    lbf, ubf, groups = search.lb, search.ub, search.groups
    d = lbf.shape[0]
    garr = _build_group_arrays(groups)
    forward = search.rows

    # Initialize at a random point; track the best (lowest) margin so far.
    best = rng.uniform(lbf, ubf).astype(search.np_type)
    by = forward(best[None])
    bm = float(_batch_total_margin(by, garr)[0])
    if bm <= 0 and in_unsafe_region(by[0], groups):
        return 0, (best, by[0])

    evals = 1  # the initial forward(best[None]) above counts against the budget
    while evals < n_iters:
        # Clamp the final batch so total model evaluations never exceed n_iters
        # (keeps the budget exact and comparable across `batch` sizes).
        cur_batch = min(batch, n_iters - evals)
        frac = max(p_init * (1.0 - evals / max(n_iters, 1)), 0.02)
        blk = max(1, int(frac * d))
        cand = np.tile(best, (cur_batch, 1))
        for i in range(cur_batch):
            idx = rng.choice(d, size=blk, replace=False)
            if rng.random() < 0.5:
                # box extremes (optimal for L-inf perturbation-ball CEs)
                cand[i, idx] = np.where(rng.random(blk) < 0.5, ubf[idx], lbf[idx])
            else:
                # interior values (VNN-LIB CEs are not always at a box corner)
                cand[i, idx] = rng.uniform(lbf[idx], ubf[idx]).astype(search.np_type)
        outs = forward(cand)
        evals += cur_batch
        m = _batch_total_margin(outs, garr)
        j = int(np.argmin(m))
        if m[j] < bm:
            bm = float(m[j])
            best = cand[j].copy()
            # Verify against the canonical check before claiming SAT (soundness).
            if bm <= 0 and in_unsafe_region(outs[j], groups):
                # Row j of the batched forward can differ from the batch-1
                # forward of the same point in the last bits (float
                # reordering), and batch 1 is how the witness is replayed.
                # Re-run the point alone; if it misses, keep searching from
                # its batch-1 margin.
                y1 = forward(best[None])
                evals += 1
                if in_unsafe_region(y1[0], groups):
                    return 0, (best, y1[0])
                bm = float(_batch_total_margin(y1, garr)[0])

    return 2, None


_ATTACKS = {'random': _falsify_random, 'pgd': _falsify_pgd,
            'apgd': _falsify_apgd, 'square': _falsify_square}

# Available falsification methods: one attack, 'strong' (random, then apgd,
# then square), or attacks joined by '+', which run in that order.
METHODS = ['random', 'pgd', 'apgd', 'square', 'strong',
           'random+pgd', 'random+pgd+apgd', 'random+square', 'random+apgd']


@dataclasses.dataclass(frozen=True)
class FalsifyConfig:
    """The options of a counterexample search.

    Attributes:
        method: One of `METHODS`: an attack ('random', 'pgd', 'apgd',
            'square'), 'strong', or attacks joined by '+', which run in
            that order.
        n_samples: The draws of 'random'. With 0 the attack draws nothing,
            which leaves a cascade to its other attacks.
        n_restarts: The starting points of 'pgd' and of 'apgd'.
        n_steps: The steps from each starting point.
        step_size: The step of 'pgd' and the first step of 'apgd', one
            number for every coordinate. None is 1 percent ('pgd') or 5
            percent ('apgd') of each side of the box.
        n_iters: The most model evaluations of 'square'.
        batch: The candidates of one forward of 'square'.
        p_init: The share of the coordinates that a candidate of 'square'
            changes at first, in (0, 1].

    Raises:
        ValueError: An unknown method, a count that is no integer or is
            negative, a `batch` below 1, a step that is not positive, or a
            share outside (0, 1].
    """
    method: str = 'random+apgd'
    n_samples: int = 500
    n_restarts: int = 10
    n_steps: int = 50
    step_size: Optional[float] = None
    n_iters: int = 8000
    batch: int = 256
    p_init: float = 0.3

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown method {self.method!r}. Available: {METHODS}")
        for name, least in (('n_samples', 0), ('n_restarts', 0), ('n_steps', 0), ('n_iters', 0),
                            ('batch', 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < least:
                raise ValueError(f"{name} must be an integer of at least {least}, got {value!r}")
        if self.step_size is not None and not (np.isfinite(self.step_size) and self.step_size > 0):
            raise ValueError(f"step_size must be a positive number or None, got {self.step_size!r}")
        if not 0 < self.p_init <= 1:
            raise ValueError(f"p_init must lie in (0, 1], got {self.p_init!r}")

    def options(self) -> dict:
        """The options of the attacks as the keywords of `falsify`."""
        options = dataclasses.asdict(self)
        del options['method']
        return options


_OPTION_NAMES = tuple(f.name for f in dataclasses.fields(FalsifyConfig) if f.name != 'method')


def _falsify_impl(
    model: torch.nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    property: Property,
    method: str = 'random',
    seed: Optional[int] = None,
    **kwargs
) -> FalsifyResult:
    """Run the attacks that `method` names, in order, up to the first
    counterexample. Every attack is seeded with `seed` and reads its own
    options out of `kwargs`."""
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Available: {METHODS}")
    names = ('random', 'apgd', 'square') if method == 'strong' else method.split('+')
    for name in names:
        result, cex = _ATTACKS[name](model, lb, ub, property, seed=seed, **kwargs)
        if result == 0:
            return result, cex
    return 2, None


def replayed(model: torch.nn.Module, x, lb: np.ndarray, ub: np.ndarray, property: Optional[Property], *,
             box: str = 'as_written', assertions: Optional[dict] = None
             ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The candidate `x` as a counterexample `(x, y)`, both flat, when
    `check_witness` accepts it on the model run alone, at batch size 1 and in
    the model's own number type. None otherwise. `lb`, `ub`, `property`,
    `box` and `assertions` are those of `falsify`. `property` is None for one
    that its assertions alone state.

    A candidate can come from a proof, and the box of a proof reaches a
    little over the box of the inputs. It is moved to the nearest input that
    `box` allows.

    Raises:
        UnsupportedError: A model of another type than float64, float32 and
            float16.
    """
    dtype, np_type = model_types(model)
    device = _detect_model_device(model)
    model.eval()
    lo, hi = _ends(np.ravel(lb), np.ravel(ub), np_type, box)
    if np.any(lo > hi):
        return None
    x = np.clip(np.ravel(x), lo, hi)

    def forward(fed):
        with torch.no_grad():
            out = model(torch.as_tensor(fed, dtype=dtype, device=device).reshape(1, *lb.shape))
        return out.detach().cpu().numpy()

    return check_witness(forward, x, lb, ub, None if property is None else unsafe_groups(property),
                         assertions=assertions, input_type=np_type, box=box)


def falsify(
    model: torch.nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    property: Property,
    method: str = 'random',
    seed: Optional[int] = None,
    *,
    box: str = 'as_written',
    assertions: Optional[dict] = None,
    **kwargs
) -> FalsifyResult:
    """
    Attempt to find a counterexample of the property on the box `[lb, ub]`.

    The bounds have the shape of one input of the model, without the batch
    axis: `(n,)` for a fully connected model, `(C, H, W)` for a convolution.
    The attacks draw their points in the flat box and reshape them for the
    model, which they run in the model's own number type.

    A counterexample `(x, y)` is returned only after `check_witness` accepted
    it: `y` is the model's output at batch size 1, in the model's own number
    type, in the unsafe set at tolerance 0. Under the box rule 'as_written'
    `x` is the point that was fed, inside the box as written. Under
    'input_type' `x` is a float64 point of the box whose rounding to the
    model's type was fed. A batched forward can differ from the batch-1
    forward of the same point in the last bits, and batch 1 is how an
    external checker replays a witness.

    Args:
        model: PyTorch neural network model
        lb: Lower bounds of the box
        ub: Upper bounds of the box, same shape as lb
        property: Property specification (unsafe region), can be:
                  - dict with 'Hg' field containing HalfSpace(s)
                  - list of dicts with 'Hg' field
                  - HalfSpace object
                  - list of HalfSpace objects
        method: One of `METHODS`: an attack ('random', the default, 'pgd',
            'apgd', 'square'), 'strong', or attacks joined by '+'
        seed: Random seed for reproducibility (default: None)
        assertions: The reader's result with its `assertions`, where the
            rows of the property can accept a point that the text rejects.
            A counterexample must satisfy them too (`check_witness`).
        box: The box rule of `check_witness`. 'as_written' (default): the
            point that is fed to the model lies in `[lb, ub]`, and the
            attacks search the values of the model's type inside the box.
            'input_type': the bounds are rounded to the model's number type
            first, which is how the VNN-COMP 2026 checker compares them.
        **kwargs: The options of the attacks. An attack reads its own:

            'random':
                - n_samples (int): Number of samples (default: 500)
            'pgd' and 'apgd':
                - n_restarts (int): Number of start points (default: 10)
                - n_steps (int): Steps per restart (default: 50)
                - step_size (float): One step for every coordinate
                  (default: 1 % of each side of the box for 'pgd', 5 % as
                  the first step for 'apgd')
            'square':
                - n_iters (int): Model evaluations (default: 8000)
                - batch (int): Candidates per forward (default: 256)
                - p_init (float): First fraction of the coordinates that a
                  candidate changes (default: 0.3)

    Returns:
        Tuple of (result, counterexample) where:
        - result: 0 if counterexample found (SAT), 2 if no counterexample (unknown)
        - counterexample: Tuple of (input, output) if found, None otherwise

    Raises:
        TypeError: An option that no attack has.
        ValueError: An unknown method or box rule, an option outside its
            limits (`FalsifyConfig`), bounds of two shapes, a bound that is
            not finite, or a lower bound above its upper bound
        UnsupportedError: A model of another type than float64, float32 and
            float16, or one that returns several tensors

    Example:
        >>> import torch
        >>> from n2v.utils import falsify, load_vnnlib
        >>>
        >>> model = torch.nn.Sequential(torch.nn.Linear(5, 5), torch.nn.ReLU())
        >>> prop = load_vnnlib('property.vnnlib')
        >>>
        >>> # Random sampling
        >>> result, cex = falsify(model, prop['lb'], prop['ub'], prop['prop'])
        >>>
        >>> # PGD
        >>> result, cex = falsify(model, prop['lb'], prop['ub'], prop['prop'],
        ...                       method='pgd', n_restarts=20)
        >>>
        >>> # Combined approach
        >>> result, cex = falsify(model, prop['lb'], prop['ub'], prop['prop'],
        ...                       method='random+pgd', n_samples=1000, n_restarts=10)
    """
    if box not in ('as_written', 'input_type'):
        raise ValueError(f"box must be 'as_written' or 'input_type', got {box!r}")
    unknown = sorted(set(kwargs) - set(_OPTION_NAMES))
    if unknown:
        raise TypeError(
            f"falsify() got the unknown option {unknown[0]!r}. The options are "
            f"{', '.join(_OPTION_NAMES)}")
    FalsifyConfig(method=method, **kwargs)
    lb, ub = _checked_box(lb, ub)
    result, cex = _falsify_impl(model, lb, ub, property, method=method,
                                seed=seed, box=box, **kwargs)
    if cex is None:
        return result, cex
    checked = replayed(model, cex[0], lb, ub, property, box=box, assertions=assertions)
    if checked is None:
        return 2, None
    return result, (checked[0].reshape(np.asarray(cex[0]).shape), checked[1])

"""The search for counterexamples from many starts at once (`n2v.utils.attack`), on the processor."""

import numpy as np
import pytest
import torch

from n2v.sets.halfspace import HalfSpace
from n2v.utils import attack as module
from n2v.utils.attack import _batched, _squares, _Unsafe, attack


def _half(G, g):
    return HalfSpace(np.atleast_2d(np.asarray(G, dtype=float)), np.asarray(g, dtype=float).reshape(-1, 1))


def _network(seed=0, inputs=3, outputs=2):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(inputs, 24), torch.nn.ReLU(), torch.nn.Linear(24, outputs)).double()


def _reference(model, shape):
    def run(x):
        with torch.no_grad():
            return model(torch.as_tensor(np.asarray(x)).reshape(1, *shape)).numpy().ravel()
    return run


def _confirm(model, regions, shape, calls=None):
    """Accepts a point only if it lies in the box and the network's own output lies in the unsafe set."""
    run = _reference(model, shape)

    def confirm(k, x):
        if calls is not None:
            calls.append(k)
        lb, ub, groups = regions[k]
        y = run(x)
        inside = np.all(x >= np.ravel(lb)) and np.all(x <= np.ravel(ub))
        unsafe = all(any(np.all(h.G @ y <= np.ravel(h.g)) for h in group) for group in groups)
        return (k, x) if inside and unsafe else None
    return confirm


def _run(model, regions, shape=(3,), seconds=5.0, **options):
    options.setdefault("confirm", _confirm(model, regions, shape))
    return attack(model, regions, shape, seconds, reference=_reference(model, shape), device="cpu", **options)


def _least_output(model, lb, ub, n=200_000):
    x = torch.as_tensor(np.random.default_rng(1).uniform(lb, ub, (n, len(lb))))
    with torch.no_grad():
        return model(x)[:, 0].min().item()


def test_finds_what_uniform_samples_do_not():
    model, lb, ub = _network(3, inputs=12), -np.ones(12), np.ones(12)
    least = _least_output(model, lb, ub)
    regions = [(lb, ub, [[_half([1, 0], [least - 0.05])]])]
    found, starts = _run(model, regions, (12,))
    assert found is not None and starts > 0
    k, x = found
    assert k == 0 and _reference(model, (12,))(x)[0] <= least - 0.05


def test_many_rows_at_once():
    """Twelve outputs have to come close to the values of one hidden input together."""
    model, lb, ub = _network(5, inputs=20, outputs=12), -np.ones(20), np.ones(20)
    hidden = _reference(model, (20,))(np.random.default_rng(4).uniform(lb, ub))
    rows = np.vstack([np.eye(12), -np.eye(12)])
    regions = [(lb, ub, [[HalfSpace(rows, (rows @ hidden + 1e-3).reshape(-1, 1))]])]
    found, _ = _run(model, regions, (20,))
    assert found is not None and np.abs(_reference(model, (20,))(found[1]) - hidden).max() <= 1e-3


def test_no_answer_when_there_is_no_counterexample():
    model = _network()
    found, starts = _run(model, [(-np.ones(3), np.ones(3), [[_half([1, 0], [-1e6])]])], seconds=0.5)
    assert found is None and starts > 0


def test_says_which_region():
    model, box = _network(), (-np.ones(3), np.ones(3))
    never, always = [[_half([1, 0], [-1e6])]], [[_half([1, 0], [1e6])]]
    found, _ = _run(model, [(*box, never), (*box, never), (*box, always), (*box, never)])
    assert found[0] == 2


def test_every_region_gets_starts():
    """More regions than starts in the first batch: the last one still has its turn."""
    model, box = _network(), (-np.ones(3), np.ones(3))
    regions = [(*box, [[_half([1, 0], [-1e6])]])] * 99 + [(*box, [[_half([1, 0], [1e6])]])]
    found, starts = _run(model, regions)
    assert found[0] == 99 and starts >= 100


def test_a_refused_candidate_does_not_end_the_search():
    """After a refusal the search goes on to a point that lies deeper in the unsafe set."""
    model, calls = _network(), []
    middle = _reference(model, (3,))(np.zeros(3))[0]
    regions = [(-np.ones(3), np.ones(3), [[_half([1, 0], [middle])]])]

    def third(k, x):
        calls.append(k)
        return "third" if len(calls) == 3 else None
    found, _ = _run(model, regions, confirm=third)
    assert found == "third"


def test_a_refusal_in_one_region_leaves_the_others_alone():
    """The first region looks far more unsafe than the second one, and is always refused."""
    model, box = _network(), (-np.ones(3), np.ones(3))
    regions = [(*box, [[_half([1, 0], [1e6])]]), (*box, [[_half([1, 0], [10.0])]])]
    found, _ = _run(model, regions, confirm=lambda k, x: "second" if k == 1 else None)
    assert found == "second"


def test_all_refused_is_no_answer():
    found, starts = _run(_network(), [(-np.ones(3), np.ones(3), [[_half([1, 0], [1e6])]])], seconds=0.5,
                         confirm=lambda k, x: None)
    assert found is None and starts > 0


def test_candidates_lie_in_the_box():
    model, seen = _network(), []
    lb, ub = np.array([0.1, -3.0, 5.0]), np.array([0.1, -2.0, 5.5])

    def look(k, x):
        seen.append(x)
    _run(model, [(lb, ub, [[_half([1, 0], [1e6])]])], seconds=0.3, confirm=look)
    assert seen and all(np.all(x >= lb) and np.all(x <= ub) for x in seen)


def test_the_rows_of_the_unsafe_set():
    """All groups hold, one half-space of a group is enough, and every row of a half-space holds."""
    groups = [[_half([[1, 0], [0, 1]], [1, 1]), _half([1, 1], [-4])], [_half([-1, 0], [2])]]
    unsafe = _Unsafe([(None, None, groups)], torch.float64, "cpu")
    y = torch.tensor([[0.0, 0.0], [0.0, 2.0], [-1.0, -4.0], [-3.0, 0.0]], dtype=torch.float64)
    inside = unsafe.excess(y, torch.zeros(4, dtype=torch.long)).amax(2).amin(1) <= 0
    assert inside.tolist() == [True, False, True, False]
    assert unsafe.region == [0, 0]


def test_several_regions_are_measured_by_their_aim():
    regions = [(None, None, [[_half([1, 0], [0])]]), (None, None, [[_half([[0, 1], [1, 0]], [0, 5])]])]
    unsafe = _Unsafe(regions, torch.float64, "cpu")
    y = torch.tensor([[2.0, 7.0], [2.0, 7.0]], dtype=torch.float64)
    assert unsafe.excess(y, torch.tensor([0, 1])).amax(2).tolist() == [[2.0], [7.0]]


def test_too_many_choices_are_refused():
    group = [_half([1, 0], [0])] * 8
    with pytest.raises(ValueError, match="too many choices"):
        _Unsafe([(None, None, [group] * 5)], torch.float64, "cpu")


class _OneAtATime(torch.nn.Module):
    """A graph with the batch size 1 written into it."""

    def __init__(self, inner, wrong=False):
        super().__init__()
        self.inner, self.wrong = inner, wrong

    def forward(self, x):
        y = self.inner(x.reshape(1, 3))
        return y + 1.0 if self.wrong and torch.is_grad_enabled() else y


def test_a_graph_with_a_fixed_batch_size_is_mapped():
    model = _OneAtATime(_network())
    run = _batched(model, (3,), torch.rand(5, 3, dtype=torch.float64), _reference(model, (3,)))
    x = torch.rand(7, 3, dtype=torch.float64)
    assert torch.allclose(run(x), model.inner(x))


def test_a_batch_that_disagrees_with_the_network_is_not_used():
    model = _OneAtATime(_network(), wrong=True)
    regions = [(-np.ones(3), np.ones(3), [[_half([1, 0], [1e6])]])]
    assert _run(model, regions) == (None, 0)


def test_the_model_itself_stays_as_it_is():
    model = _network()
    _run(model, [(-np.ones(3), np.ones(3), [[_half([1, 0], [-1e6])]])], seconds=0.2)
    assert all(p.requires_grad and p.grad is None for p in model.parameters())


def test_infinite_bounds_are_refused():
    with pytest.raises(ValueError, match="finite"):
        _run(_network(), [(np.full(3, -np.inf), np.ones(3), [[_half([1, 0], [0])]])])


def test_the_time_limit_holds():
    import time
    began = time.monotonic()
    _run(_network(), [(-np.ones(3), np.ones(3), [[_half([1, 0], [-1e6])]])], seconds=0.5)
    assert time.monotonic() - began < 3.0


class _Steps(torch.nn.Module):
    """Signs of random sums, so that all gradients are zero."""

    def __init__(self, inputs, hidden=40):
        super().__init__()
        torch.manual_seed(2)
        self.register_buffer("inner", torch.randn(hidden, inputs, dtype=torch.float64))
        self.register_buffer("outer", torch.randn(1, hidden, dtype=torch.float64))

    def forward(self, x):
        return torch.sign(x.flatten(1) @ self.inner.T) @ self.outer.T


def test_patches_need_no_gradients():
    model, lb, ub = _Steps(30), -np.ones(30), np.ones(30)
    regions = [(lb, ub, [[_half([1], [_least_output(model, lb, ub, 20_000) - 3.0])]])]
    assert _run(model, regions, (30,), seconds=1.0, patches=0)[0] is None
    assert _run(model, regions, (30,), patches=1)[0] is not None


def test_patches_of_an_image():
    model, lb, ub = _Steps(48), -np.ones(48), np.ones(48)
    regions = [(lb, ub, [[_half([1], [_least_output(model, lb, ub, 20_000) - 3.0])]])]
    assert _run(model, regions, (3, 4, 4), patches=1)[0] is not None


@pytest.mark.parametrize("shape", [(12,), (3, 2, 2)])
def test_patches_stay_in_the_box_and_leave_fixed_inputs(shape):
    """Every point that the network sees, not only the one that is found."""
    lb, ub = np.linspace(-1, 0.5, 12), np.linspace(-0.5, 2, 12)
    ub[[0, 5, 11]] = lb[[0, 5, 11]]
    seen, inner = [], _network(1, inputs=12)

    class Watched(torch.nn.Module):
        def forward(self, x):
            seen.append(x.detach().flatten(1).clone())
            return inner(x.flatten(1))

        def parameters(self, recurse=True):
            return inner.parameters(recurse)
    module.copy.deepcopy, keep = (lambda m: m), module.copy.deepcopy
    try:
        _run(Watched(), [(lb, ub, [[_half([1, 0], [-1e6])]])], shape, seconds=0.5, patches=1)
    finally:
        module.copy.deepcopy = keep
    points = torch.cat(seen).numpy()
    assert len(points) > 1000 and (points >= lb).all() and (points <= ub).all()
    assert (points.max(0) > points.min(0))[lb < ub].all()


def test_both_kinds_of_rounds_use_all_their_step_sizes(monkeypatch):
    """A patch round in every third turn must not always take the place of the same descent."""
    numbers = {"_patch": [], "_descend": []}
    for name in numbers:
        monkeypatch.setattr(module, name, lambda *a, _name=name: numbers[_name].append(a[7]))
    monkeypatch.setattr(module, "_ROUND", 0.0)
    _run(_network(), [(-np.ones(3), np.ones(3), [[_half([1, 0], [-1e6])]])], seconds=0.2)
    for name, seen in numbers.items():
        assert seen[:20] == list(range(20)), name
    assert abs(len(numbers["_descend"]) - 2 * len(numbers["_patch"])) <= 2


def test_a_square_is_one_square_in_every_channel():
    on = dict(device="cpu", dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    here, new = torch.zeros(40, 3 * 6 * 5, dtype=torch.bool), torch.full((40, 3 * 6 * 5), 0.5, dtype=torch.float64)
    square = torch.arange(40) % 2 == 0
    inside, level = _squares(here, new, square, 0.3, (3, 6, 5), on)
    assert not inside[1::2].any() and (level[1::2] == 0.5).all()
    for mask, values in zip(inside[::2].reshape(-1, 3, 6, 5), level[::2].reshape(-1, 3, 6, 5)):
        rows, columns = mask[0].any(1).nonzero().ravel(), mask[0].any(0).nonzero().ravel()
        assert len(rows) == len(columns) == 3 and rows[-1] - rows[0] == 2 and columns[-1] - columns[0] == 2
        assert (mask == mask[0]).all() and mask[0].sum() == 9
        assert all(len(v[m].unique()) == 1 and v[m][0] in (0, 1) for v, m in zip(values, mask))
    assert len({tuple(m.tolist()) for m in inside[::2]}) > 3

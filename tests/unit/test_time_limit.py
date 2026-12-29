"""The time limit of n2v.verify.

A limit that is over may only ever give UNKNOWN. A rule that stops early and returns what it has would drop
reachable states, and an empty list of sets means that nothing is reachable, which `verify` reads as a proof. So the
main tests run a question once, count how often the clock is read, and then let the time run out at each of these
readings in turn. The clock is a fake one: it stands still for a given number of readings and then jumps.
"""

import multiprocessing
import threading
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v import FalsifyConfig, HalfSpace, ReachConfig, Spec
from n2v import _budget
from n2v._budget import TimeIsUp, check_time, time_limit
from n2v.nn.reach import trace_model
from n2v.reachability.layers import _image_maps
from n2v.refine.crown_bounds import CrownBatch, prepare_layers
from n2v.refine.graph import lower_graph
from n2v.refine.graph_bounds import GraphBatch
from n2v.refine.reach_relaxed import extract_layers

_PRODUCT = """(vnnlib-version <2.0>)
(declare-network N (declare-input X real [3]) (declare-output Y real [2]))
(assert (and (>= X[0] 0.0) (<= X[0] 1.0) (>= X[1] 0.0) (<= X[1] 1.0) (>= X[2] 0.0) (<= X[2] 1.0)))
(assert (>= (* X[0] Y[0]) {limit}))
"""
_TWO = """(vnnlib-version <2.0>)
(declare-network f (declare-input X_f real [3]) (declare-output Y_f real [2]))
(declare-network g (equal-to f) (declare-input X_g real [3]) (declare-output Y_g real [2]))
(assert (and (>= X_f[0] 0.0) (<= X_f[0] 1.0) (>= X_f[1] 0.0) (<= X_f[1] 1.0) (>= X_f[2] 0.0) (<= X_f[2] 1.0)))
(assert (and (== X_f[0] X_g[0]) (== X_f[1] X_g[1]) (== X_f[2] X_g[2])))
(assert (>= Y_f[0] (+ Y_g[0] {limit})))
"""


class _Clock:
    """Stands still for `readings` readings, then it jumps, past every limit unless `jump` is set."""

    def __init__(self, readings=None):
        self.readings, self.read, self.jump = readings, 0, 1e9

    def __call__(self):
        self.read += 1
        return 0.0 if self.readings is None or self.read <= self.readings else self.jump


@pytest.fixture
def clock(monkeypatch):
    def set_to(readings=None):
        new = _Clock(readings)
        monkeypatch.setattr(_budget, "_clock", new)
        return new
    return set_to


def _layers(seed=1):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(3, 6), nn.ReLU(), nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 2)).double().eval()


def _image():
    torch.manual_seed(2)
    return nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                         nn.Linear(8, 2)).double().eval()


def _smooth():
    torch.manual_seed(3)
    return nn.Sequential(nn.Linear(3, 5), nn.GELU(), nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 2)).double().eval()


def _greatest(net, shape):
    """The greatest first output at 20,000 points of the unit box and all its corners."""
    size = int(np.prod(shape))
    x = np.random.default_rng(0).random((20000, size))
    x[:10000] = x[:10000] > 0.5
    with torch.no_grad():
        return float(net(torch.tensor(x).reshape(-1, *shape))[:, 0].max())


def _above(limit):
    """The unsafe outputs y_0 >= limit."""
    return HalfSpace(np.array([[-1.0, 0.0]]), np.array([-limit]))


def _box(size, unsafe):
    return Spec.from_box(np.zeros(size), np.ones(size), unsafe)


def _question(kind, tmp_path, holds):
    """(model, spec, methods) of a small question. A property that does not hold is violated by a clear margin at an
    input that sampling finds, so UNSAT would be wrong."""
    if kind == "exact":
        net = _layers()
        top = _greatest(net, (3,))
        return net, _box(3, _above(top + 5.0 if holds else top - 0.05)), "exact"
    if kind == "exact, two regions":
        net = _layers()
        top = _greatest(net, (3,))
        safe, other = (np.zeros(3), np.ones(3), _above(top + 5.0)), _above(top + 5.0 if holds else top - 0.05)
        return net, Spec(Spec.from_box(*safe).regions + _box(3, other).regions), "exact"
    if kind == "approx on an image":
        net = _image()
        top = _greatest(net, (1, 4, 4))
        return (n2v.NeuralNetwork(net, input_size=(1, 4, 4)),
                _box(16, _above(top + 50.0 if holds else top - 0.05)), "approx")
    if kind == "backward":
        net = _smooth()
        top = _greatest(net, (3,))
        return net, _box(3, _above(top + 50.0 if holds else top - 0.05)), "backward"
    path = tmp_path / "question.vnnlib"
    if kind == "nonlinear":
        net = _layers()
        path.write_text(_PRODUCT.format(limit=100.0 if holds else -100.0))
        return net, path, ("falsify", "approx") if holds else "approx"
    net = _layers()
    path.write_text(_TWO.format(limit=100.0 if holds else -1.0))
    return {"f": net}, path, ("falsify", "approx") if holds else "approx"


_KINDS = ["exact", "exact, two regions", "approx on an image", "backward", "nonlinear", "two networks"]


@pytest.mark.parametrize("holds", [True, False], ids=["holds", "violated"])
@pytest.mark.parametrize("kind", _KINDS)
def test_time_that_runs_out_anywhere_never_gives_a_wrong_answer(kind, holds, tmp_path, clock):
    model, spec, methods = _question(kind, tmp_path, holds)
    reference = n2v.verify(model, spec, methods=methods)
    assert (reference.verdict == "UNSAT") == holds, str(reference)
    whole = clock()
    unlimited = n2v.verify(model, spec, methods=methods, timeout=5.0)
    assert unlimited.verdict == reference.verdict
    assert whole.read > 4, "the long loops do not read the clock"
    for readings in np.unique(np.linspace(1, whole.read - 1, 120).astype(int)):
        clock(int(readings))
        result = n2v.verify(model, spec, methods=methods, timeout=5.0)
        assert result.verdict == "UNKNOWN", f"after {readings} of {whole.read} readings: {result}"
        assert result.counterexample is None
        assert result.stages[-1].outcome == "timeout"
        assert "time limit" in result.reason
    clock(whole.read)
    assert n2v.verify(model, spec, methods=methods, timeout=5.0).verdict == reference.verdict


def test_a_rule_that_hides_the_end_of_the_time_cannot_give_a_proof(clock, monkeypatch):
    # A handler anywhere below could take the end of the time for a result without sets, which proves every property.
    from n2v._api import verify as module
    clock(3)

    def hides(*args, **options):
        try:
            while True:
                check_time()
        except TimeIsUp:
            return []
    monkeypatch.setattr(module, "reach", hides)
    monkeypatch.setattr(module, "verify_specification", lambda sets, prop: type("Answer", (), {"verdict": "UNSAT"}))
    net = _layers()
    result = n2v.verify(net, _box(3, _above(_greatest(net, (3,)) - 0.05)), methods="approx", timeout=5.0)
    assert result.verdict == "UNKNOWN" and result.stages[-1].outcome == "timeout"


@pytest.mark.parametrize("method", ["random", "pgd", "apgd", "square"])
def test_the_search_stops(method, clock):
    net = _layers()
    spec = _box(3, _above(_greatest(net, (3,)) + 5.0))
    config = FalsifyConfig(method=method)
    whole = clock()
    assert n2v.verify(net, spec, methods=config, timeout=5.0).verdict == "UNKNOWN"
    assert whole.read > 2
    clock(whole.read - 1)
    result = n2v.falsify(net, spec, config, timeout=5.0)
    assert result.verdict == "UNKNOWN" and result.stages[-1].outcome == "timeout"


@pytest.mark.parametrize("workers", ["threads", "processes"])
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="the pool of processes needs fork")
def test_the_limit_reaches_the_workers(workers, clock):
    net = _layers()
    spec = _box(3, _above(_greatest(net, (3,)) - 0.05))
    config = ReachConfig(method="exact", parallel=True, n_workers=2)
    with n2v.config_context():
        n2v.set_parallel(True, n_workers=2, threshold=1 if workers == "threads" else None)
        clock()
        assert n2v.verify(net, spec, methods=config, timeout=5.0).verdict != "UNSAT"
        for readings in (6, 12, 20, 40, 80):
            clock(readings)
            result = n2v.verify(net, spec, methods=config, timeout=5.0)
            assert result.verdict != "UNSAT", str(result)


@pytest.mark.parametrize("query", ["bounds", "_stored_ranges"])
def test_the_threads_of_a_range_query_see_the_limit(query, clock):
    star = n2v.sets.Star.from_bounds(-np.ones(8), np.ones(8))
    star = star.affine_map(np.random.default_rng(0).normal(size=(8, 8))).intersect_half_space(
        np.ones((1, 8)), np.array([[0.5]]))
    with n2v.config_context():
        n2v.set_parallel(True, n_workers=2, threshold=1)
        watched = clock()
        with time_limit(1.0):
            getattr(star, query)()
        assert watched.read > 16        # at least once per linear program, two for each entry
        clock(4)
        with pytest.raises(TimeIsUp), time_limit(1.0):
            getattr(star, query)()


def _builders():
    """For every type of set that has generators, a function that builds one."""
    flat, image = np.ones(4), np.ones((2, 2, 1))
    found = {kind.__name__: (lambda kind=kind: kind.from_bounds(-flat, flat))
             for kind in (n2v.sets.Star, n2v.sets.Zono, n2v.sets.Hexatope, n2v.sets.Octatope)}
    found.update({kind.__name__: (lambda kind=kind: kind.from_bounds(-image, image))
                  for kind in (n2v.sets.ImageStar, n2v.sets.ImageZono)})
    found["GraphStar"] = lambda: n2v.sets.GraphStar.from_bounds(-np.ones((2, 2)), np.ones((2, 2)))
    found["ImplicitStar"] = lambda: n2v.sets.ImplicitStar.from_box(-flat, flat)
    return found


@pytest.mark.parametrize("kind", list(_builders()))
def test_every_set_that_is_built_notices_the_end_of_the_time(kind, clock):
    # An exact run can carry thousands of sets through an affine layer, without one linear program.
    build = _builders()[kind]
    build()
    clock(1)
    with pytest.raises(TimeIsUp), time_limit(1.0):
        build()


def test_a_backward_pass_notices_the_end_of_the_time(clock):
    reached = n2v.reach(_smooth(), n2v.sets.ImplicitStar.from_box(np.zeros(3), np.ones(3)), "approx")[0]
    rows = np.array([[1.0, -1.0], [2.0, 1.0]])      # no bound of the set itself, which it may have kept
    watched = clock()
    with time_limit(1.0):
        reached.function_bounds(rows)
    assert watched.read > 4                         # once per step of the pass
    clock(3)
    with pytest.raises(TimeIsUp), time_limit(1.0):
        reached.function_bounds(rows)


def test_the_bounds_of_a_wave_of_boxes_notice_the_end_of_the_time(clock):
    """A wave of a thousand boxes takes seconds on a wide network, and the search looks at the time between waves."""
    prepared, boxes = prepare_layers(extract_layers(_layers())), np.zeros((4, 3))
    watched = clock()
    with time_limit(1.0):
        CrownBatch(prepared, boxes, boxes + 1.0)
    assert watched.read > 4                         # once per layer of every pass, 1 + 3 of them
    clock(3)
    with pytest.raises(TimeIsUp), time_limit(1.0):
        CrownBatch(prepared, boxes, boxes + 1.0)


def _wave():
    """y = x^2 - |x|, at least -1/4. No chain of layers, so 'split' goes over its graph."""
    class Wave(nn.Module):
        def forward(self, x):
            return x * x - torch.relu(x) - torch.relu(-x)
    return Wave().double().eval()


def test_the_bounds_over_a_graph_notice_the_end_of_the_time(clock):
    net = lower_graph(trace_model(_wave()), (1, 1), [])
    low = np.full((4, 1), -1.0)
    watched = clock()
    with time_limit(1.0):
        bounds = GraphBatch(net, low, low + 2.0)
        forward = watched.read
        bounds.backward(len(net.ops) - 1, torch.ones((4, 1, 1), dtype=torch.float64))
    assert forward >= len(net.ops) - 1 and watched.read >= forward + 3
    for readings in (2, forward + 2):
        clock(readings)
        with pytest.raises(TimeIsUp), time_limit(1.0):
            bounds = GraphBatch(net, low, low + 2.0)
            bounds.backward(len(net.ops) - 1, torch.ones((4, 1, 1), dtype=torch.float64))


@pytest.mark.parametrize("limit, verdict", [(-0.26, "UNSAT"), (-0.24, "SAT")])
def test_splits_over_a_graph_that_run_out_of_time_prove_nothing(clock, limit, verdict):
    """The time ends at every reading of the clock in turn."""
    net, spec = _wave(), Spec.from_box([-1.0], [1.0], HalfSpace(np.array([[1.0]]), np.array([limit])))
    whole = clock()
    assert n2v.verify(net, spec, methods="split", timeout=5.0).verdict == verdict
    assert whole.read > 20
    for readings in range(1, whole.read):
        clock(readings)
        result = n2v.verify(net, spec, methods="split", timeout=5.0)
        assert result.verdict == "UNKNOWN" and result.stages[-1].outcome == "timeout", readings


def test_without_a_limit_the_clock_is_not_read(clock):
    net = _layers()
    watched = clock()
    result = n2v.verify(net, _box(3, _above(_greatest(net, (3,)) + 5.0)))
    assert result.verdict == "UNSAT" and watched.read == 0
    assert check_time() == float("inf")


def test_methods_share_the_time_and_the_one_that_was_stopped_is_the_last_record(clock):
    net = _layers()
    spec = _box(3, _above(_greatest(net, (3,)) + 5.0))
    search = clock()
    n2v.verify(net, spec, methods="falsify", timeout=5.0)
    clock(search.read + 3)
    result = n2v.verify(net, spec, methods=("falsify", "exact", "approx"), timeout=5.0)
    assert [(stage.method, stage.outcome) for stage in result.stages] == [("falsify", "UNKNOWN"), ("exact", "timeout")]
    assert "falsify" in result.reason and "5" in result.reason


class _Ticking(_Clock):
    """Goes on by one second at every reading."""

    def __call__(self):
        self.read += 1
        return float(self.read)


@pytest.fixture
def ticking(monkeypatch):
    def start():
        new = _Ticking()
        monkeypatch.setattr(_budget, "_clock", new)
        return new
    return start


def _seconds_of(ticking, *question, methods):
    """The seconds of the ticking clock that a call without a shortage takes."""
    watched = ticking()
    assert n2v.verify(*question, methods=methods, timeout=1e6).verdict == "UNSAT"
    return watched.read


def test_a_method_leaves_half_of_the_time_to_the_ones_after_it(ticking):
    net = _layers()
    question = net, _box(3, _above(_greatest(net, (3,)) + 5.0))
    alone = _seconds_of(ticking, *question, methods="exact")
    assert _seconds_of(ticking, *question, methods="approx") < alone / 2
    ticking()
    result = n2v.verify(*question, methods=("exact", "approx"), timeout=1.5 * alone)
    assert [(stage.method, stage.outcome) for stage in result.stages] == [("exact", "timeout"), ("approx", "UNSAT")]
    assert result.verdict == "UNSAT"
    ticking()
    assert n2v.verify(*question, methods="exact", timeout=1.5 * alone).verdict == "UNSAT", "the last one gets it all"
    ticking()
    result = n2v.verify(*question, methods=("exact", "exact"), timeout=1.5 * alone)
    assert result.verdict == "UNKNOWN" and [stage.outcome for stage in result.stages] == ["timeout", "timeout"]


def test_a_backward_pass_ends_by_itself_where_another_method_follows(ticking, monkeypatch):
    """Without a time limit of the call. The last method, so also one that is asked for alone, runs to its end."""
    net = _smooth()
    question = net, _box(3, _above(_greatest(net, (3,)) + 50.0))
    alone = _seconds_of(ticking, *question, methods="backward")
    for seconds, first in ((alone / 2, "timeout"), (2.0 * alone, "UNSAT")):
        monkeypatch.setattr(n2v._api.verify, "_OWN_SECONDS", seconds)
        ticking()
        result = n2v.verify(*question, methods=("backward", "approx"))
        assert result.verdict == "UNSAT" and result.stages[0].outcome == first, str(result)
        assert ("without a time limit" in result.stages[0].note) == (first == "timeout")
        assert len(result.stages) == (2 if first == "timeout" else 1)
    monkeypatch.setattr(n2v._api.verify, "_OWN_SECONDS", alone / 2)
    ticking()
    assert n2v.verify(*question, methods="backward").verdict == "UNSAT"


@pytest.mark.parametrize("workers", ["threads", "processes"])
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="the pool of processes needs fork")
def test_the_workers_of_the_next_method_do_not_see_the_end_of_the_first_share(workers, clock):
    """The clock jumps past the first share, 50 of 100 seconds, and not past the time of the call."""
    net = _layers()
    question = net, _box(3, _above(_greatest(net, (3,)) + 5.0))
    config, first = ReachConfig(method="exact", parallel=True, n_workers=2), []
    with n2v.config_context():
        n2v.set_parallel(True, n_workers=2, threshold=1 if workers == "threads" else None)
        for readings in (3, 6, 12, 20, 40, 80):
            clock(readings).jump = 60.0
            result = n2v.verify(*question, methods=(config, config), timeout=100.0)
            assert result.verdict == "UNSAT", f"after {readings} readings: {result}"
            first.append(result.stages[0].outcome)
    assert first.count("timeout") >= 3, first


def test_a_method_that_used_up_its_share_gives_no_proof(ticking, monkeypatch):
    """Time is left for the call, but a rule of the first method hid the end of its share."""
    net = _layers()
    question = net, _box(3, _above(_greatest(net, (3,)) - 0.05))
    real = n2v._api.verify._Linear.prove

    def hides(self, config):
        try:
            return real(self, config)
        except TimeIsUp:
            return "UNSAT", "a list of sets that lacks some", None
    monkeypatch.setattr(n2v._api.verify._Linear, "prove", hides)
    ticking()
    result = n2v.verify(*question, methods=("exact", "approx"), timeout=20.0)
    assert result.verdict == "UNKNOWN" and result.stages[0].outcome == "timeout", str(result)
    assert len(result.stages) == 2, "the second method had time"


def test_a_slow_question_ends_near_its_limit():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(8, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(),
                        nn.Linear(40, 2)).double().eval()
    spec = _box(8, _above(1e4))
    began = time.monotonic()
    result = n2v.verify(net, spec, methods="exact", timeout=1.5)
    seconds = time.monotonic() - began
    assert result.verdict == "UNKNOWN" and result.stages[-1].outcome == "timeout", str(result)
    assert 1.4 < seconds < 8.0      # the machine can be busy
    assert result.seconds < 8.0


def _long_program():
    """A linear program of several seconds, as the arguments of solve_lp."""
    draw, size = np.random.default_rng(0), 900
    box = 10.0 * np.ones(size)
    return dict(f=draw.normal(size=size), A=draw.normal(size=(size, size)), b=np.ones(size), lb=-box, ub=box)


@pytest.mark.parametrize("solver", ["highspy", "scipy"])
def test_a_solver_that_stops_on_its_own_limit_is_no_failed_solve(solver, clock, monkeypatch):
    # Our clock stands still, so only the timer of HiGHS ends. A return value would say "no optimum" here, and what a
    # caller makes of that must not matter.
    from n2v.utils import lpsolver
    if solver == "scipy":
        monkeypatch.setattr(lpsolver, "_HAS_HIGHSPY", False)
    elif not lpsolver._HAS_HIGHSPY:
        pytest.skip("highspy is not installed")
    program = _long_program()
    clock()
    began = time.monotonic()
    with pytest.raises(TimeIsUp), time_limit(0.2):
        lpsolver.solve_lp(**program)
    assert time.monotonic() - began < 3.0


def test_a_model_that_was_stopped_can_be_solved_later_without_a_limit():
    lpsolver = pytest.importorskip("n2v.utils.lpsolver")
    highspy = pytest.importorskip("highspy")
    model = highspy.Highs()
    model.silent()
    size = 300                                          # about 0.2 s
    draw = np.random.default_rng(0)
    model.addVars(size, -10.0 * np.ones(size), 10.0 * np.ones(size))
    for row in draw.normal(size=(size, size)):
        model.addRow(-highspy.kHighsInf, 1.0, size, np.arange(size, dtype=np.int32), row)
    cost = draw.normal(size=size)
    with pytest.raises(TimeIsUp), time_limit(1e-3):
        lpsolver._run_highs(model, size, cost, True)
    assert lpsolver._run_highs(model, size, cost, True) == highspy.HighsModelStatus.kOptimal


@pytest.mark.parametrize("own, outer, ends", [(0.2, None, "status"), (0.2, 100.0, "status"), (100.0, 0.2, "raises")])
def test_the_limit_that_a_caller_gives_one_program_stays_in_force(own, outer, ends):
    # Whose limit is over decides what happens: a caller handles the end of its own, and never sees the outer one.
    highspy = pytest.importorskip("highspy")
    from n2v.refine import phase_split
    program = _long_program()
    size = program["f"].size
    model = highspy.Highs()
    model.silent()
    model.addVars(size, program["lb"], program["ub"])
    model.changeColsCost(size, np.arange(size, dtype=np.int32), program["f"])
    for row in program["A"]:
        model.addRow(-highspy.kHighsInf, 1.0, size, np.arange(size, dtype=np.int32), row)
    began = time.monotonic()
    with time_limit(outer):
        def solve():
            return phase_split._minimum(model, program["f"], program["A"], program["b"], program["lb"],
                                        program["ub"], own)
        if ends == "raises":
            with pytest.raises(TimeIsUp):
                solve()
        else:
            assert solve() == (-np.inf, None)       # nothing proven
    assert time.monotonic() - began < 3.0


@pytest.mark.parametrize("outer", [None, 100.0])
def test_the_time_limit_among_the_options_of_solve_lp_stays_in_force(outer, monkeypatch):
    from n2v.utils import lpsolver
    monkeypatch.setattr(lpsolver, "_HAS_HIGHSPY", False)
    began = time.monotonic()
    with time_limit(outer):
        x, value, status, _ = lpsolver.solve_lp(**_long_program(), options={"time_limit": 0.2})
    assert x is None and value is None and status not in ("optimal", "infeasible", "unbounded")
    assert time.monotonic() - began < 3.0


def test_a_limit_in_a_limit_ends_with_the_shorter_one(clock):
    clock()
    with time_limit(3.0):
        with time_limit(10.0):
            assert check_time() == 3.0
        with time_limit(1.0):
            assert check_time() == 1.0
        assert check_time() == 3.0
        with time_limit(None):
            assert check_time() == 3.0
    assert check_time() == float("inf")


def test_a_limit_belongs_to_its_thread():
    seen = []
    with time_limit(100.0):
        other = threading.Thread(target=lambda: seen.append(check_time()))
        other.start()
        other.join()
        assert check_time() <= 100.0
    assert seen == [float("inf")]


def test_the_end_of_the_time_is_no_failure_that_a_handler_may_replace(clock):
    # The handlers `except Exception` of the library stand for a failed solve or a layer without a rule.
    assert not issubclass(TimeIsUp, Exception)
    clock(1)
    with pytest.raises(TimeIsUp), time_limit(1.0):
        try:
            check_time()
        except Exception:
            pytest.fail("the end of the time was taken for a failure")
    check_time()        # the limit ended with its block


@pytest.mark.parametrize("timeout", [0, -1.0, float("nan"), "5", True])
def test_a_timeout_that_is_no_positive_number_is_refused(timeout):
    with pytest.raises((TypeError, ValueError), match="timeout"):
        n2v.verify(_layers(), _box(3, _above(0.0)), timeout=timeout)


def test_a_limit_counts_one_run_and_not_the_earlier_ones():
    """HiGHS adds up the time of all runs of a model, and a split solves one model thousands of times."""
    lpsolver = pytest.importorskip("n2v.utils.lpsolver")
    highspy = pytest.importorskip("highspy")
    model = highspy.Highs()
    model.silent()
    size = 200
    draw = np.random.default_rng(0)
    model.addVars(size, -10.0 * np.ones(size), 10.0 * np.ones(size))
    for row in draw.normal(size=(size, size)):
        model.addRow(-highspy.kHighsInf, 1.0, size, np.arange(size, dtype=np.int32), row)
    for _ in range(8):
        assert lpsolver._run_highs(model, size, draw.normal(size=size), True) == highspy.HighsModelStatus.kOptimal
    for column, value in enumerate(draw.normal(size=size)):
        model.changeColCost(column, value)
    # One more run takes about an eighth of this.
    assert lpsolver.run_highs(model, 0.9 * model.getRunTime()) == highspy.HighsModelStatus.kOptimal


def test_a_solve_that_reaches_its_iteration_limit_did_not_run_out_of_time():
    """SciPy has one status for both."""
    lpsolver = pytest.importorskip("n2v.utils.lpsolver")
    draw = np.random.default_rng(0)
    with time_limit(100.0):
        result = lpsolver._scipy_linprog(draw.normal(size=30), options={"maxiter": 1}, A_ub=draw.normal(size=(30, 30)),
                                         b_ub=np.ones(30), bounds=(-10, 10), method="highs")
    assert result.status == 1


def test_a_convolution_of_many_columns_stops_between_two_batches(monkeypatch):
    """The columns of a large image star take many seconds, and the walk over the layers looks only between layers."""
    monkeypatch.setattr(_image_maps, "_COLUMN_BATCH_BYTES", 1)          # one column in a batch
    batches = []

    def slow(x):
        batches.append(len(x))
        time.sleep(0.02 if len(x) else 0.0)
        return x
    V = np.zeros((2, 2, 1, 500))
    began = time.monotonic()
    with pytest.raises(TimeIsUp), time_limit(0.1):
        _image_maps.map_basis_columns(slow, V)
    assert time.monotonic() - began < 2.0 and 1 < len(batches) < 100

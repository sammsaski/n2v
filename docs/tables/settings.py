"""Write the tables of the settings page.

    python docs/tables/settings.py OUT_DIR

Every default is read from the tool: from n2v.get_config for the settings of
the process, and from the fields of the dataclasses for ReachConfig,
FalsifyConfig and ConformalReachConfig. Every value that a table names as
refused is tried, and the script stops when the tool accepts it. The meaning
of each field is written here; the script stops when a field has no meaning
or a meaning names no field.

Files written to OUT_DIR:
    settings_global.md          the five settings of the process
    settings_lp_solvers.md      the names of the LP solvers
    settings_reach_config.md    the fields of ReachConfig
    settings_falsify_config.md  the fields of FalsifyConfig
    settings_falsify_methods.md the methods of FalsifyConfig
    settings_conformal_config.md the fields of ConformalReachConfig
"""

import dataclasses
import os
import sys
import warnings

import numpy as np
import torch

import n2v
from n2v.config import CVXPY_SOLVER_PACKAGES, HIGHS_SOLVERS, LP_SOLVERS
from n2v.utils.falsify import METHODS as FALSIFY_METHODS

falsify_module = sys.modules["n2v.utils.falsify"]


GLOBAL = {
    "lp_solver": ("`n2v.set_lp_solver(name)`",
                  "The solver of every LP whose run names no solver. A name is checked when it is set: an unknown name and a solver that is not installed are refused there."),
    "parallel_lp": ("`n2v.set_parallel(True)` sets it, `set_parallel(False)` and `set_parallel('auto')` clear it",
                    "Solve the LPs of every range query of a set on threads, whatever the number of dimensions."),
    "auto_parallel": ("`n2v.set_parallel('auto')` sets it, `set_parallel(False)` clears it",
                      "With `parallel_lp` off: solve the LPs of a range query on threads when the query is over at least `parallel_threshold` dimensions."),
    "parallel_threshold": ("`n2v.set_parallel(..., threshold=k)`",
                           "The number of dimensions from which `auto_parallel` uses threads."),
    "n_workers": ("`n2v.set_parallel(..., n_workers=k)`",
                  "The size of the thread pool of a range query, at most 2 below 10 dimensions and at most 4 below 20. Also the most processes of the pool of the exact ReLU rule on stars, at most one per star, when `parallel_lp` is on and the run has no ReachConfig."),
}

REACH = {
    "method": ("`'exact'`, `'approx'`",
               "The method of every layer that `layer_methods` does not name. It must equal the method argument of `n2v.reach`."),
    "lp_solver": ("`None` or a name of the LP solver table",
                  "The solver of the LPs of this run. `None` stands for the setting `lp_solver` of the process."),
    "verbose": ("`None`, or any value",
                "With a true value, such as `'display'`, the walk and the rules that split write their progress to the Python logger of n2v (levels DEBUG and INFO). `None`, `False` and other false values write nothing. Nothing is printed unless logging is configured."),
    "parallel": ("`True`, `False`",
                 "Map the stars of the exact ReLU rule on a pool of processes, at most `n_workers` and at most one per star. A pool is started only when that number is above 1."),
    "n_workers": ("an integer of at least 1",
                  "The most processes of that pool."),
    "relax_factor": ("`None`, or a number in (0, 1]",
                     "With `relax_method` 'range', 'area' or 'bound': the share of the crossing neurons that are relaxed without an LP. Required there and refused with 'standard'."),
    "relax_method": ("`'standard'`, `'range'`, `'area'`, `'bound'`",
                     "How the approximate ReLU rule of a star bounds the neurons whose input range crosses 0: 'standard' from the interval estimate alone, the other three with LP bounds for a share of them, ranked by that measure."),
    "smooth_method": ("`'standard'`, `'band'`",
                      "How the approximate rules of a star enclose smooth functions. 'standard': each layer in its own way; a MatMul of two sets and a Softmax return a box over new variables. 'band': the affine map around the middle of the input ranges plus a bound of the rest, for MatMul and Mul of two sets, Softmax, LayerNorm, RMSNorm, Sigmoid, Tanh, GELU, SiLU, Erf and Clip. It keeps what ties the outputs to the inputs and solves no LP."),
    "solver": ("`None`, `'lp'`",
               "How the ReLU rule of a Hexatope or an Octatope decides the side of a neuron: `None` by the interval estimate, `'lp'` by an LP per neuron. Another value is refused when the rule runs."),
    "layer_methods": ("a dict from a layer reference or a layer type to `'exact'` or `'approx'`",
                      "The method of single layers where it differs from `method`. A reference (ReLU_2) wins over a type (ReLU). A type that the network does not hold does nothing."),
    "bounds_prepass": ("`'none'`, `'interval'`, `'zonotope'`",
                       "A pass before the run that bounds the input of every ReLU and LeakyReLU, by interval arithmetic or by a zonotope reach. The star rules of the two layers solve no LP for a neuron whose side these bounds decide."),
    "kan_split": ("`None`, True or False",
                  "KAN layers on a star with `'approx'`: True cuts the star at the knots of the splines before the edges are relaxed. This gives more stars and a tighter union. `None` keeps one star."),
    "kan_max_stars": ("`None`, or an integer of at least 1",
                      "The largest number of stars that a KAN layer makes of one star. The exact rule stops with an error when it is not enough, and `kan_split` relaxes the rest without cuts. `None` is no limit for `'exact'` and 4096 for `kan_split`."),
    "kan_tighten": ("`None`, True or False",
                    "KAN layers on a star with `'approx'`: True also bounds each relaxed edge by its own range, with one variable per edge. `None` does so for layers with up to 256 relaxed edges."),
}

FALSIFY = {
    "method": ("a name of the method table", "The attacks of the search, run in order up to the first counterexample."),
    "n_samples": ("an integer of at least 0", "The uniform draws of the attack 'random'. With 0 it draws nothing."),
    "n_restarts": ("an integer of at least 0", "The starting points of 'pgd' and of 'apgd'."),
    "n_steps": ("an integer of at least 0", "The steps of 'pgd' and of 'apgd' from each starting point."),
    "step_size": ("`None`, or a positive number",
                  "The step of 'pgd' and the first step of 'apgd', one number for every input. `None` is 1 percent ('pgd') or 5 percent ('apgd') of each side of the box."),
    "n_iters": ("an integer of at least 0", "The most model evaluations of 'square'."),
    "batch": ("an integer of at least 1", "The candidates of one forward pass of 'square'."),
    "p_init": ("a number in (0, 1]", "The share of the inputs that a candidate of 'square' changes at first. The share shrinks as the search goes on."),
}

ATTACKS = {
    "random": "draws `n_samples` uniform points of the box",
    "pgd": "projected gradient descent on the margin of the unsafe region, from `n_restarts` uniform starting points, `n_steps` steps each",
    "apgd": "projected gradient descent whose step halves when the margin stops improving (Auto-PGD)",
    "square": "a random search without gradients: each candidate sets a random share of the inputs to the ends of the box or to uniform values inside it, and each improvement is kept (adapted from the Square Attack)",
}

CONFORMAL = {
    "surrogate": ("`'clipping_block'`, `'naive'`",
                  "The surrogate that the scores of the calibration outputs are measured against: 'clipping_block' projects each output onto the convex hull of the training outputs, 'naive' takes the mean of the training outputs."),
    "m": ("an integer of at least 1", "The number of calibration samples."),
    "ell": ("`None`, or an integer in [1, m]", "The rank of the score that is the threshold. `None` is `m - 1`."),
    "epsilon": ("a number in (0, 1)", "The share of the outputs that the box may miss: the coverage is `1 - epsilon`."),
    "training_samples": ("`None`, or an integer of at least 1", "The samples that fit the surrogate. `None` is `m // 2`."),
    "scale_samples": ("`None`, or an integer of at least 1", "The samples from which the clipping block takes the scale of the error in each output, apart from the training and the calibration samples. `None` is `m // 10`, at least 1. The naive surrogate draws none."),
    "pca_components": ("`None`, or an integer of at least 1", "Fit the surrogate on this many principal components of the outputs. `None` uses all outputs."),
    "batch_size": ("an integer of at least 1", "The samples of one forward pass."),
    "seed": ("`None`, or an integer", "With an integer, the global NumPy random state is seeded with it before sampling. `None` leaves that state as it is."),
    "dtype": ("`None`, `'float16'`, `'float32'`, `'float64'`", "The number type of the inputs that a function receives. `None` stands for float32. A PyTorch module always receives its own type. A box that is too narrow for the type is refused."),
    "verbose": ("`True`, `False`", "Write the steps of the run to the Python logger of n2v (levels DEBUG and INFO)."),
}

# Values that each table names as refused, tried below.
REFUSED_REACH = [dict(method="x"), dict(relax_method="x"), dict(relax_method="range"),
                 dict(relax_method="range", relax_factor=1.5), dict(relax_factor=0.5),
                 dict(smooth_method="x"),
                 dict(layer_methods={"ReLU": "x"}), dict(bounds_prepass="x"), dict(n_workers=0),
                 dict(kan_split=1), dict(kan_max_stars=0), dict(kan_tighten="x")]
REFUSED_FALSIFY = [dict(method="x"), dict(n_samples=-1), dict(n_restarts=-1), dict(n_steps=-1),
                   dict(n_iters=-1), dict(batch=0), dict(step_size=0.0), dict(p_init=0.0),
                   dict(p_init=1.5)]
REFUSED_CONFORMAL = [dict(surrogate="x"), dict(m=0), dict(m=10, ell=11), dict(m=10, ell=0),
                     dict(epsilon=0.0), dict(epsilon=1.0), dict(training_samples=0), dict(scale_samples=0),
                     dict(pca_components=0), dict(batch_size=0)]


def default_of(field):
    """The default of a dataclass field, as the table writes it."""
    if field.default is not dataclasses.MISSING:
        value = field.default
    else:
        value = field.default_factory()
    return f"`{value!r}`"


def check_meanings(cls, meanings):
    """Stop unless `meanings` holds one entry per field of `cls`."""
    fields = [field.name for field in dataclasses.fields(cls)]
    if sorted(fields) != sorted(meanings):
        raise SystemExit(f"{cls.__name__}: fields {fields}, meanings {sorted(meanings)}")


def check_refused(cls, cases):
    """Stop when `cls` accepts one of `cases`."""
    for case in cases:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cls(**case)
        except ValueError:
            continue
        raise SystemExit(f"{cls.__name__}({case}) is accepted, but the table names it as refused")


def config_table(cls, meanings):
    """The table of the fields of a dataclass: field, default, values, meaning."""
    check_meanings(cls, meanings)
    rows = ["| Field | Default | Values | Meaning |", "|---|---|---|---|"]
    for field in dataclasses.fields(cls):
        values, meaning = meanings[field.name]
        rows.append(f"| `{field.name}` | {default_of(field)} | {values} | {meaning} |")
    return "\n".join(rows) + "\n"


def check_global():
    """Stop unless the setters change the settings as the global table says."""
    if sorted(n2v.get_config()) != sorted(GLOBAL):
        raise SystemExit(f"settings {sorted(n2v.get_config())}, meanings {sorted(GLOBAL)}")
    expected = [(lambda: n2v.set_parallel(True), dict(parallel_lp=True)),
                (lambda: n2v.set_parallel(False), dict(parallel_lp=False, auto_parallel=False)),
                (lambda: n2v.set_parallel("auto"), dict(parallel_lp=False, auto_parallel=True)),
                (lambda: n2v.set_parallel("auto", n_workers=3, threshold=7), dict(n_workers=3, parallel_threshold=7)),
                (lambda: n2v.set_lp_solver("highs-ds"), dict(lp_solver="highs-ds"))]
    for call, values in expected:
        with n2v.config_context():
            call()
            got = n2v.get_config()
            if any(got[key] != value for key, value in values.items()):
                raise SystemExit(f"a setter gave {got}, the table says {values}")
    for call, error in [(lambda: n2v.set_lp_solver("nope"), ValueError),
                        (lambda: n2v.set_parallel("yes"), TypeError),
                        (lambda: n2v.set_parallel(True, n_workers=0), ValueError)]:
        try:
            call()
        except error:
            continue
        raise SystemExit("a setter accepted a value that the page names as refused")


def check_relations():
    """Stop unless the derived defaults of ConformalReachConfig are as stated and n2v.reach refuses a
    ReachConfig of another method."""
    config = n2v.ConformalReachConfig(m=10)
    if (config.ell, config.training_samples) != (9, 5):
        raise SystemExit(f"ConformalReachConfig(m=10) has ell {config.ell} and training_samples {config.training_samples}")
    try:
        n2v.reach(n2v.NeuralNetwork(torch.nn.Identity()),
                  n2v.Star.from_bounds(np.zeros(2), np.ones(2)), "approx", config=n2v.ReachConfig(method="exact"))
    except TypeError:
        return
    raise SystemExit("n2v.reach accepted a ReachConfig of another method")


def cascade(method):
    """The attacks that `method` names, in the order the page states."""
    return ["random", "apgd", "square"] if method == "strong" else method.split("+")


def check_cascades():
    """Stop unless the search runs the attacks of each method in the order of `cascade`."""
    ran = []
    stand_ins = {name: (lambda name: lambda *args, **kwargs: (ran.append(name), (2, None))[1])(name)
                 for name in falsify_module._ATTACKS}
    saved = dict(falsify_module._ATTACKS)
    falsify_module._ATTACKS.update(stand_ins)
    try:
        for method in FALSIFY_METHODS:
            ran.clear()
            falsify_module._falsify_impl(None, np.zeros(1), np.ones(1), None, method=method)
            if ran != cascade(method):
                raise SystemExit(f"method {method!r} ran {ran}")
    finally:
        falsify_module._ATTACKS.update(saved)


def write(out_dir, name, text):
    with open(os.path.join(out_dir, name), "w") as handle:
        handle.write(text)
    print("wrote", name)


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)

    check_global()
    defaults = n2v.get_config()
    rows = ["| Setting | Default | Changed by | Meaning |", "|---|---|---|---|"]
    for name in defaults:
        changed_by, meaning = GLOBAL[name]
        rows.append(f"| `{name}` | `{defaults[name]!r}` | {changed_by} | {meaning} |")
    write(out_dir, "settings_global.md", "\n".join(rows) + "\n")

    if LP_SOLVERS != HIGHS_SOLVERS + tuple(CVXPY_SOLVER_PACKAGES):
        raise SystemExit("LP_SOLVERS is not the HiGHS names followed by the CVXPY names")
    highs = {"highs": "HiGHS chooses its method", "highs-ds": "the dual simplex method of HiGHS",
             "highs-ipm": "the interior point method of HiGHS"}
    if sorted(highs) != sorted(HIGHS_SOLVERS):
        raise SystemExit(f"HiGHS names {HIGHS_SOLVERS}")
    rows = ["| Name | Runs through | Python package |", "|---|---|---|"]
    for name in HIGHS_SOLVERS:
        rows.append(f"| `'{name}'` | {highs[name]}, through scipy and highspy | scipy, highspy |")
    for name, package in CVXPY_SOLVER_PACKAGES.items():
        rows.append(f"| `'{name}'` | CVXPY | {package} |")
    write(out_dir, "settings_lp_solvers.md", "\n".join(rows) + "\n")

    check_refused(n2v.ReachConfig, REFUSED_REACH)
    write(out_dir, "settings_reach_config.md", config_table(n2v.ReachConfig, REACH))

    check_refused(n2v.FalsifyConfig, REFUSED_FALSIFY)
    write(out_dir, "settings_falsify_config.md", config_table(n2v.FalsifyConfig, FALSIFY))

    check_cascades()
    rows = ["| Method | What runs |", "|---|---|"]
    for method in FALSIFY_METHODS:
        parts = cascade(method)
        if len(parts) == 1:
            text = ATTACKS[parts[0]]
        else:
            text = ", then ".join(f"'{part}'" for part in parts)
        rows.append(f"| `'{method}'` | {text} |")
    write(out_dir, "settings_falsify_methods.md", "\n".join(rows) + "\n")

    check_refused(n2v.ConformalReachConfig, REFUSED_CONFORMAL)
    check_relations()
    write(out_dir, "settings_conformal_config.md", config_table(n2v.ConformalReachConfig, CONFORMAL))


if __name__ == "__main__":
    main()

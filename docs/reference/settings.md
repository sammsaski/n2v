# Settings

This page lists every setting of n2v with its default and its meaning. It covers the five settings of the process and the fields of ReachConfig, FalsifyConfig and ConformalReachConfig. The defaults and the lists of names are read from the tool by `docs/tables/settings.py`.

## Settings of the process

Five settings apply to the whole Python process. A range query is the computation of the bounds of every entry of a star, by one LP for each side of each entry.

```{include} ../_generated/reference/settings_global.md
```

| Function | What it does |
|---|---|
| [`n2v.set_lp_solver(name)`](#n2v.set_lp_solver) | Sets `lp_solver`. |
| [`n2v.set_parallel(enabled, n_workers=None, threshold=None)`](#n2v.set_parallel) | `enabled` is True, False or `'auto'`. A count left at None keeps its value. Every argument is checked before a setting changes. |
| [`n2v.get_config()`](#n2v.get_config) | The five settings as a dict. It is a copy, so changing it changes no setting. |
| [`n2v.config_context(**changes)`](#n2v.config_context) | Changes the named settings for the length of a `with` block, and restores all five when the block ends, also by an exception. A key that is no setting raises TypeError. |

The settings belong to the process that sets them. The worker processes of the exact ReLU rule receive the LP solver as a plain value and read no setting. A process that you start yourself with the start method spawn imports n2v anew and reads the defaults.

## LP solvers

A solver is named by a string. `set_lp_solver` and the field `lp_solver` of ReachConfig take these names:

```{include} ../_generated/reference/settings_lp_solvers.md
```

A solver that runs through CVXPY needs its package installed. A name that is not in the table raises ValueError. A solver that CVXPY does not find raises UnsupportedError, whose message names the package to install and the solvers that are installed.

An LP whose optimum is used as a bound runs on HiGHS whatever solver is set. A HiGHS name that is set is kept.

## ReachConfig

The options of a run of [`n2v.reach`](#n2v.reach) with the method `'exact'` or `'approx'`, passed as `n2v.reach(model, input_set, method, config=ReachConfig(...))`.

```{include} ../_generated/reference/settings_reach_config.md
```

- A ReachConfig whose `method` differs from the method argument of `n2v.reach` raises TypeError.
- A name in `lp_solver` is checked when the run starts, not when the ReachConfig is built.
- Without a ReachConfig, the exact ReLU rule uses a process pool when the setting `parallel_lp` is on, with the setting `n_workers`. With a ReachConfig, its fields `parallel` and `n_workers` decide, and the settings of the process do not.
- [`n2v.verify`](#n2v.verify) builds a ReachConfig of the method for each method given by name. To run a stage with other options, put a ReachConfig in `methods` in place of the name.

## FalsifyConfig

The options of the search for a counterexample, for [`n2v.falsify`](#n2v.falsify) and for the stage `'falsify'` of [`n2v.verify`](#n2v.verify) (put a FalsifyConfig in `methods` in place of the name).

```{include} ../_generated/reference/settings_falsify_config.md
```

The values of `method`:

```{include} ../_generated/reference/settings_falsify_methods.md
```

For a specification that is kept as expression trees (a nonlinear specification) and for a specification over two networks, the search of `n2v.verify` draws `n_samples` points and reads no other field.

## ConformalReachConfig

The options of [`n2v.conformal_reach`](#n2v.conformal_reach), also passed as `n2v.reach(model, box, 'conformal', config=ConformalReachConfig(...))`.

```{include} ../_generated/reference/settings_conformal_config.md
```

The result is a [`ProbabilisticBox`](#n2v.ProbabilisticBox) whose coverage is `1 - epsilon` and whose confidence depends on `m`, `ell` and `epsilon` only. The fields `ell` and `training_samples` hold their computed values once the object is built. `ConformalReachConfig(m=10)` has `ell` 9 and `training_samples` 5.

The fields of the Clopper-Pearson method are listed at [`n2v.ClopperPearsonConfig`](#n2v.ClopperPearsonConfig) and [`n2v.ClopperPearsonReachConfig`](#n2v.ClopperPearsonReachConfig). The scenario approach takes the fields of the first.

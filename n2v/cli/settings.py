"""The settings of a command, from a TOML file and from flags.

The keywords of `n2v.verify` and the classes FalsifyConfig and ReachConfig are the only definition of the settings.
The file spells them out:

    timeout = 60
    seed = 0
    methods = ["approx", {falsify = {method = "strong", n_restarts = 30}}, "exact"]

A method is a name, or a table with the name and the fields of its class. The exact method uses the workers of the
command and computes interval bounds first, unless its table says otherwise. A flag overrides the file.
"""

import dataclasses
import tomllib
from typing import Any, Collection, Dict, Mapping, Optional, Sequence, Tuple, Union

from n2v.nn import ReachConfig
from n2v.utils.falsify import FalsifyConfig

Method = Union[str, FalsifyConfig, ReachConfig]

DEFAULT_METHODS = ("falsify", "split", "backward", "approx", "exact")


class UsageError(ValueError):
    """A flag, a settings file or a list of questions that a command cannot take."""


def read_config(path: str, known: Collection[str]) -> Dict[str, Any]:
    """The entries of a TOML file, all of which have to be `known`."""
    try:
        with open(path, "rb") as file:
            entries = tomllib.load(file)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise UsageError(f"cannot read the settings file {path}: {error}") from error
    unknown = sorted(set(entries) - set(known))
    if unknown:
        raise UsageError(f"{path} has the unknown setting {unknown[0]!r}. The settings are {', '.join(sorted(known))}")
    return entries


def read_methods(entries: Sequence[Union[str, Mapping[str, Mapping[str, Any]]]],
                 workers: int = 1) -> Tuple[Method, ...]:
    """The methods of `n2v.verify`, from names and from tables {name: fields of its class}."""
    if isinstance(entries, str) or not isinstance(entries, Sequence):
        raise UsageError(f"methods is a list, got {entries!r}")
    if not entries:
        raise UsageError("methods is empty")
    return tuple(_method(entry, workers) for entry in entries)


def _method(entry, workers: int) -> Method:
    if isinstance(entry, str):
        name, fields = entry, {}
    elif isinstance(entry, Mapping):
        if len(entry) != 1:
            raise UsageError(f"a table of methods holds one method, got {dict(entry)!r}")
        (name, fields), = entry.items()
        if not isinstance(fields, Mapping):
            raise UsageError(f"the options of the method {name!r} are a table, got {fields!r}")
    else:
        raise UsageError(f"a method is a name or a table, got {entry!r}")
    if name in ("backward", "split"):
        if fields:
            raise UsageError(f"the method {name!r} has no options")
        return name
    if name not in ("falsify", "approx", "exact"):
        raise UsageError(f"unknown method {name!r}. The methods are falsify, approx, exact, backward and split")
    if name != "falsify" and "method" in fields:
        raise UsageError(f"the options of {name!r} hold a second method")
    if name == "exact":
        count = fields.get("n_workers", workers)
        fields = {"parallel": count != 1, "n_workers": count, "bounds_prepass": "interval", **fields}
    try:
        return FalsifyConfig(**fields) if name == "falsify" else ReachConfig(method=name, **fields)
    except (TypeError, ValueError) as error:
        raise UsageError(f"the options of the method {name!r}: {error}") from error


def verify_options(entries: Mapping[str, Any], *, timeout: Optional[float] = None, seed: Optional[int] = None,
                   methods: Optional[str] = None, workers: int = 1) -> Dict[str, Any]:
    """The keywords for `n2v.verify`, from the entries of a file and from the flags, which win where they are given.
    `methods` of a flag is a list of names with commas. Without methods, these are the ones of `n2v.verify` and then
    the exact method. A box is rounded to the input type of the network, as the checker of VNN-COMP 2026 does it,
    unless the file says otherwise."""
    options = {"counterexample_box": "input_type"}
    options.update({name: entries[name] for name in ("timeout", "seed", "methods", "proof_box", "counterexample_box")
                    if name in entries})
    if timeout is not None:
        options["timeout"] = timeout
    if seed is not None:
        options["seed"] = seed
    if methods is not None:
        options["methods"] = [name.strip() for name in methods.split(",")]
    options["methods"] = read_methods(options.get("methods", DEFAULT_METHODS), workers)
    limit = options.get("timeout", 1)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 < limit < float("inf"):
        raise UsageError(f"timeout is a positive number of seconds, got {limit!r}")
    start = options.get("seed", 0)
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise UsageError(f"seed is a whole number of at least 0, got {start!r}")
    for name, rules in (("proof_box", ("outer", "as_written")), ("counterexample_box", ("as_written", "input_type"))):
        if options.get(name, rules[0]) not in rules:
            raise UsageError(f"{name} is {rules[0]!r} or {rules[1]!r}, got {options[name]!r}")
    return options


def to_json(options: Mapping[str, Any]) -> Dict[str, Any]:
    """The options as `read_config` and `verify_options` take them, with every field of the methods written out: a
    default can change with the version."""
    stored = dict(options)
    if "methods" in stored:
        stored["methods"] = [_table(method) for method in stored["methods"]]
    return stored


def _table(method: Method) -> Union[str, Dict[str, Dict[str, Any]]]:
    if isinstance(method, str):
        return method
    fields = {f.name: getattr(method, f.name) for f in dataclasses.fields(method)}
    fields = {name: dict(value) if isinstance(value, Mapping) else value for name, value in fields.items()
              if value is not None}
    return {"falsify": fields} if isinstance(method, FalsifyConfig) else {fields.pop("method"): fields}

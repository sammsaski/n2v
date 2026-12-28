"""The unsafe set of a property.

An unsafe set is a list of groups, and a group is a list of HalfSpaces. An
output is unsafe when it lies in every group, and it lies in a group when
it lies in one of the group's HalfSpaces. A HalfSpace is a conjunction of
rows, so the unsafe set reads: AND over groups, OR inside a group, AND over
the rows of one HalfSpace.

A property is handed to n2v in one of four shapes:

- a HalfSpace: one group of one HalfSpace
- a list of HalfSpaces: one group
- a dict `{'Hg': HalfSpace}` or `{'Hg': [HalfSpace, ...]}`: one group
- a list of such dicts: one group per dict, as `load_vnnlib` returns it

A Spec is a linear property of one network: input regions, each a box with
its own unsafe set. An input of a region whose output lies in the unsafe
set of that region is a counterexample of the property.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from n2v.sets.halfspace import HalfSpace


def unsafe_groups(prop) -> List[List[HalfSpace]]:
    """The unsafe set of a property as its list of groups.

    Args:
        prop: a property in one of the four shapes of the module docstring

    Raises:
        TypeError: `prop`, or the 'Hg' of a dict, is of another type
        ValueError: the property names no unsafe set (an empty list, an
            empty group, a dict without 'Hg', a list that mixes dicts and
            HalfSpaces or holds another item), a HalfSpace has no rows, or
            the HalfSpaces are not all over the same number of outputs
    """
    if isinstance(prop, HalfSpace):
        groups = [[prop]]
    elif isinstance(prop, dict):
        groups = [_group_of_dict(prop)]
    elif isinstance(prop, list):
        if not prop:
            raise ValueError("The property is an empty list and names no unsafe set")
        if all(isinstance(item, dict) for item in prop):
            groups = [_group_of_dict(item) for item in prop]
        elif all(isinstance(item, HalfSpace) for item in prop):
            groups = [list(prop)]
        else:
            kinds = sorted({type(item).__name__ for item in prop})
            raise ValueError(
                f"A property list holds only HalfSpaces or only dicts with 'Hg', got items of type {', '.join(kinds)}"
            )
    else:
        raise TypeError(
            f"Property must be HalfSpace, list of HalfSpace, or dict with 'Hg' field, got {type(prop).__name__}"
        )

    dims = {hs.dim for group in groups for hs in group}
    if len(dims) > 1:
        raise ValueError(f"The HalfSpaces of a property are over different numbers of outputs: {sorted(dims)}")
    for group in groups:
        for hs in group:
            if hs.G.shape[0] == 0:
                raise ValueError("A HalfSpace of the property has no rows and names no unsafe set")
    return groups


def _group_of_dict(item: dict) -> List[HalfSpace]:
    if 'Hg' not in item:
        raise ValueError(f"A property dict has the key 'Hg', got the keys {sorted(map(str, item))}")
    hg = item['Hg']
    if isinstance(hg, HalfSpace):
        return [hg]
    if not isinstance(hg, list):
        raise TypeError(f"Property 'Hg' must be HalfSpace or list, got {type(hg).__name__}")
    if not hg:
        raise ValueError("The 'Hg' of a property dict is an empty list and names no unsafe set")
    if not all(isinstance(hs, HalfSpace) for hs in hg):
        kinds = sorted({type(hs).__name__ for hs in hg})
        raise ValueError(f"The 'Hg' list of a property dict holds only HalfSpaces, got items of type {', '.join(kinds)}")
    return list(hg)


def _box_end(name: str, values) -> np.ndarray:
    end = np.array(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(end)):
        raise ValueError(f"{name} of an input region must be finite, got {end[~np.isfinite(end)][0]}")
    end.setflags(write=False)
    return end


@dataclass(frozen=True, eq=False)
class InputRegion:
    """One input box and the unsafe set of the outputs of its inputs.

    Attributes:
        lb: The lower end of the box, a flat float64 array in the row-major
            order of the model's input.
        ub: The upper end, as `lb`.
        unsafe: The unsafe set as groups of HalfSpaces (module docstring).
            Any of the four shapes of a property is taken and stored as its
            groups.
        outward: The region that a proof has to cover where that is a larger
            one, else None. A VNN-LIB text over real numbers can hold a
            decimal that is no float64 number, such as 0.1. `lb`, `ub` and
            `unsafe` then hold the nearest float64, and `outward` holds the
            same numbers rounded outward.

    Raises:
        ValueError: A bound is not finite, the two ends differ in size, a
            lower bound lies above its upper bound, `unsafe` names no
            unsafe set, or `outward` does not cover the region.
        TypeError: `unsafe` is of a type that is no property.
    """
    lb: np.ndarray
    ub: np.ndarray
    unsafe: Tuple[Tuple[HalfSpace, ...], ...]
    outward: Optional['InputRegion'] = None

    def __post_init__(self):
        lb, ub = _box_end("lb", self.lb), _box_end("ub", self.ub)
        if lb.size != ub.size:
            raise ValueError(f"lb has {lb.size} entries and ub has {ub.size}")
        if np.any(lb > ub):
            bad = int(np.argmax(lb > ub))
            raise ValueError(f"input {bad} has the lower bound {lb[bad]} above the upper bound {ub[bad]}")
        groups = self.unsafe
        if not (isinstance(groups, tuple) and all(isinstance(group, tuple) for group in groups)):
            groups = unsafe_groups(groups)
        object.__setattr__(self, 'lb', lb)
        object.__setattr__(self, 'ub', ub)
        object.__setattr__(self, 'unsafe', tuple(tuple(group) for group in groups))
        if self.outward is not None and not self.outward._covers(self):
            raise ValueError(
                "`outward` does not cover the region. Leave it out after a change of the numbers of a region")

    def _covers(self, other: 'InputRegion') -> bool:
        """Whether this region is `other` with numbers moved outward only."""
        if self.lb.size != other.lb.size or np.any(self.lb > other.lb) or np.any(self.ub < other.ub):
            return False
        if [len(group) for group in self.unsafe] != [len(group) for group in other.unsafe]:
            return False
        return all(np.array_equal(mine.G, its.G) and np.all(mine.g >= its.g) and np.array_equal(mine.strict, its.strict)
                   for group, its_group in zip(self.unsafe, other.unsafe) for mine, its in zip(group, its_group))

    @property
    def proved(self) -> 'InputRegion':
        """The region that a proof has to cover: `outward`, or the region
        itself."""
        return self if self.outward is None else self.outward

    @property
    def prop(self) -> List[dict]:
        """The unsafe set in the shape `load_vnnlib` returns: one dict
        `{'Hg': [HalfSpace, ...]}` per group."""
        return [{'Hg': list(group)} for group in self.unsafe]


@dataclass(frozen=True, eq=False)
class Spec:
    """A linear property of one network.

    Attributes:
        regions: The input regions. The property has a counterexample when
            one region has an input whose output lies in the unsafe set of
            that region.
        assertions: The asserts of the text as expression trees, where the
            stored rows can accept a point that the text rejects (see
            `n2v.utils.vnnlib2.evaluate_nonlinear`); None otherwise. A
            counterexample must satisfy them too.
        tensors: The tensors that the property declares, when it needs more
            of a network than one output for one input (see
            `n2v.utils.load_vnnlib.load_vnnlib`); None otherwise.

    Raises:
        ValueError: No region, or regions over different numbers of inputs.
    """
    regions: Tuple[InputRegion, ...]
    assertions: Optional[list] = None
    tensors: Optional[dict] = None

    def __post_init__(self):
        regions = tuple(self.regions)
        if not regions:
            raise ValueError("A Spec has at least one input region")
        sizes = sorted({region.lb.size for region in regions})
        if len(sizes) > 1:
            raise ValueError(f"The regions of a Spec are over different numbers of inputs: {sizes}")
        object.__setattr__(self, 'regions', regions)

    @classmethod
    def from_box(cls, lb, ub, unsafe) -> 'Spec':
        """The property of one input box.

        Args:
            lb: The lower end of the box, of any shape.
            ub: The upper end, with as many entries.
            unsafe: The unsafe set, in one of the four shapes of a property:
                a HalfSpace `G y <= g` states that an output with
                `G y <= g` is unsafe.
        """
        return cls((InputRegion(lb, ub, unsafe),))

    @classmethod
    def from_vnnlib(cls, result: dict) -> 'Spec':
        """The linear property that `load_vnnlib` read.

        Raises:
            ValueError: The property is not linear or is over several
                networks (its 'format' says so), or it has no 'pairs'.
        """
        if result.get('format') in ('nonlinear', 'relational') or 'pairs' not in result:
            raise ValueError(
                f"A Spec is a linear property of one network, and this one has the format "
                f"{result.get('format')!r}. Pass what load_vnnlib returned to n2v.verify")
        def region(pair):
            outward = pair.get('outward')
            return InputRegion(pair['lb'], pair['ub'], pair['prop'], None if outward is None else region(outward))
        return cls(tuple(map(region, result['pairs'])), result.get('assertions'), result.get('tensors'))


def in_unsafe_region(y, groups: List[List[HalfSpace]], tol: float = 0.0) -> bool:
    """Whether the output `y` lies in the unsafe set `groups`.

    Args:
        y: one output, of any shape with as many entries as the HalfSpaces
            have columns
        groups: the unsafe set, as `unsafe_groups` returns it
        tol: a row holds when G[i] @ y <= g[i] + tol, and a strict row when
            G[i] @ y < g[i] + tol. The default 0 is the output tolerance
            of the VNN-COMP 2026 grader.

    Raises:
        ValueError: `groups` is empty, or `y` has another number of entries
    """
    if len(groups) == 0:
        raise ValueError("in_unsafe_region: an empty list of groups names no region")
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    return all(any(hs.contains(y, tol=tol) for hs in group) for group in groups)

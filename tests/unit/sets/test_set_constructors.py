"""Unit tests of what the constructors of the sound set types share.

Every sound set derives from ReachableSet. Its public constructor checks the
caller's arrays and stores float64 copies. The private constructor _trusted
stores the arrays it is given. Each type names its center and its generators
in the shape of one point of the set. One test reads the rounding radius
that an operation leaves, and one that an affine map and a change of shape
keep the predicate system of a star.
"""


import numpy as np
import pytest

from n2v.sets import Box, GraphStar, ImageStar, ImageZono, ReachableSet, Star, Zono

_H, _W, _C = 2, 1, 2
_NODES, _FEATURES = 2, 2


def _arrays(name, dtype=np.float64):
    """The arrays of one small set of each type, in the order of its public
    constructor, as new arrays of `dtype`."""
    rng = np.random.default_rng(3)
    V = rng.integers(-4, 5, size=(4, 3)) / 2.0
    C = np.array([[1.0, -0.5]])
    d = np.array([[0.75]])
    lb, ub = -np.ones((2, 1)), np.ones((2, 1))
    arrays = {"Box": [V[:, :1] - 1.0, V[:, :1] + 0.5],
              "Zono": [V[:, :1], V[:, 1:]],
              "ImageZono": [V[:, :1], V[:, 1:]],
              "Star": [V, C, d, lb, ub],
              "ImageStar": [V.reshape(_H, _W, _C, 3), C, d, lb, ub],
              "GraphStar": [V.reshape(_NODES, _FEATURES, 3), C, d, lb, ub]}[name]
    return [np.array(a, dtype=dtype) for a in arrays]


def _build(name, arrays):
    if name == "ImageZono":
        center, generators = arrays
        return ImageZono(center.reshape(_H, _W, _C), generators.reshape(_H, _W, _C, -1))
    return {"Box": Box, "Zono": Zono, "Star": Star, "ImageStar": ImageStar,
            "GraphStar": GraphStar}[name](*arrays)


def _point(name):
    """The shape of one point of the small set of each type."""
    if name.startswith("Image"):
        return (_H, _W, _C)
    return (_NODES, _FEATURES) if name == "GraphStar" else (4,)


def _stored(name, s):
    """The arrays a set stores, in the order of `_arrays`."""
    if name == "Box":
        return [s.lb, s.ub]
    if name in ("Zono", "ImageZono"):
        return [s.center.reshape(-1, 1), s.generators.reshape(s.dim, -1)]
    return [s.V, s.C, s.d, s.predicate_lb, s.predicate_ub]


_TYPES = ["Box", "Zono", "ImageZono", "Star", "ImageStar", "GraphStar"]


@pytest.mark.parametrize("name", _TYPES)
def test_every_sound_set_is_a_reachable_set(name):
    """Each sound set type derives from the base class, and the base class
    itself cannot be built."""
    assert isinstance(_build(name, _arrays(name)), ReachableSet)
    with pytest.raises(TypeError):
        ReachableSet()


@pytest.mark.parametrize("name", _TYPES)
def test_public_constructor_stores_float64_copies(name):
    """Given float32 arrays, the set stores float64 arrays with the same
    numbers, and it does not change when the caller overwrites the arrays
    afterwards. Catches an array kept by reference and a type kept as
    given."""
    given = _arrays(name, np.float32)
    s = _build(name, given)
    before = [a.copy() for a in _stored(name, s)]
    for stored, array in zip(before, given):
        assert stored.dtype == np.float64
        assert np.array_equal(stored.ravel(), array.ravel())
        array.fill(7.0)
    for stored, kept in zip(_stored(name, s), before):
        assert np.array_equal(stored, kept), "the set changed with the caller's array"


@pytest.mark.parametrize("name", _TYPES)
def test_public_constructor_refuses_nan(name):
    """A NaN in any array states no set: ValueError, whichever array holds
    it."""
    for position in range(len(_arrays(name))):
        arrays = _arrays(name)
        arrays[position].flat[0] = np.nan
        with pytest.raises(ValueError):
            _build(name, arrays)


@pytest.mark.parametrize("name", _TYPES)
def test_center_and_generators_have_the_shape_of_a_point(name):
    """`center` has the shape of one point of the set and `generators` that
    shape with one more axis, which `num_generators` counts; their numbers
    are the stored ones. Catches a column where a vector is due and the
    center left among the generators."""
    arrays = _arrays(name)
    s = _build(name, arrays)
    point = _point(name)
    assert s.center.shape == point
    assert s.generators.shape == point + (s.num_generators,)
    if name == "Box":
        lb, ub = (a.ravel() for a in arrays)
        assert np.array_equal(s.center, (lb + ub) / 2)
        assert np.array_equal(s.generators, np.diag((ub - lb) / 2))
    else:
        both = np.concatenate([s.center[..., None], s.generators], axis=-1)
        given = arrays[0] if "Star" in name else np.hstack(arrays[:2])
        assert np.array_equal(both.reshape(4, -1), given.reshape(4, -1))


def test_a_set_from_the_public_constructor_has_radius_zero():
    """A set a user builds carries a rounding radius of zero, one number per
    entry in the shape of a point; a box carries none."""
    for name in ("Zono", "ImageZono", "Star", "ImageStar", "GraphStar"):
        s = _build(name, _arrays(name))
        assert s.rounding_radius.shape == s.center.shape
        assert not s.rounding_radius.any()
    assert not hasattr(_build("Box", _arrays("Box")), "rounding_radius")


@pytest.mark.parametrize("name", _TYPES)
def test_trusted_constructor_stores_the_arrays_it_is_given(name):
    """`_trusted` keeps the very arrays it gets, and it requires the rounding
    radius by keyword. Catches a copy on the
    path of the kernels and a default that would let a caller drop the
    radius."""
    arrays = _arrays(name)
    cls = type(_build(name, _arrays(name)))
    sizes = [_H, _W, _C] if name == "ImageZono" else []
    extra = {}
    if name != "Box":
        extra["rounding_radius"] = np.zeros(_point(name))
    s = cls._trusted(*arrays, *sizes, **extra)
    assert all(np.shares_memory(stored, array) for stored, array in zip(_stored(name, s), arrays))
    assert s.center.shape == _point(name)
    for missing in extra:
        with pytest.raises(TypeError):
            cls._trusted(*arrays, *sizes, **{k: v for k, v in extra.items() if k != missing})


@pytest.mark.parametrize("name", ["Zono", "ImageZono", "Star", "ImageStar", "GraphStar"])
def test_an_operation_gives_one_rounding_radius_per_entry(name):
    """After an affine map a set carries one rounding radius per entry of its
    points: finite, never negative, in the shape of a point. A map that only
    moves entries around adds nothing to it."""
    s = _build(name, _arrays(name))
    rng = np.random.default_rng(5)
    if name == "ImageStar":
        mapped = s.affine_map(rng.uniform(0.5, 1.5, 4), rng.uniform(-1, 1, 4))
        moved = s.affine_map(np.ones(4))
    else:
        mapped = s.affine_map(rng.uniform(-1, 1, (4, 4)), rng.uniform(-1, 1, 4))
        moved = s.affine_map(np.eye(4)[[2, 0, 3, 1]])
    for out in (mapped, moved):
        assert out.rounding_radius.shape == out.center.shape
        assert np.all(np.isfinite(out.rounding_radius)) and np.all(out.rounding_radius >= 0)
    assert mapped.rounding_radius.any()
    assert not moved.rounding_radius.any()


def _a_star_and_an_image_star():
    return _build("Star", _arrays("Star")), _build("ImageStar", _arrays("ImageStar"))


def test_an_affine_map_and_a_change_of_shape_keep_the_predicate_system():
    """An affine map and a change between a star and an image star leave the
    predicate variables, their rows and their box as they are: the result is
    written over the predicate system of the set it came from."""
    star, image = _a_star_and_an_image_star()
    rng = np.random.default_rng(7)
    kept = {
        "Star.affine_map": (star, star.affine_map(rng.uniform(-1, 1, (3, 4)), rng.uniform(-1, 1, 3))),
        "ImageStar._from_star": (star, ImageStar._from_star(star, _H, _W, _C)),
        "ImageStar.affine_map by factors": (image, image.affine_map(rng.uniform(0.5, 1.5, 4))),
        "ImageStar.affine_map by a matrix": (image, image.affine_map(rng.uniform(-1, 1, (4, 4)))),
        "ImageStar.to_star": (image, image.to_star()),
        "ImageStar.flatten_to_star": (image, image.flatten_to_star()),
    }
    for what, (before, after) in kept.items():
        for name in ("C", "d", "predicate_lb", "predicate_ub"):
            np.testing.assert_array_equal(getattr(after, name), getattr(before, name), err_msg=f"{what}, {name}")

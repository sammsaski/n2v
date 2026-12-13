"""Tests for layer operations."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from n2v.sets import Star, Zono, Box, ImageStar, ImageZono, Hexatope, Octatope
from n2v.nn.layer_ops import (
    linear_reach, relu_reach, conv2d_reach,
    maxpool2d_reach, avgpool2d_reach, flatten_reach
)
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.errors import ModelError, UnsupportedError

class TestMaxPool2DReach:
    """Tests for MaxPool2D layer reachability."""

    def test_maxpool2d_star_exact(self, simple_image_star):
        """Test MaxPool2D exact method."""
        layer = nn.MaxPool2d(2, 2)

        result = maxpool2d_reach.maxpool2d_star_exact(
            layer, [simple_image_star],
            NodeInputs(), RuleOptions()
        )

        assert len(result) >= 1  # May split
        assert result[0].height == 2  # 4 -> 2
        assert result[0].width == 2
        for star in result:
            pytest.assert_image_star_valid(star)

    def test_maxpool2d_star_approx(self, simple_image_star):
        """Test MaxPool2D approximate method."""
        layer = nn.MaxPool2d(2, 2)

        result = maxpool2d_reach.maxpool2d_star_approx(
            layer, [simple_image_star],
            NodeInputs(), RuleOptions()
        )

        # Approx doesn't split
        assert len(result) == 1
        assert result[0].height == 2
        assert result[0].width == 2

    def test_maxpool2d_zono(self, simple_image_zono):
        """Test MaxPool2D with ImageZono."""
        layer = nn.MaxPool2d(2, 2)

        result = maxpool2d_reach.maxpool2d_zono_approx(layer, [simple_image_zono],
                                                       NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].height == 2
        assert result[0].width == 2


# A (C, H, W) = (2, 3, 4) image, stored (3, 4, 2), every pixel over its own
# interval.
_H, _W, _C = 3, 4, 2


def _image(kind):
    lb = np.arange(_H * _W * _C, dtype=np.float64).reshape(_H, _W, _C)
    if kind == "ImageStar":
        return ImageStar.from_bounds(lb, lb + 0.5, shape=(_H, _W, _C))
    return ImageZono.from_bounds(lb, lb + 0.5, shape=(_H, _W, _C))


_MAXPOOL_KERNELS = {
    "star_exact": ("ImageStar", maxpool2d_reach.maxpool2d_star_exact),
    "star_approx": ("ImageStar", maxpool2d_reach.maxpool2d_star_approx),
    "zono_approx": ("ImageZono", maxpool2d_reach.maxpool2d_zono_approx),
}

# Pools that torch refuses on a 3 by 4 image: padding above half the kernel
# (also under ceil mode), and windows that leave no output.
_POOLS_WITHOUT_OUTPUT = {
    "k2-s1-p2": dict(kernel_size=2, stride=1, padding=2),
    "k3-s1-p2": dict(kernel_size=3, stride=1, padding=2),
    "k5-s1": dict(kernel_size=5, stride=1),
    "k4-s1": dict(kernel_size=4, stride=1),
    "k5": dict(kernel_size=5),
    "k2-s1-p2-ceil": dict(kernel_size=2, stride=1, padding=2, ceil_mode=True),
}

_POOLS_WITH_OUTPUT = {
    "k2-p1": dict(kernel_size=2, padding=1),
    "k3-s1-p1": dict(kernel_size=3, stride=1, padding=1),
    # In ceil mode a last window along the height would start in the padding;
    # torch leaves it out, so the output is 2 by 3, as in floor mode.
    "k2-s2-p1-ceil": dict(kernel_size=2, stride=2, padding=1, ceil_mode=True),
}


@pytest.mark.parametrize("pool", sorted(_POOLS_WITHOUT_OUTPUT))
@pytest.mark.parametrize("kernel", sorted(_MAXPOOL_KERNELS))
def test_maxpool_kernels_refuse_a_pool_that_does_not_fit_the_image(kernel, pool):
    """API unit test: a MaxPool2d that torch cannot apply to the image (its
    padding is more than half its kernel, or it leaves no window) is refused
    by each kernel, on a direct call, with ModelError naming the layer and
    the image size; not answered with an empty image, and not with numpy's
    or torch's own error."""
    kind, rule = _MAXPOOL_KERNELS[kernel]
    layer = nn.MaxPool2d(**_POOLS_WITHOUT_OUTPUT[pool])
    with pytest.raises(ModelError, match=r"MaxPool2d.*height 3 and width 4"):
        rule(layer, [_image(kind)], NodeInputs(), RuleOptions())


@pytest.mark.parametrize("pool", sorted(_POOLS_WITH_OUTPUT))
@pytest.mark.parametrize("kernel", sorted(_MAXPOOL_KERNELS))
def test_maxpool_kernels_answer_a_padded_pool_that_fits_the_image(kernel, pool):
    """API unit test: the neighbors of the refused pools that torch answers
    (padding at most half the kernel) are answered with torch's output
    height and width."""
    kind, rule = _MAXPOOL_KERNELS[kernel]
    layer = nn.MaxPool2d(**_POOLS_WITH_OUTPUT[pool])
    with torch.no_grad():
        shape = layer(torch.zeros(1, _C, _H, _W)).shape[2:]
    out = rule(layer, [_image(kind)], NodeInputs(), RuleOptions())
    assert out and all((s.height, s.width) == tuple(shape) for s in out)


def test_maxpool_ceil_pool_whose_one_window_is_partial():
    """API unit test: MaxPool2d(5, ceil_mode=True) on a 3 by 4 image has one
    window, which only ceil mode adds (torch's output is 1 by 1; in floor
    mode no window fits). The zonotope kernel answers torch's shape; the
    star kernels, which build floor-mode windows only, refuse with
    NotImplementedError, not with torch's error from a floor-mode probe."""
    layer = nn.MaxPool2d(5, ceil_mode=True)
    out = maxpool2d_reach.maxpool2d_zono_approx(layer, [_image("ImageZono")], NodeInputs(),
                                                RuleOptions())
    assert [(s.height, s.width) for s in out] == [(1, 1)]
    for rule in (maxpool2d_reach.maxpool2d_star_exact, maxpool2d_reach.maxpool2d_star_approx):
        with pytest.raises(NotImplementedError, match="ceil_mode"):
            rule(layer, [_image("ImageStar")], NodeInputs(), RuleOptions())


def _flat(kind):
    lb = np.arange(_H * _W * _C, dtype=np.float64).reshape(-1, 1)
    return (Star if kind == "Star" else Zono).from_bounds(lb, lb + 0.5)


_NOT_THE_RULES_SETS = {
    "star_exact-Star": ("star_exact", ["Star"]),
    "star_exact-ImageStar,Star": ("star_exact", ["ImageStar", "Star"]),
    "star_approx-Star": ("star_approx", ["Star"]),
    "star_approx-ImageStar,Star": ("star_approx", ["ImageStar", "Star"]),
    "zono_approx-Zono": ("zono_approx", ["Zono"]),
    "zono_approx-ImageZono,Zono": ("zono_approx", ["ImageZono", "Zono"]),
    "zono_approx-ImageZono,ImageStar": ("zono_approx", ["ImageZono", "ImageStar"]),
}


@pytest.mark.parametrize("case", sorted(_NOT_THE_RULES_SETS))
def test_maxpool_kernels_refuse_a_set_of_another_class(case):
    """API unit test: each kernel answers its own image set class only (the
    star rules ImageStar, the zonotope rule ImageZono). A flat Star or Zono
    carries no image shape on which to place the windows, and a list that
    holds a set of another class anywhere is refused before any set is
    answered: UnsupportedError, not a TypeError or an AttributeError from
    an attribute the set does not have."""
    kernel, kinds = _NOT_THE_RULES_SETS[case]
    rule = _MAXPOOL_KERNELS[kernel][1]
    sets = [_image(kind) if kind.startswith("Image") else _flat(kind) for kind in kinds]
    with pytest.raises(UnsupportedError, match="MaxPool2d"):
        rule(nn.MaxPool2d(2), sets, NodeInputs(), RuleOptions())


@pytest.mark.parametrize("kernel", sorted(_MAXPOOL_KERNELS))
def test_maxpool_kernels_answer_an_image_of_no_channel(kernel):
    """API unit test: an image set of height 2, width 4 and no channel (a set
    of dimension 0) is answered with one set of no channel of the pooled
    height and width, 1 by 2 under MaxPool2d(2), not refused and not
    dropped."""
    kind, rule = _MAXPOOL_KERNELS[kernel]
    if kind == "ImageStar":
        image = ImageStar(np.zeros((2, 4, 0, 1)), np.zeros((0, 0)), np.zeros((0, 1)))
    else:
        image = ImageZono(np.zeros((2, 4, 0)), np.zeros((2, 4, 0, 0)))
    out = rule(nn.MaxPool2d(2), [image], NodeInputs(), RuleOptions())
    assert [(s.height, s.width, s.num_channels, s.dim) for s in out] == [(1, 2, 0, 0)]


def test_maxpool_exact_rule_refuses_a_solver_name_that_is_no_solver():
    """API unit test: the exact star rule, called directly, refuses an LP
    solver name that names no solver with ValueError, as its docstring
    states, although none of its steps passes the name to an LP."""
    with pytest.raises(ValueError, match="no-such-solver"):
        maxpool2d_reach.maxpool2d_star_exact(nn.MaxPool2d(2), [_image("ImageStar")], NodeInputs(),
                                             RuleOptions(lp_solver="no-such-solver"))

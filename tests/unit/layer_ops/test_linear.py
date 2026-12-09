"""Tests for layer operations."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from n2v.errors import UnsupportedError
from n2v.sets import Star, Zono, Box, ImageStar, ImageZono, Hexatope, Octatope
from n2v.nn.layer_ops import (
    linear_reach, relu_reach, conv2d_reach,
    maxpool2d_reach, avgpool2d_reach, flatten_reach
)
from n2v.reachability.rule import NodeInputs, RuleOptions


def _image_set(kind, height, width, channels):
    """An ImageStar or ImageZono of the given (height, width, channels) over
    [-1/2, 1/2] in every entry."""
    lo = np.full((height, width, channels), -0.5)
    cls = ImageStar if kind == "ImageStar" else ImageZono
    return cls.from_bounds(lo, -lo, height, width, channels)


_FLAT_RULES = {
    "Star": (Star, linear_reach.linear_star_exact),
    "Zono": (Zono, linear_reach.linear_zono_exact),
    "Box": (Box, linear_reach.linear_box_approx),
    "Hexatope": (Hexatope, linear_reach.linear_hexatope_exact),
    "Octatope": (Octatope, linear_reach.linear_octatope_exact),
}

class TestLinearReach:
    """Tests for Linear layer reachability."""

    def test_linear_star(self, simple_star):
        """Test Linear layer with Star."""
        layer = nn.Linear(3, 2)
        layer.eval()

        result = linear_reach.linear_star_exact(layer, [simple_star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].dim == 2
        pytest.assert_star_valid(result[0])

    def test_linear_zono(self, simple_zono):
        """Test Linear layer with Zono."""
        layer = nn.Linear(3, 2)
        layer.eval()

        result = linear_reach.linear_zono_exact(layer, [simple_zono], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].dim == 2
        pytest.assert_zono_valid(result[0])

    def test_linear_box(self, simple_box):
        """Test Linear layer with Box."""
        layer = nn.Linear(3, 2)
        layer.eval()

        result = linear_reach.linear_box_approx(layer, [simple_box], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].dim == 2

    def test_linear_preserves_exactness(self):
        """Test that Linear is exact (no over-approximation)."""
        layer = nn.Linear(2, 2)
        # Set to identity + constant
        with torch.no_grad():
            layer.weight.data = torch.eye(2)
            layer.bias.data = torch.ones(2)

        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        result = linear_reach.linear_star_exact(layer, [star], NodeInputs(), RuleOptions())[0]

        # Expected: [0, 1] + 1 = [1, 2]
        result.estimate_ranges()
        np.testing.assert_allclose(result.state_lb, np.array([[1.0], [1.0]]), atol=1e-5)
        np.testing.assert_allclose(result.state_ub, np.array([[2.0], [2.0]]), atol=1e-5)

    def test_linear_hexatope(self, simple_hexatope):
        """Test Linear layer with Hexatope."""
        layer = nn.Linear(3, 2)
        layer.eval()

        result = linear_reach.linear_hexatope_exact(layer, [simple_hexatope], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].dim == 2
        pytest.assert_hexatope_valid(result[0])

    def test_linear_hexatope_identity(self):
        """Test Linear layer with Hexatope using identity transformation."""
        layer = nn.Linear(3, 3)
        with torch.no_grad():
            layer.weight.data = torch.eye(3)
            layer.bias.data = torch.zeros(3)

        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        hexatope = Hexatope.from_bounds(lb, ub)

        result = linear_reach.linear_hexatope_exact(layer, [hexatope], NodeInputs(), RuleOptions())[0]

        # Identity should preserve bounds
        result_lb, result_ub = result.get_bounds(solver='lp')
        np.testing.assert_allclose(result_lb, lb, atol=1e-5)
        np.testing.assert_allclose(result_ub, ub, atol=1e-5)

    def test_linear_hexatope_dimension_change(self):
        """Test Linear layer with Hexatope changing dimensions."""
        layer = nn.Linear(3, 2)
        with torch.no_grad():
            # Simple projection: output = [x0, x1]
            layer.weight.data = torch.tensor([[1.0, 0.0, 0.0],
                                              [0.0, 1.0, 0.0]])
            layer.bias.data = torch.zeros(2)

        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [2.0], [3.0]])
        hexatope = Hexatope.from_bounds(lb, ub)

        result = linear_reach.linear_hexatope_exact(layer, [hexatope], NodeInputs(), RuleOptions())[0]

        assert result.dim == 2
        result_lb, result_ub = result.get_bounds(solver='lp')
        np.testing.assert_allclose(result_lb, np.array([[0.0], [1.0]]), atol=1e-5)
        np.testing.assert_allclose(result_ub, np.array([[1.0], [2.0]]), atol=1e-5)

    def test_linear_octatope(self, simple_octatope):
        """Test Linear layer with Octatope."""
        layer = nn.Linear(3, 2)
        layer.eval()

        result = linear_reach.linear_octatope_exact(layer, [simple_octatope], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].dim == 2
        pytest.assert_octatope_valid(result[0])

    def test_linear_octatope_identity(self):
        """Test Linear layer with Octatope using identity transformation."""
        layer = nn.Linear(3, 3)
        with torch.no_grad():
            layer.weight.data = torch.eye(3)
            layer.bias.data = torch.zeros(3)

        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        result = linear_reach.linear_octatope_exact(layer, [octatope], NodeInputs(), RuleOptions())[0]

        # Identity should preserve bounds
        result_lb, result_ub = result.get_bounds(solver='lp')
        np.testing.assert_allclose(result_lb, lb, atol=1e-5)
        np.testing.assert_allclose(result_ub, ub, atol=1e-5)

    def test_linear_octatope_dimension_change(self):
        """Test Linear layer with Octatope changing dimensions."""
        layer = nn.Linear(3, 2)
        with torch.no_grad():
            # Simple projection: output = [x0, x1]
            layer.weight.data = torch.tensor([[1.0, 0.0, 0.0],
                                              [0.0, 1.0, 0.0]])
            layer.bias.data = torch.zeros(2)

        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [2.0], [3.0]])
        octatope = Octatope.from_bounds(lb, ub)

        result = linear_reach.linear_octatope_exact(layer, [octatope], NodeInputs(), RuleOptions())[0]

        assert result.dim == 2
        result_lb, result_ub = result.get_bounds(solver='lp')
        np.testing.assert_allclose(result_lb, np.array([[0.0], [1.0]]), atol=1e-5)
        np.testing.assert_allclose(result_ub, np.array([[1.0], [2.0]]), atol=1e-5)

    def test_linear_octatope_with_bias(self):
        """Test Linear layer with Octatope including bias translation."""
        layer = nn.Linear(2, 2)
        with torch.no_grad():
            layer.weight.data = torch.eye(2)
            layer.bias.data = torch.tensor([1.0, 2.0])

        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        result = linear_reach.linear_octatope_exact(layer, [octatope], NodeInputs(), RuleOptions())[0]

        # Expected: [0, 1] + [1, 2] = [1, 2] to [2, 3]
        result_lb, result_ub = result.get_bounds(solver='lp')
        np.testing.assert_allclose(result_lb, np.array([[1.0], [2.0]]), atol=1e-5)
        np.testing.assert_allclose(result_ub, np.array([[2.0], [3.0]]), atol=1e-5)

    @pytest.mark.parametrize("rule,kind,image,features", [
        pytest.param(rule, kind, image, features,
                     id=f"{kind}-{'x'.join(map(str, image))}-Linear({features[0]},{features[1]})")
        for rule, kind, image, features in (
            ("linear_star_exact", "ImageStar", (3, 4, 2), (24, 24)),
            ("linear_star_exact", "ImageStar", (3, 4, 2), (4, 3)),
            ("linear_star_exact", "ImageStar", (1, 4, 1), (4, 4)),
            ("linear_zono_exact", "ImageZono", (3, 4, 2), (24, 24)),
            ("linear_zono_exact", "ImageZono", (3, 4, 2), (4, 3)),
            ("linear_zono_exact", "ImageZono", (1, 4, 1), (4, 3)))])
    def test_linear_rule_refuses_an_image_set(self, rule, kind, image, features):
        """API unit test (a refusal): a Linear rule called directly with an
        image set raises UnsupportedError, whatever the image's size. torch
        applies a Linear to the last axis of the (1, C, H, W) tensor, which
        no rule models: Linear(24, 24) over the whole stored vector is
        another function, Linear(4, 3) over the last axis has no rule, and
        the 1 x 4 x 1 image is refused as well. Catches a missing check and
        a refusal raised as another type, such as the set's ValueError."""
        layer = nn.Linear(*features)
        with pytest.raises(UnsupportedError):
            getattr(linear_reach, rule)(layer, [_image_set(kind, *image)],
                                        NodeInputs(), RuleOptions())

    def test_linear_rule_refuses_an_image_set_behind_a_flat_set(self):
        """API unit test (a refusal): the Star rule called directly with a
        list whose first set is a flat Star of 24 entries and whose second
        is an ImageStar of (height, width, channels) = (3, 4, 2) raises
        UnsupportedError under Linear(24, 24), as it does for the image set
        alone. Catches a check that reads only the first set of the list,
        which maps the image set as one vector in its stored order."""
        flat = Star.from_bounds(-np.ones((24, 1)), np.ones((24, 1)))
        with pytest.raises(UnsupportedError):
            linear_reach.linear_star_exact(
                nn.Linear(24, 24), [flat, _image_set("ImageStar", 3, 4, 2)],
                NodeInputs(), RuleOptions())

    @pytest.mark.parametrize("kind", sorted(_FLAT_RULES))
    @pytest.mark.parametrize("shape,features,refused", [
        # torch cannot apply the layer
        pytest.param((1, 2, 4), (8, 3), True, id="shape(1,2,4)-Linear(8,3)"),
        # applied to each of two rows
        pytest.param((1, 2, 4), (4, 3), True, id="shape(1,2,4)-Linear(4,3)"),
        # two rows, no batch axis
        pytest.param((2, 4), (4, 3), True, id="shape(2,4)-Linear(4,3)"),
        # one row: the map of the whole set
        pytest.param((1, 8), (8, 3), False, id="shape(1,8)-Linear(8,3)"),
    ])
    def test_linear_rule_reads_the_tracked_shape(self, kind, shape, features,
                                                 refused):
        """API unit test (a refusal and a shape): each Linear rule called
        directly with a flat set of 8 entries and the tracked shape of its
        tensor in node.shapes. A shape with more than one row over the last
        axis raises UnsupportedError: torch applies the layer to each row,
        or cannot apply it at all, and no rule maps row by row. A shape with
        one row is mapped as one vector, to a set of out_features entries.
        Catches a rule that ignores the shape (it answers Linear(8, 3) or
        raises the set's ValueError for Linear(4, 3)) and one that counts
        the rows without the first axis (it answers the (2, 4) shape)."""
        cls, rule = _FLAT_RULES[kind]
        lo, hi = -np.ones((8, 1)), np.ones((8, 1))
        input_set = cls(lo, hi) if cls is Box else cls.from_bounds(lo, hi)
        layer = nn.Linear(*features)
        node = NodeInputs(shapes=(shape,))
        if refused:
            with pytest.raises(UnsupportedError):
                rule(layer, [input_set], node, RuleOptions())
        else:
            (output,) = rule(layer, [input_set], node, RuleOptions())
            assert type(output) is cls and output.dim == features[1]

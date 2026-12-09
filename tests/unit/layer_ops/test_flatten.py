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

class TestFlattenReach:
    """Tests for Flatten layer reachability."""

    def test_flatten_star(self, simple_image_star):
        """Test Flatten with ImageStar."""
        layer = nn.Flatten()

        result = flatten_reach.flatten_star_exact(layer, [simple_image_star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert isinstance(result[0], Star)
        assert result[0].dim == 16  # 4*4*1
        pytest.assert_star_valid(result[0])

    def test_flatten_zono(self, simple_image_zono):
        """Test Flatten with ImageZono."""
        layer = nn.Flatten()

        result = flatten_reach.flatten_zono_exact(layer, [simple_image_zono], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert isinstance(result[0], Zono)
        assert result[0].dim == 16

    def test_a_list_whose_second_set_is_of_another_family_is_refused(
            self, simple_image_star, simple_image_zono):
        """Unit test of an API (a refusal): a direct call of the star rule on
        a list of an ImageStar and then an ImageZono raises UnsupportedError.
        Catches a check that reads only the first set of the list and passes
        the ImageZono on unflattened."""
        with pytest.raises(UnsupportedError):
            flatten_reach.flatten_star_exact(
                nn.Flatten(), [simple_image_star, simple_image_zono],
                NodeInputs(), RuleOptions())

    def test_an_image_zono_of_dimension_zero_gives_a_zono_of_dimension_zero(self):
        """Unit test of an API (a shape): the zonotope rule answers an
        ImageZono with no entry (height 0) with one flat Zono of dimension 0.
        Catches a rule or a set operation that refuses or drops an image of
        dimension 0."""
        image = ImageZono(np.zeros((0, 1)), np.zeros((0, 2)), 0, 3, 2)

        result = flatten_reach.flatten_zono_exact(nn.Flatten(), [image], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert type(result[0]) is Zono and result[0].dim == 0



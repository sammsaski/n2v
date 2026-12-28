"""
Load a VNN-LIB property file.

The text is read by `n2v.utils.vnnlib2`, which holds the format and the
meaning of a property. This module opens the file and checks that every
input region of a linear property is a box with finite ends.
"""

from typing import Dict

import numpy as np

from n2v.utils.vnnlib2 import VNNLibParseError, read_property


def load_vnnlib(property_file: str, outward: bool = True) -> Dict:
    """
    Load a VNN-LIB property file of version 1.0 or 2.0.

    Args:
        property_file: path of the property file
        outward: give the 'outward' entries below. Without them a proof
            covers the nearest float64 of each decimal only, and a large
            file is read in less than half the time.

    Returns:
        dict: For a linear property of one network:

        - 'pairs': one dict per input region with

          - 'lb', 'ub': the ends of the input box, flat float64 arrays
          - 'prop': the unsafe set of the region, a list of groups
            `{'Hg': HalfSpace}` or `{'Hg': [HalfSpace, ...]}`. An
            output is unsafe when it lies in every group, and it lies
            in a list when it lies in one of its HalfSpaces.
          - 'outward': the same three with every decimal rounded
            outward, which is what a proof has to cover. Only when the
            text is over real numbers and holds a decimal that is no
            float64 number. The three above hold the nearest float64.

        - 'lb', 'ub': the ends of the one region, or a list per region
        - 'prop': the unsafe set, only when every region has the same
        - 'assertions': the asserts as expression trees, when the
          stored rows can accept a point that the text rejects (see
          `n2v.utils.vnnlib2.evaluate_nonlinear`)

        - 'tensors': only for a property that needs more of a network than
          one output for one input: its declared 'inputs', 'outputs' and
          'hidden' nodes, 'inputs_read', whether the output rows end with a
          copy of the inputs, and 'output_size', the number of entries of
          the declared outputs (`n2v.utils.vnnlib2`)

        A property outside the linear form has 'format' equal to
        'nonlinear' and is stated by its 'assertions'. A property over
        several networks has 'format' equal to 'relational'. Both have
        their 'outward' beside 'lb' and 'ub'.

    Raises:
        VNNLibParseError: a ValueError, when the text cannot be stated or
            an input region is no box with finite ends
    """
    with open(property_file, 'r') as f:
        text = f.read()
    try:
        result = read_property(text, outward)
        if 'pairs' in result:
            _validate_pairs(result)
    except VNNLibParseError as error:
        raise VNNLibParseError(f'{property_file}: {error}') from None
    return result


def _validate_pairs(result: Dict) -> None:
    """Refuse an input region that is unbounded or empty."""
    for i, pair in enumerate(result['pairs']):
        lb, ub = pair['lb'], pair['ub']
        if not (np.isfinite(lb).all() and np.isfinite(ub).all()):
            bad = int(np.argmin(np.isfinite(lb) & np.isfinite(ub)))
            raise VNNLibParseError(
                f'input {bad} has no finite lower and upper bound in '
                f'region {i}'
            )
        if (lb > ub).any():
            bad = int(np.argmax(lb > ub))
            raise VNNLibParseError(
                f'input {bad} has the lower bound {lb[bad]} above the upper '
                f'bound {ub[bad]} in region {i}'
            )

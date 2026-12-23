"""Oracles the soundness and contract tests are checked against.

Nothing here calls an n2v kernel, solver wrapper or set method. The modules
import the set classes only to recognise them, read a computed set's stored
arrays (basis, constraint rows, predicate bounds, rounding radius) and decide
the question themselves, so a bug in n2v cannot agree with itself.
``rational.star`` reads a set through ``membership.rows`` and
``membership.radius``, so the exact oracle accepts the same seven set types.
Whether a true output is covered is asked of the stored set widened by its
rounding radius; whether a point of a computed set is a true output is asked
of the stored set alone.
The three oracles:

``rational``
    Piecewise-linear operations: the exact image of a polytope as a union of
    vertex-described pieces in ``fractions.Fraction``, and exact membership of
    a rational point in a computed star.
``interval_proof``
    Smooth operations: a containment proof by interval branch and bound, with
    the function enclosed by mpmath interval arithmetic.
``membership``
    Point replay: is a float point a member of a computed set, by one LP on
    the set's own rows. It reads every set type n2v returns:
    Star, ImageStar, Zono, ImageZono, Box, Hexatope (difference rows) and
    Octatope (UTVPI rows), and stays reliable on predicate
    boxes as narrow as the solver tolerance by solving in scaled variables
    and checking the solver's point itself.

Each module has a self-test that plants a bug in a correct enclosure and
watches the oracle reject it; an oracle that accepts everything is the one
failure these tests cannot afford.
"""

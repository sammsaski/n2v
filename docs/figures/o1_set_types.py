"""Draw one set and three ways to hold it: a star, a zonotope and a box. Written as o1_set_types.svg.

The set is a triangle: the inputs x of the box [-1, 1] x [-1, 1] with x1 >= x2, mapped by the first two rows of
the tiny network's W1 (the values z1, z2 of the first two hidden neurons before the ReLU). A star holds the
triangle exactly: the cut x1 >= x2 is one more row of its predicate. A zonotope cannot express the cut; the one
drawn is the image of the whole box. The box is the smallest box around the triangle, from the star's bounds.

Usage: python o1_set_types.py OUT_DIR
"""

import os
import sys

import numpy as np

import n2v

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "tutorial"))
from plotting import draw_box, draw_sets, new_axes, save  # noqa: E402
from tiny_network import tiny_network  # noqa: E402


def draw(out_dir, extension="svg"):
    w1 = tiny_network()[0].weight.detach().double().numpy()
    first_two = w1[:2]
    lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])

    # x1 >= x2 is the half-space -x1 + x2 <= 0.
    star = n2v.Star.from_bounds(lb, ub).intersect_half_space(np.array([[-1.0, 1.0]]), np.array([0.0]))
    star = star.affine_map(first_two)
    zono = n2v.Zono.from_bounds(lb, ub).affine_map(first_two)
    box_lb, box_ub = star.bounds()
    zono_lb, zono_ub = zono.bounds()
    print("star bounds:", box_lb, box_ub)
    print("zonotope bounds:", zono_lb, zono_ub)

    fig, ax = new_axes(xlabel="$z_1$", ylabel="$z_2$", figsize=(5.6, 4.4))
    draw_sets(ax, [zono.to_star()], "approx", label="a zonotope that holds it")
    draw_box(ax, box_lb, box_ub, "approx", label="the box of the set's bounds")
    draw_sets(ax, [star], "exact", label="the set, held exactly by a star")
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-2.0, 2.0)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_aspect("equal")
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 0, 1]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(1.02, 1.0),
              frameon=False, fontsize=9)
    path = save(fig, out_dir, "o1_set_types." + extension)
    print("wrote", path)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python o1_set_types.py OUT_DIR")
    draw(sys.argv[1])


if __name__ == "__main__":
    main()

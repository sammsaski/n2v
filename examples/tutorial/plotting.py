"""Drawing helpers shared by the tutorial steps and the figures of the docs.

One color per kind of set, so every figure reads the same way: blue for exact sets, orange for approximate sets,
aqua for probabilistic sets, red for the unsafe region and gray for input sets and sample points.
"""

import os

import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from n2v.sets.plot import star_vertices

COLORS = {
    "exact": "#257de0",
    "approx": "#f47230",
    "probabilistic": "#00b894",
    "unsafe": "#dc3c3d",
    "input": "#666666",
    "samples": "#666666",
}
TEXT = "#191919"
GRID = "#e4e4e4"

matplotlib.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": "#9c9c9c",
    "axes.labelcolor": TEXT,
    "axes.titlesize": 11,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "svg.hashsalt": "n2v",
    "figure.facecolor": "white",
})


def new_axes(title=None, xlabel="output 1", ylabel="output 2", figsize=(5.2, 4.2)):
    """Return a figure and one pair of axes with the common look."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def _tint(color, share=0.72):
    """Return `color` mixed with white, `share` of white."""
    red, green, blue = matplotlib.colors.to_rgb(color)
    return (red + (1 - red) * share, green + (1 - green) * share, blue + (1 - blue) * share)


def draw_sets(ax, sets, kind, label=None, projection=None):
    """Draw each two-dimensional set as a filled polygon in the color of its kind. Draw the larger set first.

    `sets` is a reach result or a list of star sets. `projection` names the two output entries to draw when the
    sets have more than two.
    """
    first = True
    for star in sets:
        vertices = star_vertices(star, projection=projection)
        if vertices is None or len(vertices) < 3:
            continue
        draw_polygon(ax, vertices, kind, label=label if first else None)
        first = False


def draw_polygon(ax, corners, kind, label=None):
    """Draw one polygon, given by its corners in order, filled in the color of its kind."""
    color = COLORS[kind]
    ax.add_patch(Polygon(corners, closed=True, facecolor=_tint(color), edgecolor=color, linewidth=1.2, label=label))
    ax.autoscale_view()


def draw_box(ax, lower, upper, kind, label=None, linestyle="--"):
    """Draw the box from `lower` to `upper` as an outline in the color of its kind."""
    corners = [(lower[0], lower[1]), (upper[0], lower[1]), (upper[0], upper[1]), (lower[0], upper[1])]
    ax.plot(*zip(*corners + [corners[0]]), color=COLORS[kind], linewidth=1.4, linestyle=linestyle, label=label)
    ax.autoscale_view()


def save(fig, directory, name):
    """Save the figure as `name` in `directory` and close it. An SVG file is written without a date, so it is
    the same file on every run."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    metadata = {"Date": None} if name.endswith(".svg") else None
    fig.savefig(path, bbox_inches="tight", dpi=160, metadata=metadata)
    plt.close(fig)
    return path

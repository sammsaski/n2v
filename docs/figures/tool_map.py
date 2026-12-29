"""Draw the map of n2v, the main figure of the README and of the site: tool_map.svg, and the table of its parts.

The figure takes the tiny network of the tutorial through the three kinds of analysis on the same input box. The sets,
the counterexample and the probabilistic box in it are computed by n2v when this script runs. Every name in it is a
link: a title opens its chapter of the site, a name in monospace or under a set symbol opens its source file.

PARTS is the one place where the parts of the tool are listed. The figure and the table are both written from it, and
tests/unit/test_docs_tool_map.py checks that every file and every name in it exists.

Usage: python tool_map.py OUT_DIR
The table goes to docs/_generated/tool_map.md and between the two comments in README.md that name this script.
"""

import os
import sys
from html import escape

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "examples", "tutorial"))
CODE = "https://github.com/sammsaski/n2v/blob/main/"
SITE = "https://sammsaski.github.io/n2v/"

BEGIN, END = "<!-- tool map: written by docs/figures/tool_map.py -->", "<!-- end of the tool map -->"

# key: (name in the figure, public name or None, source, chapter of the site, what it is)
PARTS = {
    "Network and specification": {
        "model": ("PyTorch module", "n2v.NeuralNetwork", "n2v/nn/neural_network.py", "overview/neural-networks", "Wraps a PyTorch module as a graph of layers"),
        "onnx": ("ONNX file", "n2v.utils.load_onnx", "n2v/utils/model_loader.py", "reference/onnx-and-vnnlib-support", "Loads an ONNX file and compares it with ONNX Runtime"),
        "gnn": ("graph network", "n2v.nn.GraphNeuralNetwork", "n2v/nn/graph_neural_network.py", "overview/graph-neural-networks", "Graph layers GCN, SAGE and GINE, also from PyTorch Geometric"),
        "vnnlib": ("VNN-LIB file", "n2v.load_vnnlib", "n2v/utils/load_vnnlib.py", "overview/specifications", "Reads VNN-LIB 1.0 and 2.0"),
        "spec": ("box and half-spaces", "n2v.Spec", "n2v/specs/types.py", "overview/specifications", "Input region and unsafe outputs, built in code"),
    },
    "Search for a counterexample": {
        "verify": ("n2v.verify", "n2v.verify", "n2v/_api/verify.py", "overview/from-sets-to-a-verdict", "Runs the stages in order until one decides"),
        "falsify": ("n2v.falsify", "n2v.falsify", "n2v/_api/verify.py", "overview/falsification", "Runs the search alone. A counterexample is checked once more on the network"),
        "falsifyconfig": ("FalsifyConfig", "n2v.FalsifyConfig", "n2v/utils/falsify.py", "how-to/verification/search-for-a-counterexample", "The attacks (random, PGD, APGD, Square), their budget and their order"),
    },
    "Compute a set that holds every output": {
        "reach": ("n2v.reach", "n2v.reach", "n2v/nn/reach.py", "overview/reachability", "Maps the input set through the network, one rule per layer, exact or approximate"),
        "reachconfig": ("ReachConfig", "n2v.ReachConfig", "n2v/nn/reach.py", "reference/settings", "Method, method per layer, relaxation, LP solver"),
        "support": ("check_support", "n2v.check_support", "n2v/_api/support.py", "reference/layer-support", "Lists the rule of every layer without a run"),
        "star": ("Star", "n2v.Star", "n2v/sets/star.py", "overview/set-representations", "Affine image of a polytope. Exact for piecewise-linear networks"),
        "imagestar": ("ImageStar", "n2v.ImageStar", "n2v/sets/image_star.py", "overview/set-representations", "Star whose points are images, for convolutional networks"),
        "zono": ("Zono", "n2v.Zono", "n2v/sets/zono.py", "overview/set-representations", "Affine image of a cube"),
        "imagezono": ("ImageZono", "n2v.ImageZono", "n2v/sets/image_zono.py", "overview/set-representations", "Zonotope whose points are images"),
        "box": ("Box", "n2v.Box", "n2v/sets/box.py", "overview/set-representations", "Lower and upper bound per entry"),
        "hexatope": ("Hexatope", "n2v.Hexatope", "n2v/sets/hexatope.py", "overview/set-representations", "Affine image of a set cut out by difference constraints"),
        "octatope": ("Octatope", "n2v.Octatope", "n2v/sets/octatope.py", "overview/set-representations", "Like the hexatope, with sums and differences of two variables"),
        "graphstar": ("GraphStar", "n2v.GraphStar", "n2v/sets/graph_star.py", "overview/graph-neural-networks", "Star over the node features of a graph"),
        "rules": ("layer rules", None, "n2v/reachability/registry.py", "reference/layer-support", "The table of rules: layer, set type, method"),
        "lp": ("linear programs", "n2v.utils.solve_lp", "n2v/utils/lpsolver.py", "how-to/performance/choose-an-lp-solver", "One interface to HiGHS and the solvers of CVXPY"),
        "cones": ("cone programs", None, "n2v/utils/predicate_cone.py", "overview/cone-linear-programs", "Linear programs with only the variables that an output depends on"),
        "certificate": ("checked bounds", None, "n2v/utils/ns_certificate.py", "overview/what-a-result-means", "Bounds from LP multipliers that hold in exact arithmetic"),
        "split": ("splits", None, "n2v/refine/decide.py", "overview/proofs-by-splits", "The method 'split' of n2v.verify. Cuts the input box or the activations until linear bounds decide every part"),
        "backward": ("backward bounds", None, "n2v/sets/implicit_star.py", "overview/from-sets-to-a-verdict", "The method 'backward' of n2v.verify. Bounds the property from the last layer to the first, also through attention"),
        "loop": ("NNCS", "n2v.nncs.NNCS", "n2v/nncs/closed_loop.py", "overview/control-systems", "A network that steers a linear or nonlinear plant: simulate, reach and verify over many steps"),
    },
    "Bound the outputs of random inputs": {
        "conformal": ("n2v.conformal_reach", "n2v.conformal_reach", "n2v/probabilistic/conformal_reach.py", "overview/probabilistic-reachability", "Surrogate and conformal calibration. Returns a box"),
        "flow": ("n2v.flow_reach", "n2v.flow_reach", "n2v/probabilistic/flow/reach.py", "how-to/probabilistic/bound-a-black-box-model", "A learned flow and conformal calibration. Returns a set that need not be convex"),
        "surrogates": ("surrogates", None, "n2v/probabilistic/surrogates/clipping_block.py", "how-to/probabilistic/choose-the-surrogate-and-the-sample-sizes", "Mean of the samples, or projection on their convex hull"),
        "calibration": ("calibration", "n2v.probabilistic.conformal.conformal_inference", "n2v/probabilistic/conformal.py", "overview/probabilistic-reachability", "Scores, threshold and confidence"),
        "rare": ("rare events", None, "n2v/probabilistic/flow/amls_bounded.py", None, "Adaptive multilevel splitting for small probabilities on a flow set"),
    },
    "Results": {
        "verifyresult": ("VerifyResult", "n2v.VerifyResult", "n2v/results.py", "overview/what-a-result-means", "Verdict, counterexample, reason and one record per stage"),
        "reachresult": ("ReachResult", "n2v.ReachResult", "n2v/results.py", "how-to/reachability/read-the-record-of-a-run", "Output sets, their bounds and the rule that ran at every layer"),
        "probbox": ("ProbabilisticBox", "n2v.ProbabilisticBox", "n2v/sets/probabilistic_box.py", "overview/probabilistic-reachability", "Box with its coverage and confidence"),
        "probset": ("ProbabilisticSet", "n2v.ProbabilisticSet", "n2v/probabilistic/flow/sets.py", "overview/probabilistic-reachability", "Set of a learned flow with its coverage and confidence"),
    },
}
PART = {key: part for group in PARTS.values() for key, part in group.items()}
CHAPTERS = {"Search for a counterexample": "overview/falsification", "Compute a set that holds every output": "overview/reachability",
            "Bound the outputs of random inputs": "overview/probabilistic-reachability"}

EXACT, APPROX, PROBABILISTIC, UNSAFE = "#257de0", "#f47230", "#00a383", "#dc3c3d"  # the colors of the other figures
INK, SOFT, LINE, GROUND = "#1c2430", "#566173", "#b9c1cc", "#f5f7fa"
WIDTH, HEIGHT = 1200, 834
# One window of the output plane for the three pictures: output 1 and output 2 of the tiny network
WINDOW = (-2.2, 5.0, -2.6, 2.9)
UNSAFE_SEARCH, UNSAFE_PROOF = 2.0, 3.5


def geometry():
    """What the three pictures show, computed by n2v on the box [-1, 1] x [-1, 1]."""
    import n2v
    from n2v.sets.plot import star_vertices
    from tiny_network import tiny_network

    model, lower, upper = tiny_network(), np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    unsafe = lambda c: n2v.Spec.from_box(lower, upper, n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-c])))
    start = n2v.Star.from_bounds(lower, upper)
    found, proved = n2v.verify(model, unsafe(UNSAFE_SEARCH)), n2v.verify(model, unsafe(UNSAFE_PROOF))
    if (found.verdict, proved.verdict) != ("SAT", "UNSAT"):
        raise SystemExit(f"the figure shows SAT and UNSAT, n2v answers {found.verdict} and {proved.verdict}")
    inputs = np.random.default_rng(3).uniform(lower, upper, size=(170, 2)).astype(np.float32)
    with torch.no_grad():
        samples = model(torch.as_tensor(inputs)).numpy()
    box = n2v.reach(model, n2v.Box(lower, upper), "conformal", config=n2v.ConformalReachConfig(m=1000, epsilon=0.01, seed=0))
    return {"exact": [star_vertices(s) for s in n2v.reach(model, start, "exact")],
            "approx": [star_vertices(s) for s in n2v.reach(model, start, "approx")],
            "samples": samples, "counterexample": np.asarray(found.counterexample.y).ravel(), "box": box.bounds()}


# Widths of Helvetica and Arial in 1/1000 of the size, for the lines under the names
WIDTHS = {" ": 278, "-": 333, "i": 222, "j": 222, "l": 222, "f": 278, "t": 278, "r": 333, "m": 833, "w": 722, "c": 500, "k": 500, "s": 500, "v": 500,
          "x": 500, "y": 500, "z": 500, "I": 278, "L": 556, "M": 833, "P": 667, "T": 611, "V": 667, "B": 667, "N": 722, "O": 778, "X": 667}


def link(address, body):
    """A link. A chapter opens in the same tab, a source file in a new one."""
    return f'<a href="{escape(address)}" target="{"_top" if address.startswith(SITE) else "_blank"}">{body}</a>'


def text(x, y, content, size=13, color=INK, weight="normal", mono=False, anchor="start"):
    family = ' font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"' if mono else ""
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{family}>{escape(content)}</text>')


def paragraph(x, y, lines, size=13, color=SOFT, leading=18):
    return "".join(text(x, y + i * leading, line, size, color) for i, line in enumerate(lines))


def source(key):
    return CODE + PART[key][2]


def names(x, y, keys, color, mono=False, size=13.5, gap=20):
    """A row of linked names with a thin line in the color of the lane under each."""
    out = []
    for key in keys:
        name = PART[key][0]
        width = size * (0.602 * len(name) if mono else sum(WIDTHS.get(c, 556) for c in name) / 1000)
        out.append(link(source(key), f'<title>{escape(PART[key][4])}. {escape(PART[key][2])}</title>'
                        + text(x, y, name, size, INK, mono=mono)
                        + f'<line x1="{x:g}" y1="{y + 4.5:g}" x2="{x + width:.1f}" y2="{y + 4.5:g}" stroke="{color}" stroke-width="1.6"/>'))
        x += width + gap
    return "".join(out)


def title(x, y, name):
    return link(SITE + CHAPTERS[name] + ".html", f"<title>Open the chapter</title>" + text(x, y, name, 19, INK, "bold"))


def arrow(points, color=LINE):
    path = " L ".join(f"{x:g} {y:g}" for x, y in points)
    return f'<path d="M {path}" fill="none" stroke="{color}" stroke-width="1.6" marker-end="url(#head)"/>'


class Picture:
    """One picture of the output plane, all three with the same window."""

    def __init__(self, x, y, width=206, height=160):
        self.x, self.y, self.width, self.height = x, y, width, height

    def at(self, point):
        x0, x1, y0, y1 = WINDOW
        return (self.x + (point[0] - x0) / (x1 - x0) * self.width, self.y + (y1 - point[1]) / (y1 - y0) * self.height)

    def polygon(self, vertices, fill, stroke, opacity=1.0, width=1.0, dash=""):
        points = " ".join("%.1f,%.1f" % self.at(v) for v in vertices)
        return (f'<polygon points="{points}" fill="{fill}" fill-opacity="{opacity:g}" stroke="{stroke}" stroke-width="{width:g}"'
                + (f' stroke-dasharray="{dash}"' if dash else "") + ' stroke-linejoin="round"/>')

    def dots(self, points, color=SOFT):
        return "".join('<circle cx="%.1f" cy="%.1f" r="1.5" fill="%s" fill-opacity="0.75"/>' % (*self.at(p), color) for p in points)

    def frame(self, limit=None):
        out = f'<rect x="{self.x:g}" y="{self.y:g}" width="{self.width:g}" height="{self.height:g}" fill="#ffffff"/>'
        if limit is not None:
            left = self.at((limit, 0))[0]
            out += (f'<rect x="{left:.1f}" y="{self.y:g}" width="{self.x + self.width - left:.1f}" height="{self.height:g}" fill="{UNSAFE}" fill-opacity="0.13"/>'
                    f'<line x1="{left:.1f}" y1="{self.y:g}" x2="{left:.1f}" y2="{self.y + self.height:g}" stroke="{UNSAFE}" stroke-width="1.4"/>'
                    + text(self.x + self.width - 4, self.y + 15, "unsafe", 11, UNSAFE, anchor="end"))
        return out

    def border(self):
        return f'<rect x="{self.x:g}" y="{self.y:g}" width="{self.width:g}" height="{self.height:g}" fill="none" stroke="{LINE}"/>'


def symbols(x, y, step=57):
    """The eight set types, each with a symbol of its shape over its name."""
    def shape(points, extra=""):
        inside = " ".join(f"{cx + px:g},{y + py:g}" for px, py in points)
        return f'<polygon points="{inside}" fill="{EXACT}" fill-opacity="0.16" stroke="{EXACT}" stroke-width="1.5" stroke-linejoin="round"/>{extra}'

    def grid():
        return "".join(f'<path d="M {cx - 12 + 8 * i:g} {y - 12:g} v 24 M {cx - 12:g} {y - 12 + 8 * i:g} h 24" stroke="{LINE}" stroke-width="0.8" fill="none"/>' for i in range(4))

    star = [(-13, 2), (-5, -12), (9, -9), (13, 3), (1, 12)]
    zono = [(-13, 3), (-6, -9), (5, -11), (13, -3), (6, 9), (-5, 11)]
    small = lambda points: [(0.68 * a, 0.68 * b) for a, b in points]
    out = []
    for i, key in enumerate(("star", "imagestar", "zono", "imagezono", "box", "hexatope", "octatope", "graphstar")):
        cx = x + 24 + i * step
        if key == "star":
            body = shape(star)
        elif key == "imagestar":
            body = grid() + shape(small(star))
        elif key == "zono":
            body = shape(zono)
        elif key == "imagezono":
            body = grid() + shape(small(zono))
        elif key == "box":
            body = shape([(-12, -9), (12, -9), (12, 9), (-12, 9)])
        elif key == "hexatope":
            body = shape([(-12, 11), (-12, -1), (-2, -11), (12, -11), (12, 1), (2, 11)])
        elif key == "octatope":
            body = shape([(-12, -5), (-5, -12), (5, -12), (12, -5), (12, 5), (5, 12), (-5, 12), (-12, 5)])
        else:
            nodes = [(-10, 7), (-1, -10), (11, 5)]
            path = " L ".join(f"{cx + a:g} {y + b:g}" for a, b in nodes)
            body = f'<path d="M {path} Z" fill="none" stroke="{LINE}" stroke-width="1.4"/>' + "".join(
                f'<rect x="{cx + a - 4.5:g}" y="{y + b - 4.5:g}" width="9" height="9" fill="#d9e7fa" stroke="{EXACT}" stroke-width="1.5"/>' for a, b in nodes)
        body += f'<rect x="{cx - 27:g}" y="{y - 15:g}" width="54" height="50" fill="#fff" fill-opacity="0"/>'
        out.append(link(source(key), f"<title>{escape(PART[key][4])}. {escape(PART[key][2])}</title>" + body + text(cx, y + 30, PART[key][0], 11, INK, anchor="middle")))
    return "".join(out)


def network(x, y):
    """The tiny network: two inputs, three hidden neurons, two outputs."""
    columns = [[(x, y + 20), (x, y + 60)], [(x + 62, y), (x + 62, y + 40), (x + 62, y + 80)], [(x + 124, y + 20), (x + 124, y + 60)]]
    out = "".join(f'<line x1="{a[0]:g}" y1="{a[1]:g}" x2="{b[0]:g}" y2="{b[1]:g}" stroke="{LINE}" stroke-width="1.3"/>'
                  for left, right in zip(columns, columns[1:]) for a in left for b in right)
    return out + "".join(f'<circle cx="{a:g}" cy="{b:g}" r="8.5" fill="#ffffff" stroke="{INK}" stroke-width="1.5"/>' for column in columns for a, b in column)


def draw(shapes):
    search, prove, sample = Picture(290, 74), Picture(290, 330), Picture(290, 638)
    lane, result = 522, 1004
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" class="n2v-tool-map" '
           'aria-label="Map of n2v. A network and a specification go into three kinds of analysis. A search returns one input that breaks the property. '
           'Reachable sets prove the property for every input. Samples bound the outputs of random inputs with a coverage and a confidence." '
           'font-family="Helvetica, Arial, sans-serif">',
           f'<defs><marker id="head" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M 0 0.6 L 7.4 4 L 0 7.4 z" fill="{LINE}"/></marker></defs>',
           f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
           # the two areas: what n2v.verify runs, and the methods that sample
           f'<rect x="268" y="14" width="708" height="570" fill="{GROUND}"/>', f'<rect x="268" y="604" width="708" height="216" fill="{GROUND}"/>']

    # what goes in
    out += [text(24, 212, "Network", 19, INK, "bold"), network(42, 236),
            names(24, 352, ["model"], SOFT), names(24, 378, ["onnx"], SOFT), names(24, 404, ["gnn"], SOFT)]
    out += [text(24, 470, "Specification", 19, INK, "bold"),
            f'<rect x="42" y="488" width="66" height="66" fill="{SOFT}" fill-opacity="0.16" stroke="{SOFT}" stroke-width="1.5"/>',
            f'<rect x="132" y="488" width="36" height="66" fill="{UNSAFE}" fill-opacity="0.13"/><line x1="132" y1="488" x2="132" y2="554" stroke="{UNSAFE}" stroke-width="1.4"/>',
            text(75, 573, "inputs", 12, SOFT, anchor="middle"), text(150, 573, "unsafe outputs", 12, SOFT, anchor="middle"),
            names(24, 602, ["vnnlib"], SOFT), names(24, 628, ["spec"], SOFT)]
    trunk = 240
    out += [f'<path d="M 188 276 H {trunk} M 188 521 H {trunk} M {trunk} 154 V 718" fill="none" stroke="{LINE}" stroke-width="1.6"/>',
            arrow([(trunk, 154), (286, 154)]), arrow([(trunk, 410), (286, 410)]), arrow([(trunk, 718), (286, 718)])]

    # search
    out += [names(290, 46, ["verify"], SOFT, mono=True), text(400, 46, "searches first and then tries the proofs, up to the first that decides", 13.5, SOFT)]
    hit = search.at(shapes["counterexample"])
    out += [search.frame(UNSAFE_SEARCH), search.dots(shapes["samples"]),
            '<circle cx="%.1f" cy="%.1f" r="7" fill="none" stroke="%s" stroke-width="1.8"/><circle cx="%.1f" cy="%.1f" r="3" fill="%s"/>' % (*hit, UNSAFE, *hit, UNSAFE),
            search.border(), title(lane, 96, "Search for a counterexample"),
            paragraph(lane, 122, ["Random inputs and attacks (PGD, APGD, Square) look for one input", "of the box whose output is unsafe."]),
            names(lane, 180, ["falsify", "falsifyconfig"], UNSAFE, mono=True)]

    # prove
    out += [arrow([(393, 238), (393, 326)]), text(405, 286, "nothing found", 13, SOFT)]
    out += [prove.frame(UNSAFE_PROOF)] + [prove.polygon(v, APPROX, APPROX, 0.22, 1.5) for v in shapes["approx"]]
    out += [prove.polygon(v, EXACT, "#ffffff", 0.8, 0.8) for v in shapes["exact"]] + [prove.border()]
    out += [f'<rect x="291" y="502" width="10" height="10" fill="{EXACT}" fill-opacity="0.8"/>', text(306, 511, "exact", 12, SOFT),
            f'<rect x="350" y="502" width="10" height="10" fill="{APPROX}" fill-opacity="0.3" stroke="{APPROX}"/>', text(365, 511, "approximate", 12, SOFT)]
    out += [title(lane, 318, "Compute a set that holds every output"),
            paragraph(lane, 344, ["One rule per layer maps the input set through the network. Linear", "programs compare the output sets with the unsafe outputs."]),
            names(lane, 400, ["reach", "reachconfig", "reachresult", "support"], EXACT, mono=True), symbols(lane - 8, 438), names(lane, 506, ["rules", "lp", "cones", "certificate"], EXACT, gap=24),
            names(lane, 536, ["split", "backward"], EXACT, gap=24), text(lane + 178, 536, "bound only the question, without a set", 13, SOFT),
            names(lane, 566, ["loop"], EXACT, mono=True), text(lane + 44, 566, "the same for a network that steers a plant", 13, SOFT)]

    # sample
    low, high = shapes["box"]
    out += [sample.frame(), sample.dots(shapes["samples"]), sample.polygon([(low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])], PROBABILISTIC, PROBABILISTIC, 0.12, 2),
            sample.border(), title(lane, 660, "Bound the outputs of random inputs"),
            paragraph(lane, 686, ["For any model that can be called, also a large one. The set comes from", "samples: it holds most outputs, not all."]),
            names(lane, 742, ["conformal", "flow"], PROBABILISTIC, mono=True), names(lane, 778, ["surrogates", "calibration", "rare"], PROBABILISTIC, gap=24)]

    # what comes out
    out += [arrow([(976, 154), (result - 8, 154)]), text(result, 104, "SAT", 24, UNSAFE, "bold"),
            paragraph(result, 130, ["An input that breaks the", "property, checked once more", "on the network."]), text(result, 210, "Each verdict comes as a", 13, SOFT), names(result, 232, ["verifyresult"], SOFT, mono=True)]
    out += [arrow([(976, 410), (result - 8, 410)]), text(result, 352, "UNSAT", 24, EXACT, "bold"),
            paragraph(result, 378, ["A proof that the property holds", "for every input of the box."]),
            paragraph(result, 424, ["Or UNKNOWN, when the", "bounds are too wide to tell."])]
    out += [arrow([(976, 718), (result - 8, 718)]), text(result, 668, "Coverage", 24, "#007d64", "bold"),
            paragraph(result, 694, ["The output of a random input", "is in the set with at least the", "stated probability, at the", "stated confidence."]),
            names(result, 780, ["probbox"], PROBABILISTIC, mono=True), names(result, 806, ["probset"], PROBABILISTIC, mono=True)]
    return "\n".join(out) + "\n</svg>\n"


def table():
    """The parts as one Markdown table per group."""
    out = []
    for group, parts in PARTS.items():
        out += [f"**{group}**", "", "| Part | What it does | Source |", "|---|---|---|"]
        for name, public, path, chapter, what in parts.values():
            shown = f"`{public}`" if public else name[0].upper() + name[1:]
            out.append(f"| {f'[{shown}]({SITE}{chapter}.html)' if chapter else shown} | {what} | [{path}]({CODE}{path}) |")
        out.append("")
    return "\n".join(out)


def write_table():
    with open(os.path.join(ROOT, "docs", "_generated", "tool_map.md"), "w", encoding="utf-8") as f:
        f.write(table())
    readme = os.path.join(ROOT, "README.md")
    with open(readme, encoding="utf-8") as f:
        before, rest = f.read().split(BEGIN)
    with open(readme, "w", encoding="utf-8") as f:
        f.write(before + BEGIN + "\n\n" + table() + "\n" + END + rest.split(END)[1])


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tool_map.svg"), "w", encoding="utf-8") as f:
        f.write(draw(geometry()))
    write_table()
    print("wrote", os.path.join(out_dir, "tool_map.svg"), "and the table of the parts")

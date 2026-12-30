#!/usr/bin/env python3
"""One checked example for every network type of every VNN-COMP category.

    sanity.py BENCHMARKS OUT [--answers FILE] [--category NAME ...]
              [--seconds S] [--memory-gb G] [--jobs N]

BENCHMARKS is the folder with one folder per category. The networks of a
category that use the same set of ONNX operators are one type, and the
smallest file of a type stands for it. For each type:

* load       the network is loaded and the property is read
* same       its outputs equal those of ONNX Runtime on random inputs of the
             property, in the number type of the file
* contained  a reach set over a small box in the middle of the input set
             contains the outputs of random inputs of that box, or the reason
             why there is no reach set
* answer     what the competition runner answers within S seconds, against
             the known answer. The runner replays each counterexample in
             ONNX Runtime before it writes it

Every type runs in processes of its own with a limit on time and memory, so
one network cannot end the others. OUT.csv and OUT.md hold the table. The
exit code is 1 when an answer or an output is wrong.

The file of the known answers has the columns category, onnx, vnnlib and
answer (sat or unsat). The names are the cells of instances.csv behind the
last "onnx/" and "vnnlib/". Of several properties of one network, the one that
comes first in this file is taken.
"""

import argparse
import ast
import collections
import concurrent.futures
import csv
import gzip
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("category", "network", "property", "operators", "load", "same", "difference",
          "contained", "answer", "known", "seconds", "note")
# The inputs of the small box that change, and its radius against the box of the property.
_FREE_INPUTS = 5
_RADIUS = 1e-2
_POINTS = 10


def _present(path):
    """The path of a file that can be packed, or None."""
    return next((p for p in (path, path + ".gz") if os.path.isfile(p)), None)


def networks_of(cell):
    """The names and the paths of the networks in the first cell of a row of
    instances.csv: one path, or a list with a pair per network."""
    if cell.lstrip().startswith("["):
        return ast.literal_eval(cell.strip())
    return [("", cell.strip())]


def instances(folder):
    """The rows of the newest version of a category: (folder of the version,
    cell of the networks, cell of the property, time limit)."""
    versions = [v for v in sorted(os.listdir(folder))
                if os.path.isfile(os.path.join(folder, v, "instances.csv"))]
    if not versions:
        return []
    root = os.path.join(folder, versions[-1])
    with open(os.path.join(root, "instances.csv"), newline="") as f:
        return [(root, row[0].strip(), row[1].strip(), float(row[2]))
                for row in csv.reader(f) if len(row) >= 3 and "test_nano" not in row[0]]


def short_name(cell, folder):
    """A cell of instances.csv behind its last `folder/`."""
    return cell.split(folder + "/")[-1]


def network_file(root, path):
    """The file of a network, also where the list names another subfolder."""
    direct = _present(os.path.join(root, path))
    if direct:
        return direct
    for folder, _, names in os.walk(os.path.join(root, "onnx")):
        for name in names:
            if name in (os.path.basename(path), os.path.basename(path) + ".gz"):
                return os.path.join(folder, name)
    raise FileNotFoundError(path)


def _bytes(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
        return f.read()


def operators(path):
    """The set of the operators of a file, without its weights."""
    import onnx
    if path.endswith(".gz"):
        graph = onnx.load_model_from_string(_bytes(path)).graph
    else:
        graph = onnx.load(path, load_external_data=False).graph
    return frozenset(node.op_type for node in graph.node)


def choose(rows, answers, category):
    """One instance per network type: the smallest network of the type, and
    of its properties one with a known answer when there is one."""
    kinds, files, order = {}, {}, {name: index for index, name in enumerate(answers)}

    def place(row):
        return order.get((category, short_name(row[1], "onnx"), short_name(row[2], "vnnlib")), len(order))
    for root, cell, _, _ in rows:
        if cell not in files:
            files[cell] = [network_file(root, path) for _, path in networks_of(cell)]
            kinds[cell] = frozenset().union(*map(operators, files[cell]))
    chosen = []
    for kind in sorted(set(kinds.values()), key=sorted):
        cells = [cell for cell in files if kinds[cell] == kind]
        size = {cell: sum(map(os.path.getsize, files[cell])) for cell in cells}
        mine = [row for row in rows if row[1] in size]
        best = min([row for row in mine if place(row) < len(order)] or mine,
                   key=lambda row: (size[row[1]], place(row)))
        chosen.append((kind, best))
    return chosen


# ---------------------------------------------------------------------------
# The checks of one network, in a process of its own
# ---------------------------------------------------------------------------

def _runtime(path):
    """The network in ONNX Runtime as a function of one flat input vector."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(_bytes(path) if path.endswith(".gz") else path, options,
                                   providers=["CPUExecutionProvider"])
    types = {"tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(float16)": np.float16}
    inputs = [(i.name, [d if isinstance(d, int) and d > 0 else 1 for d in i.shape], types[i.type])
              for i in session.get_inputs()]

    def run(x):
        feed, start = {}, 0
        for name, shape, kind in inputs:
            size = int(np.prod(shape))
            feed[name] = np.asarray(x[start:start + size], dtype=kind).reshape(shape)
            start += size
        return np.concatenate([np.ravel(y) for y in session.run(None, feed)]).astype(np.float64)
    return run, inputs


def _boxes(prop, sizes):
    """The input box of each network: the first region of the property, with
    an open end replaced by the other end or by 0."""
    if prop.get("format") == "relational":
        from n2v.nn.relational import build_joint_input_star
        star, _ = build_joint_input_star(prop)
        lb, ub = star.predicate_lb.ravel(), star.predicate_ub.ravel()
    else:
        first = prop["pairs"][0] if prop.get("pairs") else prop
        lb, ub = (np.asarray(first[end], dtype=np.float64).ravel() for end in ("lb", "ub"))
    lb = np.where(np.isfinite(lb), lb, np.where(np.isfinite(ub), ub, 0.0))
    ub = np.where(np.isfinite(ub), ub, lb)
    ends = np.cumsum([0, *sizes])
    if ends[-1] != lb.size:
        raise ValueError(f"the property has {lb.size} inputs and the networks have {ends[-1]}")
    return [(lb[a:b], ub[a:b]) for a, b in zip(ends[:-1], ends[1:])]


def _worst(ours, theirs):
    """The largest difference against the largest output of ONNX Runtime."""
    worst = float(np.abs(ours - theirs).max() / max(1.0, np.abs(theirs).max()))
    return worst if np.isfinite(worst) else float("inf")           # an output that is no number is a difference


def small_box(lb, ub):
    """A box around the middle in which at most _FREE_INPUTS inputs change:
    the widest ones of the property."""
    middle, radius = (lb + ub) / 2, (ub - lb) / 2
    free = np.argsort(-radius, kind="stable")[:_FREE_INPUTS]
    small = np.zeros_like(radius)
    small[free] = radius[free] * _RADIUS
    return middle - small, middle + small


def reach_contains(model, shape, lb, ub, rng):
    """Whether the bounds of the reach set over the box hold for the outputs
    of random inputs, both in float64: 'yes', or 'NO' with the distance."""
    import torch
    from n2v.nn import NeuralNetwork
    from vnncomp_runner import create_input_set
    model = model.double()
    given = create_input_set(lb, ub, shape)
    sets = NeuralNetwork(model).reach(given, method="approx", input_shape=shape, bounds_prepass="interval")
    low, high = (np.asarray(end, dtype=np.float64) for end in zip(*(_range(s) for s in sets)))
    points = lb + (ub - lb) * rng.random((200, lb.size))
    points[0], points[1], points[2] = lb, ub, (lb + ub) / 2
    declared = [d or 1 for d in getattr(model, "meta", {}).get("onnx_input_shape") or (1, *shape)]
    with torch.no_grad():
        for x in points:
            y = model(torch.as_tensor(x).reshape(declared)).numpy().ravel()
            out = np.maximum(low - y, y - high).max(axis=1).min()
            if not out <= 1e-9 * max(1.0, np.abs(y).max()):        # also for a bound that is no number
                return f"NO, by {out:.1e}"
    return "yes"


def _range(output):
    """The lower and the upper bounds of the entries of a set, in the order
    of the network's output (C, H, W)."""
    low, high = (np.asarray(end, dtype=np.float64) for end in output.estimate_bounds())
    if hasattr(output, "height"):
        shape = (output.height, output.width, output.num_channels)
        low, high = (end.reshape(shape).transpose(2, 0, 1) for end in (low, high))
    return low.ravel(), high.ravel()


def _vit_contains(ops, lb, ub, run, rng):
    """The same for the linear bounds of the vision transformers."""
    from n2v.nn.vit_crown import crown_margins
    size = run(lb).size
    low = np.asarray(crown_margins(ops, lb, ub, np.eye(size)), dtype=np.float64).ravel()
    high = -np.asarray(crown_margins(ops, lb, ub, -np.eye(size)), dtype=np.float64).ravel()
    for x in lb + (ub - lb) * rng.random((50, lb.size)):
        y = run(x)
        out = np.maximum(low - y, y - high).max()
        if out > 1e-5 * max(1.0, np.abs(y).max()):       # the outputs are those of the float32 file
            return f"NO, by {out:.1e}"
    return "yes"


def check(category, paths, prop_path, tell):
    """Run the checks on the networks of one instance. `tell(column=text)`
    receives each result as soon as it is known."""
    import torch
    from n2v.utils import load_vnnlib
    from n2v.utils.model_loader import load_onnx
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    prop = load_vnnlib(prop_path)
    runs = [_runtime(path) for path in paths]
    boxes = _boxes(prop, [sum(int(np.prod(shape)) for _, shape, _ in inputs) for _, inputs in runs])
    contained, worst, note = [], 0.0, []
    for path, (run, inputs), (lb, ub) in zip(paths, runs, boxes):
        vit = "vit" in category.lower()
        if vit:
            from n2v.nn.vit_crown import load_vit_onnx
            model = load_vit_onnx(path)
        else:
            model = load_onnx(path, check_onnxruntime=False)
        tell(load="yes")
        for x in lb + (ub - lb) * rng.random((_POINTS, lb.size)):
            feed, start = [], 0
            for _, shape, kind in inputs:
                size = int(np.prod(shape))
                feed.append(torch.as_tensor(x[start:start + size].astype(np.float64 if vit else kind)).reshape(shape))
                start += size
            with torch.no_grad():
                ours = model(*feed)
            ours = ours if isinstance(ours, (list, tuple)) else [ours]
            worst = max(worst, _worst(np.concatenate([y.double().numpy().ravel() for y in ours]), run(x)))
        tell(same="yes" if worst < 1e-4 else "NO", difference=f"{worst:.0e}")
        if len(inputs) > 1:
            contained.append("none")
            note.append(f"no reach set for {len(inputs)} input tensors")
            continue
        shape = tuple(inputs[0][1])
        shape = shape[1:] if len(shape) > 1 and shape[0] == 1 else shape
        try:
            if vit:
                from n2v.nn.vit_crown import to_ops
                contained.append(_vit_contains(to_ops(model), *small_box(lb, ub), run, rng))
            else:
                contained.append(reach_contains(model, shape, *small_box(lb, ub), rng))
        except Exception as e:  # noqa: BLE001 - the reason belongs in the table
            contained.append("none")
            note.append(f"no reach set: {type(e).__name__}: {str(e) or 'no message'}")
        tell(contained=next((c for c in contained if c != "yes"), "yes"), note=" ".join(note)[:300])
    tell(contained=next((c for c in contained if c != "yes"), "yes"), note=" ".join(note)[:300])


# ---------------------------------------------------------------------------
# The parent
# ---------------------------------------------------------------------------

def _limited(command, seconds, memory):
    """Run a command in a session of its own with a limit on its memory.
    Returns '' or 'time', and its error output."""
    def cap():
        resource.setrlimit(resource.RLIMIT_DATA, (memory, memory))
    with tempfile.TemporaryFile("w+") as err:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                                   start_new_session=True, preexec_fn=cap)
        try:
            process.wait(timeout=seconds)
            ended = ""
        except subprocess.TimeoutExpired:
            ended = "time"
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        err.seek(0)
        return ended, err.read()[-2000:]


def _unpacked(path, folder):
    """The file itself, or its unpacked copy in the folder."""
    if not path.endswith(".gz"):
        return path
    copy = os.path.join(folder, os.path.basename(path)[:-3])
    with open(copy, "wb") as f:
        f.write(_bytes(path))
    return copy


def example(category, kind, row, known, seconds, memory):
    """The row of the table for one network type."""
    root, cell, prop_cell, limit = row
    out = dict.fromkeys(FIELDS, "")
    out.update(category=category, network=short_name(cell, "onnx").removesuffix("')]"),
               property=short_name(prop_cell, "vnnlib"), operators=" ".join(sorted(kind)), load="no",
               known=known or "")
    with tempfile.TemporaryDirectory() as folder:
        names = networks_of(cell)
        paths = [_unpacked(network_file(root, path), folder) for _, path in names]
        prop = _unpacked(_present(os.path.join(root, prop_cell)), folder)
        told = os.path.join(folder, "told.json")
        ended, err = _limited([sys.executable, "-W", "ignore", os.path.abspath(__file__), "--check", category,
                               prop, told, *paths], 2 * seconds, memory)
        if os.path.exists(told):
            with open(told) as f:
                for line in f:
                    out.update(json.loads(line))
        if ended or not out["contained"]:
            reason = "time limit of the checks" if ended else (err.strip().splitlines() or ["no message"])[-1]
            out["note"] = (out["note"] + " " + reason).strip()[:300]
        result, log = os.path.join(folder, "result.txt"), os.path.join(folder, "log.json")
        # A property of two networks finds its files next to itself, so it stays in its folder.
        networks = repr([(name, path) for (name, _), path in zip(names, paths)]) if len(names) > 1 else paths[0]
        began = time.time()
        _limited([sys.executable, "-W", "ignore", os.path.join(HERE, "vnncomp_runner.py"), category, networks,
                  prop, result, str(min(seconds, limit)), "--log", log], seconds + 30, memory)
        out["seconds"] = f"{time.time() - began:.1f}"
        out["answer"] = "ended"
        if os.path.exists(result):
            with open(result) as f:
                out["answer"] = f.readline().strip()
        if out["answer"] not in ("sat", "unsat") and os.path.exists(log):
            with open(log) as f:
                out["note"] = (out["note"] + " | " + json.load(f)["reason"])[:600].strip(" |")
    return out


def wrong(row):
    """Whether a row shows an error of n2v, not only a missing feature."""
    contradicts = row["answer"] in ("sat", "unsat") and row["known"] in ("sat", "unsat") \
        and row["answer"] != row["known"]
    return contradicts or row["same"] == "NO" or row["contained"].startswith("NO")


def table(rows):
    """The rows as a Markdown table."""
    head = ("category", "network", "load", "same", "difference", "contained", "answer", "known", "seconds", "note")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        cells = [str(row[name]).replace("|", "/").replace("\n", " ") for name in head]
        cells[1] = cells[1][-40:]
        lines.append("| " + " | ".join(cells) + " |")
    solved = {row["category"] for row in rows if row["answer"] in ("sat", "unsat")}
    lines += ["", f"{len({row['category'] for row in rows})} categories, {len(rows)} network types, "
                  f"{len(solved)} categories with an answer, {sum(map(wrong, rows))} wrong rows."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmarks")
    parser.add_argument("out")
    parser.add_argument("--answers")
    parser.add_argument("--category", action="append")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--memory-gb", type=float, default=4.0)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    answers = {}
    if args.answers:
        with open(args.answers, newline="") as f:
            answers = {(r["category"], r["onnx"], r["vnnlib"]): r["answer"] for r in csv.DictReader(f)}
    work = []
    for category in sorted(args.category or os.listdir(args.benchmarks)):
        rows = instances(os.path.join(args.benchmarks, category))
        for kind, row in choose(rows, answers, category) if rows else ():
            known = answers.get((category, short_name(row[1], "onnx"), short_name(row[2], "vnnlib")))
            work.append((category, kind, row, known, args.seconds, int(args.memory_gb * 2**30)))
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(lambda w: example(*w), work):
            rows.append(row)
            print(row["category"], row["load"], row["same"], row["contained"], row["answer"], row["note"][:120],
                  flush=True)
    with open(args.out + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with open(args.out + ".md", "w") as f:
        f.write(table(rows))
    print(collections.Counter(row["answer"] for row in rows))
    return int(any(map(wrong, rows)))


def _check_main(category, prop, told, *paths):
    with open(told, "a", buffering=1) as f:
        check(category, paths, prop, lambda **columns: f.write(json.dumps(columns) + "\n"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        sys.path.insert(0, HERE)
        _check_main(*sys.argv[2:])
    else:
        sys.exit(main())

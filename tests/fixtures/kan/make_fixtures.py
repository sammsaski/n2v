"""Build the KAN test fixtures from the released KAN verification benchmark.

Usage: python tests/fixtures/kan/make_fixtures.py <path to the benchmark's 'benchmarks' folder>

The benchmark accompanies "Formal Verification of Kolmogorov-Arnold Networks"
(Wooding and Johnson, ICLR 2027).  Each ``<name>.npz`` written here holds

* the network, in the benchmark's own layout (``n_layers``, ``coef{i}``,
  ``base{i}``, ``meta{i}``), so ``n2v.utils.load_kan`` reads it directly;
* the normalisation ``u = (x - x_center) / x_halfspan``, ``y = mu + sd * z``;
* up to ``MAX_QUERIES`` of its queries in the network's own input coordinates:
  ``q_lo``, ``q_hi`` and, for a classifier, ``q_label``;
* the verdicts and certified bounds published for the reference
  implementation: ``ref_<method>_verdict`` and ``ref_<method>_bound``.

The reference numbers were produced by a separate implementation, so agreeing
with them checks this one against more than itself.
"""

import json
import sys
from pathlib import Path

import numpy as np

MAX_QUERIES = 60
NETS = ("e1-annulus-pwl", "e1-annulus-cubic", "cs5-moons-pwl",
        "cs1-barrier-pwl", "cs1-barrier-cubic", "cs1-ctrl-pwl",
        "cs1-ctrl-cubic", "lorenz-e23-d3-pwl", "lorenz-e23-d3-cubic")
HERE = Path(__file__).resolve().parent


def build(root: Path, name: str) -> dict:
    out = dict(np.load(root / "nets" / f"{name}.npz", allow_pickle=False))
    spec = json.loads((root / "props" / f"{name}.json").read_text())
    n_in, n_out = spec["input_dim"], spec["output_dim"]
    norm = spec.get("normalisation", {})
    inp, outp = norm.get("input", {}), norm.get("output", {})

    def vec(value, n, default):
        return np.full(n, default) if value is None else \
            np.broadcast_to(np.asarray(value, float), (n,)).copy()

    out["x_center"] = vec(inp.get("x_center"), n_in, 0.0)
    out["x_halfspan"] = vec(inp.get("x_halfspan"), n_in, 1.0)
    out["mu"] = vec(outp.get("mu"), n_out, 0.0)
    out["sd"] = vec(outp.get("sd"), n_out, 1.0)

    qfile = root / "props" / f"{name}_queries.npz"
    if not qfile.exists():
        return out
    q = np.load(qfile, allow_pickle=False)
    if "x0" in q.files:
        n = len(q["q_point"])
        # evenly spaced over the released order, so every radius is present
        keep = np.unique(np.linspace(0, n - 1, min(n, MAX_QUERIES)).astype(int))
        x0 = q["x0"][q["q_point"][keep]]
        eps = q["q_eps"][keep][:, None]
        out.update(q_lo=x0 - eps, q_hi=x0 + eps,
                   q_label=q["label"][q["q_point"][keep]])
    else:
        boxes = [b for p in spec["properties"] for b in p["boxes"]]
        rules = [p["rule"] for p in spec["properties"] for _ in p["boxes"]]
        keep = np.arange(len(boxes))
        out.update(q_lo=np.array([b["lo"] for b in boxes]),
                   q_hi=np.array([b["hi"] for b in boxes]),
                   q_rule=np.array(rules))
    for key in q.files:
        if key.startswith("ref_"):
            out[key] = q[key][keep]
    return out


def main():
    root = Path(sys.argv[1])
    for name in NETS:
        data = build(root, name)
        np.savez_compressed(HERE / f"{name}.npz", **data)
        print(name, len(data.get("q_lo", ())), "queries")


if __name__ == "__main__":
    main()

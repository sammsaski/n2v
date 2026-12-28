"""Convert the ACAS Xu VNN-LIB 1.0 properties (examples/ACASXu/vnnlib) into
VNN-LIB 2.0 `real` queries whose declared shapes match the ACAS Xu ONNX
models (input [1,1,1,5], output [1,5]).

    python examples/VNNLIB2_CLI/convert_acasxu.py

Writes examples/VNNLIB2_CLI/queries/prop_<k>.vnnlib and type-checks each with
the official `vnnlib` parser.  Notes on the official parser: it needs the
`(vnnlib-version <2.0>)` header form, rejects scientific notation, and (in
`real` expressions) rejects integer literals, so every constant is written as
a plain decimal.
"""

import glob
import os
import re
from decimal import Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "ACASXu", "vnnlib")
DST = os.path.join(HERE, "queries")

HEADER = """(vnnlib-version <2.0>)

; Converted from examples/ACASXu/vnnlib/{src} (VNN-LIB 1.0).
; `real` = explicit consent to a real-valued analysis (standard section 3.5).
(declare-network acasxu
    (declare-input  X real [1,1,1,5])
    (declare-output Y real [1,5])
)
"""

_NUM = re.compile(r"(?<![\w\]\[])-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?(?![\w\[])")


def _decimal(tok: str) -> str:
    s = format(Decimal(tok), "f")
    return s if "." in s else s + ".0"


def convert(text: str, src: str) -> str:
    body = []
    for line in text.splitlines():
        if line.strip().startswith("(declare-const"):
            continue
        if not line.lstrip().startswith(";"):
            line = _NUM.sub(lambda m: _decimal(m.group(0)), line)
        line = re.sub(r"\bX_(\d+)\b", r"X[0,0,0,\1]", line)
        line = re.sub(r"\bY_(\d+)\b", r"Y[0,\1]", line)
        body.append(line)
    # Merge the separate single-line output-only asserts into ONE
    # (assert (and ...)).  Semantically identical (assertions are conjoined),
    # but n2v's 2.0 lowering (n2v/utils/vnnlib2.py) turns each top-level
    # output assert into its own property group, which loses the conjunction
    # during reachability checking (prop_3/prop_4 then come back unknown).
    single = re.compile(r"^\(assert (\(.*\))\)\s*$")
    outs = [i for i, ln in enumerate(body) if single.match(ln.strip())
            and "Y[" in ln and "X[" not in ln]
    if len(outs) > 1:
        conj = [single.match(body[i].strip()).group(1) for i in outs]
        merged = "(assert (and\n" + "\n".join("    " + c for c in conj) + "\n))"
        body = [ln for i, ln in enumerate(body) if i not in outs[1:]]
        body[outs[0]] = merged
    out = "\n".join(body).strip("\n")
    out = re.sub(r"\n{3,}", "\n\n", out)
    return HEADER.format(src=src) + "\n" + out + "\n"


def main():
    import vnnlib
    os.makedirs(DST, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(SRC, "prop_*.vnnlib"))):
        name = os.path.basename(p)
        with open(p) as f:
            q = convert(f.read(), name)
        vnnlib.parse_query_string(q)           # raises on parse/type errors
        with open(os.path.join(DST, name), "w") as f:
            f.write(q)
        print("wrote", os.path.relpath(os.path.join(DST, name)))


if __name__ == "__main__":
    main()

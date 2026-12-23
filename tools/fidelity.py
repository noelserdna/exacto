"""Exacto against the official float engine: the same requests through both, answer by answer.

    cargo build --release --example infer
    python3 tools/fidelity.py                   # the official conformance requests
    python3 tools/fidelity.py --texts T.json    # plus your own texts (a JSON list of strings) x 5 questions

Each question runs alone (questions never attend to each other, so the answers are those of a joint pass).
Reports, per set, how often the decision is the same and how far the probabilities are (|dp|); for `span`,
P(present) and whether the token pair is the same.
"""
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_int as X  # noqa: E402  (also checks that weights/tinydecide exists)

ROOT = X.ROOT
RUNNER = ROOT / "target/release/examples/infer"
KIND = {"noul": 0, "choice": 1, "score": 2, "span": 3}
QS = X.QS_CAL[:4] + [X.QS_CAL[5]]


def requests(m, texts):
    conf = json.loads((X.MODEL / "conformance/cases.json").read_text())["requests"]
    out, skipped = [], 0
    for name, items in (("conformance", [(r["state"], q) for r in conf for q in r["questions"]]),
                        ("texts", [(t, q) for t in texts for q in QS])):
        for state, q in items:
            try:
                enc = X.E.encode_request(m.tok, m.meta, state, [q])
            except ValueError:  # the official engine refuses it too (too long)
                skipped += 1
                continue
            out.append({"set": name, "state": state, "q": q, "enc": enc})
    return out, skipped


def pack(reqs):
    b = struct.pack("<I", len(reqs))
    for r in reqs:
        e, q = r["enc"], r["enc"]["qs"][0]
        t, s = len(e["ids"]), sum(1 for k in e["blk"] if k == 0)
        b += struct.pack(f"<5H{len(q['opt'])}H", t, s, KIND[q["type"]], q["ans"], len(q["opt"]), *q["opt"])
        b += struct.pack(f"<{t}H", *e["ids"]) + struct.pack(f"<{t}H", *e["pos"])
    return b


def main():
    if not RUNNER.exists():
        sys.exit("build the runner first: cargo build --release --example infer")
    texts = json.loads(Path(sys.argv[sys.argv.index("--texts") + 1]).read_text()) if "--texts" in sys.argv else []
    m = X.TinyDecide.load(X.MODEL)
    reqs, skipped = requests(m, texts)
    for r in reqs:
        r["ref"] = m.answer(r["state"], [r["q"]])["answers"][0]
    res = subprocess.run([str(RUNNER), str(X.OUT)], input=pack(reqs), capture_output=True, check=True)
    print(f"{len(reqs)} answers ({skipped} requests refused by the official engine as too long)")
    st = {}
    for r, line in zip(reqs, res.stdout.decode().splitlines()):
        _hashes, pick, *probs = line.split(" ")
        p = np.array([int(v) for v in probs]) / 65536
        ref = r["ref"]
        key = r["set"] + ("/span" if ref["type"] == "span" else "")
        s = st.setdefault(key, {"n": 0, "dp": [], "same": 0, "pres": [0, 0]})
        if ref["type"] == "noul":
            dp, same = abs(ref["p"] - p[1]), (ref["p"] >= .5) == (int(pick) == 1)
        elif ref["type"] == "span":
            same = ref["tok"] == [int(probs[2]), int(probs[3])]
            dp = abs(ref["p_present"] - p[0])
            if ref["p_present"] >= .5:
                s["pres"][0] += same
                s["pres"][1] += 1
        else:
            rp = np.array(ref["probs"])
            dp, same = float(np.abs(rp - p).max()), ref["pick"] == int(pick)
            if ref["type"] == "score":
                k = len(rp)
                dp = max(dp, abs(ref["score"] - float((p * np.arange(k)).sum() / (k - 1))))
        s["n"] += 1
        s["dp"].append(dp)
        s["same"] += same
    for name, s in st.items():
        dp = np.array(s["dp"])
        what = "same tokens" if name.endswith("span") else "same decision"
        line = (f"{name:18s} n={s['n']:4d}  {what} {s['same'] / s['n']:.1%}  |dp| <= 0.02: {(dp <= .02).mean():.1%}  "
                f"mean {dp.mean():.4f}  p95 {np.quantile(dp, .95):.4f}  max {dp.max():.4f}")
        if name.endswith("span"):
            line += f"  (dp of P(present); same tokens when a span is present: {s['pres'][0]}/{s['pres'][1]})"
        print(line)


if __name__ == "__main__":
    main()

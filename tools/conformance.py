"""Runs the official conformance suite of the downloaded TinyDecide build (10.4M, S768) on its own Python engine:
a check that the float reference Exacto is compared with is the right one."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "weights/tinydecide"
sys.path.insert(0, str(MODEL / "python/tests"))
sys.argv = [sys.argv[0], str(MODEL), str(MODEL / "full"), str(MODEL / "conformance")]
import test_conformance as tc  # noqa: E402

cases = json.loads((MODEL / "conformance/cases.json").read_text(encoding="utf-8"))
sys.exit(0 if tc.run_build("S768", MODEL, cases) else 1)

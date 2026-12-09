"""
analysis/threshold_sweep.py offline, on the guard file of test_c2_metrics.py:
  q0 correct, not flagged | q1 wrong, span 0.9, fixed by retry 1 | q2 wrong, span 0.8, both retries
  fail (one not JSON, one empty) | q3 correct, span 0.7, retry 1 abstains | q4 wrong, not flagged
plus hand-made attempts for the cases the fixture lacks (an earlier retry that passes only at a
higher threshold, and a retry prompt that would change). Expected values are worked out by hand.

    python tests/test_threshold_sweep.py
"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "analysis"))
sys.path.insert(0, str(HERE))

import threshold_sweep as ts  # noqa: E402
from test_analyze_guard import build  # noqa: E402
from test_c2_metrics import enrich  # noqa: E402


def att(confs=(), needs=None, invalid=None):
    return {"confs": list(confs), "needs_retry": bool(confs) if needs is None else needs, "invalid": invalid}


def run_tests():
    tmp = Path(tempfile.mkdtemp())
    exp, out = build(tmp)
    enrich(out)
    table = ts.main(["--export", str(exp), "--guard-root", str(out), "--grading", str(out / "grading"),
                     "--models", "qwen", "--thresholds", "0.5", "0.75", "0.85", "0.95",
                     "--out-dir", str(tmp / "analysis")])
    t = {r["threshold"]: r for r in table}
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    check("0.5 = C2: 3/5 flagged, 2 correct, 2 wrong, nothing unknown",
          (t[0.5]["flagged"], t[0.5]["retry_rate"], t[0.5]["correct"], t[0.5]["wrong"], t[0.5]["unknown"],
           t[0.5]["approx"]) == (3, 0.6, 2, 2, 0, 0))
    check("0.5: 4 retries (q1 1, q2 2, q3 1) = 0.8 per question", t[0.5]["retries_per_q"] == 0.8)
    check("0.5 detector: P 2/3, R 2/3", (t[0.5]["det_precision"], t[0.5]["det_recall"]) == (0.6667, 0.6667))
    check("0.75: q3 no longer flagged, keeps its correct C1 answer",
          (t[0.75]["flagged"], t[0.75]["correct"], t[0.75]["wrong"], t[0.75]["reverted_to_c1"]) == (2, 3, 2, 1))
    check("0.75 detector: P 1, R 2/3", (t[0.75]["det_precision"], t[0.75]["det_recall"]) == (1.0, 0.6667))
    check("0.85: only q1 flagged; q2 keeps attempt 1 as before",
          (t[0.85]["flagged"], t[0.85]["retries_per_q"], t[0.85]["correct"], t[0.85]["wrong"]) == (1, 0.2, 3, 2))
    check("0.95: nothing flagged = C1 (2 correct, 3 wrong), recall 0",
          (t[0.95]["flagged"], t[0.95]["correct"], t[0.95]["wrong"], t[0.95]["det_recall"]) == (0, 2, 3, 0.0))
    check("phi_1 bounds equal when nothing is unknown", t[0.75]["phi_1_low"] == t[0.75]["phi_1_high"] == 0.2)

    # An earlier retry passes only at a higher threshold: it was never graded.
    q = {"checked": True, "kept": 2, "attempts": [att([0.9]), att([0.6]), att()]}
    check("retry 2 kept at 0.5", ts.simulate(q, 0.5) == {"flagged": True, "retries": 2, "final": 2, "approx": False})
    check("retry 1 passes at 0.7 (unknown verdict), prompt unchanged",
          ts.simulate(q, 0.7) == {"flagged": True, "retries": 1, "final": 1, "approx": False})
    q2 = {"checked": True, "kept": 1, "attempts": [att([0.9, 0.6]), att()]}
    check("a span below t would leave the retry prompt: approx", ts.simulate(q2, 0.7)["approx"] is True)
    check("empty answer / too long fails at any threshold", ts.fails(att(needs=True), 0.99, retry=True))
    check("invalid retry fails even without spans", ts.fails(att(invalid="truncated"), 0.99, retry=True))
    check("skipped question: never flagged",
          ts.simulate({"checked": False, "kept": 0, "attempts": [att([0.9])]}, 0.5)["flagged"] is None)
    check("csv written", (tmp / "analysis" / "threshold_sweep.csv").exists())

    width = max(len(n) for n, _ in checks)
    for name, ok in checks:
        print(f"{'OK ' if ok else 'BAD'} {name:{width}}")
    bad = sum(not ok for _, ok in checks)
    print(f"\n{len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)

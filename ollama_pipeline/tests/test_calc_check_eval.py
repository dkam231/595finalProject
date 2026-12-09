"""
analysis/calc_check_eval.py offline, on the guard file of test_c2_metrics.py with attempt-1 answers,
spans and evidence filled in:
  q1 wrong C1 answer, its only span is a number found in the evidence   -> cleared (a wrong answer let through)
  q2 wrong C1 answer, its span is a company name                         -> stays flagged
  q3 correct C1 answer, its span is a ratio computed from evidence numbers -> cleared
  q0, q4 not flagged
Also runs calc_check.py's self-test.

    python tests/test_calc_check_eval.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "analysis"))
sys.path.insert(0, str(HERE))

import calc_check_eval as ce  # noqa: E402
from test_analyze_guard import build  # noqa: E402
from test_c2_metrics import enrich  # noqa: E402

ATTEMPT_1 = {
    "q1": ("Nvidia Nvidia revenue was 5.5", "revenue 5.5", "5.5"),
    "q2": ("Nvidia Nvidia is larger", "revenue 7", "Nvidia"),
    "q3": ("PayPal ratio = 10 / 4 = 2.5", "assets 10 liabilities 4", "2.5"),
}


def fill(out: Path) -> None:
    path = out / "guard/qwen/c0ffee.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for r in rows:
        if r["example_id"] in ATTEMPT_1:
            answer, evidence, span = ATTEMPT_1[r["example_id"]]
            start = answer.rindex(span)
            r["evidence"] = [{"id": "e1", "text": evidence}]
            r["generations"][0]["detection"].update(
                checked_answer=answer, spans=[{"start": start, "end": start + len(span), "text": span, "confidence": 0.9}])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_tests():
    tmp = Path(tempfile.mkdtemp())
    exp, out = build(tmp)
    enrich(out)
    fill(out)
    table = ce.main(["--export", str(exp), "--guard-root", str(out), "--grading", str(out / "grading"),
                     "--models", "qwen", "--out-dir", str(tmp / "analysis")])
    r = table[0]
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    check("retry rate 3/5 -> 1/5", (r["retry_rate_before"], r["retry_rate_after"]) == (0.6, 0.2))
    check("cleared: q3 correct, q1 wrong", (r["cleared_answers"], r["cleared_correct"], r["cleared_wrong"]) == (2, 1, 1))
    check("detector before: P 2/3, R 2/3", (r["det_precision_before"], r["det_recall_before"]) == (0.6667, 0.6667))
    check("detector after: P 1, R 1/3", (r["det_precision_after"], r["det_recall_after"]) == (1.0, 0.3333))
    check("spans: 3, cleared 2 (grounded 1, computed 1)",
          (r["spans"], r["spans_cleared"], r.get("numbers_grounded"), r.get("numbers_computed")) == (3, 2, 1, 1))
    samples = [json.loads(line) for line in (tmp / "analysis/calc_check_samples.jsonl").read_text().splitlines()]
    check("samples: q1 as cleared_wrong", [(s["kind"], s["example_id"]) for s in samples] == [("cleared_wrong", "q1")])
    check("unflagged record: nothing to clear",
          ce.recheck({"status": "ok", "guard": {}, "generations": [{"detection": {"needs_retry": False, "spans": []}}]})
          ["flagged_after"] is False)
    check("flagged without spans (empty answer) stays flagged",
          ce.recheck({"status": "ok", "guard": {}, "generations": [{"detection": {"needs_retry": True, "spans": [],
                                                                                    "checked_answer": ""}}]})
          ["flagged_after"] is True)
    check("skipped record: None", ce.recheck({"status": "ok", "guard": {"skipped": "no_evidence"}}) is None)
    selftest = subprocess.run([sys.executable, str(HERE.parent / "calc_check.py")], capture_output=True, text=True)
    check("calc_check.py self-test", selftest.returncode == 0 and "BAD" not in selftest.stdout)

    width = max(len(n) for n, _ in checks)
    for name, ok in checks:
        print(f"{'OK ' if ok else 'BAD'} {name:{width}}")
    bad = sum(not ok for _, ok in checks)
    print(f"\n{len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)

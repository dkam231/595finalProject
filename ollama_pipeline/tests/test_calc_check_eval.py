"""
analysis/calc_check_eval.py offline, on the guard file of test_c2_metrics.py with attempt-1 answers,
spans and evidence filled in (C1 verdicts: q0 correct, q1 wrong, q2 wrong, q3 correct, q4 wrong):

  q1  answer "5.5", span on it; 5.5 is in the evidence     -> calc clears it; answer_only keeps it
  q2  answer "Nvidia", spans on "Nvidia" and on "larger"   -> kept by every variant (no numbers, in the answer)
  q3  answer "2.5", span on the explanation's 10 / 4 = 2.5 -> cleared by every variant
  q0, q4 not flagged

    as_run       q1 q2 q3   3/5   P 2/3  R 2/3
    calc         q2         1/5   P 1    R 1/3
    answer_only  q1 q2      2/5   P 1    R 2/3
    answer_calc  q2         1/5   P 1    R 1/3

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

# answer, explanation, evidence, spans as (text, occurrence: 0 = first, -1 = last)
ATTEMPT_1 = {
    "q1": ("5.5", "Nvidia revenue was 5.5", "revenue 5.5", [("5.5", 0)]),
    "q2": ("Nvidia", "Nvidia is larger", "revenue 7", [("Nvidia", 0), ("larger", 0)]),
    "q3": ("2.5", "ratio = 10 / 4 = 2.5", "assets 10 liabilities 4", [("2.5", -1)]),
}


def fill(out: Path) -> None:
    path = out / "guard/qwen/c0ffee.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for r in rows:
        if r["example_id"] in ATTEMPT_1:
            answer, explanation, evidence, spans = ATTEMPT_1[r["example_id"]]
            checked = f"{answer} {explanation}"
            r["evidence"] = [{"id": "e1", "text": evidence}]
            r["generations"][0]["parsed_answer"] = {"answer": answer, "explanation": explanation}
            found = []
            for text, which in spans:
                start = checked.index(text) if which == 0 else checked.rindex(text)
                found.append({"start": start, "end": start + len(text), "text": text, "confidence": 0.9})
            r["generations"][0]["detection"].update(checked_answer=checked, spans=found)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_tests():
    tmp = Path(tempfile.mkdtemp())
    exp, out = build(tmp)
    enrich(out)
    fill(out)
    table = ce.main(["--export", str(exp), "--guard-root", str(out), "--grading", str(out / "grading"),
                     "--models", "qwen", "--out-dir", str(tmp / "analysis")])
    v = {r["variant"]: r for r in table}
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    expect = {"as_run": (0.6, 0.6667, 0.6667), "calc": (0.2, 1.0, 0.3333),
              "answer_only": (0.4, 1.0, 0.6667), "answer_calc": (0.2, 1.0, 0.3333)}
    for name, want in expect.items():
        got = (v[name]["retry_rate"], v[name]["det_precision"], v[name]["det_recall"])
        check(f"{name}: retry rate, P, R = {want}", got == want)
    check("calc clears q3 (correct) and q1 (wrong)", (v["calc"]["cleared_correct"], v["calc"]["cleared_wrong"]) == (1, 1))
    check("answer_only clears q3 only", (v["answer_only"]["cleared_correct"], v["answer_only"]["cleared_wrong"]) == (1, 0))
    check("calc spans: 4, cleared 2, kept 2 without a number",
          (v["calc"]["spans"], v["calc"]["spans_cleared"], v["calc"]["spans_kept_no_number"],
           v["calc"]["spans_kept_unverified_number"]) == (4, 2, 2, 0))
    check("answer field located in every answer", v["answer_only"]["not_aligned"] == 0)
    samples = [json.loads(line) for line in (tmp / "analysis/calc_check_samples.jsonl").read_text().splitlines()]
    check("samples: q1 cleared_wrong under calc", ("calc", "cleared_wrong", "q1") in
          {(s["variant"], s["kind"], s["example_id"]) for s in samples})
    check("unflagged record: no variant flags it",
          not any(ce.recheck({"status": "ok", "guard": {}, "generations": [
              {"detection": {"needs_retry": False, "spans": []}}]})[f"flag_{x}"] for x in ce.VARIANTS))
    check("flagged without spans (empty answer): every variant flags it",
          all(ce.recheck({"status": "ok", "guard": {}, "generations": [
              {"detection": {"needs_retry": True, "spans": [], "checked_answer": ""}}]})[f"flag_{x}"] for x in ce.VARIANTS))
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

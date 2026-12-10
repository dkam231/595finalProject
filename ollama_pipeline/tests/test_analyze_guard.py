"""
analysis/analyze_guard.py offline, on the same tiny export and guard file as test_grade_guard.py:
q0 correct both times, q1 fixed (wrong -> correct), q2 and q4 wrong both times,
q3 broken (correct -> abstained), qx excluded.

    python tests/test_analyze_guard.py
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "analysis"))
sys.path.insert(0, str(HERE))

import analyze_guard as ag  # noqa: E402
import grade_guard as gg  # noqa: E402
from test_grade_guard import G, FakeJudge, FakeVerifier, example, result  # noqa: E402


def build(tmp: Path) -> tuple[Path, Path]:
    exp, out = tmp / "export", tmp / "out"
    q = "Which company has the higher annual total revenue between Nvidia and PayPal?"
    examples = [example(f"q{i}", q, "PayPal") for i in range(5)] + [
        {**example("qx", "Chart question", "Yes"), "eligibility": "excluded"}]
    c1 = [result("q0", "PayPal"), result("q1", "Nvidia"), result("q2", "Nvidia"), result("q3", "PayPal"),
          result("q4", "Nvidia"), result("qx", None, status="excluded")]
    frozen = [G.freeze_record(r) for r in c1]
    (exp / "questions").mkdir(parents=True)
    (exp / "grading/verdicts").mkdir(parents=True)
    (exp / "questions/examples.jsonl").write_text("".join(json.dumps(e) + "\n" for e in examples))
    aliases = {"PayPal": ["PYPL"], "Nvidia": ["NVDA"]}
    (exp / "grading/aliases.json").write_text(json.dumps(aliases))
    (exp / "grading/responses-final-assertion-v2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in frozen))
    ex = {e["id"]: e for e in examples}
    first = G.grade_all(frozen, ex, aliases, FakeJudge())
    sets = {"qwen_judge": first, "consensus": G.second_opinion(first, ex, FakeVerifier(), "cid"),
            "xverify": G.verify_all(frozen, ex, aliases, FakeVerifier(), "vid")}
    for name, rows in sets.items():
        (exp / f"grading/verdicts/{name}.jsonl").write_text("".join(json.dumps(v, default=str) + "\n" for v in rows))
    guard = [result("q0", "PayPal", "guard"), result("q1", "PayPal", "guard"), result("q2", "Nvidia", "guard"),
             result("q3", "Insufficient evidence", "guard"), result("q4", "Nvidia", "guard"),
             result("qx", None, "guard", status="excluded")]
    gpath = out / "guard/qwen/c0ffee.jsonl"
    gpath.parent.mkdir(parents=True)
    gpath.write_text("".join(json.dumps(r) + "\n" for r in guard))
    gg.load_judge = lambda config: FakeJudge()
    gg.load_verifier = lambda config, path, n_ctx=None: FakeVerifier()
    gg.main(["--guard-root", str(out), "--export", str(exp), "--config", "x", "--verifier-path", "y",
             "--out-dir", str(out), "--allow-failed-contract"])
    return exp, out


def mark_failed_retries(out: Path, qids: set) -> None:
    """The guard retried these questions and no retry passed (it kept attempt 1)."""
    path = out / "guard/qwen/c0ffee.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for r in rows:
        r["guard"] = {"retried": r["example_id"] in qids, "final_attempt": 1}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_tests():
    tmp = Path(tempfile.mkdtemp())
    exp, out = build(tmp)
    mark_failed_retries(out, {"q2"})                 # q2: wrong under C1 and the guard, retries failed
    ag.main(["--export", str(exp), "--grading", str(out / "grading"), "--models", "qwen",
             "--out-dir", str(tmp / "analysis")])
    res = ag.analyze(gg.load_export(exp), out / "grading", ["qwen"], out)
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    m = {r["policy"]: r for r in res["metrics"] if r["grader"] == "consensus"}
    check("c1: 2 correct, 3 wrong, 5 answered", (m["c1"]["correct"], m["c1"]["wrong"], m["c1"]["answered"]) == (2, 3, 5))
    check("guard: 2 correct, 2 wrong, 1 abstained", (m["guard"]["correct"], m["guard"]["wrong"], m["guard"]["abstained"]) == (2, 2, 1))
    check("keep_answer: the abstaining retry is not taken", (m["keep_answer"]["correct"], m["keep_answer"]["abstained"]) == (3, 0))
    check("precision: guard 2/4", m["guard"]["precision"] == 0.5)
    mc = {(r["policy"], r["on"]): r for r in res["mcnemar"] if r["grader"] == "consensus"}
    check("mcnemar guard/correct: lost 1, gained 1, p=1", (mc[("guard", "correct")]["only_c1"],
          mc[("guard", "correct")]["only_policy"], mc[("guard", "correct")]["p"]) == (1, 1, 1.0))
    check("mcnemar guard/wrong: one wrong answer removed", mc[("guard", "wrong")]["only_c1"] == 1
          and mc[("guard", "wrong")]["only_policy"] == 0)
    tr = {(r["c1"], r["guard"]): r["n"] for r in res["transitions"] if r["grader"] == "consensus"}
    check("transitions: wrong->correct 1, correct->abstained 1", tr == {("wrong", "correct"): 1, ("correct", "abstained"): 1})
    check("exact McNemar p", ag.mcnemar_exact(0, 6) == 0.03125 and ag.mcnemar_exact(3, 3) == 1.0)
    check("fail_closed: q2's failed retries become an abstention (2 correct, 1 wrong, 2 abstained)",
          (m["fail_closed"]["correct"], m["fail_closed"]["wrong"], m["fail_closed"]["abstained"]) == (2, 1, 2))
    check("phi_1: C1 -0.2, guard 0, fail_closed +0.2",
          (m["c1"]["phi_1"], m["guard"]["phi_1"], m["fail_closed"]["phi_1"]) == (-0.2, 0.0, 0.2))
    phi = {r["policy"]: r for r in res["phi"]}
    check("phi_1 deltas vs C1: guard +0.2, fail_closed +0.4, with CIs around them",
          phi["guard"]["delta"] == 0.2 and phi["fail_closed"]["delta"] == 0.4
          and phi["fail_closed"]["ci95_low"] <= 0.4 <= phi["fail_closed"]["ci95_high"]
          and phi["fail_closed"]["retries_failed"] == 1)
    no_guard = ag.analyze(gg.load_export(exp), out / "grading", ["qwen"], tmp / "nowhere")
    check("fail_closed left out without guard records",
          {r["policy"] for r in no_guard["metrics"]} == {"c1", "guard", "keep_answer"})
    check("csv files written", all((tmp / "analysis" / f"{n}.csv").exists() for n in res))

    width = max(len(n) for n, _ in checks)
    for name, ok in checks:
        print(f"{'OK ' if ok else 'BAD'} {name:{width}}")
    bad = sum(not ok for _, ok in checks)
    print(f"\n{len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)

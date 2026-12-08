"""
grade_guard.py offline: a tiny baseline export, a guard file where some answers are C1's and some were
changed, and a fake judge and verifier. No model, no GPU.

    python tests/test_grade_guard.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grade_guard as gg  # noqa: E402
from team_llm import _root_module  # noqa: E402

G = _root_module("grading")
DV = "dv1"


def example(qid, question, gold, task="FinancialTable"):
    return {"id": qid, "question": question, "gold_answers": [gold], "gold_answer": gold, "task": task,
            "dataset_version": DV, "eligibility": "eligible", "companies": ["PayPal", "Nvidia"]}


def result(qid, answer, system="baseline", status="ok"):
    text = json.dumps({"answer": answer, "explanation": "because"}) if answer is not None else None
    return {"cohort_id": "c0ffee", "model": "qwen", "system": system, "example_id": qid, "dataset_version": DV,
            "task": "FinancialTable", "status": status,
            "final": {"text": text, "finish_reason": "stop", "status": "ok", "output_tokens": 10},
            "generations": [{"text": text, "finish_reason": "stop", "status": "ok"}]}


class FakeJudge:
    identity = {"fake": "judge"}

    def complete(self, prompt, system_prompt):
        ok = '"PayPal"' in prompt.split("FINAL ANSWER TO GRADE:")[1].split("RUBRIC:")[0]
        return json.dumps({"verdict": "match" if ok else "mismatch",
                           "reason_code": "entity_choice_match" if ok else "wrong_entity", "reason": "fake"})

    def close(self):
        pass


class FakeVerifier:
    identity = {"kind": "xverify", "fake": True}

    def verify(self, question, references, assertion):
        ok = "paypal" in assertion.lower()
        return ("match" if ok else "mismatch"), ["Correct" if ok else "Incorrect"]

    def close(self):
        pass


def run_tests():
    tmp = Path(tempfile.mkdtemp())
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
    (exp / "grading/aliases.json").write_text(json.dumps({"PayPal": ["PYPL"], "Nvidia": ["NVDA"]}))
    (exp / "grading/responses-final-assertion-v2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in frozen))
    data0 = {"examples": {e["id"]: e for e in examples}, "aliases": {"PayPal": ["PYPL"], "Nvidia": ["NVDA"]}}
    judge, verifier = FakeJudge(), FakeVerifier()
    first = G.grade_all(frozen, data0["examples"], data0["aliases"], judge)
    sets = {"qwen_judge": first,
            "consensus": G.second_opinion(first, data0["examples"], verifier, "cid"),
            "xverify": G.verify_all(frozen, data0["examples"], data0["aliases"], verifier, "vid")}
    for name, rows in sets.items():
        (exp / f"grading/verdicts/{name}.jsonl").write_text("".join(json.dumps(v, default=str) + "\n" for v in rows))

    # Guard: q0, q2, qx unchanged; q1 fixed (Nvidia -> PayPal); q3 broken (PayPal -> abstain); q4 unchanged.
    guard = [result("q0", "PayPal", "guard"), result("q1", "PayPal", "guard"), result("q2", "Nvidia", "guard"),
             result("q3", "Insufficient evidence", "guard"), result("q4", "Nvidia", "guard"),
             result("qx", None, "guard", status="excluded")]
    gpath = out / "guard/qwen/c0ffee.jsonl"
    gpath.parent.mkdir(parents=True)
    gpath.write_text("".join(json.dumps(r) + "\n" for r in guard))

    gg.load_judge = lambda config: FakeJudge()
    gg.load_verifier = lambda config, path: FakeVerifier()
    gg.main(["--guard-root", str(out), "--export", str(exp), "--config", "x", "--verifier-path", "y",
             "--out-dir", str(out), "--allow-failed-contract"])

    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    verdicts = {name: {json.loads(l)["example_id"]: json.loads(l)
                       for l in open(out / f"grading/qwen/{name}.jsonl")} for name in gg.GRADERS}
    check("one verdict per guard record", all(len(v) == len(guard) for v in verdicts.values()))
    check("unchanged answers reuse C1 verdicts",
          all("reused_from" in verdicts[n][q] for n in gg.GRADERS for q in ("q0", "q2", "q4", "qx")))
    check("changed answers are graded, not reused",
          all("reused_from" not in verdicts[n][q] for n in gg.GRADERS for q in ("q1", "q3")))
    check("fixed answer matches", all(verdicts[n]["q1"]["verdict"] == "match" for n in gg.GRADERS))
    check("abstention scores no_answer", all(verdicts[n]["q3"]["verdict"] == "no_answer" for n in gg.GRADERS))
    check("excluded stays ineligible", verdicts["qwen_judge"]["qx"]["tier"] == "ineligible")
    rows = list(__import__("csv").DictReader(open(out / "grading/summary.csv")))
    r = {row["grader"]: row for row in rows}
    check("summary: 5 eligible, 2 changed", all(row["eligible_n"] == "5" and row["changed_n"] == "2" for row in rows))
    check("summary: C1 2/5 -> guard 2/5, fixed 1, broken 1",
          all(r[n]["c1_match"] == "2" and r[n]["guard_match"] == "2" and r[n]["fixed"] == "1" and r[n]["broken"] == "1"
              for n in gg.GRADERS))

    for name in gg.GRADERS:
        report = list(__import__("csv").DictReader(open(out / f"grading/report-{name}.csv")))
        overall = {row["system"]: row for row in report if row["task"] == "ALL"}
        check(f"report-{name}: C1 and guard rows",
              set(overall) == {"baseline", "guard"} and overall["guard"]["eligible_n"] == "5"
              and "strict_score" not in report[0])
        check(f"report-{name}: guard has 1 abstention, C1 none",
              overall["guard"]["outcome_abstained_n"] == "1" and overall["baseline"]["outcome_abstained_n"] == "0")
    check("guard responses written", len(open(out / "grading/qwen/responses.jsonl").readlines()) == len(guard))

    width = max(len(n) for n, _ in checks)
    for name, ok in checks:
        print(f"{'OK ' if ok else 'BAD'} {name:{width}}")
    bad = sum(not ok for _, ok in checks)
    print(f"\n{len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)

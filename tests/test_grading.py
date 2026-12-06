"""CPU tests for the post-run grader. No model weights: judges are fakes."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import grading as G  # noqa: E402

ALIASES = {"Advanced Micro Devices": ["AMD"], "Fastenal": ["FAST"], "Nvidia": ["NVDA"], "PayPal": ["PYPL"],
           "Adobe Inc.": ["ADBE"], "Take-Two Interactive": ["TTWO"]}
AMD_FAST = {"id": "amdfast", "dataset_version": "v", "task": "StockPrice", "eligibility": "eligible",
            "question": "What were the closing stock prices for Advanced Micro Devices and Fastenal recorded on "
                        "January 20, 2022?",
            "gold_answers": ["AMD had a closing stock price of 121.89 USD, while FAST had a closing stock price of "
                             "56.17 USD."], "companies": ["Advanced Micro Devices", "Fastenal"]}
PAYPAL = {"id": "paypal", "dataset_version": "v", "task": "FinancialTable", "eligibility": "eligible",
          "question": "As of December 31, 2022, which company has the higher annual total revenue between Nvidia and "
                      "PayPal, considering Nvidia's total revenue is 26914000000 USD and PayPal's total revenue is "
                      "27518000000 USD?", "gold_answers": ["PayPal has the higher annual total revenue."],
          "companies": ["Nvidia", "PayPal"]}
ADOBE = {"id": "adobe", "dataset_version": "v", "task": "FinancialTable", "eligibility": "eligible",
         "question": "How did Adobe Inc.'s current net receivables change from Q4 2022 to the end of 2022?",
         "gold_answers": ["No change"], "companies": ["Adobe Inc."]}
TTWO = {"id": "ttwo", "dataset_version": "v", "task": "StockPrice", "eligibility": "eligible",
        "question": "What was the low stock price of Take-Two Interactive on 2022-11-01?",
        "gold_answers": ["115.96 USD"], "companies": ["Take-Two Interactive"]}
TREND = {"id": "trend", "dataset_version": "v", "task": "StockPrice", "eligibility": "eligible",
         "question": "Did the stock price of Illumina, Inc. show a similar trend to that of Lam Research?",
         "gold_answers": ["No"], "companies": ["Illumina, Inc.", "Lam Research"]}


def det(assertion, example):
    return G.deterministic_verdict(assertion, G.references_of(example), example, ALIASES)


def result(text, finish="stop", status="ok", example=AMD_FAST, **extra):
    return {"cohort_id": "c", "model": "qwen", "system": "multiagent", "example_id": example["id"],
            "dataset_version": "v", "task": example["task"], "status": status,
            "final": {"text": text, "finish_reason": finish, "status": "ok", "output_tokens": 10,
                      "output_token_budget": 8192}, **extra}


# ------------------------------------------------------------------ extraction and distinct outcomes
def test_freeze_keeps_truncation_missing_final_and_abstention_distinct():
    cases = {
        '{"answer": "PayPal", "explanation": "x"}': G.ANSWERED,
        '{"answer": "Insufficient evidence to calculate EPS"}': G.ABSTAINED,
        '{"answer": "INSUFFICIENT EVIDENCE"}': G.ABSTAINED,
        "<think>still thinking": G.UNFINISHED,
        "I think the answer is PayPal.": G.MISSING_FINAL,
    }
    for text, outcome in cases.items():
        assert G.freeze_record(result(text))["outcome"] == outcome, text
    truncated = G.freeze_record(result('{"answer": "PayPal"}', finish="length"))
    assert truncated["outcome"] == G.TRUNCATED and truncated["assertion"] == "PayPal"
    assert G.freeze_record(result("", status="error"))["outcome"] == G.RUNTIME_ERROR
    assert G.freeze_record({**result(""), "status": "excluded", "final": {}})["outcome"] == G.EXCLUDED


def test_freeze_saves_raw_text_stop_reason_calls_and_stable_hashes():
    r = result('<think>a</think>{"answer": "115.96"}', example=TTWO,
               generations=[{"finish_reason": "length"}, {"finish_reason": "stop"}, {"finish_reason": "stop"},
                            {"finish_reason": "stop"}],
               specialists=[{"role": "technical"}, {"role": "sentiment"}, {"role": "financial"}])
    record = G.freeze_record(r)
    assert record["raw_final_text"].startswith("<think>") and record["finish_reason"] == "stop"
    assert record["any_call_at_limit"] and [c["role"] for c in record["calls"]][0] == "technical"
    assert record["assertion"] == "115.96" and record["extractor_version"] == G.EXTRACTOR_VERSION
    assert G.freeze_record(r)["response_hash"] == record["response_hash"]
    changed = G.freeze_record({**r, "final": {**r["final"], "text": '{"answer": "116"}'}})
    assert changed["response_id"] == record["response_id"] and changed["response_hash"] != record["response_hash"]


def test_extractor_repairs_are_visible():
    # Llama: unquoted explanation after a valid answer field.
    assert G.extract_final_assertion('{\n "answer": 115.96,\n "explanation": The low price was 115.96\n}') == (
        "115.96", "answer_field")
    # Phi: fenced JSON with invalid \' escapes.
    text = '```json\n{"answer": "No change", "explanation": "IDs [\\\'A\\\']"}\n```'
    assert G.extract_final_assertion(text) == ("No change", "json_repaired")
    assert G.extract_final_assertion('{"answer": "Yes"}') == ("Yes", "json")


def test_extractor_reads_answer_after_explanation():
    # experiments.explanation_first puts the answer key after the explanation.
    text = '{"explanation": "Airbnb P/S 34.32 > Apple 30.77, so Apple is cheaper.", "answer": "Apple", "evidence_ids": []}'
    assert G.extract_final_assertion(text) == ("Apple", "json")
    # A broken explanation now comes before the answer; the answer-field repair still finds it.
    broken = '{"explanation": Apple P/S 30.77 is lower, "answer": "Apple Inc.", "evidence_ids": []}'
    assert G.extract_final_assertion(broken) == ("Apple Inc.", "answer_field")


# ------------------------------------------------------------------------------ deterministic tier
def test_company_choice_short_answer():
    assert det("PayPal", PAYPAL) == ("match", "entity_choice_match")
    assert det("PayPal has the higher annual total revenue.", PAYPAL) == ("match", "equivalent_wording")
    assert det("Nvidia", PAYPAL) == ("mismatch", "wrong_entity")
    assert det("PayPal has the lower revenue", PAYPAL) is None  # prose goes to the judge


def test_multi_entity_prices_in_either_order_and_format():
    for assertion in ('{"AMD": 121.89, "FAST": 56.17}', '{"FAST": 56.17, "AMD": 121.89}',
                      "{'Advanced Micro Devices': 121.89, 'Fastenal': 56.17}",
                      '{"Advanced Micro Devices": {"closing_price": 121.89, "symbol": "AMD"}, '
                      '"Fastenal": {"closing_price": 56.17, "symbol": "FAST"}}',
                      "Advanced Micro Devices: $121.89, Fastenal: $56.17",
                      "On January 20, 2022 Fastenal closed at 56.17 USD and AMD closed at 121.89 USD."):
        assert det(assertion, AMD_FAST) == ("match", "entity_pairs_match"), assertion


def test_multi_entity_swapped_wrong_and_missing_parts_fail():
    assert det('{"AMD": 56.17, "FAST": 121.89}', AMD_FAST) == ("mismatch", "swapped_values")
    assert det("AMD: $121.89, Fastenal: $57.00", AMD_FAST) == ("mismatch", "wrong_value")
    assert det('{"AMD": 121.89}', AMD_FAST) is None or det('{"AMD": 121.89}', AMD_FAST)[0] == "mismatch"
    assert det("AMD closed at 121.89 USD while Fastenal was flat", AMD_FAST) == ("mismatch", "missing_part")


def test_safe_numeric_and_unit_equivalence():
    assert det("115.96", TTWO) == ("match", "numeric_equivalent")
    assert det("$115.96", TTWO) == ("match", "numeric_equivalent")
    assert det("115.960 USD", TTWO) == ("match", "numeric_equivalent")
    assert det("115.9", TTWO) == ("mismatch", "wrong_value")
    assert det("115.96 EUR", TTWO) is None  # unit conflict: not decided deterministically
    assert det("The low was 115.96", TTWO) is None


def test_yes_no_polarity_only_on_leading_token():
    assert det("No, the trends were not similar.", TREND) == ("match", "polarity_match")
    assert det("Yes", TREND) == ("mismatch", "wrong_polarity")
    assert det("No similar trend identified due to insufficient data", TREND) is None


def test_zero_change_and_balance_answers_go_to_the_judge():
    assert det("No change", ADOBE) == ("match", "equivalent_wording")
    assert det("unchanged", ADOBE) is None
    assert det("2070000000", ADOBE) is None


# --------------------------------------------------------------------------------------------- judge
class RecordingJudge:
    identity = {"checkpoint_identity": "fake", "temperature": 0.0}

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, prompt, system_prompt):
        self.prompts.append(system_prompt + "\n" + prompt)
        return self.reply(prompt) if callable(self.reply) else self.reply


def test_judge_is_blind_to_generator_system_and_run_and_sees_one_answer():
    judge = RecordingJudge('{"verdict": "match", "reason_code": "zero_change_equivalent", "reason": "same"}')
    record = G.freeze_record({**result('{"answer": "unchanged", "explanation": "secret rationale"}', example=ADOBE),
                              "model": "qwen-SECRET", "system": "multiagent", "cohort_id": "cohort-SECRET"})
    verdict = G.grade_record(record, ADOBE, ALIASES, judge)
    assert verdict["tier"] == "judge" and verdict["verdict"] == "match" and verdict["point"] == 1
    (prompt,) = judge.prompts
    for hidden in ("qwen", "SECRET", "multiagent", "baseline", "cohort", "secret rationale", record["response_id"]):
        assert hidden not in prompt
    assert "unchanged" in prompt and "No change" in prompt and "level_not_change" in prompt


def test_judge_output_must_be_a_valid_json_verdict():
    ok = G.parse_judge_output('<think>hmm</think>{"verdict":"mismatch","reason_code":"swapped_values","reason":"x"}')
    assert ok["verdict"] == "mismatch" and ok["valid"]
    for bad in ("", "match", '{"verdict": "correct", "reason_code": "x"}',
                '{"verdict": "match", "reason_code": "swapped_values"}'):
        parsed = G.parse_judge_output(bad)
        assert parsed["verdict"] == "needs_review" and parsed["reason_code"] == "judge_invalid_output"


def test_judge_contract_gate_rejects_a_lenient_judge_and_accepts_a_correct_one():
    expected = {c["assertion"]: c["expect"] for c in G.JUDGE_CONTRACT}
    codes = {"match": "equivalent_wording", "mismatch": "other_mismatch"}

    def oracle(prompt):
        assertion = json.loads(prompt.split("FINAL ANSWER TO GRADE:\n", 1)[1].split("\n", 1)[0])
        verdict = expected[assertion]
        return json.dumps({"verdict": verdict, "reason_code": codes[verdict], "reason": "ok"})

    assert G.validate_judge(RecordingJudge(oracle))["passed"]
    lenient = G.validate_judge(RecordingJudge('{"verdict":"match","reason_code":"equivalent_wording","reason":"ok"}'))
    assert not lenient["passed"]
    failed = {c["assertion"] for c in lenient["cases"] if not c["passed"]}
    assert {"2,070,000,000 USD", "AMD closed at 56.17 USD and Fastenal closed at 121.89 USD.",
            "AMD closed at 121.89 USD."} <= failed


# ---------------------------------------------------------------------- grading, storage and reports
def test_every_eligible_answer_stays_in_the_denominator_with_both_scores():
    examples = {e["id"]: e for e in (PAYPAL, TTWO, ADOBE, AMD_FAST)}
    records = [G.freeze_record(result('{"answer": "PayPal"}', example=PAYPAL)),
               G.freeze_record(result('{"answer": "Insufficient evidence"}', example=TTWO)),
               G.freeze_record(result('{"answer": "unchanged"}', example=ADOBE)),
               G.freeze_record(result('{"answer": "x"}', finish="length", example=AMD_FAST))]
    verdicts = G.grade_all(records, examples, ALIASES)
    assert [v["verdict"] for v in verdicts] == ["match", "no_answer", "pending_judge", "no_answer"]
    strict = {("c", "qwen", "multiagent", "paypal", "v"): {"correct": None}}
    (row,) = [r for r in G.summarize(records, verdicts, strict) if r["task"] == "ALL"]
    assert row["eligible_n"] == 4 and row["match_n"] == 1 and row["strict_correct_n"] == 0
    assert row["score_lower"] == 0.25 and row["score_upper"] == 0.5 and row["pending_judge_n"] == 1
    assert row["outcome_abstained_n"] == 1 and row["outcome_truncated_n"] == 1
    flagged = G.summarize(records, verdicts, strict, {"paypal": {"flag": "x"}})
    assert [r for r in flagged if r["task"] == "ALL"][0]["unflagged_score_lower"] == 0.0


def test_verdicts_are_reused_only_for_the_same_response_references_and_versions():
    judge = RecordingJudge('{"verdict": "match", "reason_code": "zero_change_equivalent", "reason": "same"}')
    record = G.freeze_record(result('{"answer": "unchanged"}', example=ADOBE))
    first = G.grade_all([record], {"adobe": ADOBE}, ALIASES, judge)
    assert len(judge.prompts) == 1 and first[0]["judge_id"] == G.judge_id(judge)
    for key in ("response_hash", "references_hash", "rubric_version", "judge_id", "extractor_version"):
        assert first[0][key]
    G.grade_all([record], {"adobe": ADOBE}, ALIASES, judge, previous=first)
    assert len(judge.prompts) == 1
    edited = {**ADOBE, "gold_answers": ["No change (0 USD)"]}
    G.grade_all([record], {"adobe": edited}, ALIASES, judge, previous=first)
    assert len(judge.prompts) == 2
    with pytest.raises(ValueError):
        G.grade_all([record], {"adobe": {**ADOBE, "dataset_version": "other"}}, ALIASES, judge)


def test_review_sheet_is_blind_and_calibration_reports_false_accepts_and_rejects():
    examples = {e["id"]: e for e in (PAYPAL, ADOBE)}
    records = [G.freeze_record(result('{"answer": "Nvidia"}', example=PAYPAL)),
               G.freeze_record(result('{"answer": "unchanged"}', example=ADOBE))]
    sheet = G.review_sheet(records, examples)
    assert all("model" not in row and "system" not in row for row in sheet)
    verdicts = [dict(v, verdict="match") for v in G.grade_all(records, examples, ALIASES)]
    labels = [dict(row, human_verdict=h, split="heldout") for row, h in zip(
        sorted(sheet, key=lambda r: r["task"]), ("mismatch", "match"))]
    rows = {r["task"]: r for r in G.calibrate(verdicts, labels)}
    assert rows["ALL"]["false_accept_rate"] == 1.0 and rows["ALL"]["false_reject_rate"] == 0.0
    with pytest.raises(ValueError):
        G.calibrate(verdicts, [dict(labels[0], response_hash="stale")])
    assert G.split_of("abc") == G.split_of("abc")


# ------------------------------------------------------------------------- full-run judge pass
def test_judge_identity_includes_its_chat_template_settings():
    checkpoint = {"identity": "ckpt", "family": "qwen", "path": "/m/q.gguf"}
    thinking = G.LocalModelJudge(SimpleNamespace(template_kwargs={"enable_thinking": True}), checkpoint)
    plain = G.LocalModelJudge(SimpleNamespace(template_kwargs={"enable_thinking": False}), checkpoint)
    assert thinking.identity["chat_template_kwargs"] == {"enable_thinking": True}
    assert G.judge_id(thinking) != G.judge_id(plain)


def test_freeze_streams_latest_result_per_example_and_skips_a_torn_final_line(tmp_path):
    path = tmp_path / "run/results/baseline/qwen/c.jsonl"
    path.parent.mkdir(parents=True)
    first = result('{"answer": "Fastenal"}', status="error")
    retry = result('{"answer": "PayPal"}', example=PAYPAL)
    retry_amd = result('{"answer": "AMD: $121.89; FAST: $56.17"}')
    path.write_text("\n".join(json.dumps(r) for r in (first, retry, retry_amd)) + '\n{"example_id": "tor')
    frozen = G.freeze([tmp_path / "run"])
    assert [(r["example_id"], r["assertion"]) for r in frozen] == [
        ("amdfast", "AMD: $121.89; FAST: $56.17"), ("paypal", "PayPal")]
    path.write_text(json.dumps(first) + '\n{"torn\n' + json.dumps(retry) + "\n")
    with pytest.raises(ValueError, match="line 2"):
        G.freeze([tmp_path / "run"])


def test_allocation_deadline_exits_75_for_requeue_and_closes_the_judge(tmp_path, monkeypatch):
    from models import RunDeadlineReached

    class DeadlineJudge(RecordingJudge):
        closed = False

        def complete(self, prompt, system_prompt):
            raise RunDeadlineReached("Reached the allocation checkpoint deadline")

        def close(self):
            DeadlineJudge.closed = True

    monkeypatch.setattr(G, "_local_judge", lambda args: DeadlineJudge(""))
    assert G.main(["validate-judge", "--run", str(tmp_path), "--judge-family", "qwen"]) == 75
    assert DeadlineJudge.closed


def test_validate_judge_exits_nonzero_when_the_contract_fails(tmp_path, monkeypatch):
    class LenientJudge(RecordingJudge):
        def close(self):
            pass

    lenient = '{"reason": "names a company", "verdict": "match", "reason_code": "entity_choice_match"}'
    monkeypatch.setattr(G, "_local_judge", lambda args: LenientJudge(lenient))
    args = ["validate-judge", "--run", str(tmp_path), "--out", str(tmp_path / "g"), "--judge-family", "qwen"]
    assert G.main(args) == 1
    saved = json.loads(next((tmp_path / "g" / "judge_contract").glob("*.json")).read_text())
    assert not saved["passed"] and saved["rubric_version"] == G.RUBRIC_VERSION


def test_judge_prompt_asks_for_the_reason_first_and_names_the_wrong_company_rule():
    prompt = G.judge_prompt(PAYPAL["question"], PAYPAL["gold_answers"], "Nvidia", "FinancialTable",
                            {"Nvidia": ["NVDA"], "PayPal": ["PYPL"]})
    assert "is a mismatch (wrong_entity)" in prompt
    assert G.JUDGE_SYSTEM.index('"reason"') < G.JUDGE_SYSTEM.index('"verdict"')
    parsed = G.parse_judge_output('{"reason": "Names Nvidia, reference says PayPal", "verdict": "mismatch", '
                                  '"reason_code": "wrong_entity"}')
    assert parsed == {"verdict": "mismatch", "reason_code": "wrong_entity",
                      "reason": "Names Nvidia, reference says PayPal", "valid": True}


# ---------------------------------------------------------------------- xVerify second opinion
class FakeVerifier:
    identity = {"kind": "xverify", "checkpoint_identity": "fake"}

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def verify(self, question, references, assertion):
        self.calls.append(assertion)
        return self.answers.get(assertion), ["raw"]

    def close(self):
        pass


def test_grader_only_codes_never_reach_the_judge_prompt():
    for code in G.GRADER_ONLY_CODES:
        assert code not in G.REASON_GUIDE
    assert {"judges_disagree", "verifier_invalid_output"} <= G.REASON_CODES["needs_review"]


def test_verifier_output_is_read_from_its_first_line():
    assert G.parse_verifier_output("Correct") == "match"
    assert G.parse_verifier_output(" [Incorrect]\n") == "mismatch"
    assert G.parse_verifier_output("Correct.\nThe values agree.") == "match"
    for bad in ("", None, "Partially correct", "I think it is correct"):
        assert G.parse_verifier_output(bad) is None


def test_a_verdict_stands_only_when_judge_and_verifier_agree():
    match, mismatch = {"verdict": "match", "reason_code": "numeric_equivalent"}, {"verdict": "mismatch",
                                                                                  "reason_code": "wrong_value"}
    assert G.combine(match, "match") == ("match", "numeric_equivalent")
    assert G.combine(mismatch, "mismatch") == ("mismatch", "wrong_value")
    assert G.combine(match, "mismatch") == ("needs_review", "judges_disagree")
    assert G.combine(mismatch, "match") == ("needs_review", "judges_disagree")
    assert G.combine(match, None) == ("needs_review", "verifier_invalid_output")
    assert G.combine({"verdict": "needs_review", "reason_code": "hedged_or_multiple"}, "match") == \
        ("needs_review", "hedged_or_multiple")


def test_second_opinion_rechecks_only_judge_verdicts():
    base = {"rubric_version": G.RUBRIC_VERSION, "judge_id": "first", "eligible": True}
    verdicts = [{**base, "example_id": "paypal", "tier": "deterministic", "verdict": "match",
                 "reason_code": "entity_choice_match", "assertion": "PayPal", "point": 1},
                {**base, "example_id": "adobe", "tier": "judge", "verdict": "match",
                 "reason_code": "zero_change_equivalent", "assertion": "Unchanged", "point": 1},
                {**base, "example_id": "paypal", "tier": "judge", "verdict": "match",
                 "reason_code": "entity_choice_match", "assertion": "Nvidia", "point": 1}]
    verifier = FakeVerifier({"Unchanged": "match", "Nvidia": "mismatch"})
    out = G.second_opinion(verdicts, {"paypal": PAYPAL, "adobe": ADOBE}, verifier, "combined")
    assert verifier.calls == ["Unchanged", "Nvidia"]
    assert [(v["tier"], v["verdict"], v["point"]) for v in out] == [
        ("deterministic", "match", 1), ("judge", "match", 1), ("judge", "needs_review", None)]
    assert all(v["judge_id"] == "combined" for v in out)
    assert out[2]["first_judge"] == {"judge_id": "first", "verdict": "match", "reason_code": "entity_choice_match"}


def test_verifier_contract_includes_the_judges_known_misses():
    expected = {c["assertion"]: c["expect"] for c in G.VERIFIER_CONTRACT}
    assert expected["Decreased by $2404000"] == "mismatch" and len(G.VERIFIER_CONTRACT) == len(G.JUDGE_CONTRACT) + 3
    assert G.validate_verifier(FakeVerifier(expected))["passed"]
    assert not G.validate_verifier(FakeVerifier({a: "match" for a in expected}))["passed"]


def test_verify_all_grades_every_answer_and_keeps_the_rule_verdict():
    examples = {e["id"]: e for e in (PAYPAL, TTWO, ADOBE, AMD_FAST)}
    records = [G.freeze_record(result('{"answer": "PayPal"}', example=PAYPAL)),
               G.freeze_record(result('{"answer": "Insufficient evidence"}', example=TTWO)),
               G.freeze_record(result('{"answer": "unchanged"}', example=ADOBE)),
               G.freeze_record(result('{"answer": "x"}', finish="length", example=AMD_FAST))]
    verifier = FakeVerifier({"PayPal": "match", "unchanged": None})
    out = G.verify_all(records, examples, ALIASES, verifier, "xv")
    assert verifier.calls == ["PayPal", "unchanged"]
    assert [(v["tier"], v["verdict"], v["point"]) for v in out] == [
        ("verifier", "match", 1), ("outcome", "no_answer", 0), ("verifier", "needs_review", None),
        ("outcome", "no_answer", 0)]
    assert out[0]["rules"]["verdict"] == "match" and out[2]["rules"] is None
    assert all(v["judge_id"] == "xv" for v in out)

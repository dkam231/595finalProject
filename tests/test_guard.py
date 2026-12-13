"""C2 (guard.py, the teammate's C2 v3) and the C1-C4 systems, with fake inference and a fake detector."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import guard
from guard import (FORMAT_PROBLEM, Grounding, clear_spans, guard_answer, normalize, reprompt, skip_reason,
                   verify)
from systems import SYSTEMS, ResearchSystems
from utils import parse_answer

from test_pipeline import cfg, price_row, sample_example  # noqa: F401  (cfg is a fixture)


# ---------------------------------------------------------------- normalization (the teammate's n2 cases)

@pytest.mark.parametrize(("src", "want"), [
    ("5,018,000,000 USD", "5018000000 USD"), ("-$1,745,200,000 USD", "-1745200000 USD"),
    ("$683 million", "683000000"), ("$5.2 billion", "5200000000"),
    ("revenue of 1.5bn euros", "revenue of 1500000000 euros"), ("$672,879,000", "672879000"),
    ("$67.2879", "67.2879"), ("940.00 EUR", "940 EUR"), ("June 30, 2022", "2022-06-30"),
    ("Jun. 30, 2022", "2022-06-30"), ("30 June 2022", "2022-06-30"), ("December 31 2022", "2022-12-31"),
    ("Q2 2022 and Q3 2022", "Q2 2022 and Q3 2022"), ("12.5% growth", "12.5% growth"), ("May 2022", "May 2022"),
    ("1,234.56", "1234.56"), ("version 3.10", "version 3.10"), ("$407.3M", "407300000"),
    ("70 / (935.6M / 100M) = 7.48", "70 / (935600000 / 100000000) = 7.48"), ("-$58.3M", "-58300000"),
    ("$12K", "12000"), ("Q1 2022, FY2022, B2B, 10-K, H1", "Q1 2022, FY2022, B2B, 10-K, H1"),
    ("5m run, 2b note", "5m run, 2b note"), ("1.5 million", "1500000"),
])
def test_normalize_writes_numbers_and_dates_one_way(src, want):
    assert normalize(src) == want


# ---------------------------------------------------------------- calculation check (the teammate's k1 cases)

def how(answer, evidence, question=""):
    return {t["raw"]: t["how"] for t in verify(answer, Grounding([evidence, question]))}


def test_calculation_check_verifies_the_answers_own_arithmetic():
    ev = '{"indicator_name": "totalCurrentAssets", "indicator_value": "6870800000"} ' \
         '{"indicator_name": "totalCurrentLiabilities", "indicator_value": "5464600000"}'
    assert all(how("1406200000 Working Capital = 6870800000 - 5464600000 = 1406200000.", ev).values())
    assert how("1406300000 Working Capital = 6870800000 - 5464600000 = 1406300000.", ev)["1406300000"] is None
    assert how("Growth = (691500000 - 624400000) / 624400000 = 10.75%.", "624400000 691500000")["10.75"] == "computed"
    assert how("Growth = (691500000 - 624400000) / 624400000 = 12.75%.", "624400000 691500000")["12.75"] is None
    assert how("Average = (54.08 + 55.1 + 56.2) / 3 = 55.13.", "54.08 55.1 56.2")["55.13"] == "computed"
    assert how("Revenue was 5.2.", "5180000000")["5.2"] == "grounded"
    assert how("Close price was 132.29 on 2022-08-02.", '"closePrice": 132.29, "record_date": "2022-08-01"'
               )["2022-08-02"] is None
    keep, cleared = clear_spans("Growth = (691500000 - 624400000) / 624400000 = 10.75%. DexCom grew.",
                                [{"start": 47, "end": 53, "text": "10.75%", "confidence": 0.9},
                                 {"start": 55, "end": 61, "text": "DexCom", "confidence": 0.8}],
                                Grounding(["624400000 691500000"]))
    assert [s["text"] for s in cleared] == ["10.75%"] and [s["text"] for s in keep] == ["DexCom"]


# ---------------------------------------------------------------- the guard loop

def gen(answer, explanation="", *, finish="stop", text=None, prompt="PROMPT"):
    text = text if text is not None else json.dumps({"answer": answer, "explanation": explanation,
                                                     "evidence_ids": []})
    return {"text": text, "parsed_answer": parse_answer(text), "status": "ok", "finish_reason": finish,
            "prompt": prompt}


class Detector:
    """Flags every answer listed in `bad` (a whole-answer span), records what it was asked."""

    def __init__(self, bad=()):
        self.bad, self.seen = set(bad), []

    def __call__(self, passages, question, answer, min_confidence):
        self.seen.append(answer)
        spans = [{"start": 0, "end": len(answer), "text": answer, "confidence": 0.9}] if answer in self.bad else []
        return {"spans": spans, "latency_s": 0.0, "checked_answer": normalize(answer)}


DOCS = [price_row("c1", "ACME", "2023-06-30", "closePrice", 110)]


def scripted(*replies):
    prompts = []
    def generate(prompt):
        prompts.append(prompt)
        return replies[len(prompts) - 1]
    return generate, prompts


def test_an_answer_the_detector_passes_is_kept_without_a_call():
    generate, prompts = scripted()
    final, retries, record = guard_answer(gen("110"), DOCS, "Close?", generate, Detector())
    assert final["parsed_answer"]["answer"] == "110" and retries == [] and prompts == []
    assert record["retried"] is False and record["stop_reason"] == "not_flagged"


def test_a_flagged_answer_is_replaced_by_the_first_retry_that_passes():
    generate, prompts = scripted(gen("Acme"), gen("110"))
    final, retries, record = guard_answer(gen("Nvidia", "Nvidia is bigger"), DOCS, "Close?", generate,
                                          Detector(bad={"Nvidia", "Acme"}))
    assert final["parsed_answer"]["answer"] == "110" and len(retries) == 2
    assert record["final_attempt"] == 3 and record["answer_changed"] and record["stop_reason"] == "passed"
    assert prompts[0].startswith("PROMPT\n\nYour previous answer:\n") and '- "Nvidia"' in prompts[0]
    assert prompts[0].endswith(guard.EXTERNAL_RETRY_INSTRUCTION)
    assert '- "Acme"' in prompts[1] and prompts[1].startswith("PROMPT\n\n")      # built on attempt 1's prompt


def test_when_no_retry_passes_attempt_one_stays():
    generate, prompts = scripted(gen("Nvidia"), gen("Nvidia"))
    final, retries, record = guard_answer(gen("Nvidia"), DOCS, "Close?", generate, Detector(bad={"Nvidia"}))
    assert final is not retries[-1] and final["parsed_answer"]["answer"] == "Nvidia"
    assert len(prompts) == 2 and record["final_attempt"] == 1 and record["stop_reason"] == "max_retries"


def test_an_abstention_passes_unchecked():
    detector = Detector(bad={"Insufficient evidence"})
    final, retries, record = guard_answer(gen("Insufficient evidence"), DOCS, "Close?", scripted()[0], detector)
    assert detector.seen == [] and retries == [] and record["abstention_first"]


def test_an_unreadable_answer_gets_the_format_prompt():
    broken = gen(None, text='{"answer": {"ACME": 110}, "explanation": "x"')
    generate, prompts = scripted(gen("110"))
    final, retries, record = guard_answer(broken, DOCS, "Close?", generate, Detector())
    assert FORMAT_PROBLEM in prompts[0] and record["format_error_first"] and final["parsed_answer"]["answer"] == "110"


def test_a_cut_off_retry_never_replaces_attempt_one():
    generate, _ = scripted(gen("110", finish="length"), gen("110", finish="length"))
    final, _, record = guard_answer(gen("Nvidia"), DOCS, "Close?", generate, Detector(bad={"Nvidia"}))
    assert final["parsed_answer"]["answer"] == "Nvidia" and record["invalid_retries"] == 2


def test_a_failed_retry_call_stops_the_retries():
    generate, prompts = scripted({"status": "error", "text": "", "parsed_answer": {}})
    final, retries, record = guard_answer(gen("Nvidia"), DOCS, "Close?", generate, Detector(bad={"Nvidia"}))
    assert len(prompts) == 1 and final["parsed_answer"]["answer"] == "Nvidia" and record["stop_reason"] == "retry_failed"


def test_a_computed_number_is_cleared_by_the_calculation_check():
    docs = [price_row("c1", "ACME", "2023-06-30", "closePrice", 110),
            price_row("c2", "ACME", "2023-06-29", "closePrice", 100)]
    detector = Detector(bad={"10"})
    final, retries, record = guard_answer(gen("10", "Change = 110 - 100 = 10."), docs, "Change?", scripted()[0],
                                          detector)
    assert retries == [] and record["detections"][0]["cleared_spans"] == ["10"]


def test_nothing_to_check_without_evidence_or_a_complete_answer():
    assert skip_reason(gen("110"), []) == "no_evidence"
    assert skip_reason(gen("110", finish="length"), DOCS) == "truncated_attempt_1"
    _, retries, record = guard_answer(gen("110"), [], "Close?", scripted()[0], Detector(bad={"110"}))
    assert retries == [] and record["skipped"] == "no_evidence"


def test_reprompt_lists_each_span_once():
    text = reprompt("P", gen("a b"), {"spans": [{"text": "a"}, {"text": "a"}, {"text": " b "}]})
    assert text.count('- "a"') == 1 and '- "b"' in text


# ---------------------------------------------------------------- C1 to C4 side by side

class Scripted:
    checkpoint = {"family": "phi"}

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        text = self.replies.pop(0)
        return {"text": text, "parsed_answer": parse_answer(text), "status": "ok", "finish_reason": "stop",
                "prompt": prompt}


REFUSE = '{"answer": "Insufficient evidence", "explanation": "No close", "evidence_ids": []}'
ANSWER = '{"answer": "110", "explanation": "closePrice", "evidence_ids": ["c1"]}'


def test_c1_c2_and_c4_share_c1s_first_call(cfg):
    cfg["experiments"].update(refusal_retry=False, refusal_retry_table=True, guard={"detector_path": "unused"})
    example = {k: v for k, v in sample_example().items() if k != "task"}
    c1 = Scripted([REFUSE])
    assert ResearchSystems(c1, cfg).run("baseline", example, DOCS)["final"]["text"] == REFUSE   # C1: no retry
    c4 = Scripted([REFUSE, ANSWER])
    out = ResearchSystems(c4, cfg).run("retry", example, DOCS)
    assert out["final"]["text"] == ANSWER and c4.prompts[0] == c1.prompts[0] and out["refusal_retry"]["retried"]
    wrong = '{"answer": "Nvidia", "explanation": "Nvidia closed higher", "evidence_ids": ["c1"]}'
    c2 = Scripted([wrong, wrong, wrong])          # "110" would be cleared: it is in the evidence
    runner = ResearchSystems(c2, cfg)
    runner._detector = Detector(bad={"Nvidia"})
    out = runner.run("guard", example, DOCS)
    assert c2.prompts[0] == c1.prompts[0] and len(c2.prompts) == 1 + 2 and out["llm_calls"] == 3
    assert out["guard"]["retried"] and out["guard"]["final_attempt"] == 1 and "refusal_retry" not in out
    assert out["system"] == "guard" and SYSTEMS == ("baseline", "guard", "multiagent", "retry")


def test_guard_without_a_detector_path_fails_loudly(cfg):
    cfg["experiments"]["guard"] = {}
    with pytest.raises(ValueError, match="detector_path"):
        ResearchSystems(Scripted([ANSWER]), cfg).guard(sample_example(), DOCS)

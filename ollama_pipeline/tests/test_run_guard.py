"""
Offline test of run_guard.py (Config 2 on the root pipeline) with records in the root code's
format, a fake generator and a fake detector. No model, GPU or LettuceDetect needed.

    python tests/test_run_guard.py

Cases: supported answer (no retry); unsupported answer fixed by a retry; unsupported answer
never fixed (keeps attempt 1); excluded, verified_table and truncated records (skipped); a
retry over the context budget (stops); a failed retry (error record, redone on the next run).
Also checks resuming, the settings guard, the chat-template check, the retry prompt, cost
accounting and --dry-run.
"""
import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_guard                                          # noqa: E402
from answer_format import parse_answer                    # noqa: E402
from normalize import normalize                           # noqa: E402
from prompts import CHALLENGE_PROBLEM, EXTERNAL_RETRY_INSTRUCTION, FORMAT_PROBLEM  # noqa: E402

TEMPLATE = {"enable_thinking": False}
SYSTEM_PROMPT = "You answer financial benchmark questions using only supplied evidence."
SETTINGS = {"max_new_tokens": 1024, "temperature": 0.0, "seed": 542, "chat_template_kwargs": TEMPLATE}
NUM = re.compile(r"-?\d[\d,.]*\d|\d")


def doc(i, text):
    return {"id": f"financial-{i}", "company": "ACME", "timestamp": "2022-06-30",
            "source_type": "financial", "timestamp_basis": "period_end_proxy", "text": text}


def generation(text, finish="stop", tokens=(100, 20)):
    return {"prompt": None, "system_prompt": SYSTEM_PROMPT, "settings": SETTINGS, "text": text,
            "parsed_answer": parse_answer(text), "input_tokens": tokens[0], "output_tokens": tokens[1],
            "finish_reason": finish, "status": "ok", "latency_s": 1.0, "inference_latency_s": 0.9,
            "cache_hit": False}


def record(qid, question, answer, explanation, evidence, *, status="ok", source="model", finish="stop", raw=None):
    text = raw if raw is not None else json.dumps({"answer": answer, "explanation": explanation,
                                                   "evidence_ids": [evidence[0]["id"]] if evidence else []})
    g = generation(text, finish)
    g["prompt"] = (f"QUESTION METADATA\n{json.dumps({'id': qid, 'question': question})}\nEVIDENCE\n"
                   + "\n\n".join(f"[{d['id']}] {d['text']}" for d in evidence) + "\nReturn the final JSON answer.")
    r = {"cohort_id": "c0ffee", "model": "qwen", "system": "baseline", "example_id": qid, "task": "FinancialTable",
         "dataset_version": "dv1", "inference_input": {"id": qid, "question": question}, "status": status,
         "evidence": evidence, "answer_source": source, "llm_calls": 1, "physical_llm_calls": 1,
         "input_tokens": 100, "output_tokens": 20, "generation_latency_s": 1.0, "inference_latency_s": 0.9,
         "observed_latency_s": 1.5, "cache_hits": 0, "invalid_citations": [], "malformed_citations": False}
    if status == "ok":
        r.update(final=g, generations=[g] if source == "model" else [])
    return r


def fake_detect(passages, question, answer, min_confidence=0.5, normalize=False):
    if "LOOP" in answer:                       # LettuceDetect on an answer longer than its input limit
        raise Exception("Truncation error: Sequence to truncate too short to respect the provided max_length")
    f = globals()["normalize"] if normalize else (lambda t: t)
    source = f(" ".join(passages) + " " + question)
    spans = [{"text": n, "confidence": 0.99} for n in (x.strip(".,") for x in NUM.findall(f(answer)))
             if len(re.sub(r"\D", "", n)) >= 3 and n.lstrip("-") not in source]
    return {"flagged": bool(spans), "spans": spans, "n_chunks": 1, "input_tokens": 50,
            "over_limit": False, "latency_s": 0.01}


class FakeGenerator:
    """Answers by question id (found in the root prompt); records every call."""
    def __init__(self, replies, template=TEMPLATE):
        self.replies, self.calls, self.template_kwargs = replies, [], dict(template)

    def identity(self):
        return {"kind": "fake", "family": "qwen", "checkpoint": "fake.gguf", "backend": "fake"}

    def generate(self, prompt, system_prompt, settings):
        self.calls.append((prompt, system_prompt, settings))
        qid = re.search(r'"id": "([^"]+)"', prompt).group(1)
        reply = self.replies[qid]
        reply = reply.pop(0) if isinstance(reply, list) else reply
        if isinstance(reply, Exception):
            return {"status": "error", "error": f"{type(reply).__name__}: {reply}", "text": "",
                    "parsed_answer": parse_answer(""), "input_tokens": None, "output_tokens": None}
        if isinstance(reply, dict):                       # raw output, e.g. cut off at the token limit
            g = generation(reply["text"], reply.get("finish", "stop"), tokens=(150, 30))
        else:
            g = generation(json.dumps({"answer": reply, "explanation": "From the evidence.",
                                       "evidence_ids": ["financial-1"]}), tokens=(150, 30))
        g.update(prompt=prompt, system_prompt=system_prompt, settings=settings)
        return g


def args_for(tmp, **kw):
    a = dict(baseline_root=str(tmp / "root"), config="x", models=None, out_dir=str(tmp / "out"),
             max_retries=2, min_confidence=0.5, limit=None, dry_run=False)
    a.update(kw)
    return argparse.Namespace(**a)


def run_tests():
    tmp = Path(tempfile.mkdtemp())
    ev = [doc(1, "Net income = 683000000 USD"), doc(2, "Net income = 734000000 USD")]
    records = [
        record("q_ok", "How did net income change?", "Increased", "From 683000000 to 734000000 USD.", ev),
        record("q_fix", "How did net income change?", "51000000 USD", "Difference.", ev),
        record("q_keep", "How did net income change?", "51000000 USD", "Difference.", ev),
        record("q_excl", "Excluded question", None, None, ev, status="excluded"),
        record("q_vt", "Computed by table code", "1.5", "", ev, source="verified_table"),
        record("q_trunc", "Truncated", None, None, ev, finish="length", raw="<think>long reasoning without end"),
        record("q_ctx", "Context limit", "999999 USD", "", ev),
        record("q_err", "Failing retry", "888888 USD", "", ev),
        record("q_noev", "Nothing retrieved", "777777 USD", "", []),
    ]
    path = tmp / "root" / "baseline" / "qwen" / "c0ffee.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    replies = {"q_fix": "Increased from 683000000 to 734000000 USD", "q_keep": "51000000 USD",
               "q_ctx": ValueError("Prompt plus output budget exceeds context; reduce passage length"),
               "q_err": RuntimeError("server crashed")}
    gen = FakeGenerator(replies)
    stats = run_guard.process_file(path, args_for(tmp), gen, fake_detect, "fake-detector")
    out_path = tmp / "out" / "guard" / "qwen" / "c0ffee.jsonl"
    out = {r["example_id"]: r for r in run_guard.read_latest(out_path)}
    g = {k: v["guard"] for k, v in out.items()}
    checks = []
    def check(name, cond):
        checks.append((name, bool(cond)))

    check("supported answer: no retry, attempt 1", g["q_ok"]["attempts"] == 1 and g["q_ok"]["stop_reason"] == "passed")
    check("fixed by retry: final attempt 2", g["q_fix"]["final_attempt"] == 2 and g["q_fix"]["answer_changed"]
          and out["q_fix"]["final"]["parsed_answer"]["answer"].startswith("Increased"))
    check("never fixed: 3 attempts, keeps attempt 1", g["q_keep"]["attempts"] == 3 and g["q_keep"]["final_attempt"] == 1
          and g["q_keep"]["stop_reason"] == "max_retries" and out["q_keep"]["final"]["role"] == "attempt_1")
    check("excluded: skipped, status kept", g["q_excl"]["skipped"] == "baseline_status_excluded" and out["q_excl"]["status"] == "excluded")
    check("verified_table: skipped", g["q_vt"]["skipped"] == "no_model_answer")
    check("truncated: skipped", g["q_trunc"]["skipped"] == "truncated_attempt_1")
    check("no evidence: skipped, attempt 1 kept", g["q_noev"]["skipped"] == "no_evidence"
          and out["q_noev"]["status"] == "ok" and len(out["q_noev"]["generations"]) == 1)
    check("context limit: stops, keeps attempt 1", g["q_ctx"]["stop_reason"] == "context_limit" and g["q_ctx"]["final_attempt"] == 1)
    check("failed retry: error record", out["q_err"]["status"] == "error" and "server crashed" in out["q_err"]["error"])
    check("system is guard, cohort kept", all(r["system"] == "guard" and r["cohort_id"] == "c0ffee" for r in out.values()))
    check("cost: llm_calls = 1 + retries", out["q_keep"]["llm_calls"] == 3 and out["q_fix"]["llm_calls"] == 2
          and out["q_ok"]["llm_calls"] == 1)
    check("cost: tokens add retries", out["q_keep"]["input_tokens"] == 100 + 2 * 150 and out["q_keep"]["output_tokens"] == 20 + 2 * 30)
    check("cost: observed latency includes Config 1", out["q_ok"]["observed_latency_s"] >= 1.5)
    prompt, system_prompt, settings = gen.calls[0]
    root_prompt = records[1]["final"]["prompt"]
    check("retry prompt = root prompt + feedback + instruction", prompt.startswith(root_prompt)
          and "Your previous answer:" in prompt and '"51000000"' in prompt and prompt.endswith(EXTERNAL_RETRY_INSTRUCTION))
    check("retry uses Config 1 system prompt and settings", system_prompt == SYSTEM_PROMPT and settings == SETTINGS)
    check("attempt 1 is Config 1's generation", out["q_ok"]["generations"][0]["reused_from_baseline"]
          and out["q_ok"]["generations"][0]["text"] == records[0]["final"]["text"])

    # Resume: only the error question is redone (now succeeding).
    gen2 = FakeGenerator({"q_err": "Increased from 683000000 to 734000000 USD"})
    run_guard.process_file(path, args_for(tmp), gen2, fake_detect, "fake-detector")
    out = {r["example_id"]: r for r in run_guard.read_latest(out_path)}
    redone = {re.search(r'"id": "([^"]+)"', c[0]).group(1) for c in gen2.calls}
    check("resume: only the failed question is redone", redone == {"q_err"} and out["q_err"]["status"] == "ok")

    # A job killed mid-write leaves a torn last line: the next record must not be glued to it.
    torn_path = tmp / "torn.jsonl"
    run_guard.append(torn_path, {"example_id": "q_before", "status": "ok"})
    with open(torn_path, "a", encoding="utf-8") as f:
        f.write('{"example_id": "q_torn", "status": "o')
    run_guard.append(torn_path, {"example_id": "q_after", "status": "ok"})
    latest = {r["example_id"]: r for r in run_guard.read_latest(torn_path)}
    check("torn last line: next record kept, torn one skipped",
          set(latest) == {"q_before", "q_after"})

    # Unusable retries: cut off at the token limit, or not JSON when attempt 1 was.
    tmp2 = Path(tempfile.mkdtemp())
    ev2 = [doc(1, "Net income = 683000000 USD"), doc(2, "Net income = 734000000 USD")]
    recs2 = [record("q_cut", "How did net income change?", "51000000 USD", "Difference.", ev2),
             record("q_plain", "How did net income change?", "51000000 USD", "Difference.", ev2),
             record("q_loop", "How did net income change?", "51000000 USD", "Difference.", ev2)]
    p2 = tmp2 / "root" / "baseline" / "qwen" / "c0ffee.jsonl"
    p2.parent.mkdir(parents=True)
    p2.write_text("\n".join(json.dumps(r) for r in recs2) + "\n", encoding="utf-8")
    gen3 = FakeGenerator({"q_cut": [{"text": '{"answer": "Increased", "explanation": "From 683', "finish": "length"},
                                    "Increased from 683000000 to 734000000 USD"],
                          "q_plain": [{"text": "Increased."}, {"text": "It increased."}],
                          "q_loop": ["LOOP LOOP LOOP", "Increased from 683000000 to 734000000 USD"]})
    run_guard.process_file(p2, args_for(tmp2), gen3, fake_detect, "fake-detector")
    o2 = {r["example_id"]: r for r in run_guard.read_latest(tmp2 / "out" / "guard" / "qwen" / "c0ffee.jsonl")}
    gc, gp = o2["q_cut"]["guard"], o2["q_plain"]["guard"]
    check("truncated retry does not pass; the next retry does",
          o2["q_cut"]["generations"][1]["invalid_retry"] == "truncated" and gc["final_attempt"] == 3
          and gc["stop_reason"] == "passed" and gc["invalid_retries"] == 1)
    check("non-JSON retries never replace a JSON attempt 1",
          gp["final_attempt"] == 1 and gp["stop_reason"] == "max_retries" and gp["invalid_retries"] == 2
          and not gp["answer_changed"])

    gl = o2["q_loop"]
    check("answer too long for the detector: not an error, does not pass, next retry does",
          gl["status"] == "ok" and gl["generations"][1]["invalid_retry"] == "too_long_to_check"
          and gl["generations"][1]["detection"]["needs_retry"] and gl["guard"]["final_attempt"] == 3)

    # Records made before the rule: an accepted truncated retry is dropped so a resumed run redoes it.
    old = json.loads(json.dumps(o2["q_cut"]))
    old["generations"] = old["generations"][:2]
    old["final"] = old["generations"][1]
    old["generations"][1].pop("invalid_retry")
    old["guard"].update(final_attempt=2, answer_changed=True)
    p3 = tmp2 / "old.jsonl"
    run_guard.append(p3, old)
    run_guard.append(p3, o2["q_plain"])
    dropped = run_guard.drop_invalid(p3)
    check("drop_invalid removes only accepted unusable retries",
          dropped == ["q_cut"] and [r["example_id"] for r in run_guard.read_latest(p3)] == ["q_plain"])

    # Settings guard and template check.
    try:
        run_guard.process_file(path, args_for(tmp, max_retries=1), FakeGenerator({}), fake_detect, "fake-detector")
        check("other settings refused", False)
    except SystemExit:
        check("other settings refused", True)
    try:
        run_guard.process_file(path, args_for(tmp, out_dir=str(tmp / "out2")),
                               FakeGenerator({}, template={"enable_thinking": True}), fake_detect, "fake-detector")
        check("chat template mismatch refused", False)
    except SystemExit:
        check("chat template mismatch refused", True)

    # Dry run: detection only.
    stats = run_guard.process_file(path, args_for(tmp, dry_run=True), None, fake_detect, "fake-detector")
    check("dry run counts", stats["checked"] == 5 and stats["would retry"] == 4 and stats["skipped: truncated_attempt_1"] == 1
          and stats["skipped: no_evidence"] == 1)

    # Defaults reproduce C2 as first run; records made before the v2 options count as those defaults.
    check("default settings: claim scope, no calc check",
          g["q_ok"]["detect_scope"] == "claim" and g["q_ok"]["calc_check"] is None
          and "cleared_spans" not in out["q_fix"]["generations"][0]["detection"])
    legacy = tmp / "legacy"
    for r in run_guard.read_latest(out_path):
        for k in run_guard.SETTING_DEFAULTS:
            r["guard"].pop(k, None)
        run_guard.append(legacy / "guard" / "qwen" / "c0ffee.jsonl", r)
    try:
        run_guard.process_file(path, args_for(tmp, out_dir=str(legacy)), FakeGenerator({}), fake_detect, "fake-detector")
        check("records without the v2 settings resume under the defaults", True)
    except SystemExit:
        check("records without the v2 settings resume under the defaults", False)
    try:
        run_guard.process_file(path, args_for(tmp, detect_scope="answer", calc_check=True), FakeGenerator({}),
                               fake_detect, "fake-detector")
        check("v2 options refused in a v1 output folder", False)
    except SystemExit:
        check("v2 options refused in a v1 output folder", True)

    # C2 v2: --detect-scope answer --calc-check.
    tmp4 = Path(tempfile.mkdtemp())
    recs4 = [record("q_calc", "How did net income change?", "51000000 USD", "734000000 - 683000000 = 51000000.", ev),
             record("q_expl", "How did net income change?", "Increased", "From 683000000 to 999999999 USD.", ev),
             record("q_ans", "How did net income change?", "123456 USD", "Guess.", ev),
             record("q_empty", "How did net income change?", "", "Net income was 683000000 USD.", ev),
             record("q_abst", "How did net income change?", "Insufficient evidence for 555555", "No data.", ev)]
    p4 = tmp4 / "root" / "baseline" / "qwen" / "c0ffee.jsonl"
    p4.parent.mkdir(parents=True)
    p4.write_text("\n".join(json.dumps(r) for r in recs4) + "\n", encoding="utf-8")
    v1 = run_guard.process_file(p4, args_for(tmp4, dry_run=True), None, fake_detect, "fake-detector")
    v2 = run_guard.process_file(p4, args_for(tmp4, dry_run=True, detect_scope="answer", calc_check=True), None,
                                fake_detect, "fake-detector")
    check("v2 dry run: v1 retries 4 of 5 (calc, expl, ans, abst), v2 retries 2 (ans, empty)",
          v1["would retry"] == 4 and v2["would retry"] == 2)
    gen4 = FakeGenerator({"q_ans": "Increased from 683000000 to 734000000 USD", "q_empty": "Increased"})
    run_guard.process_file(p4, args_for(tmp4, detect_scope="answer", calc_check=True), gen4, fake_detect, "fake-detector")
    o4 = {r["example_id"]: r for r in run_guard.read_latest(tmp4 / "out" / "guard" / "qwen" / "c0ffee.jsonl")}
    d_calc = o4["q_calc"]["generations"][0]["detection"]
    check("v2: computed number cleared by the calc check, no retry",
          o4["q_calc"]["guard"]["attempts"] == 1 and d_calc["detector_flagged"] and not d_calc["needs_retry"]
          and [s["text"] for s in d_calc["cleared_spans"]] == ["51000000"] and d_calc["scope"] == "answer")
    check("v2: a number only in the explanation is not checked", o4["q_expl"]["guard"]["attempts"] == 1)
    check("v2: unsupported answer field retried and fixed",
          o4["q_ans"]["guard"]["final_attempt"] == 2 and o4["q_ans"]["guard"]["answer_changed"])
    check("v2: empty answer field retried", o4["q_empty"]["guard"]["retried"])
    d_abst = o4["q_abst"]["generations"][0]["detection"]
    check("v2: an abstention passes unchecked", o4["q_abst"]["guard"]["attempts"] == 1 and d_abst["abstention"])
    v2_prompt = next(c[0] for c in gen4.calls if '"q_ans"' in c[0])
    check("v2: the retry prompt lists the remaining span", '- "123456"' in v2_prompt)
    check("v2: settings recorded", o4["q_ans"]["guard"]["detect_scope"] == "answer"
          and o4["q_ans"]["guard"]["calc_check"] == run_guard.CALC_CHECK_VERSION)

    # C2 v3: --format-check retries answers the graders' extractor cannot read.
    tmp5 = Path(tempfile.mkdtemp())
    unq = '{"answer": insufficient evidence, "explanation": "No data.", "evidence_ids": []}'
    formula = '{"answer": (734000000 - 683000000) / 683000000, "explanation": "Growth."}'
    recs5 = [record("q_unq", "How did net income change?", None, None, ev, raw=unq),
             record("q_formula", "How did net income change?", None, None, ev, raw=formula),
             record("q_fine", "How did net income change?", "Increased", "From 683000000 to 734000000 USD.", ev)]
    p5 = tmp5 / "root" / "baseline" / "qwen" / "c0ffee.jsonl"
    p5.parent.mkdir(parents=True)
    p5.write_text("\n".join(json.dumps(r) for r in recs5) + "\n", encoding="utf-8")
    v2_args = dict(detect_scope="answer", calc_check=True)
    d2 = run_guard.process_file(p5, args_for(tmp5, dry_run=True, **v2_args), None, fake_detect, "fake-detector")
    d3 = run_guard.process_file(p5, args_for(tmp5, dry_run=True, format_check=True, **v2_args), None,
                                fake_detect, "fake-detector")
    check("v3 dry run: v2 retries neither unreadable answer, v3 retries both as format errors",
          d2["would retry"] == 0 and d3["would retry"] == 2 and d3["format error"] == 2)
    gen5 = FakeGenerator({"q_unq": "Insufficient evidence",
                          "q_formula": [{"text": '{"answer": (1 + 2), "explanation": "y"}'},
                                        "Increased from 683000000 to 734000000 USD"]})
    run_guard.process_file(p5, args_for(tmp5, format_check=True, **v2_args), gen5, fake_detect, "fake-detector")
    o5 = {r["example_id"]: r for r in run_guard.read_latest(tmp5 / "out" / "guard" / "qwen" / "c0ffee.jsonl")}
    g_unq, g_formula = o5["q_unq"]["guard"], o5["q_formula"]["guard"]
    check("v3: unquoted abstention retried as a format error; the readable abstention passes",
          o5["q_unq"]["generations"][0]["detection"]["format_error"] and g_unq["final_attempt"] == 2
          and o5["q_unq"]["generations"][1]["detection"].get("abstention"))
    check("v3: a retry with no readable final answer does not pass; the next readable one does",
          o5["q_formula"]["generations"][1]["invalid_retry"] == "no_final_answer" and g_formula["final_attempt"] == 3)
    check("v3: readable answers are checked as in v2", o5["q_fine"]["guard"]["attempts"] == 1)
    fmt_prompt = next(c[0] for c in gen5.calls if '"q_unq"' in c[0])
    check("v3: the format retry prompt shows the raw answer and the format rules",
          unq in fmt_prompt and FORMAT_PROBLEM in fmt_prompt and fmt_prompt.endswith("Return the final JSON answer."))
    check("v3: settings recorded", g_unq["format_check"] == run_guard.FORMAT_REPROMPT_VERSION
          and g_unq["detect_scope"] == "answer")
    try:
        run_guard.process_file(p5, args_for(tmp5, **v2_args), FakeGenerator({}), fake_detect, "fake-detector")
        check("v2 options refused in a v3 output folder", False)
    except SystemExit:
        check("v2 options refused in a v3 output folder", True)

    # Abstention challenge: --challenge-abstentions on top of v3.
    tmp6 = Path(tempfile.mkdtemp())
    abst = lambda qid: record(qid, "How did net income change?", "Insufficient evidence", "Not stated.", ev)  # noqa: E731
    recs6 = [abst("q_ok"), abst("q_flag"), abst("q_again"), abst("q_unver"),
             record("q_ans", "How did net income change?", "Increased", "From 683000000 to 734000000 USD.", ev)]
    p6 = tmp6 / "root" / "baseline" / "qwen" / "c0ffee.jsonl"
    p6.parent.mkdir(parents=True)
    p6.write_text("\n".join(json.dumps(r) for r in recs6) + "\n", encoding="utf-8")
    v3_args = dict(detect_scope="answer", calc_check=True, format_check=True)
    dc = run_guard.process_file(p6, args_for(tmp6, dry_run=True, challenge_abstentions=True, **v3_args), None,
                                fake_detect, "fake-detector")
    check("challenge dry run: 4 abstentions would be challenged, none retried",
          dc["would challenge"] == 4 and dc["would retry"] == 0)
    gen6 = FakeGenerator({"q_ok": "734000000 USD", "q_flag": "999999 USD", "q_again": "Insufficient evidence",
                          "q_unver": "42"})
    run_guard.process_file(p6, args_for(tmp6, challenge_abstentions=True, **v3_args), gen6, fake_detect, "fake-detector")
    o6 = {r["example_id"]: r for r in run_guard.read_latest(tmp6 / "out" / "guard" / "qwen" / "c0ffee.jsonl")}
    ch = {q: (o6[q]["guard"]["final_attempt"], o6[q]["generations"][-1].get("challenge", {}).get("rejected"))
          for q in ("q_ok", "q_flag", "q_again", "q_unver")}
    check("challenge: a supported answer replaces the abstention", ch["q_ok"] == (2, None)
          and o6["q_ok"]["guard"]["stop_reason"] == "challenge_accepted" and o6["q_ok"]["guard"]["answer_changed"])
    check("challenge: flagged, abstaining-again and unverified answers are rejected; the abstention stays",
          ch["q_flag"] == (1, "flagged") and ch["q_again"] == (1, "abstained_again")
          and ch["q_unver"] == (1, "unverified_number"))
    check("challenge: one extra call per abstention, none for answers",
          [o6[q]["llm_calls"] for q in ("q_ok", "q_ans")] == [2, 1] and not o6["q_ans"]["guard"]["challenged"])
    ch_prompt = next(c[0] for c in gen6.calls if '"q_ok"' in c[0])
    check("challenge prompt: previous answer and the a1 text", CHALLENGE_PROBLEM in ch_prompt
          and ch_prompt.endswith("Return the final JSON answer."))
    check("challenge: settings recorded",
          o6["q_ok"]["guard"]["challenge_abstentions"] == run_guard.CHALLENGE_REPROMPT_VERSION)
    try:
        run_guard.process_file(p6, args_for(tmp6, dry_run=True, challenge_abstentions=True), None,
                               fake_detect, "fake-detector")
        check("challenge refused without --detect-scope answer", False)
    except SystemExit:
        check("challenge refused without --detect-scope answer", True)

    # The export zip layout (scripts/analysis/export_records.py): records/<family>/C1.jsonl.
    export = tmp / "export"
    c1 = export / "records" / "qwen" / "C1.jsonl"
    c1.parent.mkdir(parents=True)
    c1.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    (export / "records" / "qwen" / "C3.jsonl").write_text("", encoding="utf-8")   # C3 is never read
    found = run_guard.baseline_files(export)
    check("export layout: only C1 found", found == [c1])
    check("export layout: cohort from the records", run_guard.file_identity(c1) == ("qwen", "c0ffee"))
    check("export layout: --models filter", run_guard.baseline_files(export, ["phi"]) == [])
    run_guard.process_file(c1, args_for(tmp, baseline_root=str(export), out_dir=str(tmp / "out3")),
                           FakeGenerator(replies), fake_detect, "fake-detector")
    check("export layout: output named by cohort",
          len(run_guard.read_latest(tmp / "out3" / "guard" / "qwen" / "c0ffee.jsonl")) == len(records))
    mixed = export / "records" / "phi" / "C1.jsonl"
    mixed.parent.mkdir(parents=True)
    mixed.write_text(json.dumps({**records[0], "cohort_id": "a"}) + "\n"
                     + json.dumps({**records[1], "cohort_id": "b"}) + "\n", encoding="utf-8")
    try:
        run_guard.file_identity(mixed)
        check("export layout: two cohorts refused", False)
    except SystemExit:
        check("export layout: two cohorts refused", True)

    width = max(len(n) for n, _ in checks)
    for name, ok in checks:
        print(f"{'OK ' if ok else 'BAD'} {name:{width}}")
    bad = sum(not ok for _, ok in checks)
    print(f"\n{len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)

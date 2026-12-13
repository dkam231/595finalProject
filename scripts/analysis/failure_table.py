"""Build one compact table of every graded answer in a full run, for failure analysis of C1 and C3.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/failure_table.py [--run aggdirect-full-Db7xrzM5]

Streams the run's raw C1/C3 records, the graded responses and the three verdict files (keeping only short
fields), joins them with the eligible examples (gold answer, task, cited documents), and writes to
artifacts/analysis/failures-<run>/:

- answers.pkl: one row per (model, system, question): answer, explanation, outcome, consensus / Qwen judge /
  xVerify verdicts, packed evidence ids, retrieval slot statuses, output tokens and, for C3, each specialist's
  role, whether it was consulted and its answer.
- questions.pkl: one row per eligible question: question, gold, task, subtasks, companies, cited documents and
  the packed evidence text (retrieval is shared, so it is taken from Phi's C1 record and checked against the
  other models' packed ids).

Login node: about 2 minutes, under 1.5 GB.
"""
import argparse
import ast
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_graded_runs import CONSENSUS, MODELS, QWEN_JUDGE, RUBRIC, RUNS, XVERIFY, stream, where  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
SYSTEMS = ("baseline", "guard", "multiagent", "retry")


def literal(value):
    if isinstance(value, str) and value[:1] in "[{(":
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def raw_files(run, model, system):
    files = list((RUNS / run).glob(f"all-array-*/{model}/run_0001/results/{system}/{model}/*.jsonl"))
    if not files and system in ("guard", "retry"):      # runs before the C1-C4 sweep hold only C1 and C3
        return None
    if len(files) != 1:
        raise SystemExit(f"{run}: expected one {system} results file for {model}, found {len(files)}")
    return files[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="aggdirect-full-Db7xrzM5")
    args = parser.parse_args()
    run = RUNS / args.run
    out = PROJECT / "artifacts/analysis" / f"failures-{args.run}"
    out.mkdir(parents=True, exist_ok=True)

    processed = next(run.glob("all-array-*/phi/run_0001/data/processed"))
    examples = {e["id"]: e for e in stream(processed / "examples.jsonl") if e.get("eligibility") == "eligible"}

    rows, evidence_text, evidence_ids = [], {}, {}
    for model in MODELS:
        for system in SYSTEMS:
            path = raw_files(args.run, model, system)
            for r in stream(path) if path else ():
                if "inference_input" not in r or r["example_id"] not in examples:
                    continue
                final = r.get("final") or {}
                parsed = final.get("parsed_answer") or {}
                ev = r.get("evidence") or []
                ids = tuple(e["id"] for e in ev)
                slots = (r.get("retrieval_trace") or {}).get("required_inputs") or []
                row = {
                    "model": model, "system": system, "id": r["example_id"],
                    "answer": str(parsed.get("answer", "")).strip(),
                    "explanation": str(parsed.get("explanation", ""))[:3000],
                    "parse_status": parsed.get("parse_status"),
                    "cited_ids": tuple(parsed.get("evidence_ids") or []),
                    "finish_reason": final.get("finish_reason"),
                    "output_tokens": final.get("output_tokens"),
                    "input_tokens": final.get("input_tokens"),
                    "n_evidence": len(ids), "evidence_ids": ids,
                    "source_types": tuple(sorted({e["source_type"] for e in ev})),
                    "slots": len(slots),
                    "slots_unpacked": sum(1 for s in slots if s.get("status") != "packed"),
                    "slot_statuses": tuple(sorted({s.get("status") for s in slots if s.get("status") != "packed"})),
                    "gap_metrics": tuple(sorted({str(s.get("metric")) for s in slots if s.get("status") != "packed"})),
                    "slot_metrics": tuple(sorted({str(s.get("metric")) for s in slots})),
                    "context_status": r.get("context_status"),
                }
                if system == "multiagent":
                    specs = r.get("specialists") or []
                    row["specialists"] = tuple(
                        (s.get("role"), bool(s.get("consulted")), str((s.get("findings") or {}).get("answer", ""))[:400],
                         str((s.get("findings") or {}).get("explanation", ""))[:800])
                        for s in specs)
                rows.append(row)
                if model == "phi" and system == "baseline":
                    evidence_text[r["example_id"]] = "\n".join(
                        f"[{e['id']}] company={e.get('company')} date={e.get('timestamp')} type={e['source_type']}\n{e['text']}"
                        for e in ev)
                evidence_ids.setdefault(r["example_id"], set()).add(ids)
    answers = pd.DataFrame(rows)
    differ = sum(1 for v in evidence_ids.values() if len(v) > 1)
    print(f"raw answers {len(answers):,}; questions whose packed evidence differs between models/systems: {differ}")

    # Graded outcome and the three graders.
    responses = {r["response_id"]: (r["model"], r["system"], r["example_id"], r.get("assertion"), r.get("outcome"))
                 for r in stream(run / "grading" / "responses-final-assertion-v2.jsonl")}
    verdicts = run / "grading" / "verdicts" / RUBRIC
    graded = {}
    for v in stream(verdicts / f"{CONSENSUS}.jsonl"):
        graded[v["response_id"]] = {"cons_verdict": v["verdict"], "cons_reason": v.get("reason_code"),
                                    "cons_tier": v.get("tier"), "cons_explain": str(v.get("reason") or "")[:500]}
    for v in stream(verdicts / f"{QWEN_JUDGE}.jsonl"):
        graded[v["response_id"]].update(qwen_verdict=v["verdict"], qwen_tier=v.get("tier"))
    for v in stream(verdicts / f"{XVERIFY}.jsonl"):
        rules = (v.get("rules") or {}).get("verdict")
        graded[v["response_id"]].update(
            xverify_ok=(rules == "match") if rules is not None else (v.get("tier") == "verifier" and v["verdict"] == "match"))
    grade_rows = []
    for rid, g in graded.items():
        model, system, example_id, assertion, outcome = responses[rid]
        grade_rows.append({"model": model, "system": system, "id": example_id, "assertion": assertion,
                           "outcome": outcome, **g})
    grades = pd.DataFrame(grade_rows)
    answers = answers.merge(grades, on=["model", "system", "id"], how="inner", validate="one_to_one")
    answers["qwen_ok"] = answers.qwen_verdict == "match"
    answers["where"] = answers.apply(where, axis=1)
    print(f"graded and joined: {len(answers):,}")

    q = []
    for e in examples.values():
        q.append({"id": e["id"], "task": e["task"], "question": e["question"], "gold": e["gold_answer"],
                  "subtasks": tuple(literal(e.get("subtasks")) or ()), "companies": tuple(literal(e.get("companies")) or ()),
                  "company": e.get("company"), "cutoff": e.get("cutoff"),
                  "refs": tuple(literal(e.get("evidence_refs")) or ()), "evidence_text": evidence_text.get(e["id"], "")})
    questions = pd.DataFrame(q)
    answers = answers.merge(questions[["id", "task"]], on="id", how="left")
    answers.to_pickle(out / "answers.pkl")
    questions.to_pickle(out / "questions.pkl")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

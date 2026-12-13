"""Package one full run's per-question records for all three models into a single zip.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/export_records.py [--run calcrules-full-SjCv7juX]

Writes artifacts/exports/<run>-records.zip, streaming every file (low memory; fine on the login node):

  README.md                         what is in the zip and how the files join
  answers_and_evidence/<model>.jsonl  one line per eligible question and system: the question, the answer, the
                                    evidence the model was shown, and the three grading verdicts
  records/<model>/C1.jsonl, C3.jsonl  the raw run records, unchanged (also the 1,237 excluded questions)
  grading/...                       graded answers, verdicts, reports and grader contracts, unchanged
  questions/examples.jsonl          every benchmark question with its reference answers and cited evidence
"""
import argparse
import json
from pathlib import Path
import zipfile

PROJECT = Path(__file__).resolve().parents[2]
MODELS = ("qwen", "phi", "llama")
SYSTEMS = {"baseline": "C1", "guard": "C2", "multiagent": "C3", "retry": "C4"}
GRADERS = {"772b356a479f87fc": "qwen_judge", "20a8329849541bad": "xverify", "ab23a1e6379e2713": "consensus"}
RUBRIC = "fintmm-judge-rubric-v2"


def stream(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def run_dir(run, model):
    found = sorted(run.glob(f"all-array-*/{model}/run_0001"))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {model} run under {run}, found {found}")
    return found[0]


def record_file(run, model, system):
    found = sorted((run_dir(run, model) / "results" / system / model).glob("*.jsonl"))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {model} {system} results file, found {found}")
    return found[0]


def flat_row(record, model, example, verdicts):
    final = record.get("final") or {}
    parsed = final.get("parsed_answer") or {}
    graded = {name: verdicts[name].get((model, record["system"], record["example_id"])) for name in GRADERS.values()}
    consensus = graded["consensus"] or {}
    row = {
        "model": model, "system": SYSTEMS[record["system"]], "example_id": record["example_id"],
        "task": record.get("task"), "question": example.get("question"),
        "company": example.get("company"), "cutoff": example.get("cutoff"),
        "gold_answers": example.get("gold_answers") or [example.get("gold_answer")],
        "benchmark_evidence_refs": example.get("evidence_refs") or [],
        "answer": parsed.get("answer"), "explanation": parsed.get("explanation"),
        "cited_evidence_ids": parsed.get("evidence_ids") or [],
        "invalid_citations": record.get("invalid_citations") or [],
        "final_text": final.get("text"), "finish_reason": final.get("finish_reason"),
        "graded_assertion": consensus.get("assertion"), "outcome": consensus.get("outcome"),
        "verdicts": {name: (v or {}).get("verdict") for name, v in graded.items()},
        "decided_by": {name: (v or {}).get("tier") for name, v in graded.items()},
        "consensus_reason": consensus.get("reason_code"),
        "evidence": [{"id": d.get("id"), "parent_id": d.get("parent_id"), "source_type": d.get("source_type"),
                      "company": d.get("company"), "timestamp": d.get("timestamp"), "text": d.get("text")}
                     for d in record.get("evidence") or []],
    }
    if record["system"] == "multiagent":
        row["specialists"] = [{"role": s.get("role"), "consulted": s.get("consulted"),
                               "answer": (s.get("findings") or {}).get("answer"),
                               "explanation": (s.get("findings") or {}).get("explanation"),
                               "evidence_ids": (s.get("findings") or {}).get("evidence_ids") or []}
                              for s in record.get("specialists") or []]
    return row


README = """# Per-question records: {run}

Exported {date} from `artifacts/runs/{run}` (FinTMMBench, 4,439 eligible questions of 5,676; three models;
C1 = one call over the retrieved evidence, C3 = specialists + aggregator over the same evidence).

## Files

| Path | Contents |
|---|---|
| `answers_and_evidence/<model>.jsonl` | **Start here.** One line per eligible question and system ({rows} lines in all). See the fields below. |
| `records/<model>/C1.jsonl`, `C3.jsonl` | Raw run records exactly as saved, including the 1,237 excluded questions (`"status": "excluded"`). They also hold the full prompts, every model call, token counts, latencies and the retrieval trace. |
| `grading/responses-final-assertion-v2.jsonl` | The answer text each grader saw, keyed by `response_id`, with `model`, `system` and `example_id`. |
| `grading/verdicts/<grader>.jsonl` | One verdict per `response_id`: `qwen_judge` = rules then the Qwen3.5-4B judge; `xverify` = rules then xVerify-3B; `consensus` = correct only when both model graders agree. |
| `grading/report-*.csv`, `disagreements-*.csv`, `judge_contract/` | Score reports per model, system and task; the answers the graders disagree on; the graders' contract tests. |
| `questions/examples.jsonl` | Every benchmark question with its reference answers (`gold_answers`), the evidence the benchmark cites (`evidence_refs`) and its eligibility. |

## Fields in `answers_and_evidence/<model>.jsonl`

- `model`, `system` (`C1` or `C3`), `example_id`, `task`, `question`, `company`, `cutoff`
- `gold_answers`: the benchmark's reference answers. `benchmark_evidence_refs`: the parent document IDs the benchmark cites.
- `answer`, `explanation`, `cited_evidence_ids`: the model's parsed final answer. `final_text`: its raw output.
  `invalid_citations`: cited IDs that were not in the evidence it was shown.
- `evidence`: **the passages the model was shown**, in prompt order (`id`, `parent_id`, `source_type`, `company`,
  `timestamp`, `text`). C1 and C3 share the same retrieved evidence for a question. The list is empty when
  retrieval found nothing for the question ({empty} of the {rows} lines).
- `specialists` (C3 only): each specialist's `role`, whether it was `consulted`, and its `answer`, `explanation`
  and `evidence_ids`. A specialist is consulted only when evidence of its type was retrieved.
- `graded_assertion`: the answer text the graders scored. `outcome`: `answered`, `abstained`, `truncated`,
  `missing_final` and so on.
- `verdicts.qwen_judge|xverify|consensus`: `match` (correct), `mismatch`, `no_answer` (abstained or no final answer),
  or `needs_review`. For consensus, `needs_review` means the two model graders disagree or one could not decide. For
  the Qwen judge it means the judge could not decide (invalid judge output, an ambiguous reference or an
  unverifiable format; {judge_review} answers). xVerify never returns it. `decided_by`: `deterministic` (the rules),
  `judge`, `verifier` or `outcome` (no answer to grade). `consensus_reason` explains the consensus verdict.

Accuracy in the project's tables is `verdict == "match"` over all eligible questions. The consensus range runs from
counting `needs_review` as wrong (low end) to counting it as right (high end).

## Joining the raw files

`records/*` and `answers_and_evidence/*` share `(model, system, example_id)`; the raw records use `baseline` for
C1 and `multiagent` for C3. The grading files join on `response_id` through `grading/responses-final-assertion-v2.jsonl`.
Evidence IDs are passage IDs (`<parent>-<n>`); `benchmark_evidence_refs` are parent IDs.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="calcrules-full-SjCv7juX")
    args = parser.parse_args()
    run = PROJECT / "artifacts/runs" / args.run
    grading = run / "grading"
    out = PROJECT / "artifacts/exports"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{args.run}-records.zip"
    partial = target.with_suffix(".zip.partial")

    examples = {e["id"]: e for e in stream(run_dir(run, "phi") / "data/processed/examples.jsonl")}
    cohort = {r["response_id"]: (r["model"], r["system"], r["example_id"])
              for r in stream(grading / "responses-final-assertion-v2.jsonl")}
    verdicts = {name: {} for name in GRADERS.values()}
    for grader_id, name in GRADERS.items():
        for v in stream(grading / "verdicts" / RUBRIC / f"{grader_id}.jsonl"):
            if v["response_id"] in cohort:
                model, system, example_id = cohort[v["response_id"]]
                verdicts[name][(model, system, example_id)] = {
                    key: v.get(key) for key in ("verdict", "tier", "outcome", "assertion", "reason_code")}

    counts, rows, empty, judge_review = {}, 0, 0, 0
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for model in MODELS:
            for system, label in SYSTEMS.items():
                zf.write(record_file(run, model, system), f"records/{model}/{label}.jsonl")
        for model in MODELS:
            # A zip entry open for streaming must be closed before any other file is added.
            with zf.open(f"answers_and_evidence/{model}.jsonl", "w", force_zip64=True) as flat:
                for system, label in SYSTEMS.items():
                    path = record_file(run, model, system)
                    n = missing = 0
                    for record in stream(path):
                        if record.get("status") == "excluded":
                            continue
                        row = flat_row(record, model, examples[record["example_id"]], verdicts)
                        missing += any(v is None for v in row["verdicts"].values())
                        empty += not row["evidence"]
                        judge_review += row["verdicts"]["qwen_judge"] == "needs_review"
                        flat.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                        n += 1
                    counts[f"{model} {label}"] = {"questions": n, "missing_verdicts": missing}
                    rows += n
        zf.write(grading / "responses-final-assertion-v2.jsonl", "grading/responses-final-assertion-v2.jsonl")
        for grader_id, name in GRADERS.items():
            zf.write(grading / "verdicts" / RUBRIC / f"{grader_id}.jsonl", f"grading/verdicts/{name}.jsonl")
        for path in sorted(grading.glob("*.csv")) + sorted(grading.glob("aliases.json")):
            zf.write(path, f"grading/{path.name}")
        for path in sorted((grading / "judge_contract").glob("*")):
            zf.write(path, f"grading/judge_contract/{path.name}")
        zf.write(run_dir(run, "phi") / "data/processed/examples.jsonl", "questions/examples.jsonl")
        from datetime import date
        zf.writestr("README.md", README.format(run=args.run, date=date.today().isoformat(), rows=f"{rows:,}",
                                              empty=f"{empty:,}", judge_review=judge_review))
    partial.replace(target)
    print(json.dumps(counts, indent=1))
    print(f"Wrote {target} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

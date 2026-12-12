"""
How to read the shared result records for evaluation (standard library only).

    python samples/read_results.py                    # the sample in samples/results
    python samples/read_results.py outputs/results    # the real runs

Layout: <root>/<system>/<model folder>/<cohort_id>.jsonl, one record per line
(docs/ORACLE_PIPELINE.md section 7). A file can hold an earlier "error" record and a later
successful one for the same question: the LATEST record per question wins.

eval_view() returns the fields evaluation needs:

    prediction   final answer (what accuracy scores)
    claim        answer + explanation (what HHEM checks; same as the root claim_text)
    premise      the evidence THIS record's final answer was based on, as the model saw it
                 (never the gold answer)
    gold         list of gold answers (a question can have more than one)
    cost         llm_calls, input/output tokens, observed latency
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

INSUFFICIENT = "insufficient evidence"


def load_results(root) -> list[dict]:
    """Latest record per (cohort, system, model, question)."""
    latest = {}
    for path in sorted(Path(root).glob("*/*/*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:          # e.g. a line cut by a power loss
                    continue
                latest[(r["cohort_id"], r["system"], r["model"], r["example_id"])] = r
    return list(latest.values())


def premise(record: dict) -> str:
    """Evidence as shown to the model: "[id] text" items separated by blank lines."""
    return "\n\n".join(f"[{e['id']}] {e['text']}" for e in record.get("evidence", []))


def eval_view(r: dict) -> dict:
    parsed = (r.get("final") or {}).get("parsed_answer") or {}
    answer, explanation = parsed.get("answer", ""), parsed.get("explanation", "")
    return {
        "cohort_id": r["cohort_id"], "model": r["model"], "system": r["system"],
        "example_id": r["example_id"], "task": r["task"], "status": r["status"],
        "prediction": answer,
        "claim": f"{answer} {explanation}".strip(),
        "premise": premise(r),
        "gold": [g["answer"] for g in r.get("gold", [])],
        "refusal": INSUFFICIENT in answer.lower(),
        "parse_status": parsed.get("parse_status"),
        "llm_calls": r.get("llm_calls"), "input_tokens": r.get("input_tokens"),
        "output_tokens": r.get("output_tokens"), "observed_latency_s": r.get("observed_latency_s"),
        "invalid_citation_count": len(r.get("invalid_citations", [])),
    }


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
    rows = [eval_view(r) for r in load_results(root)]
    print(f"{len(rows)} records in {root}\n")

    print(f"{'cohort':28} {'model':16} {'system':9} {'n':>3} {'ok':>3} {'refusals':>8} {'calls/q':>7} {'sec/q':>6}")
    groups = defaultdict(list)
    for v in rows:
        groups[(v["cohort_id"], v["model"], v["system"])].append(v)
    for (cohort, model, system), vs in sorted(groups.items()):
        ok = [v for v in vs if v["status"] == "ok"]
        print(f"{cohort:28} {model:16} {system:9} {len(vs):3d} {len(ok):3d} {sum(v['refusal'] for v in ok):8d} "
              f"{sum(v['llm_calls'] for v in ok) / max(len(ok), 1):7.2f} "
              f"{sum(v['observed_latency_s'] for v in ok) / max(len(ok), 1):6.2f}")

    # Pairing: the same question answered by several systems within one cohort and model.
    by_question = defaultdict(dict)
    for v in rows:
        by_question[(v["cohort_id"], v["model"], v["example_id"])][v["system"]] = v
    print(f"\nPaired questions by systems present: "
          f"{dict(Counter(tuple(sorted(s)) for s in by_question.values()))}")

    # One paired example, as evaluation would use it.
    for (cohort, model, qid), systems in by_question.items():
        if len(systems) > 1:
            print(f"\nExample: {model}, {qid} ({cohort})")
            for name, v in sorted(systems.items()):
                print(f"  {name:9} prediction={v['prediction']!r}  gold={v['gold']}  "
                      f"premise={len(v['premise'])} chars  calls={v['llm_calls']}")
            break

    # Evidence can differ between systems for the same question: in Config 2 a passing
    # retry on a long question saw slightly shorter evidence (its prompt is longer).
    # Score each record against its OWN premise; merging evidence by ID across systems
    # (as the root evaluate() does) would overwrite one version with the other.
    differ = [k for k, s in by_question.items() if len({v["premise"] for v in s.values()}) > 1]
    print(f"\nQuestions whose evidence text differs between systems: {len(differ)}"
          + (f" (e.g. {differ[0][1]}, {differ[0][2]})" if differ else ""))

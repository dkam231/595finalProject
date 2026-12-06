"""How much does missing evidence cost, and why is benchmark-cited evidence missed?

Joins, for one full run: each eligible question's benchmark-cited documents (evidence_refs), what
retrieval packed for it (initial_evidence and retrieval_trace in the raw run records), and the
consensus grading verdicts. Reads saved files only and streams them, so it runs on the login node.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/evidence_gap.py [--run calcrules-full-SjCv7juX]

Writes CSVs to artifacts/analysis/evidence_gap-<run>/ and prints the main tables.
Coverage compares parent documents, as scripts/task_classifier/check_retrieval.py does, so a packed
news excerpt counts as covering its article even if the excerpt misses the relevant sentence.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import re

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
CONSENSUS = "ab23a1e6379e2713"
RUBRIC = "fintmm-judge-rubric-v2"
MODELS, SYSTEMS = ("qwen", "phi", "llama"), ("baseline", "multiagent")
SYSTEM_LABELS = {"baseline": "C1", "multiagent": "C3"}
TASKS = ("FinancialTable", "StockPrice", "NewsSentiment", "NewsEvent", "MultiPriceTable")


def stream(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.endswith("\n") and line.strip():
                yield json.loads(line)


def parent(doc_id):
    return re.sub(r"-\d+$", "", doc_id)


def day(text):
    try:
        return date.fromisoformat(str(text)[:10])
    except ValueError:
        return None


STOP = {"inc", "the", "class", "corporation", "corp", "plc", "co", "company", "group", "holdings", "a", "c", "of",
        "and", "us", "international", "technologies", "technology"}


def fix_for(row):
    """Group a miss reason into the retrieval change that would address it (or a benchmark issue)."""
    if row.reason == "company not requested":
        named = isinstance(row.company, str) and re.fullmatch(r"[A-Z]{1,5}", row.company)
        tokens = [t for t in re.findall(r"[a-z]+", str(row.company).lower()) if t not in STOP]
        named = named or (tokens and tokens[0] in row.question.lower())
        return "entity names" if named else "benchmark cites unrelated company"
    if row.reason == "dated after the question's cutoff":
        return "after cutoff (benchmark look-ahead)"
    if row.reason == "slot filled by a different document":
        if row.source == "sentiment":
            return "news article choice"
        return "Q4 / year-end: pack both rows" if str(row.doc_date).endswith("12-31") else "quarters parsed as a year"
    if row.reason == "requested and in range, not found":
        return "news article choice" if row.source == "sentiment" else "other"
    if row.reason == "requested, but for another period":
        return "ranges: every quarter / day"
    if row.reason in ("metric not requested", "no evidence plan for the question", "source type not requested"):
        return "metric / concept expansion"
    if row.reason == "matched, cut by passage/char budget":
        return "passage cap (12)"
    return "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="calcrules-full-SjCv7juX")
    args = parser.parse_args()
    run = PROJECT / "artifacts/runs" / args.run
    out = PROJECT / "artifacts/analysis" / f"evidence_gap-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    run_dirs = {m: next(iter(sorted(run.glob(f"all-array-*/{m}/run_0001")))) for m in MODELS}
    processed = run_dirs["phi"] / "data/processed"

    examples = {e["id"]: e for e in stream(processed / "examples.jsonl") if e.get("eligibility") == "eligible"}
    cited_parents = {ref for e in examples.values() for ref in e.get("evidence_refs") or []}

    # Retrieval per question, from every model and system, to confirm it is shared.
    packed, trace, packed_variants = {}, {}, defaultdict(set)
    for model, run_dir in run_dirs.items():
        for system in SYSTEMS:
            for path in sorted((run_dir / "results" / system / model).glob("*.jsonl")):
                for r in stream(path):
                    if r.get("example_id") not in examples or r.get("status") != "ok":
                        continue
                    ids = tuple(sorted(d["parent_id"] for d in r.get("initial_evidence") or []))
                    packed_variants[r["example_id"]].add(ids)
                    if model == "qwen" and system == "baseline":
                        packed[r["example_id"]] = set(ids)
                        trace[r["example_id"]] = r.get("retrieval_trace") or {}
    differing = sum(len(v) > 1 for v in packed_variants.values())
    print(f"{len(examples):,} eligible questions; retrieval differs between model/system runs on {differing}.")

    # Metadata of every cited document (chunks share their parent's metadata).
    meta = {}
    for d in stream(processed / "documents.jsonl"):
        p = d.get("parent_id") or parent(d["id"])
        if p in cited_parents and p not in meta:
            s = d.get("structured") or {}
            meta[p] = {"source": d.get("source_type"), "company": d.get("company"), "date": d.get("timestamp"),
                       "metric": (s.get("indicator_name") or "").lower(), "interval": (s.get("Interval") or "").lower()}

    # Coverage and miss reasons per question.
    questions, misses = [], []
    for qid, ex in examples.items():
        refs = list(dict.fromkeys(ex.get("evidence_refs") or []))
        have = packed.get(qid)
        if have is None:
            continue
        t = trace.get(qid, {})
        cutoff = day(t.get("extended_cutoff") or ex.get("cutoff"))
        candidates = {c["parent_id"] for c in t.get("candidates") or []}
        slots = t.get("required_inputs") or []
        hit = [r for r in refs if r in have]
        coverage = ("no refs" if not refs else "all" if len(hit) == len(refs) else "partial" if hit else "none")
        statuses = Counter(s["status"] for s in slots)
        questions.append({"example_id": qid, "task": ex["task"], "coverage": coverage, "refs": len(refs),
                          "refs_packed": len(hit), "packed": len(have), "empty": not have,
                          "slots": len(slots), **{f"slots_{k}": v for k, v in statuses.items()}})
        for ref in refs:
            if ref in have:
                continue
            m = meta.get(ref, {})
            source, doc_day = m.get("source"), day(m.get("date"))
            same_company = [s for s in slots if s["company"] == m.get("company")]
            same_source = [s for s in same_company if s["source"] == source]
            same_metric = [s for s in same_source if source == "sentiment" or s["metric"] == m.get("metric")]

            def in_period(s):
                start, end = day(s.get("start")), day(s.get("end"))
                if doc_day is None or end is None:
                    return True
                if s.get("match_policy") == "latest_on_or_before":
                    return doc_day <= end
                return (start is None or start <= doc_day) and doc_day <= end

            # Packing only takes a candidate of a requested source if it fills a still-empty requested
            # slot (retrieval.py), so whether the document matches a slot decides why it was left out.
            matching = [s for s in same_metric if in_period(s)]
            if m == {}:
                reason = "cited id not in corpus"
            elif cutoff and doc_day and doc_day > cutoff:
                reason = "dated after the question's cutoff"
            elif not slots:
                reason = "no evidence plan for the question"
            elif not same_company:
                reason = "company not requested"
            elif not same_source:
                reason = "source type not requested"
            elif not same_metric:
                reason = "metric not requested"
            elif not matching:
                reason = "requested, but for another period"
            elif any(s["status"] == "packed" for s in matching):
                reason = "slot filled by a different document"
            elif any(s["status"] == "packing" for s in matching):
                reason = "matched, cut by passage/char budget"
            else:
                reason = "requested and in range, not found"
            misses.append({"example_id": qid, "task": ex["task"], "ref": ref, "source": source,
                           "shortlisted": ref in candidates, "packed_n": len(have),
                           "evidence_chars": t.get("evidence_chars"),
                           "company": m.get("company"), "metric": m.get("metric"), "interval": m.get("interval"),
                           "doc_date": m.get("date"), "cutoff": str(cutoff),
                           "requested_weekend": any((d := day(s.get("end"))) is not None and d.weekday() >= 5
                                                    for s in same_metric),
                           "reason": reason, "question": ex["question"][:300],
                           "requested": "; ".join(f"{s['source']}:{s['metric']}:{s.get('start')}..{s.get('end')}:{s['status']}"
                                                  for s in same_company)[:500]})
    q = pd.DataFrame(questions)
    miss = pd.DataFrame(misses)
    miss["fix"] = miss.apply(fix_for, axis=1)
    q.to_csv(out / "questions.csv", index=False)
    miss.to_csv(out / "missed_cited_documents.csv", index=False)

    # Verdicts: correct (consensus low end), abstained or wrong, per model and system.
    cohort = {r["response_id"]: (r["model"], r["system"], r["example_id"])
              for r in stream(run / "grading" / "responses-final-assertion-v2.jsonl")}
    verdict_rows = []
    for v in stream(run / "grading/verdicts" / RUBRIC / f"{CONSENSUS}.jsonl"):
        if not v.get("eligible") or v["response_id"] not in cohort:
            continue
        model, system, qid = cohort[v["response_id"]]
        result = "correct" if v["verdict"] == "match" else "abstained" if v.get("outcome") == "abstained" else "not correct"
        verdict_rows.append({"model": model, "system": system, "example_id": qid, "result": result})
    joined = pd.DataFrame(verdict_rows).merge(q[["example_id", "task", "coverage"]], on="example_id")

    pd.set_option("display.width", 220)
    print("\n== Coverage of benchmark-cited evidence (questions) ==")
    cov = pd.crosstab(q.task, q.coverage, margins=True, margins_name="All").reindex(list(TASKS) + ["All"])
    print(cov)
    cov.to_csv(out / "coverage_by_task.csv")

    print("\n== Consensus result by coverage (share of questions) ==")
    rows = []
    for (model, system, coverage), part in joined.groupby(["model", "system", "coverage"]):
        share = part.result.value_counts(normalize=True)
        rows.append({"run": f"{model} {SYSTEM_LABELS[system]}", "coverage": coverage, "n": len(part),
                     "correct": round(100 * share.get("correct", 0), 1),
                     "abstained": round(100 * share.get("abstained", 0), 1),
                     "not correct": round(100 * share.get("not correct", 0), 1)})
    by_cov = pd.DataFrame(rows)
    print(by_cov.pivot(index="run", columns="coverage", values=["correct", "abstained"]).to_string())
    by_cov.to_csv(out / "result_by_coverage.csv", index=False)

    # Rough ceiling: every question at its task's all-cited correct rate (correlational, not causal).
    print("\n== Rough ceiling if every question had all its cited evidence (same task, same model) ==")
    ceiling = []
    for (model, system), part in joined.groupby(["model", "system"]):
        actual = (part.result == "correct").mean()
        full = part[part.coverage == "all"].groupby("task").result.apply(lambda s: (s == "correct").mean())
        expected = part.task.map(full).mean()
        ceiling.append({"run": f"{model} {SYSTEM_LABELS[system]}", "now": round(100 * actual, 1),
                        "all evidence, task-matched": round(100 * expected, 1),
                        "gap (pts)": round(100 * (expected - actual), 1)})
    ceiling = pd.DataFrame(ceiling)
    print(ceiling.to_string(index=False))
    ceiling.to_csv(out / "ceiling.csv", index=False)

    print("\n== Why cited documents are missed (documents; questions affected) ==")
    reasons = (miss.groupby(["reason"]).agg(documents=("ref", "size"), questions=("example_id", "nunique"),
                                             shortlisted=("shortlisted", "mean"))
               .sort_values("documents", ascending=False))
    print(reasons.to_string())
    by_task = pd.crosstab(miss.reason, miss.task).reindex(columns=[t for t in TASKS if t in set(miss.task)])
    print(by_task.to_string())
    reasons.to_csv(out / "miss_reasons.csv")
    by_task.to_csv(out / "miss_reasons_by_task.csv")
    by_source = pd.crosstab(miss.reason, miss.source)
    print(by_source.to_string())
    cut = miss[miss.reason == "matched, cut by passage/char budget"].drop_duplicates("example_id")
    print(f"\nBudget cuts ({len(cut):,} questions): passages packed {cut.packed_n.value_counts().sort_index().to_dict()}; "
          f"evidence chars median {cut.evidence_chars.median():,.0f}, max {cut.evidence_chars.max():,.0f}")
    tech = miss[miss.source == "technical"]
    print(f"\nMissed price rows whose requested date is a weekend: {tech.requested_weekend.sum():,} of {len(tech):,}")

    # Rough value of each fix: questions whose every miss falls under it, moved to their task's
    # all-cited correct rate. Correlational, and it ignores questions with several kinds of miss.
    print("\n== Rough value of each fix, C1 consensus points (questions whose only misses it covers) ==")
    fixes_by_q = miss.groupby("example_id").fix.agg(set)
    value = []
    for fix in sorted(set(miss.fix)):
        only = {qid for qid, kinds in fixes_by_q.items() if kinds == {fix}}
        row = {"fix": fix, "documents": int((miss.fix == fix).sum()),
               "questions touched": int(sum(fix in kinds for kinds in fixes_by_q)), "fully fixed": len(only)}
        for model in MODELS:
            part = joined[(joined.model == model) & (joined.system == "baseline")]
            correct = part.result.eq("correct")
            p_all = correct[part.coverage == "all"].groupby(part.task).mean()
            sub = part.example_id.isin(only)
            row[f"{model} C1"] = round(100 * (part.task[sub].map(p_all) - correct[sub]).sum() / len(part), 2)
        value.append(row)
    value = pd.DataFrame(value).sort_values("qwen C1", ascending=False)
    print(value.to_string(index=False))
    value.to_csv(out / "fix_value.csv", index=False)
    miss.to_csv(out / "missed_cited_documents.csv", index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

"""
Methods 2 and 3 offline: how C2's attempt-1 flags change with the calculation check (calc_check.py)
and/or when only the answer field counts, from the saved C2 run (no model, no detector; fine on a
login node).

Variants (each only removes flags, so its retries are a subset of C2's):
  as_run       C2 as run: flagged if LettuceDetect found any span (or the answer is empty)
  calc         method 2: spans whose numbers the answer accounts for are cleared (calc_check.py)
  answer_only  method 3, approximated: only spans that overlap the answer field count; spans in the
               explanation are ignored. LettuceDetect saw answer + explanation, so a rerun on the
               answer alone could flag differently; this is an estimate of that rerun
  answer_calc  both: spans in the answer field, minus those the calculation check clears (operands
               may come from the explanation)

Per model and variant, exact for the saved spans:
  retry rate   flagged / checked
  detector     flag rate, precision, recall (wrong answers caught), F1 on C1's answered answers graded
               correct or wrong (the population of c2_metrics.py's detector table)
  cleared      answers flagged as run but not under the variant, by C1 verdict
  spans        for calc: flagged spans, cleared, kept with an unverified number, kept without numbers

    python analysis/calc_check_eval.py --export ~/baseline/export [--grader consensus] [--samples 40]

Writes <out-dir>/calc_check.csv and calc_check_samples.jsonl (default outputs/external/analysis): up
to --samples questions per model, variant (calc, answer_calc) and kind, for reading by hand:
"cleared_wrong" (a wrong answer the variant lets through) and "kept_correct" (a correct answer still
flagged, with the spans that remain).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from answer_format import claim_text  # noqa: E402
from c2_metrics import read_jsonl, rows_for, write_csv  # noqa: E402
from calc_check import CALC_CHECK_VERSION, Grounding, clear_spans  # noqa: E402
from grade_guard import load_export  # noqa: E402
from normalize import normalize  # noqa: E402
from run_guard import evidence_passages, question_of  # noqa: E402

VARIANTS = ("as_run", "calc", "answer_only", "answer_calc")
SAMPLED = ("calc", "answer_calc")


def recheck(record: dict) -> dict | None:
    """Attempt 1 of one C2 record under each variant; None if C2 did not check it."""
    g = record.get("guard") or {}
    gens = record.get("generations") or []
    if g.get("skipped") or record.get("status") != "ok" or not gens:
        return None
    det = gens[0].get("detection") or {}
    parsed = gens[0].get("parsed_answer") or {}
    spans = [s for s in det.get("spans") or [] if isinstance(s, dict)]
    flagged = bool(det.get("needs_retry"))
    answer = det.get("checked_answer")
    if answer is None:
        answer = normalize(claim_text(parsed))
    head = normalize(f"{parsed.get('answer', '')}")                  # the answer field, as claim_text starts
    aligned = answer.startswith(head)
    in_answer = lambda s: (s.get("start") if s.get("start") is not None else answer.find(s.get("text") or "\0")) \
        < len(head)                                                                    # noqa: E731
    if flagged and spans:
        grounding = Grounding([normalize(p) for p in evidence_passages(record.get("evidence") or [])]
                              + [normalize(question_of(record))])
        keep, cleared = clear_spans(answer, spans, grounding)
    else:
        keep, cleared = spans, []
    empty = flagged and not spans                                      # an empty answer: flagged by any variant
    kept = {"as_run": spans, "calc": keep, "answer_only": [s for s in spans if in_answer(s)],
            "answer_calc": [s for s in keep if in_answer(s)]}
    return {"checked": True, "aligned": aligned, "answer": answer, "spans": len(spans), "cleared_spans": cleared,
            "kept": kept, **{f"flag_{v}": flagged and (empty or bool(kept[v])) for v in VARIANTS}}


def detector(rows: list[dict], key: str) -> dict:
    use = [r for r in rows if r["c1_out"] == "answered" and r["c1"] in ("match", "mismatch") and r.get("checked")]
    tp = sum(r[key] and r["c1"] == "mismatch" for r in use)
    fp = sum(r[key] and r["c1"] == "match" for r in use)
    fn = sum(not r[key] and r["c1"] == "mismatch" for r in use)
    p = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return {"det_n": len(use), "det_flag_rate": round((tp + fp) / len(use), 4) if use else None,
            "det_precision": round(p, 4) if p is not None else None,
            "det_recall": round(rec, 4) if rec is not None else None,
            "det_f1": round(2 * p * rec / (p + rec), 4) if p and rec else None}


def kind(r: dict) -> str:
    if r["c1_out"] != "answered":
        return r["c1_out"]
    return {"match": "correct", "mismatch": "wrong"}.get(r["c1"], "review")


def evaluate(rows: list[dict], variant: str) -> dict:
    checked = [r for r in rows if r.get("checked")]
    key = f"flag_{variant}"
    flagged = sum(r[key] for r in checked)
    cleared = Counter(kind(r) for r in checked if r["flag_as_run"] and not r[key])
    out = {"variant": variant, "checked": len(checked), "flagged": flagged,
           "retry_rate": round(flagged / len(checked), 4) if checked else None,
           "cleared_answers": sum(cleared.values()),
           **{f"cleared_{k}": cleared.get(k, 0) for k in ("correct", "wrong", "review", "abstained")},
           **detector(rows, key)}
    if variant == "calc":
        kept = [s for r in checked for s in r["kept"]["calc"]]
        how = Counter(h for r in checked for s in r["cleared_spans"] for h in s["how"])
        out.update(spans=sum(r["spans"] for r in checked), spans_cleared=sum(len(r["cleared_spans"]) for r in checked),
                   spans_kept_unverified_number=sum(bool(s.get("unverified")) for s in kept),
                   spans_kept_no_number=sum(not s.get("unverified") for s in kept),
                   **{f"numbers_{k}": v for k, v in sorted(how.items())})
    if variant.startswith("answer"):
        out["not_aligned"] = sum(not r["aligned"] for r in checked)
    return out


def samples(rows: list[dict], model: str, variant: str, n: int) -> list[dict]:
    key = f"flag_{variant}"
    groups = {"cleared_wrong": [r for r in rows if r.get("checked") and r["flag_as_run"] and not r[key]
                                and kind(r) == "wrong"],
              "kept_correct": [r for r in rows if r.get("checked") and r[key] and kind(r) == "correct"]}
    return [{"model": model, "variant": variant, "kind": k, "example_id": r["qid"], "task": r.get("task"),
             "answer": r["answer"],
             "cleared": [{"text": s.get("text"), "numbers": s["numbers"], "how": s["how"]} for s in r["cleared_spans"]],
             "kept": [{"text": s.get("text"), "unverified": s.get("unverified")} for s in r["kept"][variant]]}
            for k, group in groups.items() for r in group[:n]]


def main(argv=None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", required=True)
    parser.add_argument("--guard-root", default="outputs/external")
    parser.add_argument("--grading", default="outputs/external/grading")
    parser.add_argument("--models", nargs="*", default=["qwen", "phi", "llama"])
    parser.add_argument("--grader", default="consensus")
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--out-dir", default="outputs/external/analysis")
    args = parser.parse_args(argv)
    grading = Path(args.grading)
    models = [m for m in args.models if (grading / m / "responses.jsonl").exists()]
    if not models:
        raise SystemExit(f"No graded C2 results under {grading}")
    data = load_export(Path(args.export))
    table, examples = [], []
    for model in models:
        checks = {}
        for path in sorted((Path(args.guard_root) / "guard" / model).glob("*.jsonl")):
            for record in read_jsonl(path):
                checks[record["example_id"]] = recheck(record) or {"checked": False}
        rows = rows_for(data, grading, checks, model, args.grader)
        print(f"\n== {model} ({args.grader}, calc check {CALC_CHECK_VERSION})")
        print("  variant       retry rate  det P   det R   det F1  cleared: correct  wrong  review  abstained")
        for variant in VARIANTS:
            res = {"model": model, "grader": args.grader, "calc_check": CALC_CHECK_VERSION, **evaluate(rows, variant)}
            table.append(res)
            print(f"  {variant:12s}  {res['retry_rate']:>9.3f}  {res['det_precision']:.3f}   {res['det_recall']:.3f}   "
                  f"{res['det_f1']:.3f}   {res['cleared_correct']:>15}  {res['cleared_wrong']:>5}  "
                  f"{res['cleared_review']:>6}  {res['cleared_abstained']:>9}")
            if variant == "calc":
                calc = res
            if variant.startswith("answer") and res["not_aligned"]:
                print(f"    ({res['not_aligned']} answers whose answer field could not be located exactly)")
        print(f"  calc spans {calc['spans']}: cleared {calc['spans_cleared']}, kept with an unverified number "
              f"{calc['spans_kept_unverified_number']}, kept without a number {calc['spans_kept_no_number']}")
        for variant in SAMPLED:
            examples += samples(rows, model, variant, args.samples)
    out = Path(args.out_dir)
    write_csv(out / "calc_check.csv", table)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calc_check_samples.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
                                                  encoding="utf-8")
    print(f"\n-> {out}/calc_check.csv, calc_check_samples.jsonl")
    return table


if __name__ == "__main__":
    main()

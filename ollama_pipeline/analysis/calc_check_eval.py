"""
Method 2 offline: how the calculation check (calc_check.py) would change C2's attempt-1 flags, from the
saved C2 run (no model, no detector; fine on a login node).

For every checked question, the check clears LettuceDetect's flagged spans whose numbers the answer
accounts for (grounded in the evidence or question, or computed from such numbers in its own
explanation; see calc_check.py). The answer stays flagged if any span remains (or it is empty). The
check only removes flags, so retries after it are a subset of C2's; their effect on accuracy needs a
rerun, but the attempt-1 numbers are exact:

  retry rate   flagged / checked, before and after the check
  detector     flag rate, precision, recall (wrong answers caught), F1 on C1's answered answers graded
               correct or wrong (the population of c2_metrics.py's detector table), before and after
  cleared      answers whose flag the check removed, by C1 verdict (correct / wrong / review / abstained)
  spans        flagged spans, spans with a number, spans cleared, and how their numbers were verified

    python analysis/calc_check_eval.py --export ~/baseline/export [--grader consensus] [--samples 40]

Writes <out-dir>/calc_check.csv and calc_check_samples.jsonl (default outputs/external/analysis): up
to --samples questions per model and kind, for reading by hand: "cleared_wrong" (a wrong answer the
check let through) and "kept_correct" (a correct answer still flagged, with what stays unverified).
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


def recheck(record: dict) -> dict | None:
    """Attempt 1 of one C2 record, before and after the check; None if C2 did not check it."""
    g = record.get("guard") or {}
    gens = record.get("generations") or []
    if g.get("skipped") or record.get("status") != "ok" or not gens:
        return None
    det = gens[0].get("detection") or {}
    spans = [s for s in det.get("spans") or [] if isinstance(s, dict)]
    before = bool(det.get("needs_retry"))
    answer = det.get("checked_answer")
    if answer is None:
        answer = normalize(claim_text(gens[0].get("parsed_answer") or {}))
    if before and spans:
        grounding = Grounding([normalize(p) for p in evidence_passages(record.get("evidence") or [])]
                              + [normalize(question_of(record))])
        keep, cleared = clear_spans(answer, spans, grounding)
    else:
        keep, cleared = spans, []
    after = before and (bool(keep) or not spans)          # no spans but flagged: an empty answer
    return {"flagged_before": before, "flagged_after": after, "spans": len(spans), "kept_spans": keep,
            "cleared_spans": cleared, "answer": answer}


def detector(rows: list[dict], key: str) -> dict:
    use = [r for r in rows if r["c1_out"] == "answered" and r["c1"] in ("match", "mismatch")
           and r.get(key) is not None]
    tp = sum(r[key] and r["c1"] == "mismatch" for r in use)
    fp = sum(r[key] and r["c1"] == "match" for r in use)
    fn = sum(not r[key] and r["c1"] == "mismatch" for r in use)
    p = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return {"n": len(use), "flag_rate": round((tp + fp) / len(use), 4) if use else None,
            "precision": round(p, 4) if p is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "f1": round(2 * p * rec / (p + rec), 4) if p and rec else None}


def evaluate(rows: list[dict]) -> dict:
    checked = [r for r in rows if r.get("flagged_before") is not None]
    before = sum(r["flagged_before"] for r in checked)
    after = sum(r["flagged_after"] for r in checked)
    cleared = [r for r in checked if r["flagged_before"] and not r["flagged_after"]]
    kind = lambda r: {"match": "correct", "mismatch": "wrong"}.get(r["c1"], "review") \
        if r["c1_out"] == "answered" else r["c1_out"]                                   # noqa: E731
    by = Counter(kind(r) for r in cleared)
    spans = [s for r in checked for s in r["cleared_spans"]]
    how = Counter(h for s in spans for h in s["how"])
    numeric_kept = sum(bool(s.get("unverified")) for r in checked for s in r["kept_spans"])
    d0, d1 = detector(rows, "flagged_before"), detector(rows, "flagged_after")
    return {
        "checked": len(checked), "flagged_before": before, "flagged_after": after,
        "retry_rate_before": round(before / len(checked), 4) if checked else None,
        "retry_rate_after": round(after / len(checked), 4) if checked else None,
        "cleared_answers": len(cleared), **{f"cleared_{k}": by.get(k, 0) for k in ("correct", "wrong", "review", "abstained")},
        "det_n": d0["n"], "det_flag_rate_before": d0["flag_rate"], "det_flag_rate_after": d1["flag_rate"],
        "det_precision_before": d0["precision"], "det_precision_after": d1["precision"],
        "det_recall_before": d0["recall"], "det_recall_after": d1["recall"],
        "det_f1_before": d0["f1"], "det_f1_after": d1["f1"],
        "spans": sum(r["spans"] for r in checked), "spans_cleared": len(spans),
        "spans_kept_with_unverified_number": numeric_kept,
        **{f"numbers_{k}": v for k, v in sorted(how.items())},
    }


def samples(rows: list[dict], model: str, n: int) -> list[dict]:
    out = []
    cleared_wrong = [r for r in rows if r.get("flagged_before") and not r["flagged_after"] and r["c1"] == "mismatch"
                     and r["c1_out"] == "answered"]
    kept_correct = [r for r in rows if r.get("flagged_after") and r["c1"] == "match" and r["c1_out"] == "answered"]
    for kind, group in (("cleared_wrong", cleared_wrong), ("kept_correct", kept_correct)):
        for r in group[:n]:
            out.append({"model": model, "kind": kind, "example_id": r["qid"], "task": r.get("task"),
                        "answer": r["answer"],
                        "cleared": [{"text": s.get("text"), "numbers": s["numbers"], "how": s["how"]}
                                    for s in r["cleared_spans"]],
                        "kept": [{"text": s.get("text"), "unverified": s.get("unverified")} for s in r["kept_spans"]]})
    return out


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
                res = recheck(record)
                checks[record["example_id"]] = res or {"flagged_before": None, "flagged_after": None}
        rows = rows_for(data, grading, checks, model, args.grader)
        res = {"model": model, "grader": args.grader, "calc_check": CALC_CHECK_VERSION, **evaluate(rows)}
        table.append(res)
        examples += samples(rows, model, args.samples)
        print(f"\n== {model} ({args.grader}, calc check {CALC_CHECK_VERSION})")
        print(f"  retry rate      {res['retry_rate_before']:.3f} -> {res['retry_rate_after']:.3f}"
              f"   ({res['flagged_before']} -> {res['flagged_after']} of {res['checked']} checked)")
        print(f"  detector (n={res['det_n']})  flag rate {res['det_flag_rate_before']} -> {res['det_flag_rate_after']}"
              f"   P {res['det_precision_before']} -> {res['det_precision_after']}"
              f"   R {res['det_recall_before']} -> {res['det_recall_after']}"
              f"   F1 {res['det_f1_before']} -> {res['det_f1_after']}")
        print(f"  cleared answers {res['cleared_answers']}: correct {res['cleared_correct']}, wrong {res['cleared_wrong']},"
              f" review {res['cleared_review']}, abstained {res['cleared_abstained']}")
        print(f"  spans {res['spans']}: cleared {res['spans_cleared']}, kept with an unverified number "
              f"{res['spans_kept_with_unverified_number']}; cleared numbers "
              + ", ".join(f"{k[8:]} {v}" for k, v in res.items() if k.startswith("numbers_")))
    out = Path(args.out_dir)
    write_csv(out / "calc_check.csv", table)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calc_check_samples.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
                                                  encoding="utf-8")
    print(f"\n-> {out}/calc_check.csv, calc_check_samples.jsonl")
    return table


if __name__ == "__main__":
    main()

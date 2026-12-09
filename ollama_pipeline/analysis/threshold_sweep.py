"""
Method 1: what C2 would do with a higher LettuceDetect threshold, from the saved C2 run (no model,
no detector; fine on a login node).

C2 flags an answer when a span's confidence is at or above min_confidence (0.5 in the run). A span's
confidence is the highest hallucination probability among its tokens, and LettuceDetect forms the
spans before filtering them by min_confidence, so the saved spans tell exactly which answers a
threshold t >= 0.5 would still flag: those with a span at or above t. An empty answer, an answer too
long to check, and an invalid retry fail at any threshold.

Per model and threshold:
  retry rate   attempt-1 answers flagged at t / answers checked (exact)
  detector     flag rate, precision, recall (wrong answers caught), F1 on C1's answered answers graded
               correct or wrong (exact; the same population as c2_metrics.py's detector table)
  retries/q    retries generated per eligible question if the saved retries are reused
  outcomes     walking the saved attempts, the final answer is the first that passes at t, else
               attempt 1. Its verdict is known when it is attempt 1 (C1's verdict) or the attempt C2
               kept (C2's verdict); an earlier retry that passes only at the higher threshold was never
               graded ("unknown"), so accuracy and phi_1 are given as bounds (unknown all wrong / all
               correct). A retry prompt lists the previous answer's flagged spans, so at t > 0.5 a
               retry after an attempt with a span below t would have had a shorter prompt: such final
               answers are counted in "approx" (their text, and so their verdict, could differ).

At t = 0.5 the simulation must reproduce C2 exactly (checked and printed).

    python analysis/threshold_sweep.py --export ~/baseline/export
        [--thresholds 0.5 0.6 0.7 0.8 0.9 0.95 0.99] [--grader consensus]

Writes <out-dir>/threshold_sweep.csv (default outputs/external/analysis) and prints the table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from c2_metrics import read_jsonl, rows_for, write_csv  # noqa: E402
from grade_guard import load_export  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
RUN_THRESHOLD = 0.5


# ---------------------------------------------------------------- loading (small fields only)

def attempt_info(gen: dict) -> dict:
    d = gen.get("detection") or {}
    confs = [s.get("confidence") or 0.0 for s in d.get("spans") or [] if isinstance(s, dict)]
    return {"needs_retry": bool(d.get("needs_retry")), "confs": confs, "invalid": gen.get("invalid_retry")}


def guard_attempts(guard_root: Path, model: str) -> dict:
    """Per question: skipped or not, the attempts' detections, and the index of the attempt C2 kept."""
    out = {}
    for path in sorted((guard_root / "guard" / model).glob("*.jsonl")):
        for r in read_jsonl(path):
            g = r.get("guard") or {}
            gens = r.get("generations") or []
            out[r["example_id"]] = {
                "checked": not g.get("skipped") and r.get("status") == "ok" and bool(gens),
                "attempts": [attempt_info(x) for x in gens],
                "kept": (g.get("final_attempt") or 1) - 1,
            }
    return out


# ---------------------------------------------------------------- simulation

def fails(att: dict, t: float, retry: bool) -> bool:
    """Would this attempt be retried (attempt 1) or rejected (a retry) at threshold t >= 0.5?"""
    if retry and att["invalid"]:
        return True
    if not att["needs_retry"]:
        return False                    # nothing at or above 0.5, so nothing at or above t
    if not att["confs"]:
        return True                     # empty answer or too long to check: fails at any threshold
    return max(att["confs"]) >= t


def simulate(q: dict, t: float) -> dict:
    """The final attempt C2 would keep at threshold t, reusing the saved attempts."""
    atts = q["attempts"]
    if not q["checked"]:
        return {"flagged": None, "retries": 0, "final": 0, "approx": False}
    if not fails(atts[0], t, retry=False):
        return {"flagged": False, "retries": 0, "final": 0, "approx": False}
    final, used = 0, len(atts) - 1
    for i in range(1, len(atts)):
        if not fails(atts[i], t, retry=True):
            final, used = i, i
            break
    # Retry i was prompted with attempt i-1's spans; at t > 0.5 those below t would not be listed.
    approx = final > 0 and any(c < t for a in atts[:final] for c in a["confs"])
    return {"flagged": True, "retries": used, "final": final, "approx": approx}


def sweep(rows: list[dict], guard: dict, thresholds) -> list[dict]:
    out = []
    n = len(rows)
    for t in thresholds:
        checked = flagged = retries = approx = unknown = correct = wrong = review = 0
        reverted = kept_c2 = 0
        tp = fp = fn = 0
        for r in rows:
            q = guard.get(r["qid"], {"checked": False, "attempts": [], "kept": 0})
            s = simulate(q, t)
            checked += q["checked"]
            flagged += bool(s["flagged"])
            retries += s["retries"]
            if s["final"] == 0:
                verdict = r["c1"]
                reverted += q["kept"] != 0
            elif s["final"] == q["kept"]:
                verdict = r["c2"]
                kept_c2 += 1
            else:
                verdict = None
            approx += s["approx"]
            if verdict is None:
                unknown += 1
            else:
                correct += verdict == "match"
                wrong += verdict == "mismatch"
                review += verdict in ("needs_review", "pending_judge")
            if r["c1_out"] == "answered" and r["c1"] in ("match", "mismatch") and s["flagged"] is not None:
                is_wrong = r["c1"] == "mismatch"
                tp += s["flagged"] and is_wrong
                fp += s["flagged"] and not is_wrong
                fn += (not s["flagged"]) and is_wrong
        p = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        out.append({
            "threshold": t, "eligible": n, "checked": checked, "flagged": flagged,
            "retry_rate": round(flagged / checked, 4) if checked else None,
            "retries_per_q": round(retries / n, 4),
            "det_precision": round(p, 4) if p is not None else None,
            "det_recall": round(rec, 4) if rec is not None else None,
            "det_f1": round(2 * p * rec / (p + rec), 4) if p and rec else None,
            "correct": correct, "wrong": wrong, "review": review, "unknown": unknown, "approx": approx,
            "reverted_to_c1": reverted, "kept_c2_answer": kept_c2,
            "accuracy_low": round(correct / n, 4), "accuracy_high": round((correct + unknown) / n, 4),
            "phi_1_low": round((correct - wrong - unknown) / n, 4),
            "phi_1_high": round((correct + unknown - wrong) / n, 4),
        })
    return out


# ---------------------------------------------------------------- main

def main(argv=None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", required=True)
    parser.add_argument("--guard-root", default="outputs/external")
    parser.add_argument("--grading", default="outputs/external/grading")
    parser.add_argument("--models", nargs="*", default=["qwen", "phi", "llama"])
    parser.add_argument("--grader", default="consensus")
    parser.add_argument("--thresholds", nargs="*", type=float, default=list(THRESHOLDS))
    parser.add_argument("--out-dir", default="outputs/external/analysis")
    args = parser.parse_args(argv)
    if any(t < RUN_THRESHOLD for t in args.thresholds):
        raise SystemExit(f"Spans below {RUN_THRESHOLD} were not saved: thresholds must be >= {RUN_THRESHOLD}")
    grading = Path(args.grading)
    models = [m for m in args.models if (grading / m / "responses.jsonl").exists()]
    if not models:
        raise SystemExit(f"No graded C2 results under {grading}")
    data = load_export(Path(args.export))
    table = []
    for model in models:
        guard = guard_attempts(Path(args.guard_root), model)
        rows = rows_for(data, grading, guard, model, args.grader)
        res = sweep(rows, guard, sorted(set(args.thresholds) | {RUN_THRESHOLD}))
        base = next(r for r in res if r["threshold"] == RUN_THRESHOLD)
        c2_correct = sum(r["c2"] == "match" for r in rows)
        c2_wrong = sum(r["c2"] == "mismatch" for r in rows)
        ok = base["unknown"] == 0 and base["approx"] == 0 and (base["correct"], base["wrong"]) == (c2_correct, c2_wrong)
        print(f"\n== {model} ({args.grader}); t = {RUN_THRESHOLD} reproduces C2: {'yes' if ok else 'NO'}"
              f" (C2 correct {c2_correct}, wrong {c2_wrong})")
        print("   t     retry rate  retries/q  det P   det R   det F1  correct  wrong  unknown  approx  "
              "accuracy       phi_1")
        for r in res:
            if r["threshold"] not in args.thresholds:
                continue
            print(f"  {r['threshold']:<5}  {r['retry_rate']:>9.3f}  {r['retries_per_q']:>9.3f}  "
                  f"{r['det_precision'] or 0:.3f}   {r['det_recall'] or 0:.3f}   {r['det_f1'] or 0:.3f}   "
                  f"{r['correct']:>6}  {r['wrong']:>5}  {r['unknown']:>7}  {r['approx']:>6}  "
                  f"{r['accuracy_low']:.3f}-{r['accuracy_high']:.3f}  {r['phi_1_low']:+.3f}..{r['phi_1_high']:+.3f}")
            table.append({"model": model, "grader": args.grader, **r})
    write_csv(Path(args.out_dir) / "threshold_sweep.csv", table)
    print(f"\n-> {args.out_dir}/threshold_sweep.csv")
    return table


if __name__ == "__main__":
    main()

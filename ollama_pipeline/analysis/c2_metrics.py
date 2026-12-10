"""
More metrics for C2 (the guard) against C1, from saved files only (no model; fine on a login node).

  answers    per model and grader, for C1 and C2: coverage (answered / eligible), accuracy (low:
             correct / eligible; high: also counting grader disagreements), selective accuracy
             (correct / answered), risk (wrong / answered), and the abstention-aware score
             phi_c = (correct - c * wrong) / eligible for c = 0.5, 1, 2 (c = how much worse a wrong
             answer is than no answer)
  deltas     C2 - C1 for accuracy, wrong answers / eligible and phi_1, with paired bootstrap 95% CIs
  detector   LettuceDetect on C1's answered answers as a detector of wrong answers (attempt 1, before
             any retry): flag rate, precision, recall, F1 (wrong = graded mismatch; correct = match;
             grader disagreements left out) and AUROC with the highest span confidence as the score
  retries    what the guard did: checked, flagged, retried, passed after a retry, kept attempt 1,
             invalid retries by kind, mean attempts; and, per grader, among answers it changed: fixed
             (C1 not correct -> C2 correct), broken (C1 correct -> C2 not), and how many of the new
             abstentions replaced a wrong answer (abstention precision)
  cost       per eligible question, C1 vs C2: model calls, input and output tokens, generation
             seconds, and detection seconds; generation + detection seconds per correct answer; the
             median and 95th percentile of the seconds per question (C2: generation + detection)

    python analysis/c2_metrics.py --export ~/baseline/export
        [--guard-root outputs/external] [--grading outputs/external/grading]

Writes <out-dir>/{answers,deltas,detector,retries,cost}.csv (default outputs/external/analysis) and
prints the consensus tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grade_guard import GRADERS, load_export  # noqa: E402

PHI_C = (0.5, 1.0, 2.0)
BOOT, SEED = 2000, 542


# ---------------------------------------------------------------- loading (small fields only)

def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue                     # a torn last line from a killed job


def guard_summary(guard_root: Path, model: str) -> dict:
    """Per question, the fields the metrics need from the (large) guard records; latest record wins."""
    out = {}
    for path in sorted((guard_root / "guard" / model).glob("*.jsonl")):
        for r in read_jsonl(path):
            gens = r.get("generations") or []
            g = r.get("guard") or {}

            def top(gen):
                spans = (gen.get("detection") or {}).get("spans") or []
                return max((s.get("confidence") or 0 for s in spans if isinstance(s, dict)), default=0.0)

            out[r["example_id"]] = {
                "status": r.get("status"), "skipped": g.get("skipped"), "retried": bool(g.get("retried")),
                "stop": g.get("stop_reason"), "attempts": len(gens), "final_attempt": g.get("final_attempt"),
                "changed": bool(g.get("answer_changed")),
                "flagged": (gens[0].get("detection") or {}).get("needs_retry") if gens and not g.get("skipped") else None,
                "score": top(gens[0]) if gens and not g.get("skipped") else None,
                "invalid": [x.get("invalid_retry") for x in gens[1:] if x.get("invalid_retry")],
                "c1_out_tokens": (gens[0].get("output_tokens") or 0) if gens else 0,
                "c1_in_tokens": (gens[0].get("input_tokens") or 0) if gens else 0,
                "in_tokens": r.get("input_tokens") or 0,
                "c1_gen_s": (gens[0].get("latency_s") or 0) if gens else 0,
                "calls": r.get("llm_calls") or 0, "out_tokens": r.get("output_tokens") or 0,
                "gen_s": r.get("generation_latency_s") or 0, "detect_s": g.get("detection_latency_s") or 0,
            }
    return out


def rows_for(data: dict, grading: Path, guard: dict, model: str, grader: str) -> list[dict]:
    """One row per eligible question with C1 and C2 verdict and outcome, plus the guard fields."""
    c2_out = {r["example_id"]: r["outcome"] for r in read_jsonl(grading / model / "responses.jsonl")}
    c2_v = {v["example_id"]: v for v in read_jsonl(grading / model / f"{grader}.jsonl")}
    rows = []
    for (m, qid), c1 in data["c1"].items():
        if m != model:
            continue
        old, new = data["verdicts"][grader].get(c1["response_id"]), c2_v.get(qid)
        if not old or not new or not old.get("eligible"):
            continue
        rows.append({"qid": qid, "task": c1.get("task"), "c1": old["verdict"], "c1_out": c1["outcome"],
                     "c2": new["verdict"], "c2_out": c2_out.get(qid), **guard.get(qid, {})})
    return rows


# ---------------------------------------------------------------- metrics

def vectors(rows: list[dict], side: str) -> dict:
    v = np.array([r[side] for r in rows])
    out = np.array([r[f"{side}_out"] for r in rows])
    return {"correct": (v == "match").astype(float), "wrong": (v == "mismatch").astype(float),
            "review": np.isin(v, ["needs_review", "pending_judge"]).astype(float),
            "answered": (out == "answered").astype(float), "abstained": (out == "abstained").astype(float)}


def answer_metrics(x: dict) -> dict:
    n, a = len(x["correct"]), x["answered"].sum()
    m = {"eligible": n, "answered": int(a), "abstained": int(x["abstained"].sum()),
         "correct": int(x["correct"].sum()), "wrong": int(x["wrong"].sum()), "review": int(x["review"].sum()),
         "coverage": a / n, "accuracy": x["correct"].mean(), "accuracy_high": (x["correct"] + x["review"]).mean(),
         "selective_accuracy": x["correct"].sum() / a if a else None, "risk": x["wrong"].sum() / a if a else None}
    for c in PHI_C:
        m[f"phi_{c:g}"] = (x["correct"] - c * x["wrong"]).mean()
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}


def bootstrap(diff: np.ndarray, reps: int = BOOT, seed: int = SEED) -> tuple[float, float]:
    """Paired percentile bootstrap 95% CI of the mean per-question difference."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(reps, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def auroc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Probability a random positive scores higher than a random negative (ties count half)."""
    pos, neg = scores[positive], scores[~positive]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):                                   # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def detector_metrics(rows: list[dict]) -> dict:
    """Attempt-1 flags as a detector of wrong C1 answers (answered, graded match or mismatch)."""
    use = [r for r in rows if r["c1_out"] == "answered" and r["c1"] in ("match", "mismatch")
           and r.get("flagged") is not None]
    if not use:
        return {}
    wrong = np.array([r["c1"] == "mismatch" for r in use])
    flag = np.array([bool(r["flagged"]) for r in use])
    tp, fp, fn = int((flag & wrong).sum()), int((flag & ~wrong).sum()), int((~flag & wrong).sum())
    p = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return {"n": len(use), "wrong_share": round(float(wrong.mean()), 4), "flag_rate": round(float(flag.mean()), 4),
            "precision": round(p, 4) if p is not None else None, "recall": round(rec, 4) if rec is not None else None,
            "f1": round(2 * p * rec / (p + rec), 4) if p and rec else None,
            "auroc": round(auroc(np.array([r["score"] or 0.0 for r in use]), wrong), 4)}


def retry_metrics(rows: list[dict]) -> dict:
    checked = [r for r in rows if r.get("skipped") is None and r.get("status") == "ok"]
    retried = [r for r in checked if r.get("retried")]
    inv = Counter(k for r in retried for k in r.get("invalid", []))
    changed = [r for r in checked if r.get("changed")]
    new_abst = [r for r in changed if r["c2_out"] == "abstained" and r["c1_out"] == "answered"]
    return {"checked": len(checked), "flagged": sum(bool(r.get("flagged")) for r in checked),
            "retried": len(retried), "passed_after_retry": sum(r.get("stop") == "passed" for r in retried),
            "kept_attempt_1": sum(r.get("final_attempt") == 1 for r in retried),
            "mean_attempts_when_retried": round(sum(r["attempts"] for r in retried) / len(retried), 3) if retried else None,
            **{f"invalid_{k}": v for k, v in sorted(inv.items())},
            "changed": len(changed),
            "fixed": sum(r["c1"] != "match" and r["c2"] == "match" for r in changed),
            "broken": sum(r["c1"] == "match" and r["c2"] != "match" for r in changed),
            "new_abstentions": len(new_abst),
            "new_abstentions_were_wrong": sum(r["c1"] == "mismatch" for r in new_abst),
            "new_abstentions_were_correct": sum(r["c1"] == "match" for r in new_abst),
            "abstention_precision": round(sum(r["c1"] == "mismatch" for r in new_abst) / len(new_abst), 4)
            if new_abst else None}


def cost_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    ok = [r for r in rows if r.get("status") == "ok"]
    c2_calls = sum((r.get("calls") or 0) for r in ok)
    c1_calls = c2_calls - sum(max((r.get("attempts") or 1) - 1, 0) for r in ok)   # C2 = C1's calls + retries
    c1_tok = sum(r.get("c1_out_tokens", 0) for r in ok)
    c2_tok = sum(r.get("out_tokens", 0) for r in ok)
    c1_in = sum(r.get("c1_in_tokens", 0) for r in ok)
    c2_in = sum(r.get("in_tokens", 0) for r in ok)
    c1_q = np.array([r.get("c1_gen_s", 0) for r in ok] or [0.0])
    c2_q = np.array([r.get("gen_s", 0) + r.get("detect_s", 0) for r in ok] or [0.0])
    c1_s = sum(r.get("c1_gen_s", 0) for r in ok)
    c2_s = sum(r.get("gen_s", 0) for r in ok)
    det_s = sum(r.get("detect_s", 0) for r in ok)
    c1_ok, c2_ok = sum(r["c1"] == "match" for r in rows), sum(r["c2"] == "match" for r in rows)
    return {"eligible": n,
            "c1_calls_per_q": round(c1_calls / n, 3), "c2_calls_per_q": round(c2_calls / n, 3),
            "c1_in_tokens_per_q": round(c1_in / n, 1), "c2_in_tokens_per_q": round(c2_in / n, 1),
            "c1_out_tokens_per_q": round(c1_tok / n, 1), "c2_out_tokens_per_q": round(c2_tok / n, 1),
            "c1_s_p50": round(float(np.percentile(c1_q, 50)), 3), "c2_s_p50": round(float(np.percentile(c2_q, 50)), 3),
            "c1_s_p95": round(float(np.percentile(c1_q, 95)), 3), "c2_s_p95": round(float(np.percentile(c2_q, 95)), 3),
            "c1_gen_s_per_q": round(c1_s / n, 3), "c2_gen_s_per_q": round(c2_s / n, 3),
            "c2_detect_s_per_q": round(det_s / n, 3),
            "c1_s_per_correct": round(c1_s / c1_ok, 3) if c1_ok else None,
            "c2_s_per_correct": round((c2_s + det_s) / c2_ok, 3) if c2_ok else None}


# ---------------------------------------------------------------- main

def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def compute(data: dict, grading: Path, guard_root: Path, models: list[str]) -> dict:
    out = {k: [] for k in ("answers", "deltas", "detector", "retries", "cost")}
    for model in models:
        guard = guard_summary(guard_root, model)
        for grader in GRADERS:
            rows = rows_for(data, grading, guard, model, grader)
            if not rows:
                continue
            c1, c2 = vectors(rows, "c1"), vectors(rows, "c2")
            for system, x in (("C1", c1), ("C2", c2)):
                out["answers"].append({"model": model, "grader": grader, "system": system, **answer_metrics(x)})
            for name, d in (("accuracy", c2["correct"] - c1["correct"]), ("wrong_rate", c2["wrong"] - c1["wrong"]),
                            ("phi_1", (c2["correct"] - c2["wrong"]) - (c1["correct"] - c1["wrong"]))):
                lo, hi = bootstrap(d)
                out["deltas"].append({"model": model, "grader": grader, "metric": name, "delta": round(float(d.mean()), 4),
                                      "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)})
            out["detector"].append({"model": model, "grader": grader, **detector_metrics(rows)})
            out["retries"].append({"model": model, "grader": grader, **retry_metrics(rows)})
            if grader == "consensus":
                out["cost"].append({"model": model, **cost_metrics(rows)})
    return out


def show(out: dict, grader: str = "consensus") -> None:
    print(f"\n== answers ({grader})")
    for r in out["answers"]:
        if r["grader"] == grader:
            print(f"  {r['model']:5s} {r['system']}  coverage {r['coverage']:.3f}  acc {r['accuracy']:.3f}-{r['accuracy_high']:.3f}  "
                  f"selective {r['selective_accuracy']:.3f}  risk {r['risk']:.3f}  "
                  f"phi(.5/1/2) {r['phi_0.5']:.3f}/{r['phi_1']:.3f}/{r['phi_2']:.3f}")
    print(f"\n== C2 - C1 with paired bootstrap 95% CI ({grader})")
    for r in out["deltas"]:
        if r["grader"] == grader:
            print(f"  {r['model']:5s} {r['metric']:10s} {r['delta']:+.4f}  [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]")
    print(f"\n== LettuceDetect on C1 answers as a wrong-answer detector ({grader})")
    for r in out["detector"]:
        if r["grader"] == grader and r.get("n"):
            print(f"  {r['model']:5s} n={r['n']}  wrong {r['wrong_share']:.3f}  flagged {r['flag_rate']:.3f}  "
                  f"P {r['precision']}  R {r['recall']}  F1 {r['f1']}  AUROC {r['auroc']}")
    print(f"\n== retries ({grader})")
    for r in out["retries"]:
        if r["grader"] == grader:
            extra = {k: v for k, v in r.items() if k not in ("model", "grader")}
            print(f"  {r['model']:5s} {extra}")
    print("\n== cost per eligible question")
    for r in out["cost"]:
        print(f"  {r['model']:5s} calls {r['c1_calls_per_q']} -> {r['c2_calls_per_q']}  in tokens "
              f"{r['c1_in_tokens_per_q']} -> {r['c2_in_tokens_per_q']}  out tokens "
              f"{r['c1_out_tokens_per_q']} -> {r['c2_out_tokens_per_q']}  gen s {r['c1_gen_s_per_q']} -> "
              f"{r['c2_gen_s_per_q']} (+ detect {r['c2_detect_s_per_q']})  s/correct {r['c1_s_per_correct']} -> "
              f"{r['c2_s_per_correct']}  s/question p50 {r['c1_s_p50']} -> {r['c2_s_p50']}  "
              f"p95 {r['c1_s_p95']} -> {r['c2_s_p95']}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", required=True)
    parser.add_argument("--guard-root", default="outputs/external")
    parser.add_argument("--grading", default="outputs/external/grading")
    parser.add_argument("--models", nargs="*", default=["qwen", "phi", "llama"])
    parser.add_argument("--out-dir", default="outputs/external/analysis")
    args = parser.parse_args(argv)
    grading = Path(args.grading)
    models = [m for m in args.models if (grading / m / "responses.jsonl").exists()]
    if not models:
        raise SystemExit(f"No graded C2 results under {grading}")
    out = compute(load_export(Path(args.export)), grading, Path(args.guard_root), models)
    for name, rows in out.items():
        write_csv(Path(args.out_dir) / f"{name}.csv", rows)
    show(out)
    print(f"\n-> {args.out_dir}/{{answers,deltas,detector,retries,cost}}.csv")


if __name__ == "__main__":
    main()

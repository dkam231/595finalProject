"""
What the guard did to the answers, from saved verdicts only (no model, no GPU; fine on a login node).

Pairs every eligible question's C1 verdict (the baseline export) with its guard verdict
(grade_guard.py's output) per model and grader, and reports:

  metrics      accuracy (match / eligible), answered, abstained, wrong (mismatch: answered and graded
               wrong), needs_review, precision (match / answered), recall (match / eligible, = accuracy)
               and F1 (their harmonic mean), for three policies:
                 c1           the baseline's C1 answers
                 guard        the guard as run (first retry that passed, otherwise attempt 1)
                 keep_answer  the guard, except that a retry which abstains where C1 answered is not
                              taken (the C1 answer and verdict stay). Simulated: no regeneration needed.
  mcnemar      paired exact McNemar tests against C1, on correct answers and on wrong answers: questions
               in that state only under C1, only under the policy, the difference and the p-value
  transitions  C1 state -> guard state (correct / wrong / review / abstained / no_answer) counts
  by_task      the metrics per task

    python analysis/analyze_guard.py --export ~/baseline/export --grading outputs/external/grading

Writes <out-dir>/{metrics,mcnemar,transitions,by_task}.csv (default outputs/external/analysis) and
prints the consensus tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grade_guard import GRADERS, load_export  # noqa: E402

POLICIES = ("c1", "guard", "keep_answer")
STATES = ("correct", "wrong", "review", "abstained", "no_answer")


# ---------------------------------------------------------------- loading

def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pairs(data: dict, grading: Path, model: str, grader: str) -> list[dict]:
    """One row per eligible question: C1 and guard verdict and outcome."""
    guard_out = {r["example_id"]: r["outcome"] for r in read_jsonl(grading / model / "responses.jsonl")}
    guard_v = {v["example_id"]: v for v in read_jsonl(grading / model / f"{grader}.jsonl")}
    rows = []
    for (m, qid), c1 in data["c1"].items():
        if m != model:
            continue
        old = data["verdicts"][grader].get(c1["response_id"])
        new = guard_v.get(qid)
        if not old or not new or not old.get("eligible"):
            continue
        rows.append({"example_id": qid, "task": c1.get("task"),
                     "c1": old["verdict"], "c1_outcome": c1["outcome"],
                     "guard": new["verdict"], "guard_outcome": guard_out.get(qid),
                     "changed": "reused_from" not in new})
    return rows


def with_policy(row: dict, policy: str) -> tuple[str, str]:
    """(verdict, outcome) of a question under a policy."""
    if policy == "c1":
        return row["c1"], row["c1_outcome"]
    if (policy == "keep_answer" and row["guard_outcome"] == "abstained"
            and row["c1_outcome"] == "answered"):
        return row["c1"], row["c1_outcome"]
    return row["guard"], row["guard_outcome"]


def state(verdict: str, outcome: str) -> str:
    if verdict == "match":
        return "correct"
    if verdict == "mismatch":
        return "wrong"
    if verdict in ("needs_review", "pending_judge"):
        return "review"
    return "abstained" if outcome == "abstained" else "no_answer"


# ---------------------------------------------------------------- statistics

def metrics(rows: list[dict], policy: str) -> dict:
    states = Counter(state(*with_policy(r, policy)) for r in rows)
    answered = sum(with_policy(r, policy)[1] == "answered" for r in rows)
    n = len(rows)
    return {"n": n, "accuracy": round(states["correct"] / n, 4) if n else None,
            "accuracy_high": round((states["correct"] + states["review"]) / n, 4) if n else None,
            "correct": states["correct"], "wrong": states["wrong"], "review": states["review"],
            "answered": answered, "abstained": sum(with_policy(r, policy)[1] == "abstained" for r in rows),
            "precision": round(states["correct"] / answered, 4) if answered else None,
            "recall": round(states["correct"] / n, 4) if n else None,          # = accuracy (QA with abstention)
            "f1": round(2 * states["correct"] / (answered + n), 4) if answered + n else None,
            "wrong_rate_answered": round(states["wrong"] / answered, 4) if answered else None}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: discordant pairs b (only C1) vs c (only the other)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(rows: list[dict], policy: str, target: str) -> dict:
    """Discordant pairs for one state (correct or wrong) between C1 and a policy."""
    b = sum(state(*with_policy(r, "c1")) == target and state(*with_policy(r, policy)) != target for r in rows)
    c = sum(state(*with_policy(r, "c1")) != target and state(*with_policy(r, policy)) == target for r in rows)
    return {"only_c1": b, "only_policy": c, "delta": c - b, "p": round(mcnemar_exact(b, c), 6)}


# ---------------------------------------------------------------- main

def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def analyze(data: dict, grading: Path, models: list[str]) -> dict:
    out = {"metrics": [], "mcnemar": [], "transitions": [], "by_task": []}
    for grader in GRADERS:
        for model in models:
            rows = pairs(data, grading, model, grader)
            for policy in POLICIES:
                out["metrics"].append({"grader": grader, "model": model, "policy": policy, **metrics(rows, policy)})
            for policy in ("guard", "keep_answer"):
                for target in ("correct", "wrong"):
                    out["mcnemar"].append({"grader": grader, "model": model, "policy": policy, "on": target,
                                           **paired(rows, policy, target)})
            moves = Counter((state(r["c1"], r["c1_outcome"]), state(r["guard"], r["guard_outcome"])) for r in rows)
            for (a, b), k in sorted(moves.items()):
                if a != b:
                    out["transitions"].append({"grader": grader, "model": model, "c1": a, "guard": b, "n": k})
            by_task = defaultdict(list)
            for r in rows:
                by_task[r["task"]].append(r)
            for task, part in sorted(by_task.items()):
                for policy in POLICIES:
                    m = metrics(part, policy)
                    out["by_task"].append({"grader": grader, "model": model, "task": task, "policy": policy,
                                           **{k: m[k] for k in ("n", "accuracy", "correct", "wrong", "abstained",
                                                                "precision")}})
    return out


def show(out: dict, grader: str = "consensus") -> None:
    print(f"\n== {grader}: accuracy / wrong answers / abstained / precision")
    for r in out["metrics"]:
        if r["grader"] == grader:
            print(f"  {r['model']:5s} {r['policy']:11s} acc {r['accuracy']:.3f}  correct {r['correct']:5d}  "
                  f"wrong {r['wrong']:5d}  review {r['review']:4d}  abstained {r['abstained']:5d}  "
                  f"precision {r['precision']:.3f}")
    print(f"\n== {grader}: paired vs C1 (exact McNemar)")
    for r in out["mcnemar"]:
        if r["grader"] == grader:
            print(f"  {r['model']:5s} {r['policy']:11s} {r['on']:7s} C1 only {r['only_c1']:4d}  "
                  f"{r['policy']} only {r['only_policy']:4d}  delta {r['delta']:+5d}  p={r['p']:.2g}")
    print(f"\n== {grader}: where changed answers went (C1 -> guard)")
    for r in out["transitions"]:
        if r["grader"] == grader:
            print(f"  {r['model']:5s} {r['c1']:9s} -> {r['guard']:9s} {r['n']:5d}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", required=True, help="the unpacked baseline export")
    parser.add_argument("--grading", default="outputs/external/grading", help="grade_guard.py's output")
    parser.add_argument("--models", nargs="*", default=["qwen", "phi", "llama"])
    parser.add_argument("--out-dir", default="outputs/external/analysis")
    args = parser.parse_args(argv)

    grading = Path(args.grading)
    models = [m for m in args.models if (grading / m / "responses.jsonl").exists()]
    if not models:
        raise SystemExit(f"No graded guard results under {grading}")
    out = analyze(load_export(Path(args.export)), grading, models)
    for name, rows in out.items():
        write_csv(Path(args.out_dir) / f"{name}.csv", rows)
    show(out)
    print(f"\n-> {args.out_dir}/{{metrics,mcnemar,transitions,by_task}}.csv")


if __name__ == "__main__":
    main()

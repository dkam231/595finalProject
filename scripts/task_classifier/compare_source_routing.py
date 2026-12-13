"""Compare retrieval routed by the source classifier with current routing (login node, seconds).

    ~/.conda/envs/finalProject/bin/python scripts/task_classifier/compare_source_routing.py \
        --check artifacts/task_classifier/<source classifier id>/retrieval_check

Reads <check>/{predicted,sources-replace,sources-union}/retrieval.jsonl (check_source_routing.slurm) and the
examples, and prints for each source policy against current routing (predicted task):
- questions with every cited passage packed (all_cited), gained / lost, exact McNemar p, cited-passage recall,
  empty evidence and passages packed, overall and by cited source label (technical / financial / sentiment /
  multi) and by benchmark task;
- questions whose packed evidence lacks a cited source type entirely;
- the questions whose packed evidence changed, which a seeded GPU run would regenerate.
Writes comparison.csv (one row per question) and comparison_summary.csv to <check>.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_source_classifier import PREFIX_SOURCE, source_label  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
ARMS = ("predicted", "sources-replace", "sources-union")


def mcnemar(gained, lost):
    n = gained + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n)


def read(path):
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", type=Path, required=True)
    parser.add_argument("--examples", type=Path, default=next(
        (PROJECT / "artifacts/runs/aggdirect-full-Db7xrzM5").glob("all-array-*/phi/run_0001/data/processed/examples.jsonl")))
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)

    examples = {e["id"]: e for e in map(json.loads, args.examples.read_text(encoding="utf-8").splitlines())
                if e.get("eligibility") == "eligible"}
    arms = {arm: read(args.check / arm / "retrieval.jsonl") for arm in ARMS if (args.check / arm / "retrieval.jsonl").exists()}
    if "predicted" not in arms or len(arms) < 2:
        raise SystemExit(f"Need predicted and at least one sources-* arm under {args.check}")
    summary = json.loads((args.check / "predicted" / "summary.json").read_text())
    print(f"current routing reproduces the run's packed evidence: {summary.get('reference_mismatches')} mismatches")

    rows = []
    for qid, e in examples.items():
        row = {"id": qid, "task": e["task"], "label": source_label(e)}
        for arm, results in arms.items():
            r = results[qid]
            packed_types = {PREFIX_SOURCE[p.split("-")[0]] for p in r["packed"]}
            row[f"{arm}:all_cited"] = bool(r["all_cited"])
            row[f"{arm}:cited_packed"] = r["cited_packed_n"]
            row[f"{arm}:packed"] = len(r["packed"])
            row[f"{arm}:empty"] = r["empty"]
            row[f"{arm}:type_missing"] = not ({"multi": {"technical", "financial"}}.get(row["label"], {row["label"]})
                                              <= packed_types)
            row[f"{arm}:packed_ids"] = tuple(r["packed"])
        row["cited_n"] = arms["predicted"][qid]["cited_n"]
        rows.append(row)
    frame = pd.DataFrame(rows)

    out = []
    for arm in arms:
        if arm == "predicted":
            continue
        frame[f"{arm}:changed"] = frame[f"{arm}:packed_ids"] != frame["predicted:packed_ids"]
        for group_col in (None, "label", "task"):
            groups = [("ALL", frame)] if group_col is None else list(frame.groupby(group_col))
            for name, part in groups:
                a, b = part["predicted:all_cited"], part[f"{arm}:all_cited"]
                gained, lost = int((b & ~a).sum()), int((a & ~b).sum())
                out.append({
                    "arm": arm, "group": group_col or "all", "value": name, "n": len(part),
                    "evidence changed": int(part[f"{arm}:changed"].sum()),
                    "all_cited now %": round(100 * a.mean(), 1), "all_cited new %": round(100 * b.mean(), 1),
                    "Δ pts": round(100 * (b.mean() - a.mean()), 2), "+/−": f"+{gained}/−{lost}",
                    "p": f"{mcnemar(gained, lost):.3g}",
                    "passage recall now %": round(100 * part["predicted:cited_packed"].sum() / part.cited_n.sum(), 1),
                    "passage recall new %": round(100 * part[f"{arm}:cited_packed"].sum() / part.cited_n.sum(), 1),
                    "type missing now": int(part["predicted:type_missing"].sum()),
                    "type missing new": int(part[f"{arm}:type_missing"].sum()),
                    "empty now": int(part["predicted:empty"].sum()), "empty new": int(part[f"{arm}:empty"].sum()),
                    "mean passages now": round(part["predicted:packed"].mean(), 2),
                    "mean passages new": round(part[f"{arm}:packed"].mean(), 2),
                })
    table = pd.DataFrame(out)
    for arm in table.arm.unique():
        print(f"\n== {arm} vs current routing")
        print(table[table.arm == arm].drop(columns="arm").to_string(index=False))
    table.to_csv(args.check / "comparison_summary.csv", index=False)
    frame.drop(columns=[c for c in frame.columns if c.endswith(":packed_ids")]).to_csv(
        args.check / "comparison.csv", index=False)
    print(f"\nwrote {args.check / 'comparison_summary.csv'} and comparison.csv")


if __name__ == "__main__":
    main()

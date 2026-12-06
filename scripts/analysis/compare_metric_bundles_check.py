"""Compare the full-corpus retrieval checks with retrieval.metric_bundles off and on (check_metric_bundles.slurm).

    ~/.conda/envs/finalProject/bin/python scripts/analysis/compare_metric_bundles_check.py

Reads artifacts/analysis/metric_bundles-check/{off,on}/predicted/, prints coverage of the benchmark-cited
evidence per task, and writes comparison.csv (per question) and comparison_by_task.csv beside them.
"Evidence changed" counts questions whose packed passages differ; only those need new model calls.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "artifacts/analysis/metric_bundles-check"
TASKS = ("FinancialTable", "StockPrice", "NewsSentiment", "NewsEvent", "MultiPriceTable")


def load(arm):
    folder = ROOT / arm / "predicted"
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "retrieval.jsonl").open(encoding="utf-8") if line.strip()]
    frame = pd.DataFrame(rows)[["id", "task", "packed", "cited_n", "cited_packed_n", "all_cited", "empty"]]
    frame["packed"] = frame.packed.map(tuple)
    return summary, frame


def main():
    off_summary, off = load("off")
    on_summary, on = load("on")
    print(f"Off arm vs the run it replays: {off_summary['reference_mismatches']} mismatches "
          f"over {off_summary['questions']:,} questions (must be 0).")
    both = off.merge(on, on=["id", "task", "cited_n"], suffixes=("_off", "_on"))
    both = both[both.cited_n > 0].copy()
    both["changed"] = both.packed_off != both.packed_on
    both["split"] = both.id.map(lambda i: "A" if int(hashlib.sha256(i.encode()).hexdigest(), 16) % 2 == 0 else "B")
    rows = []
    for name, part in [*((t, both[both.task == t]) for t in TASKS), *((f"split {s}", g) for s, g in both.groupby("split")),
                       ("ALL", both)]:
        rows.append({"group": name, "n": len(part),
                     "all cited off": round(100 * part.all_cited_off.mean(), 1),
                     "all cited on": round(100 * part.all_cited_on.mean(), 1),
                     "recall off": round(100 * part.cited_packed_n_off.sum() / part.cited_n.sum(), 1),
                     "recall on": round(100 * part.cited_packed_n_on.sum() / part.cited_n.sum(), 1),
                     "gained": int((part.all_cited_on & ~part.all_cited_off).sum()),
                     "lost": int((part.all_cited_off & ~part.all_cited_on).sum()),
                     "fewer cited": int((part.cited_packed_n_on < part.cited_packed_n_off).sum()),
                     "evidence changed": int(part.changed.sum())})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    both.drop(columns=["packed_off", "packed_on"]).to_csv(ROOT / "comparison.csv", index=False)
    table.to_csv(ROOT / "comparison_by_task.csv", index=False)
    print(f"Wrote {ROOT / 'comparison_by_task.csv'}")


if __name__ == "__main__":
    main()

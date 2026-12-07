"""Why C3 (specialists + aggregator) differs from C1 on the same questions, for one graded full run.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/c3_vs_c1.py [--run bundles-full-g19sLgKl]

Streams the run's raw C3 records (keeps only short fields) and joins them with the consensus verdicts
(the low end, as in compare_graded_runs.py). Prints:

1. C1 vs C3 outcome per question (right / graders disagree / wrong / refused / cut off).
2. How often the aggregator's answer copies a consulted specialist's answer (first 80 characters).
3. C3 refusals where C1 answered, split by whether every consulted specialist refused and whether the
   question's evidence spans more than one source type. Each specialist sees only its own type, so on
   price-plus-financials questions (P/E, P/S, P/B) every specialist can say insufficient evidence.

Login node: about 10 s and 200 MB.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_graded_runs import MODELS, RUNS, load  # noqa: E402

REFUSAL = re.compile(r"insufficient|cannot be (?:determined|calculated|computed)|not (?:enough|available)", re.I)


def c3_records(run):
    rows = []
    for model in MODELS:
        files = list((RUNS / run).glob(f"all-array-*/{model}/run_0001/results/multiagent/{model}/*.jsonl"))
        if len(files) != 1:
            raise SystemExit(f"{run}: expected one C3 results file for {model}, found {len(files)}")
        with files[0].open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if "inference_input" not in record:
                    continue
                answer = str(((record.get("final") or {}).get("parsed_answer") or {}).get("answer", "")).strip()
                specialists = [str((s.get("findings") or {}).get("answer", "")).strip()
                               for s in record.get("specialists") or [] if s.get("consulted")]
                rows.append({
                    "model": model, "id": record["example_id"],
                    "multi_source": len({d["source_type"] for d in record.get("evidence", [])}) > 1,
                    "copies_specialist": any(s[:80] == answer[:80] for s in specialists),
                    "all_specialists_refuse": bool(specialists) and all(REFUSAL.search(s) for s in specialists),
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="bundles-full-g19sLgKl")
    args = parser.parse_args()
    pd.set_option("display.width", 200)
    graded = load(args.run)
    wide = graded.pivot_table(index=["model", "id", "task"], columns="system", values="where",
                              aggfunc="first").reset_index()
    frame = wide.merge(c3_records(args.run), on=["model", "id"], how="inner")
    order = ["right", "graders disagree", "wrong", "refused", "cut off"]

    print("== C1 (rows) vs C3 (columns), questions ==")
    for model in MODELS:
        part = frame[frame.model == model]
        table = pd.crosstab(part.baseline, part.multiagent).reindex(index=order, columns=order, fill_value=0)
        print(f"-- {model}\n{table}\n")

    print("== Aggregator answer copies a specialist's answer (share of questions) ==")
    print(frame.groupby("model").copies_specialist.mean().round(3).to_string(), "\n")

    print("== C3 refusals: what C1 did, by evidence source types ==")
    refused = frame[frame.multiagent == "refused"]
    table = pd.crosstab([refused.model, refused.multi_source], refused.baseline).reindex(columns=order, fill_value=0)
    print(table, "\n")

    print("== C1 right: C3 refusal rate by evidence source types ==")
    right = frame[frame.baseline == "right"]
    rate = right.groupby(["model", "multi_source"]).agg(questions=("id", "size"),
                                                          c3_refused=("multiagent", lambda s: (s == "refused").mean()))
    print(rate.round(3), "\n")

    answered = refused[refused.baseline.isin(["right", "wrong", "graders disagree"])]
    print("== C3 refused, C1 answered: every consulted specialist refused (share) ==")
    print(answered.groupby("model").all_specialists_refuse.mean().round(3).to_string())


if __name__ == "__main__":
    main()

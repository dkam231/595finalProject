"""What would experiments.arithmetic_repair change? Apply it to a graded run's stored answers, without a GPU.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/repair_estimate.py [--run aggdirect-full-Db7xrzM5]

The repair only rewrites numbers in a finished answer (systems.repair_final), so a run with it switched on replays
every model call from the cache and differs only in the answers it repairs. For each model and system this streams
the raw results, applies the repair, and grades each changed answer with grading.deterministic_verdict, the same
rule tier that decides numeric answers before the judge. Per model and system it prints:
- how many answers write out arithmetic, how many have a wrong step, how many get repaired;
- for repaired answers: the consensus verdict before, and the rule verdict after (match / mismatch / left to the
  judge), with gains (not right -> rule match) and losses (right -> rule mismatch) as points of all eligible questions;
- a few repaired answers.
Writes repairs.csv to artifacts/analysis/repair-<run>/. Login node: about a minute, under 500 MB.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_graded_runs import LABELS, MODELS, RUNS, SYSTEMS, load, stream  # noqa: E402
from grading import deterministic_verdict, extract_final_assertion, references_of  # noqa: E402
from systems import repair_final  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="aggdirect-full-Db7xrzM5")
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    run = RUNS / args.run

    graded = load(args.run).set_index(["model", "system", "id"])
    aliases = json.loads((run / "grading/aliases.json").read_text())
    rows, examples = [], None
    for model in MODELS:
        (folder,) = run.glob(f"*-array-*/{model}/run_0001")
        if examples is None:
            examples = {e["id"]: e for e in stream(folder / "data/processed/examples.jsonl")}
        for system in SYSTEMS:
            (path,) = (folder / "results" / system / model).glob("*.jsonl")
            for r in stream(path):
                key = (model, system, r.get("example_id"))
                if "inference_input" not in r or not r.get("final") or key not in graded.index:
                    continue
                fixed, record = repair_final(r["final"])
                row = {"model": model, "system": system, "id": r["example_id"], "task": graded.at[key, "task"],
                       "steps": record["steps"] if record else 0, "wrong_steps": len(record["wrong"]) if record else 0,
                       "repaired": bool(record and record.get("repaired")), "where": graded.at[key, "where"],
                       "cons_low": graded.at[key, "cons_low"]}
                if row["repaired"]:
                    before = extract_final_assertion(r["final"].get("text"))[0]
                    after = extract_final_assertion(fixed.get("text"))[0]
                    example = examples[r["example_id"]]
                    verdict = deterministic_verdict(after, references_of(example), example, aliases) if after else None
                    row.update(before=before, after=after, rule_after=verdict[0] if verdict else "judge decides",
                               gold=" | ".join(map(str, references_of(example)))[:120],
                               question=r["inference_input"]["question"][:140])
                rows.append(row)
    df = pd.DataFrame(rows)

    print(f"{args.run}: {len(df):,} graded answers\n\n== Arithmetic written out, wrong, repaired")
    summary = []
    for (model, system), part in df.groupby(["model", "system"], sort=False):
        rep = part[part.repaired]
        gained = int(((rep.rule_after == "match") & ~rep.cons_low).sum())
        lost = int(((rep.rule_after == "mismatch") & rep.cons_low).sum())
        summary.append({
            "model": LABELS[model], "system": LABELS[system], "n": len(part),
            "with steps %": round(100 * (part.steps > 0).mean(), 1),
            "wrong step % of those": round(100 * (part.wrong_steps > 0).sum() / max(1, (part.steps > 0).sum()), 1),
            "repaired": len(rep), "was right": int(rep.cons_low.sum()),
            "rule match after": int((rep.rule_after == "match").sum()),
            "rule mismatch after": int((rep.rule_after == "mismatch").sum()),
            "judge decides": int((rep.rule_after == "judge decides").sum()),
            "gained": gained, "lost": lost, "net pts (rules only)": round(100 * (gained - lost) / len(part), 2)})
    print(pd.DataFrame(summary).to_string(index=False))

    rep = df[df.repaired]
    print("\n== Repaired answers by task (all models and systems)")
    print(rep.groupby("task").agg(repaired=("id", "size"), rule_match=("rule_after", lambda x: (x == "match").sum()),
                                  was_right=("cons_low", "sum")).to_string())
    print("\n== Examples")
    for _, r in rep.sample(min(10, len(rep)), random_state=0).iterrows():
        print(f"- [{LABELS[r.model]} {LABELS[r.system]} {r.task}] {r.question}\n    {r.before!r} -> {r.after!r}   "
              f"gold {r.gold!r}   rule after: {r.rule_after}, before: {r['where']}")

    out = Path(__file__).resolve().parents[2] / "artifacts/analysis" / f"repair-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "repairs.csv", index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

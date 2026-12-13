"""Did the calculator help? Pair a graded calculator run's C1 answers with the control run's on the same questions.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/calculator_pilot.py \
        [--control bundles-full-g19sLgKl] [--treatment calc-pilot-xCB0n8St]

Reads the treatment's raw C1 records (the calculator record: requested, how found, each expression with its result
or error) and both runs' consensus verdicts (compare_graded_runs.load), and prints per model:
1. how often the model asked for the calculator, expressions per request, expressions that failed to evaluate;
2. consensus (low end) accuracy control -> treatment with gained / lost and exact McNemar p, overall and split by
   whether the calculator was used, and by task;
3. where answers go (right / disagree / wrong / refused / cut off) and the extra calls and output tokens;
4. a few calculator traces (question, expressions, results, final answer, verdict change).
Writes calculator_pairs.csv to artifacts/analysis/calculator-<treatment>/. Login node, seconds.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from compare_graded_runs import MODELS, PROJECT, RUNS, load, mcnemar, stream

ORDER = ["right", "graders disagree", "wrong", "refused", "cut off"]


def calculator_records(run):
    rows = []
    for model in MODELS:
        files = list((RUNS / run).glob(f"*-array-*/{model}/run_0001/results/baseline/{model}/*.jsonl"))
        if len(files) != 1:
            raise SystemExit(f"{run}: expected one C1 results file for {model}, found {len(files)}")
        for r in stream(files[0]):
            if "inference_input" not in r:
                continue
            calc = r.get("calculator") or {}
            items = calc.get("calculations") or []
            rows.append({"model": model, "id": r["example_id"], "question": r["inference_input"]["question"],
                         "used": bool(calc.get("requested")), "found": calc.get("found"),
                         "expressions": len(items), "errors": sum("error" in c for c in items),
                         "trace": " | ".join(f"{c.get('expression')} = {c.get('result', 'ERROR')}" for c in items)[:400],
                         "answer": str((r.get("final") or {}).get("parsed_answer", {}).get("answer", ""))[:200],
                         "calls": r.get("llm_calls"), "output_tokens": r.get("output_tokens")})
    return pd.DataFrame(rows)


def paired(part, label):
    a, b = part.cons_low_a, part.cons_low_b
    gained, lost = int((b & ~a).sum()), int((a & ~b).sum())
    return {"group": label, "n": len(part), "control %": round(100 * a.mean(), 1), "calculator %": round(100 * b.mean(), 1),
            "Δ pts": round(100 * (b.mean() - a.mean()), 1), "+/−": f"+{gained}/−{lost}", "p": f"{mcnemar(gained, lost):.3g}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", default="bundles-full-g19sLgKl")
    parser.add_argument("--treatment", default="calc-pilot-xCB0n8St")
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)

    a, b = load(args.control), load(args.treatment)
    a, b = a[a.system == "baseline"], b[b.system == "baseline"]
    pairs = a.merge(b.drop(columns=["task"]), on=["model", "system", "id"], suffixes=("_a", "_b"))
    calc = calculator_records(args.treatment)
    pairs = pairs.merge(calc, on=["model", "id"], how="left", validate="one_to_one")
    print(f"control {args.control}, treatment {args.treatment}: {len(pairs):,} paired C1 answers "
          f"({pairs.id.nunique()} questions x {pairs.model.nunique()} models)\n")

    print("== 1. Calculator use")
    use = pairs.groupby("model").agg(n=("id", "size"), used_pct=("used", "mean"),
                                     expressions_per_use=("expressions", lambda x: x[x > 0].mean()),
                                     expression_errors=("errors", "sum"), expressions=("expressions", "sum"),
                                     lenient_parse=("found", lambda x: (x == "lenient").sum()))
    use["used_pct"] = (100 * use.used_pct).round(1)
    print(use.round(2).to_string())
    print("\ncalculator use by task (%):")
    print((100 * pairs.pivot_table(index="task", columns="model", values="used", aggfunc="mean")).round(1).to_string())

    print("\n== 2. Accuracy (consensus low end), control -> calculator")
    rows = []
    for model in [m for m in MODELS if m in set(pairs.model)] + ["ALL"]:
        part = pairs if model == "ALL" else pairs[pairs.model == model]
        rows.append({"model": model, **paired(part, "all")})
        rows.append({"model": model, **paired(part[part.used], "calculator used")})
        rows.append({"model": model, **paired(part[~part.used], "answered directly")})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nby task (models pooled):")
    print(pd.DataFrame([paired(part, task) for task, part in pairs.groupby("task")]).to_string(index=False))

    print("\n== 3. Where answers go (%) and cost")
    for arm in ("a", "b"):
        share = (100 * pd.crosstab(pairs.model, pairs[f"where_{arm}"], normalize="index")).reindex(columns=ORDER).round(1)
        print(f"{'control' if arm == 'a' else 'calculator'}:\n{share.to_string()}")
    cost = pairs.groupby("model").agg(calls_per_question=("calls", "mean"), output_tokens=("output_tokens", "mean"))
    print("\ncalculator run cost per question:\n" + cost.round(2).to_string())

    print("\n== 4. Traces where the verdict changed")
    changed = pairs[pairs.used & (pairs.cons_low_a != pairs.cons_low_b)]
    for _, r in changed.sample(min(8, len(changed)), random_state=0).iterrows():
        print(f"- [{r.model} {r.task} {'gained' if r.cons_low_b else 'lost'}] {r.question[:160]}\n"
              f"    calc: {r.trace[:300]}\n    answer: {r.answer[:160]}")

    out = PROJECT / "artifacts/analysis" / f"calculator-{args.treatment}"
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "calculator_pairs.csv", index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

"""Why C1 and C3 lose points: a loss budget and the failure modes behind it, for one graded full run.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/failure_table.py  [--run R]   # once, ~20 s
    ~/.conda/envs/finalProject/bin/python scripts/analysis/failure_report.py [--run R]

Reads artifacts/analysis/failures-<run>/ (from failure_table.py), classifies every answer that the consensus
grader's low end does not count as right, prints the tables and writes them as CSV to the same folder:

1. loss_budget.csv: accuracy points lost per model x system, one primary cause per answer (failure_lib.cause):
   B benchmark defect, R retrieval (cited evidence not all packed; gap block shown), F broken JSON / cut off,
   M model behaviour (refusals, contradictions, wrong answers, news judgment), G graders disagree.
2. refusal_reasons.csv: refusals by the reason the model gives, split by evidence coverage.
3. relations.csv: how wrong answers relate to the gold (wrong company, near miss, gold only in explanation ...).
4. arithmetic.csv: 'expression = result' steps written in explanations, re-evaluated.
5. c3_by_specialists.csv: C1 vs C3 accuracy by how many specialists C3 consulted.
6. benchmark_flags.csv: questions flagged as benchmark defects (one row per question).
7. classified.pkl: every answer with its classification, for follow-up questions.

Coverage compares packed evidence with the benchmark's cited documents (parent ids). Shape checks (numbers,
companies, Yes/No, direction) are heuristics for describing failures; the grades themselves are the run's.
Login node: about 1 minute, under 1 GB.
"""
import argparse

import pandas as pd

from failure_lib import PROJECT, classify, load

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 30)
ORDER = ["right", "graders disagree", "wrong", "refused", "cut off"]


def points(counts):
    return (counts / 4439 * 100).round(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="aggdirect-full-Db7xrzM5")
    args = parser.parse_args()
    out = PROJECT / "artifacts/analysis" / f"failures-{args.run}"
    df, questions = load(args.run)
    df = classify(df)
    df.drop(columns=["evidence_text"]).to_pickle(out / "classified.pkl")

    print("== 1. Loss budget: accuracy points per model (each answer that is not right has one primary cause)")
    budget = points(df.groupby(["sys", "cause", "model"]).size().unstack("model", fill_value=0))
    budget["mean"] = budget.mean(axis=1).round(1)
    budget = budget.sort_values(["sys", "mean"], ascending=[True, False])
    print(budget.to_string())
    budget.to_csv(out / "loss_budget.csv")

    print("\n== 1b. Where answers go, by coverage of the benchmark's cited documents (% of answers)")
    cov = (pd.crosstab([df.model, df.sys, df.coverage], df["where"], normalize="index") * 100).reindex(columns=ORDER).round(1)
    cov["n"] = df.groupby(["model", "sys", "coverage"]).size()
    print(cov.to_string())
    cov.to_csv(out / "where_by_coverage.csv")

    print("\n== 2. Refusals by stated reason (counts), and C1 refusals by coverage")
    refused = df[df["where"] == "refused"]
    reasons = pd.crosstab([refused.sys, refused.refusal_reason], refused.model, margins=True)
    print(reasons.to_string())
    c1r = refused[refused.sys == "C1"]
    print(pd.crosstab(c1r.refusal_reason, c1r.coverage, margins=True).to_string())
    reasons.to_csv(out / "refusal_reasons.csv")
    gap = df[(df.sys == "C1") & (df.coverage == "all")].assign(gap_block=lambda x: x.slots_unpacked > 0)
    gap_table = (pd.crosstab([gap.model, gap.gap_block], gap["where"], normalize="index") * 100).reindex(columns=ORDER).round(1)
    gap_table["n"] = gap.groupby(["model", "gap_block"]).size()
    print("\nC1, all cited documents packed: outcome with and without a RETRIEVAL GAPS block in the prompt (%)")
    print(gap_table.to_string())

    print("\n== 3. Answers that are not right, related to the gold by its shape (counts, models pooled)")
    rel = df[df["where"].isin(["wrong", "graders disagree"])]
    relations = pd.crosstab([rel.gshape, rel.relation], [rel.sys, rel["where"]])
    print(relations.to_string())
    relations.to_csv(out / "relations.csv")
    contradictions = df[df.cause == "M answer contradicts own explanation"].groupby(["model", "sys"]).size()
    print("answer contradicts its own explanation (counts):", contradictions.to_dict())

    print("\n== 4. Arithmetic written in explanations ('expression = result'), re-evaluated")
    shown = df[(df.steps_ok + df.steps_bad) > 0]
    arithmetic = shown.groupby(["model", "sys"]).apply(lambda x: pd.Series({
        "answers showing arithmetic": len(x),
        "% with a wrong step": round(100 * (x.steps_bad > 0).mean(), 1),
        "right % (all steps correct)": round(100 * (x[x.steps_bad == 0]["where"] == "right").mean(), 1),
        "right % (a step wrong)": round(100 * (x[x.steps_bad > 0]["where"] == "right").mean(), 1)}))
    print(arithmetic.to_string())
    arithmetic.to_csv(out / "arithmetic.csv")
    fmt = df.groupby(["model", "sys"]).agg(malformed=("malformed", "sum"), cut_off=("where", lambda w: (w == "cut off").sum()))
    print("\nbroken JSON in the answer field / cut off (counts):\n" + fmt.to_string())

    print("\n== 5. C1 vs C3 by number of specialists C3 consulted (consensus low, %)")
    c3 = df[df.sys == "C3"].assign(n_spec=lambda x: x.specialists.map(lambda s: sum(1 for item in s if item[1])))
    c1_right = df[df.sys == "C1"].set_index(["model", "id"])["where"].eq("right")
    c3["C1"] = [c1_right[(m, i)] for m, i in zip(c3.model, c3.id)]
    c3["C3"] = c3["where"] == "right"
    by_spec = c3.groupby(["model", "n_spec"]).agg(n=("id", "size"), C1=("C1", "mean"), C3=("C3", "mean"))
    by_spec[["C1", "C3"]] = (by_spec[["C1", "C3"]] * 100).round(1)
    by_spec["C3 - C1"] = (by_spec.C3 - by_spec.C1).round(1)
    print(by_spec.to_string())
    by_spec.to_csv(out / "c3_by_specialists.csv")
    acc = df.assign(right=df["where"] == "right").pivot_table(index=["model", "task"], columns="sys", values="right") * 100
    acc["C3 - C1"] = acc.C3 - acc.C1
    print("\nC1 vs C3 by task (%):\n" + acc.round(1).to_string())

    print("\n== 6. Benchmark defects (questions)")
    flags = df[(df.model == "qwen") & (df.sys == "C1") & df.bench_flag.notna()][["id", "task", "question", "gold", "bench_flag"]]
    print(flags.bench_flag.value_counts().to_string())
    flags.to_csv(out / "benchmark_flags.csv", index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

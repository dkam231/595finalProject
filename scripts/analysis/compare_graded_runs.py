"""Compare two graded full runs question by question (same questions, same graders).

    ~/.conda/envs/finalProject/bin/python scripts/analysis/compare_graded_runs.py \
        [--control calcrules-full-SjCv7juX] [--treatment bundles-full-g19sLgKl]

Reads each run's grading/ folder (responses-final-assertion-v2.jsonl and the three verdict files the
results notebook uses), pairs answers on (model, system, question), and prints:

1. Checks: answers that should replay from the cache are identical, and the graders give identical
   answers the same verdict (the grading noise floor).
2. Accuracy per model x system under the Qwen judge, xVerify and consensus (low end = both graders
   accept; high end also counts disagreements as right), with gained / lost questions and an exact
   McNemar p-value on the paired answers.
3. Where answers go: right / graders disagree / wrong / refused / cut off, and precision (right among
   answered).
4. The same on the questions whose packed evidence changed (from the metric_bundles retrieval check,
   when that file exists), split by whether all cited evidence was newly packed.
5. Consensus by task.

Writes per-question pairs and the tables to artifacts/analysis/compare-<control>-vs-<treatment>/.
Streams the grading files and keeps only small fields (about 150 MB peak), so it runs on the login node.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RUNS = PROJECT / "artifacts/runs"
RUBRIC = "fintmm-judge-rubric-v2"
QWEN_JUDGE = "772b356a479f87fc"  # Rules, then the Qwen judge.
CONSENSUS = "ab23a1e6379e2713"   # Rules, then Qwen judge and xVerify must agree.
XVERIFY = "20a8329849541bad"     # xVerify on every answer; the rule verdicts are kept beside it.
EVIDENCE_CHECK = PROJECT / "artifacts/analysis/metric_bundles-check/comparison.csv"
MODELS = ("qwen", "phi", "llama")
SYSTEMS = ("baseline", "guard", "multiagent", "retry")
LABELS = {"baseline": "C1", "guard": "C2", "multiagent": "C3", "retry": "C4",
          "qwen": "Qwen", "phi": "Phi", "llama": "Llama"}
TASKS = ("FinancialTable", "StockPrice", "NewsSentiment", "NewsEvent", "MultiPriceTable")
GRADERS = (("qwen_ok", "Qwen judge"), ("xverify_ok", "xVerify"), ("cons_low", "Consensus low"),
           ("cons_high", "Consensus high"))


def stream(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load(run):
    grading = RUNS / run / "grading"
    verdicts = grading / "verdicts" / RUBRIC
    for judge in (QWEN_JUDGE, CONSENSUS, XVERIFY):
        if not (verdicts / f"{judge}.jsonl").is_file():
            raise SystemExit(f"{run}: missing verdicts {judge}.jsonl; grading has not finished.")
    responses = {r["response_id"]: (r["model"], r["system"], r["example_id"], r["response_hash"])
                 for r in stream(grading / "responses-final-assertion-v2.jsonl")}
    qwen = {v["response_id"]: (bool(v["eligible"]), v["task"], v["outcome"], v["tier"], v["verdict"])
            for v in stream(verdicts / f"{QWEN_JUDGE}.jsonl")}
    cons = {v["response_id"]: (v["verdict"], v["reason_code"]) for v in stream(verdicts / f"{CONSENSUS}.jsonl")}
    xv = {v["response_id"]: (v["tier"], v["verdict"], (v.get("rules") or {}).get("verdict"))
          for v in stream(verdicts / f"{XVERIFY}.jsonl")}
    rows = []
    for rid in set(qwen) & set(cons) & set(xv):
        eligible, task, outcome, tier, q_verdict = qwen[rid]
        if not eligible:
            continue
        model, system, example_id, response_hash = responses[rid]
        c_verdict, c_reason = cons[rid]
        x_tier, x_verdict, x_rules = xv[rid]
        rows.append({
            "model": model, "system": system, "id": example_id, "task": task, "outcome": outcome,
            "response_hash": response_hash, "qwen_verdict": q_verdict, "cons_verdict": c_verdict,
            "cons_reason": c_reason,
            "qwen_ok": q_verdict == "match",
            # Same layout as the notebook: the rules decide first, xVerify decides the rest.
            "xverify_ok": (x_rules == "match") if x_rules is not None else (x_tier == "verifier" and x_verdict == "match"),
            "cons_low": c_verdict == "match",
            "cons_high": c_verdict in ("match", "needs_review"),
        })
    frame = pd.DataFrame(rows)
    frame["where"] = frame.apply(where, axis=1)
    return frame


def where(row):
    if row.outcome == "abstained":
        return "refused"
    if row.outcome != "answered":
        return "cut off"
    if row.cons_verdict == "match":
        return "right"
    if row.cons_verdict == "needs_review":
        return "graders disagree"
    return "wrong"


def mcnemar(gained, lost):
    """Exact two-sided McNemar p-value: a binomial test on the discordant pairs."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pts(x):
    return round(100 * x, 1)


def paired_table(pairs, group_cols):
    rows = []
    for key, part in pairs.groupby(group_cols, sort=True, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        row = {col: LABELS.get(value, value) for col, value in zip(group_cols, key)}
        row["n"] = len(part)
        for column, name in GRADERS:
            a, b = part[f"{column}_a"], part[f"{column}_b"]
            gained, lost = int((b & ~a).sum()), int((a & ~b).sum())
            row[f"{name} A"] = pts(a.mean())
            row[f"{name} B"] = pts(b.mean())
            row[f"{name} Δ"] = round(row[f"{name} B"] - row[f"{name} A"], 1)
            if column in ("cons_low", "qwen_ok"):
                row[f"{name} +/−"] = f"+{gained}/−{lost}"
                row[f"{name} p"] = f"{mcnemar(gained, lost):.3g}"
        rows.append(row)
    return pd.DataFrame(rows)


def where_table(pairs, group_cols):
    order = ("right", "graders disagree", "wrong", "refused", "cut off")
    rows = []
    for key, part in pairs.groupby(group_cols, sort=True, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        for arm in ("a", "b"):
            row = {col: LABELS.get(value, value) for col, value in zip(group_cols, key)}
            row["run"] = arm.upper()
            share = part[f"where_{arm}"].value_counts(normalize=True)
            row.update({name: pts(share.get(name, 0.0)) for name in order})
            answered = part[part[f"where_{arm}"].isin(("right", "graders disagree", "wrong"))]
            row["precision"] = pts((answered[f"where_{arm}"] == "right").mean()) if len(answered) else None
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--control", default="calcrules-full-SjCv7juX")
    parser.add_argument("--treatment", default="bundles-full-g19sLgKl")
    parser.add_argument("--map-a", nargs="*", default=[], metavar="FROM=TO",
                        help="rename the control's systems before pairing, e.g. baseline=retry: C4 runs before the "
                             "C1-C4 sweep stored C4 as baseline; unmapped systems of a mapped run are dropped")
    parser.add_argument("--map-b", nargs="*", default=[], metavar="FROM=TO", help="the same for the treatment")
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    a, b = load(args.control), load(args.treatment)
    for frame, mapping in ((a, args.map_a), (b, args.map_b)):
        if mapping:
            names = dict(item.split("=", 1) for item in mapping)
            frame.drop(frame.index[~frame.system.isin(names)], inplace=True)
            frame["system"] = frame.system.map(names)
    keys = ["model", "system", "id"]
    pairs = a.merge(b.drop(columns=["task"]), on=keys, suffixes=("_a", "_b"))
    pairs["model"] = pd.Categorical(pairs.model, MODELS, ordered=True)
    pairs["system"] = pd.Categorical(pairs.system, SYSTEMS, ordered=True)
    pairs = pairs.sort_values(keys).reset_index(drop=True)
    pairs["same_answer"] = pairs.response_hash_a == pairs.response_hash_b
    print(f"A = {args.control}\nB = {args.treatment}")
    print(f"Graded answers: A {len(a):,}, B {len(b):,}, paired {len(pairs):,} "
          f"({len(a) - len(pairs)} only in A, {len(b) - len(pairs)} only in B)\n")

    if EVIDENCE_CHECK.is_file():
        check = pd.read_csv(EVIDENCE_CHECK, usecols=["id", "changed", "all_cited_off", "all_cited_on"])
        pairs = pairs.merge(check, on="id", how="left")
        pairs["evidence"] = "unchanged"
        pairs.loc[pairs.changed.eq(True), "evidence"] = "changed, no new full coverage"
        pairs.loc[pairs.changed.eq(True) & pairs.all_cited_on.eq(True) & pairs.all_cited_off.eq(False),
                  "evidence"] = "changed, all cited now packed"
        pairs.loc[pairs.changed.eq(True) & pairs.all_cited_off.eq(True) & pairs.all_cited_on.eq(False),
                  "evidence"] = "changed, lost full coverage"
        changed = pairs.changed.eq(True)
    else:
        print(f"(No {EVIDENCE_CHECK.name}: evidence-change splits skipped.)\n")
        changed = ~pairs.same_answer

    print("== 1. Checks")
    for (model, system), part in pairs.groupby(["model", "system"], observed=True):
        unchanged = part[~changed.loc[part.index]]
        same = part[part.same_answer]
        print(f"  {LABELS[model]:5} {LABELS[system]}: answer differs on {int((~part.same_answer).sum()):4} questions "
              f"({int((~unchanged.same_answer).sum())} of them with unchanged evidence); "
              f"identical answers graded alike: Qwen judge {pts((same.qwen_ok_a == same.qwen_ok_b).mean())}%, "
              f"consensus {pts((same.cons_verdict_a == same.cons_verdict_b).mean())}%")
    print()

    tables = {}
    tables["by_model_system"] = paired_table(pairs, ["model", "system"])
    tables["pooled"] = paired_table(pairs.assign(all="ALL"), ["all", "system"])
    print("== 2. Accuracy, all paired questions (A → B, points; +/− = questions gained/lost; p = exact McNemar)")
    print(tables["by_model_system"].to_string(index=False))
    print(tables["pooled"].to_string(index=False))
    print()

    tables["where"] = where_table(pairs, ["model", "system"])
    print("== 3. Where answers go (% of questions; precision = right among answered)")
    print(tables["where"].to_string(index=False))
    print()

    subset = pairs[changed]
    tables["changed_by_model_system"] = paired_table(subset, ["model", "system"])
    print(f"== 4. Questions with changed evidence only ({subset.id.nunique()} questions; pooled n counts answers, questions x models)")
    print(tables["changed_by_model_system"].to_string(index=False))
    if "evidence" in pairs:
        tables["changed_by_coverage"] = paired_table(subset, ["evidence", "system"])
        print(tables["changed_by_coverage"].to_string(index=False))
        tables["changed_where"] = where_table(subset.assign(all="changed"), ["all", "system"])
        print(tables["changed_where"].to_string(index=False))
    print()

    pairs["task"] = pd.Categorical(pairs.task, TASKS, ordered=True)
    tables["by_task"] = paired_table(pairs, ["task", "system"])
    print("== 5. By task, models pooled")
    print(tables["by_task"].to_string(index=False))
    tables["by_task_model"] = paired_table(pairs, ["task", "model", "system"])

    out = PROJECT / "artifacts/analysis" / f"compare-{args.control}-vs-{args.treatment}"
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "pairs.csv", index=False)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

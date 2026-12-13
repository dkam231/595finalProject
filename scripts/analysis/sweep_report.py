"""C1-C4 within one sweep run: every system against C1 on the same questions, plus costs and C2's guard outcomes.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/sweep_report.py [--run sweep-full-CZIqVO3l]

Prints, and writes to artifacts/analysis/sweep-<run>/:

1. vs_c1.csv       accuracy of C2, C3 and C4 against C1 per model and pooled, under each grader, with questions
                   gained / lost and exact McNemar p-values (consensus low is the headline number).
2. where.csv       where answers go per model x system: right / graders disagree / wrong / refused / cut off.
3. by_type.csv     consensus low per model x question type x system, with the change from C1 and its p-value.
4. costs.csv       calls, tokens and model seconds per completed question, per model x system.
5. guard.csv       C2: answers checked, re-prompted, changed, kept; detector seconds.
6. guard_moves.csv C2: for answers whose final text differs from C1's, where C1's and C2's answers land.

Reads the grading folder through compare_graded_runs.load and streams the result files keeping only a few
fields per record (about 250 MB peak, under a minute), so it runs on the login node.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

import compare_graded_runs as cg

SYSTEMS = ("baseline", "guard", "multiagent", "retry")


def versus_c1(frame):
    base = frame[frame.system == "baseline"]
    tables = []
    for system in SYSTEMS[1:]:
        pairs = base.merge(frame[frame.system == system].drop(columns=["task"]), on=["model", "id"],
                           suffixes=("_a", "_b")).assign(system=system)
        for model in cg.MODELS + ("ALL",):
            part = pairs if model == "ALL" else pairs[pairs.model == model]
            tables.append(cg.paired_table(part.assign(scope=model), ["scope", "system"]))
    return pd.concat(tables, ignore_index=True)


def by_type(frame):
    wide = frame.pivot_table(index=["model", "id", "task"], columns="system", values="cons_low",
                             aggfunc="first").reset_index()
    rows = []
    for model in cg.MODELS + ("ALL",):
        scoped = wide if model == "ALL" else wide[wide.model == model]
        for task in cg.TASKS + ("All",):
            part = scoped if task == "All" else scoped[scoped.task == task]
            row = {"model": cg.LABELS.get(model, model), "task": task, "n": len(part),
                   "C1": cg.pts(part["baseline"].mean())}
            for system in SYSTEMS[1:]:
                gained = int((part[system] & ~part["baseline"]).sum())
                lost = int((part["baseline"] & ~part[system]).sum())
                label = cg.LABELS[system]
                row[label] = cg.pts(part[system].mean())
                row[f"{label} Δ"] = round(100 * (part[system].mean() - part["baseline"].mean()), 1)
                row[f"{label} p"] = f"{cg.mcnemar(gained, lost):.3g}"
            rows.append(row)
    return pd.DataFrame(rows)


def stream_results(run_dir):
    cost, guard = defaultdict(Counter), defaultdict(Counter)
    for path in sorted(run_dir.glob("all-array-*/*/run_0001/results/*/*/*.jsonl")):
        system, model = path.parts[-3], path.parts[-2]
        c = cost[(model, system)]
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("status") != "ok":
                    continue
                c["n"] += 1
                for key in ("llm_calls", "input_tokens", "output_tokens", "generation_latency_s"):
                    c[key] += record.get(key) or 0
                g = record.get("guard")
                if system == "guard" and g:
                    G = guard[model]
                    G["n"] += 1
                    G["checked"] += not g.get("skipped")
                    G["reprompted"] += bool(g.get("retried"))
                    G["format_error_first"] += bool(g.get("format_error_first"))
                    G["changed"] += bool(g.get("answer_changed"))
                    G["kept_after_retries"] += g.get("stop_reason") == "max_retries"
                    G["detector_s"] += g.get("detection_latency_s") or 0
    costs = pd.DataFrame([
        {"model": cg.LABELS[m], "system": cg.LABELS[s], "n": c["n"],
         "calls": round(c["llm_calls"] / c["n"], 2),
         "tokens": round((c["input_tokens"] + c["output_tokens"]) / c["n"]),
         "model_s": round(c["generation_latency_s"] / c["n"], 2)}
        for (m, s), c in sorted(cost.items(), key=lambda kv: (cg.MODELS.index(kv[0][0]), SYSTEMS.index(kv[0][1])))])
    guards = pd.DataFrame([
        {"model": cg.LABELS[m], "n": G["n"], "checked": G["checked"], "reprompted": G["reprompted"],
         "format_error_first": G["format_error_first"], "changed": G["changed"],
         "kept_after_retries": G["kept_after_retries"], "detector_s_per_q": round(G["detector_s"] / G["n"], 2)}
        for m, G in sorted(guard.items(), key=lambda kv: cg.MODELS.index(kv[0]))])
    return costs, guards


def guard_moves(frame):
    keep = ["model", "id", "where", "response_hash"]
    pairs = frame[frame.system == "baseline"][keep].merge(frame[frame.system == "guard"][keep], on=["model", "id"],
                                                          suffixes=("_c1", "_c2"))
    changed = pairs[pairs.response_hash_c1 != pairs.response_hash_c2]
    return changed.groupby(["model", "where_c1", "where_c2"]).size().rename("n").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="sweep-full-CZIqVO3l")
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    frame = cg.load(args.run)
    tables = {"vs_c1": versus_c1(frame)}
    tables["where"] = cg.where_table(frame.assign(where_a=frame["where"], where_b=frame["where"]),
                                     ["model", "system"]).query("run == 'A'").drop(columns=["run"])
    tables["by_type"] = by_type(frame)
    tables["costs"], tables["guard"] = stream_results(cg.RUNS / args.run)
    tables["guard_moves"] = guard_moves(frame)

    out = cg.PROJECT / "artifacts/analysis" / f"sweep-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        print(f"== {name}")
        print(table.to_string(index=False), end="\n\n")
        table.to_csv(out / f"{name}.csv", index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

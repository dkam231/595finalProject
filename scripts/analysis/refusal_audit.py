"""Why answers refuse: the C4 refusal retry, and whether a refusal's "X is missing" claim holds.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/refusal_audit.py [--run c4retry-full-buW1X2E9]

Needs artifacts/analysis/failures-<run>/ (failure_table.py). Prints and writes to
artifacts/analysis/refusal-audit-<run>/:

1. retry.csv / section 1 (runs with experiments.refusal_retry): per model, how often the retry call returned
   its previous answer verbatim or kept the same answer field, where the retried answers end up, the coverage of
   the benchmark's cited documents, and how Qwen's C4 answer did on the same questions (an answerability check;
   it includes lucky Yes/No guesses, so it overstates it).
2. claims.csv / section 2: refusals whose explanation says a stock price, share count or dividend figure is
   missing, or that more trading days are needed, checked against the packed evidence (and, for share counts,
   the question). "false claim" = the evidence has a row of that kind for every company the question names.
   It matches company and indicator, not the date, so it is an upper bound on false claims.

Login node: about 30 s, under 500 MB.
"""
import argparse
import glob
import json
import re
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import failure_lib as fl  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
RUNS = PROJECT / "artifacts/runs"
HEADER = re.compile(r"^\[(?P<id>[^\]]+)\] company=(?P<co>.*?) date=(?P<date>\S+) type=(?P<type>\S+)\n(?P<body>.*)$", re.M)
STATED_SHARES = re.compile(r"\d{6,}\s*(?:outstanding )?shares|shares (?:are|of) \d", re.I)
CHECKED = ("stock price missing", "needs more days than given", "share count missing", "dividend data missing")


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def retried_records(run):
    """(model, id, identical text, same answer field) for every C4 answer that got the refusal retry."""
    rows = []
    for path in sorted(glob.glob(str(RUNS / run / "*-array-*" / "*" / "run_0001" / "results" / "baseline" / "*" / "*.jsonl"))):
        model = Path(path).parent.name
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                retry = record.get("refusal_retry")
                if not (retry and retry.get("retried")):
                    continue
                gens = record["generations"]
                # The first call whose prompt carries the retry note; the table retry (v2) puts the evidence table
                # after "SECOND LOOK", so search the whole prompt.
                i = next(k for k, g in enumerate(gens) if "SECOND LOOK" in g["prompt"])
                before, after = gens[i - 1], gens[i]
                rows.append({"model": model, "id": record["example_id"],
                             "identical_text": strip_think(before["text"]) == strip_think(after["text"]),
                             "same_answer_field": (before.get("parsed_answer") or {}).get("answer")
                             == (after.get("parsed_answer") or {}).get("answer")})
    return pd.DataFrame(rows)


def inventory(evidence_text):
    """(company, date, source type, indicator) for each packed evidence document."""
    out = []
    for m in HEADER.finditer(evidence_text or ""):
        indicator = re.search(r'"indicator_name": "([^"]+)"', m["body"])
        out.append((m["co"], m["date"], m["type"], indicator[1] if indicator else None))
    return out


def has_company(names, company):
    return any(company[:10].lower() in n.lower() for n in names)


def check_claim(r, rows):
    companies = list(r.companies) if r.companies is not None and len(r.companies) else [r.company]
    prices = [x for x in rows if x[2] == "technical"]
    if r.refusal_reason == "stock price missing":
        have = {c for c, d, t, i in prices if i and "Price" in i}
        return "false claim" if all(has_company(have, c) for c in companies) else "claim true"
    if r.refusal_reason == "needs more days than given":
        dates = {}
        for c, d, t, i in prices:
            dates.setdefault(c, set()).add(d)
        return "false claim" if dates and all(len(v) >= 2 for v in dates.values()) else "claim true (1 day given)"
    if r.refusal_reason == "share count missing":
        have = {c for c, d, t, i in rows if i and "SharesOutstanding" in i}
        stated = bool(STATED_SHARES.search(r.question))
        return "false claim" if stated or all(has_company(have, c) for c in companies) else "claim true"
    if r.refusal_reason == "dividend data missing":
        have = {c for c, d, t, i in rows if i and "ividend" in i}
        return "false claim" if all(has_company(have, c) for c in companies) else "claim true"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="c4retry-full-buW1X2E9")
    args = parser.parse_args()
    out = PROJECT / "artifacts/analysis" / f"refusal-audit-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    df, questions = fl.load(args.run)
    df = fl.classify(df)
    c1 = df[df.sys == "C1"]

    retry = retried_records(args.run)
    if len(retry):
        retry = retry.merge(c1[["model", "id", "where", "coverage", "task", "refusal_reason"]], on=["model", "id"], how="left")
        qwen = c1[c1.model == "qwen"].set_index("id")["where"]
        retry["qwen_where"] = retry.id.map(qwen)
        retry.to_csv(out / "retry.csv", index=False)
        print("== 1. C4 refusal retry")
        print(retry.groupby("model").agg(retried=("id", "size"), identical_text=("identical_text", "mean"),
                                         same_answer_field=("same_answer_field", "mean")).round(3).to_string())
        print("\nwhere the retried answers end up (%)")
        print((pd.crosstab(retry.model, retry["where"], normalize="index") * 100).round(1).to_string())
        print("\ncoverage of cited documents on retried questions (%)")
        print((pd.crosstab(retry.model, retry.coverage, normalize="index") * 100).round(1).to_string())
        print("\nQwen's C4 answer on the same questions (%)")
        print((pd.crosstab(retry.model, retry.qwen_where, normalize="index") * 100).round(1).to_string())

    inv = questions.set_index("id").evidence_text.map(inventory)
    refusals = df[(df["where"] == "refused") & df.refusal_reason.isin(CHECKED)].copy()
    refusals["check"] = [check_claim(r, inv.loc[r.id]) for r in refusals.itertuples()]
    refusals[["model", "sys", "id", "task", "refusal_reason", "check", "coverage"]].to_csv(out / "claims.csv", index=False)
    print("\n== 2. Refusals that name a missing value, checked against the packed evidence (counts)")
    print(pd.crosstab([refusals.sys, refusals.refusal_reason], [refusals.model, refusals.check]).to_string())
    print("\nfalse claims per model and system (count, % of all answers)")
    false = refusals[refusals.check == "false claim"].groupby(["model", "sys"]).size()
    print(pd.DataFrame({"false_claims": false, "pct": (false / len(questions) * 100).round(1)}).to_string())
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

"""Apply the R2 pre-registered criteria. Usage: score_r2.py SAMPLE.jsonl PILOT.jsonl"""
import json
import sys
from collections import defaultdict


def load(path):
    d = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        d[r["variant"]][r["example_id"]] = r
    return d


sample, pilot = load(sys.argv[1]), load(sys.argv[2])
A, B = sample["B0_bm25_pilot"], sample["R2_ohlc_generic"]
tasks = sorted({r["task"] for r in A.values()})
print(f"{'task':16} {'n':>3} {'B0 all':>7} {'R2 all':>7} {'B0 rec':>7} {'R2 rec':>7} {'lost':>5} {'gain':>5} {'B0 ch':>6} {'R2 ch':>6}")
worst_loss = 0
for task in tasks + ["STRUCT", "ALL"]:
    ids = [k for k, r in A.items() if task == "ALL" or r["task"] == task
           or (task == "STRUCT" and r["task"] in {"StockPrice", "MultiPriceTable"})]
    n = len(ids)
    lost = sum(A[k]["all_cited"] and not B[k]["all_cited"] for k in ids)
    gain = sum(B[k]["all_cited"] and not A[k]["all_cited"] for k in ids)
    if task in tasks:
        worst_loss = max(worst_loss, lost)
    stats = [sum(X[k][m] for k in ids) / n for X in (A, B) for m in ("all_cited",)]
    recs = [sum(X[k]["cited_recall"] for k in ids) / n for X in (A, B)]
    chars = [sum(X[k]["prompt_chars"] for k in ids) / n for X in (A, B)]
    print(f"{task:16} {n:3} {stats[0]:7.2f} {stats[1]:7.2f} {recs[0]:7.2f} {recs[1]:7.2f} {lost:5} {gain:5} "
          f"{chars[0]:6.0f} {chars[1]:6.0f}")
    if task == "STRUCT":
        c1, c3 = stats[1] - stats[0] >= 0.10, chars[1] <= 1.25 * chars[0]
pilot_loss = [k[:6] for k, r in pilot["B0_bm25_pilot"].items()
              if pilot["R2_ohlc_generic"][k]["cited_recall"] < r["cited_recall"]]
print(f"\nC1 STRUCT all-cited +>=10 pts: {c1} | C2 no task loses >1: {worst_loss <= 1} (worst {worst_loss}) | "
      f"C3 chars <=+25%: {c3} | C4 pilot no loss: {not pilot_loss} {pilot_loss}")
print("PASS" if c1 and worst_loss <= 1 and c3 and not pilot_loss else "FAIL")

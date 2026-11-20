"""
Offline analysis: run LettuceDetect (guard.detect) on the saved Config 1 answers.

No answers are regenerated. Config 2's first attempt uses the same prompt and seed
as Config 1, so these detections are also Config 2's first-attempt results.

    python analysis/analyze_baseline_detection.py                            # outputs/results/baseline
    python analysis/analyze_baseline_detection.py --in-dir outputs/pilot_prompt_v5   # old format

Reads both the shared record format (records.py; the detector checks the evidence
exactly as the model saw it) and the older per-model files (full contexts rebuilt).

Writes:
    outputs/detection/baseline_<model>.jsonl   one detection per answer (resumable)
    outputs/detection/flagged_for_review.csv   every flagged answer, for manual labelling
and prints flag rates by model, question type, input length and answer features.
"""
import argparse
import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root: data, models, guard, ...

from data import PROJECT_ROOT, build_contexts, get_item, join_contexts
from answer_format import claim_text, is_refusal
from guard import DETECTOR_MODEL, detect

parser = argparse.ArgumentParser()
parser.add_argument("--in-dir", default=str(PROJECT_ROOT / "outputs" / "results" / "baseline"),
                    help="baseline answers to check, searched recursively "
                         "(default outputs/results/baseline)")
parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs" / "detection"))
args = parser.parse_args()
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

NUM = re.compile(r"\d(?:[\d,]*\d)?(?:\.\d+)?")   # no trailing comma: "30," -> "30"
REFUSAL = "does not provide"


def answer_features(answer: str, context: str) -> dict:
    """Simple answer features that the detector-cases test showed to matter."""
    nums = NUM.findall(answer)
    not_verbatim = [n for n in nums if n not in context]       # e.g. "940,000,000" vs "940000000"
    return {
        "refusal": is_refusal(answer),
        "has_number": bool(nums),
        "numbers_not_verbatim": not_verbatim,                    # reformatted or computed values
        "quarter_or_month_date": bool(re.search(
            r"\bQ[1-4]\b|\b(January|February|March|April|May|June|July|August|September|"
            r"October|November|December)\b", answer)),
    }


# ---------------------------------------------------------------- run detection

def normalize_row(row: dict) -> dict:
    """Old per-model files and the shared format (records.py) -> one view."""
    if "final" in row:                                   # shared format
        return {"uuid": row["example_id"], "model": row["model"], "type": row["task"],
                "subtask": row.get("subtask"), "question": row["question"], "gold": row["gold"],
                "parsed": row["final"]["parsed_answer"], "answer": None,
                "contexts": row["evidence"]}             # exactly what the model saw
    item = get_item(row["uuid"])
    return {"uuid": row["uuid"], "model": row["model"], "type": row["type"],
            "subtask": row["subtask"], "question": row["question"], "gold": row["gold"],
            "parsed": row.get("parsed_answer"), "answer": row.get("answer"),
            "contexts": build_contexts(item)}


in_root = Path(args.in_dir)
for in_path in sorted(in_root.rglob("*.jsonl")):
    rel = in_path.relative_to(in_root)
    out_path = out_dir / ("baseline_" + "_".join(rel.parts))
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["uuid"] for l in f if l.strip()}
    with open(in_path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    rows = [r for r in rows if r.get("status", "ok") == "ok"]        # skip failed questions
    rows = list({r.get("example_id", r.get("uuid")): r for r in rows}.values())   # latest wins
    todo = [r for r in rows if r.get("example_id", r.get("uuid")) not in done]
    print(f"{rel}: {len(done)} done, {len(todo)} to detect")

    with open(out_path, "a", encoding="utf-8") as f:
        for i, raw in enumerate(todo, 1):
            row = normalize_row(raw)
            contexts = row["contexts"]
            # v3+ JSON answers: check answer + explanation; v1/v2: the free-text answer
            parsed = row["parsed"]
            text = claim_text(parsed) if parsed else row["answer"]
            d = detect(contexts, row["question"], text)
            rec = {
                "model": row["model"], "uuid": row["uuid"], "type": row["type"],
                "subtask": row["subtask"], "question": row["question"],
                "answer": text, "gold": row["gold"],
                "parse_status": parsed["parse_status"] if parsed else "free_text",
                **{k: d[k] for k in ("flagged", "spans", "n_chunks", "input_tokens",
                                     "over_limit", "latency_s")},
                **answer_features(text, join_contexts(contexts)),
                # v3: abstention is judged on the short answer field only
                **({"refusal": is_refusal(parsed)} if parsed else {}),
                "detector": DETECTOR_MODEL,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}")

# ---------------------------------------------------------------- summary

recs = []
for p in sorted(glob.glob(f"{args.out_dir}/baseline_*.jsonl")):
    with open(p, encoding="utf-8") as f:
        recs += [json.loads(l) for l in f if l.strip()]


def table(title, key):
    groups = defaultdict(list)
    for r in recs:
        groups[key(r)].append(r)
    print(f"\n{title}")
    for g in sorted(groups, key=str):
        rs = groups[g]
        n_flag = sum(r["flagged"] for r in rs)
        print(f"  {str(g):34s} {n_flag:4d}/{len(rs):4d} flagged ({n_flag / len(rs):5.1%})")


print(f"\n==== Flag rates over {len(recs)} baseline answers ====")
table("All", lambda r: "all")
table("By model", lambda r: r["model"])
table("By question type", lambda r: r["type"])
table("By model x type", lambda r: f"{r['model']} | {r['type']}")
table("By detector input length", lambda r: "over 4K (truncated)" if r["over_limit"] else "within 4K")
table("Refusals vs. answers", lambda r: "refusal" if r["refusal"] else "answer")
table("Numbers in the answer (non-refusals)",
      lambda r: "refusal (excluded)" if r["refusal"] else
      ("no numbers" if not r["has_number"] else
       ("all numbers verbatim from context" if not r["numbers_not_verbatim"]
        else "some numbers NOT verbatim")))
table("Quarter/month-style dates in the answer", lambda r: r["quarter_or_month_date"])

lat = [r["latency_s"] for r in recs]
print(f"\nDetection latency: mean {sum(lat) / len(lat):.3f}s, max {max(lat):.3f}s")

# ---------------------------------------------------------------- review sheet

review = out_dir / "flagged_for_review.csv"
with open(review, "w", encoding="utf-8-sig", newline="") as f:     # utf-8-sig: opens cleanly in Excel
    w = csv.writer(f)
    w.writerow(["model", "uuid", "type", "question", "answer", "flagged_spans", "gold_answer",
                "over_limit", "numbers_not_verbatim",
                "manual_label (true_hallucination / false_alarm / unsure)", "notes"])
    for r in recs:
        if r["flagged"]:
            w.writerow([r["model"], r["uuid"], r["type"], r["question"], r["answer"],
                        " | ".join(f"{s['text'].strip()} ({s['confidence']:.2f})" for s in r["spans"]),
                        " / ".join(g["answer"] for g in r["gold"]),
                        r["over_limit"], " ".join(r["numbers_not_verbatim"]), "", ""])
print(f"\nFlagged answers for manual review: {review}")

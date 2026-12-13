"""Measure retrieval with no question type, the classifier's predicted type, the benchmark label, or a predicted
source class (CPU only).

For every eligible question, runs the production retriever and checks whether every passage the benchmark
cites (evidence_refs) was packed into the evidence. No model is loaded. Caches go under OUT, never into a run.

Usage (from the project root):
    python scripts/task_classifier/check_retrieval.py --config RUN/source/config.yaml \
        --predictions artifacts/task_classifier/<id>/predictions.jsonl --mode none|predicted|label --out DIR
Mode sources routes by --source-predictions (train_source_classifier.py) under --source-policy: replace (the
source class alone) or union (the task prediction, plus both sources when the source class is multi); it
writes to DIR/sources-<policy>.
Optionally --reference RESULTS.jsonl: a C1 results file from a run made with the same routing; the packed
evidence must match it question for question, which shows this check reproduces that run's retrieval.
"""
import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data import (SOURCE_POLICIES, inference_input, load_source_predictions, load_task_predictions,  # noqa: E402
                  retrieval_input, source_retrieval_input)
from retrieval import Retriever  # noqa: E402
from utils import load_config, read_jsonl  # noqa: E402

TASKS = ("FinancialTable", "StockPrice", "NewsSentiment", "NewsEvent", "MultiPriceTable")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--mode", choices=("none", "predicted", "label", "sources"), required=True)
    parser.add_argument("--source-predictions", type=Path, help="Source classifier predictions.jsonl (mode sources)")
    parser.add_argument("--source-policy", choices=SOURCE_POLICIES, default="replace")
    parser.add_argument("--source-min-confidence", type=float, default=0.5)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--metric-bundles", action="store_true", help="Enable optional financial metric bundles")
    parser.add_argument("--reference", type=Path, help="C1 results JSONL made with the same routing")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    if args.metric_bundles:
        cfg["retrieval"]["metric_bundles"] = True
    if args.mode == "sources" and not args.source_predictions:
        parser.error("--mode sources needs --source-predictions")
    out = args.out / (f"sources-{args.source_policy}" if args.mode == "sources" else args.mode)
    out.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["artifacts"] = str(out / "artifacts")
    examples = [e for e in read_jsonl(Path(cfg["paths"]["data"]) / "processed/examples.jsonl")
                if e.get("eligibility") == "eligible"]
    predictions = load_task_predictions(args.predictions)
    source_predictions = load_source_predictions(args.source_predictions) if args.mode == "sources" else None
    started = time.time()
    retriever = Retriever(cfg)
    retriever.build()
    print(f"{args.mode}: {len(examples)} questions, index built in {time.time() - started:.0f}s", flush=True)

    reference = None
    if args.reference:
        reference = {r["example_id"]: [d["id"] for d in r.get("evidence") or []]
                     for r in read_jsonl(args.reference) if r.get("status") == "ok"}
    rows, mismatches = [], 0
    for i, ex in enumerate(examples):
        public = inference_input(ex, expose_task=False)
        route = source_route = None
        if args.mode == "sources":
            search = public
            if args.source_policy == "union":
                search, route = retrieval_input(public, predictions[ex["id"]], args.min_confidence)
            search, source_route = source_retrieval_input(public, search, source_predictions[ex["id"]],
                                                          args.source_min_confidence, args.source_policy)
        elif args.mode == "predicted":
            search, route = retrieval_input(public, predictions[ex["id"]], args.min_confidence)
        elif args.mode == "label":
            search = {**public, "task": ex["task"]}
        else:
            search = public
        trace = {}
        documents = retriever.search(public["question"], search, trace=trace)
        packed = [d["id"] for d in documents]
        parents = {d.get("parent_id", d["id"]) for d in documents}
        cited = set(ex.get("evidence_refs") or [])
        same = None if reference is None else reference.get(ex["id"]) == packed
        mismatches += same is False
        rows.append({"id": ex["id"], "task": ex["task"], "route": route, "source_route": source_route, "packed": packed,
                     "sources": sorted({x.get("source") for x in trace.get("required_inputs") or []}),
                     "cited_n": len(cited), "cited_packed_n": len(cited & parents),
                     "all_cited": all(c in parents for c in cited) if cited else None,
                     "empty": not documents, "matches_reference": same})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(examples)} in {time.time() - started:.0f}s", flush=True)

    with (out / "retrieval.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = {"mode": args.mode, "source_policy": args.source_policy if args.mode == "sources" else None,
               "source_predictions": str(args.source_predictions) if args.mode == "sources" else None,
               "questions": len(rows), "seconds": round(time.time() - started),
               "reference": str(args.reference) if args.reference else None,
               "reference_mismatches": mismatches if reference is not None else None, "by_task": {}}
    for task in TASKS + ("ALL",):
        part = [r for r in rows if task == "ALL" or r["task"] == task]
        cited = [r for r in part if r["all_cited"] is not None]
        summary["by_task"][task] = {
            "n": len(part), "all_cited": sum(r["all_cited"] for r in cited) / len(cited),
            "cited_passage_recall": sum(r["cited_packed_n"] for r in cited) / sum(r["cited_n"] for r in cited),
            "empty": sum(r["empty"] for r in part) / len(part),
            "sources": dict(Counter(",".join(r["sources"]) or "(all)" for r in part).most_common(6)),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

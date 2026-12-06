"""Replay retrieval for questions routed to financial rows only, with retrieval.metric_bundles off and on.

CPU only and small enough for the login node: it builds the retriever from the financial rows alone, so it
covers only questions whose predicted type is used and routes to the financial source (FinancialTable). The
"off" pass must pack exactly what the reference run packed, question for question; that shows the reduced
corpus does not change retrieval for these questions. Coverage compares parent documents with the
benchmark's evidence_refs, as scripts/task_classifier/check_retrieval.py does.

    ~/.conda/envs/finalProject/bin/python scripts/analysis/replay_financial_retrieval.py \\
        --run calcrules-full-SjCv7juX --work <scratch dir>

Writes per-question rows and a summary to artifacts/analysis/metric_bundles-replay-<run>/.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from data import inference_input, load_task_predictions, retrieval_input  # noqa: E402
from retrieval import Retriever  # noqa: E402
from utils import load_config  # noqa: E402

import pandas as pd  # noqa: E402


def stream(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def split(example_id):
    """Fixed half of the questions, independent of anything inspected while designing the change."""
    return "A" if int(hashlib.sha256(example_id.encode()).hexdigest(), 16) % 2 == 0 else "B"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="calcrules-full-SjCv7juX")
    parser.add_argument("--work", type=Path, required=True, help="Scratch folder for the reduced corpus and caches")
    args = parser.parse_args()
    run = PROJECT / "artifacts/runs" / args.run
    out = PROJECT / "artifacts/analysis" / f"metric_bundles-replay-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    qwen = next(iter(sorted(run.glob("all-array-*/qwen/run_0001"))))
    processed = qwen / "data/processed"

    data = args.work / "data/processed"
    data.mkdir(parents=True, exist_ok=True)
    corpus = data / "documents.jsonl"
    if not corpus.exists():
        with (processed / "documents.jsonl").open(encoding="utf-8") as src, corpus.open("w", encoding="utf-8") as dst:
            for line in src:
                if '"source_type": "financial"' in line[:400]:
                    dst.write(line)

    cfg = copy.deepcopy(load_config(run / "source/config.yaml"))
    cfg["paths"]["data"] = str(args.work / "data")
    cfg["paths"]["artifacts"] = str(args.work / "artifacts")
    experiments = cfg.get("experiments") or {}
    predictions = load_task_predictions(experiments["retrieval_task_predictions"])
    min_confidence = float(experiments.get("retrieval_task_min_confidence", 0.5))

    reference = {}
    for path in sorted((qwen / "results/baseline/qwen").glob("*.jsonl")):
        for r in stream(path):
            if r.get("status") == "ok":
                reference[r["example_id"]] = [d["id"] for d in r.get("initial_evidence") or []]

    retriever = Retriever(cfg)
    retriever.build()
    rows, mismatches = [], 0
    examples = [e for e in stream(processed / "examples.jsonl") if e.get("eligibility") == "eligible"]
    for ex in examples:
        public = inference_input(ex, expose_task=False)
        search, route = retrieval_input(public, predictions[ex["id"]], min_confidence)
        if not route["used"] or route["predicted"] != "FinancialTable":
            continue
        cited = set(ex.get("evidence_refs") or [])
        row = {"example_id": ex["id"], "task": ex["task"], "split": split(ex["id"]), "cited": len(cited)}
        packed_sets = {}
        for arm, bundles in (("off", False), ("on", True)):
            cfg["retrieval"]["metric_bundles"] = bundles
            trace = {}
            documents = retriever.search(public["question"], search, trace=trace)
            parents = {d.get("parent_id", d["id"]) for d in documents}
            packed_sets[arm] = parents
            if arm == "off":
                same = reference.get(ex["id"]) == [d["id"] for d in documents]
                mismatches += not same
                row["matches_reference"] = same
            optional = trace.get("optional_inputs") or []
            row.update({f"packed_{arm}": len(documents), f"chars_{arm}": trace.get("evidence_chars"),
                        f"cited_packed_{arm}": len(cited & parents),
                        f"all_cited_{arm}": bool(cited) and cited <= parents,
                        f"optional_packed_{arm}": sum(item["status"] == "packed" for item in optional),
                        f"required_unpacked_{arm}": sum(item["status"] != "packed"
                                                        for item in trace.get("required_inputs") or [])})
        row["evidence_changed"] = packed_sets["on"] != packed_sets["off"]
        rows.append(row)
    cfg["retrieval"]["metric_bundles"] = False

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "questions.csv", index=False)
    with_refs = frame[frame.cited > 0]
    summary = {"run": args.run, "questions": len(frame), "with_cited_evidence": len(with_refs),
               "off_matches_reference": int(frame.matches_reference.sum()), "off_mismatches": mismatches}
    for name, part in (("all", with_refs), *((f"split {s}", g) for s, g in with_refs.groupby("split"))):
        summary[name] = {
            "n": len(part),
            "all_cited_off": round(part.all_cited_off.mean(), 4), "all_cited_on": round(part.all_cited_on.mean(), 4),
            "cited_recall_off": round(part.cited_packed_off.sum() / part.cited.sum(), 4),
            "cited_recall_on": round(part.cited_packed_on.sum() / part.cited.sum(), 4),
            "gained_all_cited": int((part.all_cited_on & ~part.all_cited_off).sum()),
            "lost_all_cited": int((part.all_cited_off & ~part.all_cited_on).sum()),
            "fewer_cited_packed": int((part.cited_packed_on < part.cited_packed_off).sum()),
            "passages_off": round(part.packed_off.mean(), 2), "passages_on": round(part.packed_on.mean(), 2),
            "chars_off_median": float(part.chars_off.median()), "chars_on_median": float(part.chars_on.median()),
            "chars_on_max": float(part.chars_on.max()),
            "evidence_changed": int(part.evidence_changed.sum()),
        }
    by_task = with_refs.groupby("task").agg(n=("example_id", "size"), all_cited_off=("all_cited_off", "mean"),
                                            all_cited_on=("all_cited_on", "mean"))
    summary["by_true_task"] = by_task.round(4).to_dict(orient="index")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

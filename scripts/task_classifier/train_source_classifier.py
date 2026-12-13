"""Train a source-type classifier (prices / financial statements / news / multi) with held-out predictions.

The task classifier (train_task_classifier.py) predicts the benchmark's five question types; retrieval then maps
each type to sources. This one predicts the sources directly. Its label is the set of source types among the
documents the benchmark cites for the question (evidence_refs): technical (StockPrice-*), financial
(FinancialTable-*), sentiment (News-*), or multi when more than one type is cited (in this benchmark always
prices + financial statements). The label is used for training and scoring only; inputs are the question text.

Same protocol as the task classifier: TF-IDF word + character n-grams and logistic regression, stratified 5-fold
out-of-fold predictions for every eligible question (each predicted by a model that never saw it or any question
with the same normalized text), plus excluded non-chart questions as training-only rows (never scored).

Usage (from the project root; CPU only, under two minutes, light enough for the login node):
    python scripts/task_classifier/train_source_classifier.py \
        --examples artifacts/runs/aggdirect-full-Db7xrzM5/all-array-418583/phi/run_0001/data/processed/examples.jsonl \
        --task-predictions artifacts/task_classifier/tfidf-lr-d3e5fbb8e252/predictions.jsonl \
        --out artifacts/task_classifier
Writes OUT/<classifier id>/predictions.jsonl and metrics.json. --task-predictions (optional) adds a comparison
with the sources the task classifier's predictions imply.
"""
import argparse
import ast
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_task_classifier import SETTINGS as TASK_SETTINGS, model  # noqa: E402

CLASSES = ("technical", "financial", "sentiment", "multi")
PREFIX_SOURCE = {"StockPrice": "technical", "FinancialTable": "financial", "News": "sentiment"}
# What retrieval searches for each class; multi is prices + financial statements, the only mix the benchmark cites.
CLASS_SOURCES = {"technical": ["technical"], "financial": ["financial"], "sentiment": ["sentiment"],
                 "multi": ["technical", "financial"]}
# The sources each predicted task type routes to (evidence_routing._TASK_SOURCES; MultiPriceTable as multi).
TASK_CLASS = {"StockPrice": "technical", "FinancialTable": "financial", "NewsSentiment": "sentiment",
              "NewsEvent": "sentiment", "MultiPriceTable": "multi"}
SETTINGS = {**TASK_SETTINGS, "label": "source types of the benchmark-cited documents (evidence_refs); "
                                     ">1 type = multi", "classes": list(CLASSES)}


def refs(example):
    value = example.get("evidence_refs") or []
    return ast.literal_eval(value) if isinstance(value, str) else list(value)


def source_label(example):
    """technical / financial / sentiment / multi, or None when a cited document is not text (charts) or none."""
    cited = refs(example)
    types = {PREFIX_SOURCE.get(ref.split("-")[0]) for ref in cited}
    if not cited or None in types:
        return None
    return "multi" if len(types) > 1 else types.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=Path, required=True, help="Prepared data/processed/examples.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Parent folder for the classifier output")
    parser.add_argument("--task-predictions", type=Path, help="Task classifier predictions.jsonl to compare with")
    args = parser.parse_args()

    raw = args.examples.read_bytes()
    examples = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    eligible = sorted((e for e in examples if e.get("eligibility") == "eligible"), key=lambda e: e["id"])
    extra = sorted((e for e in examples if e.get("eligibility") != "eligible" and source_label(e)),
                   key=lambda e: e["id"])
    unlabeled = [e["id"] for e in eligible if source_label(e) is None]
    if unlabeled:
        raise SystemExit(f"{len(unlabeled)} eligible questions have no text source label, e.g. {unlabeled[:3]}")
    versions = {e.get("dataset_version") for e in eligible}
    if len(versions) != 1:
        raise SystemExit(f"Expected one dataset_version, found {versions}")

    identity = {"settings": SETTINGS, "examples_sha256": hashlib.sha256(raw).hexdigest(), "sklearn": sklearn.__version__}
    clf_id = "sources-tfidf-lr-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    out = args.out / clf_id
    if (out / "predictions.jsonl").exists():
        raise SystemExit(f"{out} already exists; it is never overwritten.")
    out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    rows = eligible + extra
    questions = [e["question"] for e in rows]
    normalized = [" ".join(q.casefold().split()) for q in questions]
    X = np.array(questions, dtype=object)
    y = np.array([source_label(e) for e in rows], dtype=object)
    n = len(eligible)
    y_eligible = y[:n]
    print(f"eligible {n} {dict(Counter(y_eligible))}, extra training-only {len(extra)} {dict(Counter(y[n:]))}, "
          f"id {clf_id}", flush=True)

    folds = StratifiedKFold(SETTINGS["folds"], shuffle=True, random_state=SETTINGS["fold_seed"])
    pred = np.empty(n, dtype=object)
    proba = np.zeros((n, len(CLASSES)))
    fold_of = np.zeros(n, dtype=int)
    excluded = []
    for fold, (train, test) in enumerate(folds.split(X[:n], y_eligible)):
        held_out = {normalized[i] for i in test}
        candidates = [*train, *range(n, len(X))]
        training = [i for i in candidates if normalized[i] not in held_out]
        excluded.append(len(candidates) - len(training))
        fitted = model("tfidf").fit(X[training], y[training])
        classes = list(fitted.classes_)
        p = fitted.predict_proba(X[test])
        proba[test] = p[:, [classes.index(c) for c in CLASSES]]
        pred[test] = [CLASSES[i] for i in proba[test].argmax(axis=1)]
        fold_of[test] = fold
        print(f"fold {fold}: trained on {len(training)}, predicted {len(test)}, "
              f"accuracy {(pred[test] == y_eligible[test]).mean():.4f}", flush=True)

    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for i, e in enumerate(eligible):
            handle.write(json.dumps({
                "id": e["id"], "dataset_version": e["dataset_version"], "source_class": pred[i],
                "sources": CLASS_SOURCES[pred[i]], "confidence": round(float(proba[i].max()), 6),
                "probabilities": {c: round(float(proba[i, j]), 6) for j, c in enumerate(CLASSES)},
                "fold": int(fold_of[i]),
            }) + "\n")

    def scores(predicted):
        return {"accuracy": float((predicted == y_eligible).mean()),
                "recall": {c: float((predicted[y_eligible == c] == c).mean()) for c in CLASSES},
                "precision": {c: float((y_eligible[predicted == c] == c).mean()) if (predicted == c).any() else None
                              for c in CLASSES},
                "confusion_rows_true": {"labels": list(CLASSES),
                                        "matrix": confusion_matrix(y_eligible, predicted, labels=list(CLASSES)).tolist()}}

    confidence = proba.max(axis=1)
    metrics = {
        "classifier_id": clf_id, **identity, "examples": str(args.examples.resolve()),
        "dataset_version": versions.pop(), "python": platform.python_version(),
        "eligible_n": n, "eligible_by_class": dict(Counter(y_eligible)),
        "extra_training_n": len(extra), "extra_training_by_class": dict(Counter(y[n:])),
        "duplicate_training_rows_excluded_by_fold": excluded,
        "out_of_fold": scores(pred),
        "accuracy_by_confidence": {
            f">={t}": {"n": int((confidence >= t).sum()),
                       "accuracy": float((pred[confidence >= t] == y_eligible[confidence >= t]).mean())
                       if (confidence >= t).any() else None}
            for t in (0.5, 0.7, 0.9)},
    }
    if args.task_predictions:
        task_pred = {}
        for line in args.task_predictions.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                task_pred[row["id"]] = TASK_CLASS[row["task"]]
        implied = np.array([task_pred[e["id"]] for e in eligible], dtype=object)
        metrics["task_classifier_implied"] = {"predictions": str(args.task_predictions.resolve()), **scores(implied)}
        metrics["disagreements_with_task_classifier"] = int((implied != pred).sum())
    metrics["seconds"] = round(time.time() - started, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    show = {"out_of_fold": {k: metrics["out_of_fold"][k] for k in ("accuracy", "recall", "precision")}}
    if args.task_predictions:
        show["task_classifier_implied"] = {k: metrics["task_classifier_implied"][k]
                                           for k in ("accuracy", "recall", "precision")}
    print(json.dumps(show, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""Train a question-type classifier and write held-out (out-of-fold) predictions for every eligible question.

Retrieval may route by the predicted type instead of the benchmark's task label. Every prediction comes
from a model that never saw that question: eligible questions are split into stratified folds, and each
fold is predicted by a model trained on the other folds plus the excluded non-chart questions (which
are never scored). Only the question text is used as input.

Usage (from the project root; CPU only, about two minutes):
    python scripts/task_classifier/train_task_classifier.py \
        --examples artifacts/runs/routing-full-bw4trdi4/data/processed/examples.jsonl \
        --out artifacts/task_classifier
Writes OUT/<classifier id>/predictions.jsonl and metrics.json, and prints the id.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline, make_union

TASKS = ("FinancialTable", "StockPrice", "NewsSentiment", "NewsEvent", "MultiPriceTable")
SETTINGS = {
    "features": {"word": {"ngram_range": [1, 2], "sublinear_tf": True, "min_df": 2},
                 "char_wb": {"ngram_range": [3, 5], "sublinear_tf": True, "min_df": 2}},
    "classifier": {"type": "LogisticRegression", "C": 4.0, "max_iter": 2000},
    "folds": 5,
    "fold_seed": 595,
    "extra_training": "excluded non-chart questions (never scored)",
    "input": "question text only",
    "training_exclusion": "all rows matching a held-out normalized question",
}


def model(representation):
    clf = SETTINGS["classifier"]
    classifier = LogisticRegression(C=clf["C"], max_iter=clf["max_iter"])
    if representation == "embedding":
        return classifier
    word, char = SETTINGS["features"]["word"], SETTINGS["features"]["char_wb"]
    features = make_union(
        TfidfVectorizer(ngram_range=tuple(word["ngram_range"]), sublinear_tf=word["sublinear_tf"], min_df=word["min_df"]),
        TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(char["ngram_range"]),
                        sublinear_tf=char["sublinear_tf"], min_df=char["min_df"]),
    )
    return make_pipeline(features, classifier)


def local_embedding(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    directory = Path(manifest["local_dir"])
    if manifest["status"] != "downloaded":
        raise ValueError(f"Incomplete embedding checkpoint in {manifest_path}")
    for entry in manifest["files"]:
        with (directory / entry["path"]).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Embedding checksum mismatch for {entry['path']}")
    identity = {key: manifest[key] for key in ("model_id", "revision", "files")}
    identity.update(normalized=True, batch_size=32, device="cpu",
                    sentence_transformers=importlib.metadata.version("sentence-transformers"))
    return directory, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=Path, required=True, help="Prepared data/processed/examples.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Parent folder for the classifier output")
    parser.add_argument("--features", choices=("tfidf", "embedding"), default="tfidf")
    parser.add_argument("--embedding-manifest", type=Path,
                        default=Path.home() / "models/manifests/embedding.json")
    args = parser.parse_args()

    raw = args.examples.read_bytes()
    examples = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    eligible = sorted((e for e in examples if e.get("eligibility") == "eligible"), key=lambda e: e["id"])
    extra = sorted((e for e in examples if e.get("eligibility") != "eligible" and e.get("task") in TASKS),
                   key=lambda e: e["id"])
    unknown = Counter(e["task"] for e in eligible if e["task"] not in TASKS)
    if unknown:
        raise SystemExit(f"Unexpected eligible task types: {dict(unknown)}")
    versions = {e.get("dataset_version") for e in eligible}
    if len(versions) != 1:
        raise SystemExit(f"Expected one dataset_version, found {versions}")

    data_sha = hashlib.sha256(raw).hexdigest()
    settings = dict(SETTINGS)
    if args.features == "embedding":
        directory, settings["features"] = local_embedding(args.embedding_manifest)
    identity = {"settings": settings, "examples_sha256": data_sha, "sklearn": sklearn.__version__}
    clf_id = args.features + "-lr-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    out = args.out / clf_id
    if (out / "predictions.jsonl").exists():
        raise SystemExit(f"{out} already exists; it is never overwritten.")
    out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    questions = [e["question"] for e in eligible + extra]
    normalized = [" ".join(question.casefold().split()) for question in questions]
    X = np.array(questions, dtype=object)
    if args.features == "embedding":
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(str(directory), device="cpu", local_files_only=True)
        encoder.eval()
        X = encoder.encode(questions, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    y = np.array([e["task"] for e in eligible + extra], dtype=object)
    n = len(eligible)
    y_eligible = y[:n]
    print(f"eligible {n}, extra training-only {len(extra)}, id {clf_id}", flush=True)

    folds = StratifiedKFold(SETTINGS["folds"], shuffle=True, random_state=SETTINGS["fold_seed"])
    pred = np.empty(n, dtype=object)
    proba = np.zeros((n, len(TASKS)))
    fold_of = np.zeros(n, dtype=int)
    excluded = []
    for fold, (train, test) in enumerate(folds.split(X[:n], y_eligible)):
        held_out = {normalized[i] for i in test}
        candidates = [*train, *range(n, len(X))]
        training = [i for i in candidates if normalized[i] not in held_out]
        excluded.append(len(candidates) - len(training))
        fitted = model(args.features).fit(X[training], y[training])
        classes = list(fitted.classes_)
        p = fitted.predict_proba(X[test])
        proba[test] = p[:, [classes.index(t) for t in TASKS]]
        pred[test] = [TASKS[i] for i in proba[test].argmax(axis=1)]
        fold_of[test] = fold
        print(f"fold {fold}: trained on {len(training)}, predicted {len(test)}, "
              f"accuracy {(pred[test] == y_eligible[test]).mean():.4f}", flush=True)

    with (out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for i, e in enumerate(eligible):
            handle.write(json.dumps({
                "id": e["id"], "dataset_version": e["dataset_version"], "task": pred[i],
                "confidence": round(float(proba[i].max()), 6),
                "probabilities": {t: round(float(proba[i, j]), 6) for j, t in enumerate(TASKS)},
                "fold": int(fold_of[i]),
            }) + "\n")

    confidence = proba.max(axis=1)
    y = y_eligible
    metrics = {
        "classifier_id": clf_id, **identity, "examples": str(args.examples.resolve()),
        "dataset_version": versions.pop(), "python": platform.python_version(),
        "eligible_n": n, "extra_training_n": len(extra),
        "extra_training_tasks": dict(Counter(e["task"] for e in extra)),
        "duplicate_training_rows_excluded_by_fold": excluded,
        "out_of_fold_accuracy": float((pred == y).mean()),
        "per_task_recall": {t: float((pred[y == t] == t).mean()) for t in TASKS},
        "per_task_n": {t: int((y == t).sum()) for t in TASKS},
        "confusion_rows_true": {"labels": list(TASKS),
                                "matrix": confusion_matrix(y, pred, labels=list(TASKS)).tolist()},
        "accuracy_by_confidence": {
            f">={t}": {"n": int((confidence >= t).sum()),
                       "accuracy": float((pred[confidence >= t] == y[confidence >= t]).mean())
                       if (confidence >= t).any() else None}
            for t in (0.5, 0.7, 0.9)},
        "seconds": round(time.time() - started, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: metrics[k] for k in ("out_of_fold_accuracy", "per_task_recall", "accuracy_by_confidence")},
                     indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

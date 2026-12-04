from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt_router import (ANALYZERS, ROUTER_FORMAT, SOURCE_LABELS, PromptRouter,  # noqa: E402
                           source_labels, subtask_labels)

C_GRID = (2.0, 8.0, 32.0, 128.0)
TYPE_SOURCES = {"FinancialTable": {"FinancialTable"}, "StockPrice": {"StockPrice"},
                "NewsSentiment": {"News"}, "NewsEvent": {"News"}, "Chart": {"Chart"},
                "MultiPriceTable": {"FinancialTable", "StockPrice"}}


# ---------------------------------------------------------------- data
def load_dataset(path: Path) -> dict:
    records = json.loads(path.read_text())
    questions = [r["question"] for r in records]
    types = [r["type"] for r in records]
    sources = [source_labels(r) for r in records]
    subtasks = [subtask_labels(r) for r in records]
    subtask_names = tuple(sorted(set().union(*subtasks)))
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, r in enumerate(records):
        node = find(f"q{i}")
        for answer in r.get("answers", []):
            for ref in answer.get("source", []):
                parent[find(str(ref))] = node
    roots = [find(f"q{i}") for i in range(len(records))]
    group_ids = {root: n for n, root in enumerate(dict.fromkeys(roots))}
    return {"ids": [r.get("uuid", str(i)) for i, r in enumerate(records)],
            "questions": questions, "types": np.array(types),
            "Y_sources": np.array([[l in s for l in SOURCE_LABELS] for s in sources], dtype=int),
            "Y_subtasks": np.array([[l in s for l in subtask_names] for s in subtasks], dtype=int),
            "subtask_names": subtask_names, "groups": np.array([group_ids[r] for r in roots])}


# ---------------------------------------------------------------- model pieces
def make_vectorizers() -> list[TfidfVectorizer]:
    return [TfidfVectorizer(analyzer=ANALYZERS["word"], sublinear_tf=True, min_df=2, max_features=20000,
                            dtype=np.float64),
            TfidfVectorizer(analyzer=ANALYZERS["char"], sublinear_tf=True, min_df=3, max_features=30000,
                            dtype=np.float64),
            TfidfVectorizer(analyzer=ANALYZERS["cue"], sublinear_tf=True, min_df=1, dtype=np.float64)]


def featurize(vectorizers, questions, fit=False):
    return hstack([v.fit_transform(questions) if fit else v.transform(questions)
                   for v in vectorizers]).tocsr()


def fit_multiclass(X, y, C):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)


class ConstantBinary:
    """Stand-in when a label has a single class in the training data (exports as zero weights)."""

    def __init__(self, value: int, width: int):
        self.coef_ = np.zeros((1, width))
        self.intercept_ = np.array([10.0 if value else -10.0])

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.intercept_[0]))
        return np.tile([1 - p, p], (X.shape[0], 1))


def fit_binary(X, Y, C):
    return [LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, Y[:, j])
            if 0 < Y[:, j].sum() < len(Y) else ConstantBinary(int(Y[0, j]), X.shape[1])
            for j in range(Y.shape[1])]


def binary_proba(models, X):
    return np.column_stack([m.predict_proba(X)[:, 1] for m in models])


def oof_scores(questions, groups, y_type, Y_src, Y_sub, C, folds=5):
    """Out-of-fold probabilities for all three heads at one C (vectorizers refit per fold)."""
    n = len(questions)
    labels = np.unique(y_type)
    P_type, P_src, P_sub = np.zeros((n, len(labels))), np.zeros(Y_src.shape), np.zeros(Y_sub.shape)
    for train, test in GroupKFold(n_splits=folds).split(questions, y_type, groups):
        vecs = make_vectorizers()
        q_tr = [questions[i] for i in train]
        q_te = [questions[i] for i in test]
        Xtr, Xte = featurize(vecs, q_tr, fit=True), featurize(vecs, q_te)
        clf = fit_multiclass(Xtr, y_type[train], C)
        P_type[np.ix_(test, np.searchsorted(labels, clf.classes_))] = clf.predict_proba(Xte)
        P_src[test] = binary_proba(fit_binary(Xtr, Y_src[train], C), Xte)
        P_sub[test] = binary_proba(fit_binary(Xtr, Y_sub[train], C), Xte)
    return labels, P_type, P_src, P_sub


def recall_threshold(y, p, target):
    """Largest threshold whose recall >= target (prefer extra context over missing evidence)."""
    positives = np.sort(p[y == 1])
    if not len(positives):
        return 0.5
    k = int(np.floor((1 - target) * len(positives)))
    return float(min(0.5, positives[k]))


def f1_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


# ---------------------------------------------------------------- export
def export_weights(vecs, type_clf, src_models, sub_models, subtask_names, thresholds, decimals=6):
    def rows(models):
        return ([np.round(m.coef_[0], decimals).tolist() for m in models],
                [round(float(m.intercept_[0]), decimals) for m in models])

    src_coef, src_b = rows(src_models)
    sub_coef, sub_b = rows(sub_models)
    features = []
    for name, vec in zip(("word", "char", "cue"), vecs):
        vocab = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
        features.append({"analyzer": name, "vocabulary": vocab,
                         "idf": np.round(vec.idf_, decimals).tolist()})
    return {"format": ROUTER_FORMAT, "features": features, "heads": {
        "type": {"kind": "multiclass", "labels": type_clf.classes_.tolist(),
                 "coef": np.round(type_clf.coef_, decimals).tolist(),
                 "intercept": np.round(type_clf.intercept_, decimals).tolist(),
                 "min_confidence": thresholds["type_min_confidence"]},
        "sources": {"kind": "multilabel", "labels": list(SOURCE_LABELS), "coef": src_coef,
                    "intercept": src_b, "thresholds": thresholds["sources"]},
        "subtasks": {"kind": "multilabel", "labels": list(subtask_names), "coef": sub_coef,
                     "intercept": sub_b, "thresholds": thresholds["subtasks"]}}}


# ---------------------------------------------------------------- evaluation
def route_sets(P_src, P_type, type_labels, thresholds, min_conf):
    t = np.array([thresholds[l] for l in SOURCE_LABELS])
    chosen = P_src >= t
    fallback = (~chosen.any(1)) | (P_type.max(1) < min_conf)
    chosen[fallback] = True
    return chosen, fallback


def coverage_stats(chosen, Y):
    covered = ((chosen.astype(int) - Y) >= 0).all(1)
    return {"coverage": float(covered.mean()), "avg_sources": float(chosen.sum(1).mean()),
            "exact_match": float((chosen.astype(int) == Y).all(1).mean())}


def evaluate(data, test, labels, P_type, P_src, P_sub, thresholds):
    y = data["types"][test]
    pred = labels[P_type.argmax(1)]
    Ys, Yt = data["Y_sources"][test], data["Y_subtasks"][test]
    chosen, fallback = route_sets(P_src, P_type, labels, thresholds["sources"],
                                  thresholds["type_min_confidence"])
    p, r, f, s = precision_recall_fscore_support(Ys, P_src >= np.array(
        [thresholds["sources"][l] for l in SOURCE_LABELS]), zero_division=0)
    sub_pred = P_sub >= np.array([thresholds["subtasks"][l] for l in data["subtask_names"]])
    sp, sr, sf, ss = precision_recall_fscore_support(Yt, sub_pred, zero_division=0)
    oracle = np.array([[l in TYPE_SOURCES[t] for l in SOURCE_LABELS] for t in y])
    return {
        "n_test": int(len(test)),
        "type": {"accuracy": accuracy_score(y, pred),
                 "macro_f1": f1_score(y, pred, average="macro"),
                 "per_class_f1": dict(zip(labels.tolist(), f1_score(y, pred, average=None,
                                                                    labels=labels).round(4).tolist())),
                 "confusion": {"labels": labels.tolist(),
                               "matrix": confusion_matrix(y, pred, labels=labels).tolist()}},
        "sources": {"per_label": {l: {"precision": float(p[j]), "recall": float(r[j]), "f1": float(f[j]),
                                      "support": int(s[j]), "average_precision":
                                      float(average_precision_score(Ys[:, j], P_src[:, j]))
                                      if Ys[:, j].any() else None}
                                  for j, l in enumerate(SOURCE_LABELS)},
                    "router": {**coverage_stats(chosen, Ys), "fallback_rate": float(fallback.mean())},
                    "baselines": {"all_sources": coverage_stats(np.ones_like(Ys, bool), Ys),
                                  "gold_type_lookup": coverage_stats(oracle, Ys),
                                  "gold_sources": coverage_stats(Ys.astype(bool), Ys)}},
        "subtasks": {"micro_f1": f1_score(Yt, sub_pred, average="micro", zero_division=0),
                     "macro_f1": f1_score(Yt, sub_pred, average="macro", zero_division=0),
                     "per_label": {l: {"precision": float(sp[j]), "recall": float(sr[j]),
                                       "f1": float(sf[j]), "support": int(ss[j])}
                                   for j, l in enumerate(data["subtask_names"])}},
    }


def model_card(metrics, args, data) -> str:
    t, s, u = metrics["test"]["type"], metrics["test"]["sources"], metrics["test"]["subtasks"]
    lines = [
        "# Prompt router v2", "",
        "TF-IDF (word 1-2gram + char_wb 3-5gram + domain cue flags, digits->0) + logistic regression, question text only.",
        "v2 cues: quarter-end date (read before digits are zeroed), other date, price-based ratio.",
        f"Data: {len(data['questions'])} FinTMMBench questions, {len(set(data['groups']))} evidence groups; "
        f"group-held-out test n={metrics['test']['n_test']}. Seed {args.seed}. "
        f"C selected by 5-fold group CV: {metrics['selected_C']}.", "",
        "## Held-out test", "",
        f"- type: accuracy {t['accuracy']:.3f}, macro-F1 {t['macro_f1']:.3f}",
        f"- subtasks: micro-F1 {u['micro_f1']:.3f}, macro-F1 {u['macro_f1']:.3f}", "",
        "| source routing | coverage (all gold sources sent) | avg sources sent | exact set |",
        "|---|---|---|---|"]
    for name, row in [("router", s["router"]), *s["baselines"].items()]:
        lines.append(f"| {name} | {row['coverage']:.3f} | {row['avg_sources']:.2f} | {row['exact_match']:.3f} |")
    o = metrics["oof_all_questions"]
    lines += [f"| router, out-of-fold on all {len(data['questions'])} questions | "
              f"{o['sources']['coverage']:.3f} | {o['sources']['avg_sources']:.2f} | "
              f"{o['sources']['exact_match']:.3f} |",
              "", f"Out-of-fold type accuracy on all questions: {o['type_accuracy']:.3f}."]
    lines += ["", f"Router fallback (send all sources) rate: {s['router']['fallback_rate']:.3f}. "
              f"Source thresholds target recall {args.source_recall} on out-of-fold training predictions.", "",
              "## Use", "", "```python", "from prompt_router import PromptRouter",
              "router = PromptRouter.load('artifacts/router/router.json',",
              "                           oof_path='artifacts/router/oof_predictions.jsonl')  # oof: benchmark runs",
              "router.predict(question, example_id=uuid)", "```", "",
              "The deployed weights are refit on all questions. For experiments on these same questions use",
              "oof_predictions.jsonl (each question predicted by a model that never saw its group).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--qa", type=Path, default=ROOT / "data/raw/QA.json")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/router")
    parser.add_argument("--seed", type=int, default=542)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--source-recall", type=float, default=0.99)
    parser.add_argument("--type-min-confidence", type=float, default=0.4)
    parser.add_argument("--no-joblib", action="store_true")
    args = parser.parse_args(argv)
    start = time.time()
    data = load_dataset(args.qa)
    q, groups, y = data["questions"], data["groups"], data["types"]
    Ys, Yt = data["Y_sources"], data["Y_subtasks"]
    print(f"{len(q)} questions, {len(set(groups))} groups, types {dict(Counter(y.tolist()))}")

    train, test = next(GroupShuffleSplit(1, test_size=args.test_size, random_state=args.seed)
                       .split(q, y, groups))
    q_tr = [q[i] for i in train]

    # Select C on training groups and keep the out-of-fold scores for thresholds.
    best = None
    for C in C_GRID:
        labels, P_type, P_src, P_sub = oof_scores(q_tr, groups[train], y[train], Ys[train], Yt[train], C)
        score = np.mean([f1_score(y[train], labels[P_type.argmax(1)], average="macro"),
                         average_precision_score(Ys[train][:, Ys[train].any(0)],
                                                 P_src[:, Ys[train].any(0)], average="macro"),
                         average_precision_score(Yt[train], P_sub, average="macro")])
        print(f"  C={C:<5} cv score {score:.4f}")
        if best is None or score > best[0]:
            best = (score, C, labels, P_type, P_src, P_sub)
    _, C, labels, P_type, P_src, P_sub = best
    thresholds = {"type_min_confidence": args.type_min_confidence,
                  "sources": {l: recall_threshold(Ys[train][:, j], P_src[:, j], args.source_recall)
                              for j, l in enumerate(SOURCE_LABELS)},
                  "subtasks": {l: f1_threshold(Yt[train][:, j], P_sub[:, j])
                               for j, l in enumerate(data["subtask_names"])}}

    # Held-out test evaluation with a model fit on the training groups only.
    vecs = make_vectorizers()
    Xtr, Xte = featurize(vecs, q_tr, fit=True), featurize(vecs, [q[i] for i in test])
    type_clf = fit_multiclass(Xtr, y[train], C)
    P_type_te = np.zeros((len(test), len(labels)))
    P_type_te[:, np.searchsorted(labels, type_clf.classes_)] = type_clf.predict_proba(Xte)
    test_metrics = evaluate(data, test, labels, P_type_te, binary_proba(fit_binary(Xtr, Ys[train], C), Xte),
                            binary_proba(fit_binary(Xtr, Yt[train], C), Xte), thresholds)

    # Deployable weights: refit on every question.
    vecs = make_vectorizers()
    X = featurize(vecs, q, fit=True)
    type_clf, src_models, sub_models = fit_multiclass(X, y, C), fit_binary(X, Ys, C), fit_binary(X, Yt, C)
    weights = export_weights(vecs, type_clf, src_models, sub_models, data["subtask_names"], thresholds)

    # Cross-fitted predictions for every benchmark question.
    oof_labels, O_type, O_src, O_sub = oof_scores(q, groups, y, Ys, Yt, C)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "router.json").write_text(json.dumps(weights, separators=(",", ":")))
    with (args.out / "oof_predictions.jsonl").open("w") as stream:
        for i, ident in enumerate(data["ids"]):
            stream.write(json.dumps({"id": ident, "probabilities": {
                "type": dict(zip(oof_labels.tolist(), O_type[i].round(6).tolist())),
                "sources": dict(zip(SOURCE_LABELS, O_src[i].round(6).tolist())),
                "subtasks": dict(zip(data["subtask_names"], O_sub[i].round(6).tolist()))}}) + "\n")
    if not args.no_joblib:
        import joblib
        joblib.dump({"vectorizers": vecs, "type": type_clf, "sources": src_models, "subtasks": sub_models,
                     "thresholds": thresholds}, args.out / "router.joblib")

    # Parity check: numpy JSON inference must reproduce sklearn on the refit model.
    router = PromptRouter(json.loads((args.out / "router.json").read_text()))
    sample = list(range(0, len(q), max(1, len(q) // 50)))
    Xs = featurize(vecs, [q[i] for i in sample])
    ref = type_clf.predict_proba(Xs)
    got = np.array([[router.probabilities(q[i])["type"][l] for l in type_clf.classes_] for i in sample])
    parity = float(np.abs(ref - got).max())

    oof_router = PromptRouter(weights)  # decisions on cross-fitted scores, whole dataset
    chosen = np.array([[l in oof_router.decide({"type": dict(zip(oof_labels, O_type[i])),
                                                "sources": dict(zip(SOURCE_LABELS, O_src[i])),
                                                "subtasks": dict(zip(data["subtask_names"], O_sub[i]))})["sources"]
                        for l in SOURCE_LABELS] for i in range(len(q))])
    metrics = {"selected_C": C, "cv_score": best[0], "thresholds": thresholds, "test": test_metrics,
               "oof_all_questions": {"type_accuracy": accuracy_score(y, oof_labels[O_type.argmax(1)]),
                                     "sources": coverage_stats(chosen, Ys)},
               "json_sklearn_max_abs_diff": parity, "seconds": round(time.time() - start, 1),
               "n_features": X.shape[1]}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.out / "MODEL_CARD.md").write_text(model_card(metrics, args, data))
    print(model_card(metrics, args, data))
    print(f"parity max |diff| = {parity:.2e}; wrote {args.out}")


if __name__ == "__main__":
    main()

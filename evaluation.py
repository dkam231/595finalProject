"""Deterministic answer scoring, independent HHEM, paired statistics and reports."""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from systems import claim_text
from utils import financial_number, read_jsonl, stable_hash, write_json


def normalize_text(value: object) -> str:
    if isinstance(value, (list, dict)):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return " ".join(str(value).casefold().strip().rstrip(".").split())


def score_answer(prediction: str, gold: object, tolerance: float = 0.01) -> dict:
    """Strict normalized EM and separately labeled unit-aware numeric accuracy.

    Gold scalars only: arbitrary numbers extracted from prose are never compared.
    Lists/dictionaries use text EM and human review, not a guessed scalar score.
    """
    exact = normalize_text(prediction) == normalize_text(gold)
    pred, target = financial_number(prediction), financial_number(gold)
    if pred and target and pred[1] == target[1]:
        # Financial normalization allows equivalent scales, never tolerance-based EM.
        import math
        exact = exact or math.isclose(pred[0], target[0], rel_tol=1e-12, abs_tol=0)
    result = {"exact_match": int(exact), "numeric_absolute_error": None,
              "numeric_relative_error": None, "numeric_within_tolerance": None,
              "numeric_unit": target[1] if target else None, "numeric_gold_eligible": int(target is not None),
              "numeric_status": "prediction_not_scalar" if target else "not_scalar_numeric"}
    if target:
        result["numeric_within_tolerance"] = 0
    if pred and target:
        if pred[1] != target[1]:
            result["numeric_status"] = "unit_mismatch"
        else:
            error = abs(pred[0] - target[0])
            relative = error / abs(target[0]) if target[0] else None
            result.update(numeric_absolute_error=error, numeric_relative_error=relative,
                          numeric_within_tolerance=int(error <= tolerance * abs(target[0]) if target[0] else error == 0),
                          numeric_unit=target[1], numeric_status="scored")
    return result


def period_consistency(prediction: str, expected_period: object) -> bool | None:
    """Only an explicit period mention is checked; no mention means unknown."""
    expected = re.findall(r"\b(?:19|20)\d{2}\b|\bQ[1-4]\b", str(expected_period or ""), re.I)
    claimed = re.findall(r"\b(?:19|20)\d{2}\b|\bQ[1-4]\b", prediction, re.I)
    if not expected or not claimed:
        return None
    return {x.upper() for x in claimed}.issubset({x.upper() for x in expected})


def score_example(prediction: str, example: dict, tolerance: float = .01) -> dict:
    """Accept any explicitly provided answer annotation; never expose it to agents."""
    references = example.get("gold_answers") or [example["gold_answer"]]
    scores = [score_answer(prediction, reference, tolerance) for reference in references]
    return max(scores, key=lambda s: (s["exact_match"], s["numeric_within_tolerance"] or 0,
                                     -(s["numeric_absolute_error"] if s["numeric_absolute_error"] is not None else float("inf"))))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_results(cfg: dict, model: str = "all") -> list[dict]:
    base = Path(cfg["paths"]["artifacts"]) / "results"
    rows = []
    for system in ("baseline", "guarded", "multiagent"):
        paths = sorted((base / system).glob(f"{'*' if model == 'all' else model}/*.jsonl"))
        for path in paths:
            # Resume may append a successful retry after an error: latest per example wins.
            latest = {r["example_id"]: r for r in read_jsonl(path, tolerate_partial=True)}
            rows.extend(latest.values())
    return rows


def evaluate(cfg: dict, model: str = "all", human_labels: Path | None = None) -> list[dict]:
    from detectors import HHEMDetector
    from retrieval import format_evidence
    labels_path = Path(cfg["paths"]["data"]) / "processed/examples.jsonl"
    examples = {e["id"]: e for e in read_jsonl(labels_path)}
    results = load_results(cfg, model)
    if not results:
        raise ValueError("No saved experiment results to evaluate")
    human = {}
    if human_labels:
        with human_labels.open(newline="") as stream:
            for label in csv.DictReader(stream):
                key = (label["cohort_id"], label["model"], label["system"], label["example_id"])
                for name in ("human_hallucinated", "human_factually_consistent"):
                    if label.get(name, "") not in {"", "0", "1"}:
                        raise ValueError(f"{name} must be blank, 0 or 1")
                if key in human:
                    raise ValueError(f"Duplicate human label: {key}")
                human[key] = label
    # Same premise for each system on an example: union of actually exposed evidence.
    # This does not retrieve gold or feed HHEM scores back to correction.
    evidence = defaultdict(dict)
    for r in results:
        key = (r["cohort_id"], r["model"], r["example_id"])
        evidence[key].update({d["id"]: d for d in r.get("evidence", [])})
    detector, scored, review = HHEMDetector(cfg), [], []
    from models import describe
    detector_identity = describe(Path(detector.path), "hf")["identity"] if detector.path else None
    try:
        for r in results:
            ex = examples.get(r["example_id"])
            if ex and ex.get("dataset_version") != r.get("dataset_version"):
                raise ValueError("Prepared dataset differs from saved experiment. Restore matching data.")
            if ex is None and r["status"] != "invalid":
                raise ValueError(f"Saved example {r['example_id']} missing from current prepared dataset")
            final = r.get("final", {})
            prediction = final.get("parsed_answer", {}).get("answer", "")
            row = {key: r.get(key) for key in ("cohort_id", "model", "system", "example_id", "task",
                   "status", "llm_calls", "physical_llm_calls", "input_tokens", "output_tokens",
                   "generation_latency_s", "inference_latency_s", "detector_latency_s", "observed_latency_s", "cache_hits", "retrieval_calls",
                   "correction_iterations", "dataset_version")}
            row["invalid_citation_count"] = len(r.get("invalid_citations", []))
            row["parse_status"] = final.get("parsed_answer", {}).get("parse_status")
            row["prediction"] = prediction
            score = score_example(prediction, ex, cfg["evaluation"]["numeric_relative_tolerance"]) if ex else {}
            if r["status"] != "ok":
                attempted = r["status"] not in {"excluded", "invalid", "unavailable"}
                score.update(exact_match=0 if attempted else None,
                             numeric_absolute_error=None, numeric_relative_error=None,
                             numeric_within_tolerance=0 if attempted and score.get("numeric_gold_eligible") else None)
                if not attempted:
                    score["numeric_gold_eligible"] = None
            row.update(score)
            row["period_consistent"] = period_consistency(claim_text(final), ex.get("period")) if ex and final else None
            initial = r.get("initial")
            if initial and ex:
                before = score_example(initial["parsed_answer"]["answer"], ex)["exact_match"]
                row["correction_success"] = int(before == 0 and score.get("exact_match") == 1)
                row["correction_regression"] = int(before == 1 and score.get("exact_match") == 0)
            premise = format_evidence(sorted(evidence[(r["cohort_id"], r["model"], r["example_id"])].values(),
                                               key=lambda d: d["id"]))
            support = {"status": "unscorable", "consistency_score": None, "unsupported": None}
            if r["status"] == "ok" and evidence[(r["cohort_id"], r["model"], r["example_id"])]:
                cache_key = stable_hash([detector_identity, cfg["detectors"], premise, claim_text(final)])
                path = Path(cfg["paths"]["artifacts"]) / "cache/hhem" / (cache_key + ".json")
                support = json.loads(path.read_text()) if path.exists() else detector.score(premise, claim_text(final))
                if support["status"] == "ok":
                    write_json(path, support)
            row.update(hhem_status=support["status"], hhem_consistency=support["consistency_score"],
                       automatic_unsupported=support["unsupported"], hhem_error=support.get("error"))
            key = (r["cohort_id"], r["model"], r["system"], r["example_id"])
            label = human.get(key, {})
            if label and label.get("prediction") != claim_text(final):
                raise ValueError(f"Human labels refer to a different answer: {key}")
            for name in ("human_hallucinated", "human_factually_consistent"):
                row[name] = int(label[name]) if label.get(name, "") else None
            scored.append(row)
            review.append({"cohort_id": r["cohort_id"], "model": r["model"], "system": r["system"],
                           "example_id": r["example_id"], "question": ex["question"] if ex else "",
                           "prediction": claim_text(final), "gold_answer": ex["gold_answer"] if ex else "",
                           "evidence": premise, "status": r["status"], "human_hallucinated": "",
                           "human_factually_consistent": "", "error_categories": "", "reviewer": "", "notes": ""})
    finally:
        detector.close()
    out = Path(cfg["paths"]["artifacts"]) / "results/summaries"
    suffix = model
    write_csv(out / f"evaluation-{suffix}.csv", scored)
    review_path = out / f"human-review-{suffix}.csv"
    # Preserve genuine annotations. A new template must be explicitly renamed by the user.
    if not review_path.exists():
        write_csv(review_path, review)
    return scored


def average(values: list) -> float | None:
    valid = [float(x) for x in values if x is not None and x != ""]
    return sum(valid) / len(valid) if valid else None


def paired_comparison(baseline: list[dict], treatment: list[dict], seed: int,
                      samples: int, metric: str = "exact_match") -> dict:
    import numpy as np
    left = {r["example_id"]: r for r in baseline}
    pairs = [(left[r["example_id"]], r) for r in treatment if r["example_id"] in left]
    pairs = [(a, b) for a, b in pairs if a.get(metric) not in (None, "") and b.get(metric) not in (None, "")]
    if not pairs:
        return {"paired_n": 0, "delta": None, "ci95_low": None, "ci95_high": None}
    diffs = np.array([float(b[metric]) - float(a[metric]) for a, b in pairs])
    rng = np.random.default_rng(seed)
    boot = [float(rng.choice(diffs, len(diffs), replace=True).mean()) for _ in range(samples)]
    result = {"paired_n": len(pairs), "delta": float(diffs.mean()),
              "ci95_low": float(np.quantile(boot, .025)), "ci95_high": float(np.quantile(boot, .975))}
    if metric == "exact_match":
        from scipy.stats import binomtest
        improved, regressed = int((diffs > 0).sum()), int((diffs < 0).sum())
        result.update(improved=improved, regressed=regressed,
                      mcnemar_exact_p=float(binomtest(improved, improved + regressed, .5).pvalue)
                      if improved + regressed else 1.0)
    return result


def report(cfg: dict, model: str = "all") -> list[dict]:
    """Report evaluated rows without loading models or re-running inference."""
    import numpy as np
    out = Path(cfg["paths"]["artifacts"]) / "results/summaries"
    path = out / f"evaluation-{model}.csv"
    if not path.exists():
        raise ValueError(f"Missing {path}. First run evaluate --model {model}.")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k, v in list(r.items()):
            if k in {"exact_match", "numeric_absolute_error", "numeric_relative_error", "automatic_unsupported",
                     "input_tokens", "output_tokens", "llm_calls", "physical_llm_calls", "retrieval_calls",
                     "correction_iterations", "generation_latency_s", "inference_latency_s", "detector_latency_s", "observed_latency_s", "cache_hits",
                     "human_hallucinated", "human_factually_consistent", "correction_success", "correction_regression",
                     "numeric_gold_eligible", "numeric_within_tolerance"}:
                r[k] = None if v == "" else float(v) if v not in {"True", "False"} else float(v == "True")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["cohort_id"], row["model"], row["system"])].append(row)
    summaries, comparisons, by_task = [], [], []
    for (cohort, family, system), group in sorted(groups.items()):
        complete = [r for r in group if r["status"] == "ok"]
        attempted = [r for r in group if r["status"] not in {"excluded", "invalid", "unavailable"}]
        times = [r["observed_latency_s"] for r in complete if r["observed_latency_s"] is not None]
        summary = {"cohort_id": cohort, "model": family, "system": system, "selected_n": len(group),
                   "completed_n": len(complete), "attempted_n": len(attempted),
                   "unavailable_n": sum(r["status"] == "unavailable" for r in group),
                   "excluded_n": sum(r["status"] in {"excluded", "invalid"} for r in group),
                   "failed_n": len(attempted) - len(complete),
                   "exact_match_over_attempted": average([r.get("exact_match") for r in attempted]),
                   "hhem_scored_n": sum(r["hhem_status"] == "ok" for r in group),
                   "automatic_unsupported_rate": average([r.get("automatic_unsupported") for r in complete]),
                   "human_reviewed_n": sum(r.get("human_hallucinated") is not None for r in complete),
                   "factual_consistency_labeled_n": sum(r.get("human_factually_consistent") is not None for r in complete),
                   "human_hallucination_rate": average([r.get("human_hallucinated") for r in complete]),
                   "factual_consistency_labeled": average([r.get("human_factually_consistent") for r in complete]),
                   "latency_mean_s": average(times), "latency_median_s": float(np.median(times)) if times else None,
                   "latency_p95_s": float(np.quantile(times, .95)) if times else None,
                   "retrieval_frequency": average([float((r.get("retrieval_calls") or 0) > 0) for r in complete])}
        numeric = [r for r in attempted if r.get("numeric_gold_eligible") == 1]
        summary["numeric_gold_n"] = len(numeric)
        summary["numeric_parsed_compatible_n"] = sum(r.get("numeric_status") == "scored" and r["status"] == "ok" for r in numeric)
        summary["numeric_accuracy_over_numeric_gold"] = average([r.get("numeric_within_tolerance") for r in numeric])
        for metric in ("input_tokens", "output_tokens", "llm_calls", "physical_llm_calls", "retrieval_calls",
                       "correction_iterations", "generation_latency_s", "inference_latency_s", "detector_latency_s", "cache_hits", "correction_success", "correction_regression"):
            summary["mean_" + metric] = average([r.get(metric) for r in complete])
        base = groups.get((cohort, family, "baseline"), [])
        if system != "baseline" and base:
            pair = paired_comparison(base, group, cfg["project"]["seed"], cfg["evaluation"]["bootstrap_samples"])
            support = paired_comparison(base, group, cfg["project"]["seed"], cfg["evaluation"]["bootstrap_samples"],
                                        "automatic_unsupported")
            summary["paired_accuracy_delta"] = pair["delta"]
            summary["paired_hallucination_reduction"] = -support["delta"] if support["delta"] is not None else None
            # Same successful examples for both latency denominators.
            matched = {r["example_id"]: r for r in base if r["status"] == "ok"}
            overlap = [(matched[r["example_id"]], r) for r in complete if r["example_id"] in matched]
            denominator = average([a["observed_latency_s"] for a, b in overlap])
            numerator = average([b["observed_latency_s"] for a, b in overlap])
            summary["observed_latency_ratio_vs_baseline"] = numerator / denominator if denominator and numerator is not None else None
            comparisons.append({"cohort_id": cohort, "model": family, "system": system,
                                **pair, "support_paired_n": support["paired_n"],
                                "unsupported_delta": support["delta"],
                                "unsupported_ci95_low": support["ci95_low"], "unsupported_ci95_high": support["ci95_high"]})
        summaries.append(summary)
        # Absolute errors must never be averaged across dollars, shares and percentages.
        numeric_groups = defaultdict(list)
        for r in complete:
            if r.get("numeric_status") == "scored":
                numeric_groups[r["numeric_unit"]].append(r)
        for unit, nr in numeric_groups.items():
            by_task.append({"cohort_id": cohort, "model": family, "system": system, "group_type": "numeric_unit",
                            "group": unit, "n": len(nr),
                            "mean_absolute_error": average([r["numeric_absolute_error"] for r in nr]),
                            "mean_relative_error": average([r["numeric_relative_error"] for r in nr])})
        for task in sorted({r["task"] for r in group}):
            tr = [r for r in attempted if r["task"] == task]
            by_task.append({"cohort_id": cohort, "model": family, "system": system, "group_type": "task",
                            "group": task, "n": len(tr), "exact_match": average([r.get("exact_match") for r in tr])})
    write_csv(out / f"summary-{model}.csv", summaries)
    write_csv(out / f"paired-{model}.csv", comparisons)
    write_csv(out / f"breakdown-{model}.csv", by_task)
    write_json(out / f"summary-{model}.json", summaries)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_dir = Path(cfg["paths"]["artifacts"]) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for cohort in sorted({r["cohort_id"] for r in summaries}):
        group = [r for r in summaries if r["cohort_id"] == cohort and r["exact_match_over_attempted"] is not None]
        if not group:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        names = [r["model"] + "/" + r["system"] for r in group]
        axes[0].bar(names, [r["exact_match_over_attempted"] for r in group])
        axes[0].set(ylabel="Exact match / attempted", ylim=(0, 1))
        axes[1].bar(names, [r["latency_mean_s"] or 0 for r in group])
        axes[1].set(ylabel="Observed seconds / completed example")
        for ax in axes:
            ax.tick_params(axis="x", rotation=45)
        fig.suptitle("Measured results; cache state affects observed latency")
        fig.tight_layout()
        fig.savefig(plot_dir / f"comparison-{model}-{cohort}.png", dpi=180)
        plt.close(fig)
    return summaries

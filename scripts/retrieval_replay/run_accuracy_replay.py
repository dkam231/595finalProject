"""Replay accuracy or routing changes on a fixed held-out sample."""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data import inference_input
from evidence_routing import ROUTING_FLAGS
from grading import deterministic_verdict, freeze_record, load_aliases, references_of
from retrieval import Retriever
from run_replay import confirmation_sample
from systems import ResearchSystems
from utils import load_config, manifest, read_jsonl, stable_hash, write_json, write_jsonl


ARMS = {
    "control": {},
    "financial_dates": {"financial_as_of": True},
    "partial_sources": {"keep_partial_sources": True},
    "direct_table": {"verified_table_answers": True},
    "table_findings": {"verified_table_findings": True},
    "news_guidance": {"news_yes_no_guidance": True},
}
RETRIEVAL_SETTINGS = ("financial_as_of", "keep_partial_sources", *ROUTING_FLAGS)
EXPERIMENT_SETTINGS = ("verified_table_answers", "verified_table_findings", "news_yes_no_guidance")
ROUTING_CONTROL = {"financial_as_of": True, "keep_partial_sources": True}
ROUTING_ARMS = {
    "control": ROUTING_CONTROL,
    **{flag: {**ROUTING_CONTROL, flag: True} for flag in ROUTING_FLAGS},
    "all_routing_fixes": {**ROUTING_CONTROL, **dict.fromkeys(ROUTING_FLAGS, True)},
}


class PromptRecorder:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, **settings):
        self.prompts.append(prompt)
        return {"status": "ok", "parsed_answer": {"answer": "", "explanation": "", "evidence_ids": []}}


def replay_question(retriever, example, aliases, arms) -> list[dict]:
    public = inference_input(example)
    cited = set(example["evidence_refs"])
    retrievals = {}
    rows = []
    for arm, changes in arms.items():
        retrieval = {key: changes.get(key, False) for key in RETRIEVAL_SETTINGS}
        settings = tuple(retrieval.values())
        if settings not in retrievals:
            retriever.cfg["retrieval"].update(retrieval)
            trace = {}
            documents = retriever.search(public["question"], public, trace=trace)
            retrievals[settings] = documents, trace
        documents, trace = retrievals[settings]
        cutoff = trace.get("extended_cutoff", public["cutoff"])
        prompt_input = {**public, "cutoff": cutoff}
        inputs = tuple(trace["required_inputs"])
        parent_ids = {doc["parent_id"] for doc in documents}
        cfg = {**retriever.cfg, "experiments": {
            **retriever.cfg["experiments"], **{key: changes.get(key, False) for key in EXPERIMENT_SETTINGS},
        }}
        prompts = {}
        rule = None
        for system in ("baseline", "multiagent"):
            recorder = PromptRecorder()
            result = ResearchSystems(recorder, cfg).run(system, prompt_input, documents, required_inputs=inputs)
            prompts[system] = {
                "call_count": len(recorder.prompts),
                "chars": sum(map(len, recorder.prompts)),
                "verified_finding": any("\nVERIFIED TABLE FINDING " in prompt for prompt in recorder.prompts),
                "news_guidance": any("\nAnswer an existence question " in prompt for prompt in recorder.prompts),
            }
            if system == "baseline" and result["answer_source"] == "verified_table":
                assertion = freeze_record(result)["assertion"]
                verdict = deterministic_verdict(assertion, references_of(example), example, aliases)
                rule = {"assertion": assertion, "verdict": verdict[0] if verdict else "needs_review",
                        "reason_code": verdict[1] if verdict else None}
        rows.append({
            "arm": arm, "example_id": example["id"], "task": example["task"],
            "cited_parent_n": len(cited), "cited_parents_packed": sorted(cited & parent_ids),
            "evidence_ids": [doc["id"] for doc in documents], "evidence_chars": trace["evidence_chars"],
            "cutoff_violations": sum(bool(cutoff and doc["timestamp"] > cutoff) for doc in documents),
            "required_inputs": inputs,
            "prompts": prompts, "rule": rule,
        })
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        for task in ("ALL", row["task"]):
            groups[row["arm"], task].append(row)
    results = []
    for (arm, task), items in sorted(groups.items()):
        tracked = [row for row in items if row["required_inputs"]]
        cited = [row for row in items if row["cited_parent_n"]]
        rule_verdicts = Counter(row["rule"]["verdict"] for row in items if row["rule"])
        results.append({
            "arm": arm, "task": task, "questions": len(items), "input_tracking_n": len(tracked),
            "complete_inputs_n": sum(all(item["status"] == "packed" for item in row["required_inputs"])
                                     for row in tracked),
            "cited_question_n": len(cited),
            "all_cited_parents_n": sum(len(row["cited_parents_packed"]) == row["cited_parent_n"] for row in cited),
            "cited_parent_n": sum(row["cited_parent_n"] for row in cited),
            "cited_parent_packed_n": sum(len(row["cited_parents_packed"]) for row in cited),
            "mean_evidence_chars": sum(row["evidence_chars"] for row in items) / len(items),
            "mean_c1_prompt_chars": sum(row["prompts"]["baseline"]["chars"] for row in items) / len(items),
            "mean_c3_prompt_chars": sum(row["prompts"]["multiagent"]["chars"] for row in items) / len(items),
            "cutoff_violations": sum(row["cutoff_violations"] for row in items),
            "verified_finding_prompt_n": sum(row["prompts"]["baseline"]["verified_finding"] for row in items),
            "news_guidance_prompt_n": sum(row["prompts"]["baseline"]["news_guidance"] for row in items),
            "rule_answer_n": sum(rule_verdicts.values()), "rule_match_n": rule_verdicts["match"],
            "rule_mismatch_n": rule_verdicts["mismatch"], "rule_review_n": rule_verdicts["needs_review"],
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("accuracy", "routing"), default="accuracy")
    args = parser.parse_args()
    source, output = args.source_run.resolve(), args.output.resolve()
    cfg = load_config(source / "config.yaml", output=str(output))
    cfg["paths"]["data"] = str(source / "data")
    cfg["retrieval"].update(mode="bm25", device="cpu")
    cfg["retrieval"].update({key: False for key in RETRIEVAL_SETTINGS})
    cfg["experiments"]["force_final_answer"] = False
    arms, seed, previous_seeds = (ROUTING_ARMS, 597, (595, 596)) if args.suite == "routing" else (ARMS, 596, (595,))
    examples = read_jsonl(source / "data/processed/examples.jsonl")
    sample = confirmation_sample(examples, per_task=40, seed=seed, previous_seeds=previous_seeds)
    if not sample:
        raise ValueError("No eligible questions in the confirmation sample")
    retriever = Retriever(cfg)
    index = retriever.build()
    aliases = load_aliases(source / "data/processed/documents.jsonl")
    ids = [example["id"] for example in sample]
    write_json(output / "manifest.json", manifest(cfg, {
        "source_run": str(source), "retrieval": index, "sample_seed": seed, "excluded_seeds": previous_seeds,
        "per_task": 40, "sample_hash": stable_hash(ids), "example_ids": ids, "arms": arms,
        "dataset_versions": sorted({example["dataset_version"] for example in sample}),
    }))
    print(f"Replaying {len(sample)} questions, {len(arms)} arms, on CPU", flush=True)
    rows = [row for example in sample for row in replay_question(retriever, example, aliases, arms)]
    write_jsonl(output / "questions.jsonl", rows)
    summary = summarize(rows)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved {len(rows)} question-arm records and the summary to {output}", flush=True)


if __name__ == "__main__":
    main()

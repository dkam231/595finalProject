"""Freeze, generate, and grade the prompt pilot against saved evidence."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import inference_input
from evaluation import grade_assertion
from grading import freeze_record, grade_record, load_aliases
from models import LocalLLM, resolve_checkpoint
from systems import FORCED_ANSWER_SYSTEM_PROMPT, ResearchSystems
from utils import append_jsonl, load_config, manifest, read_jsonl, stable_hash, write_json, write_jsonl


ARMS = ("control", "evidence_check", "news_guidance", "forced_answer")
MODEL_FAMILIES = ("qwen", "phi", "llama")
EVIDENCE_CHECK = (
    "Before answering insufficient evidence, check every supplied row or excerpt for the requested company, "
    "metric, and date or time window. If the evidence supports an answer, provide it with its source IDs. "
    "If a required fact is missing, name the specific missing fact."
)


class EvidenceCheck:
    def __init__(self, model):
        self.model = model

    def generate(self, prompt, *, system_prompt, **settings):
        return self.model.generate(prompt, system_prompt=system_prompt + " " + EVIDENCE_CHECK, **settings)


def freeze_inputs(source: Path, replay: Path, output: Path) -> None:
    examples = {row["id"]: row for row in read_jsonl(source / "data/processed/examples.jsonl")}
    replay_manifest = json.loads((replay / "manifest.json").read_text())
    index = replay_manifest["retrieval"]
    if index["routing"] != "bm25-question-fields-v5" or replay_manifest["sample_seed"] != 596:
        raise ValueError("Expected the archived seed-596 replay with v5 cache keys")
    arms = read_jsonl(replay / "questions.jsonl")
    news_ids = {row["example_id"] for row in arms if row["arm"] == "news_guidance"
                and row["prompts"]["baseline"]["news_guidance"]}
    pool = {"FinancialTable": [], "NewsSentiment": []}
    for row in arms:
        if (row["arm"] == "financial_dates" and row["task"] in pool and row["required_inputs"]
                and all(item["status"] == "packed" for item in row["required_inputs"])
                and (row["task"] != "NewsSentiment" or row["example_id"] in news_ids)):
            pool[row["task"]].append(row)
    rng = Random(596)
    sample = [row for rows in pool.values() for row in rng.sample(sorted(rows, key=lambda r: r["example_id"]), 5)]
    frozen = []
    for row in sample:
        public = inference_input(examples[row["example_id"]])
        query = public["question"]
        fields = {key: public[key] for key in ("company", "companies", "task", "period", "cutoff")}
        top_k = replay_manifest["config"]["retrieval"]["top_k"]
        key = stable_hash([index["identity"], index["routing"], query, fields, top_k, None, True, False, False])
        saved = json.loads((replay / "cache/retrieval" / f"{key}.json").read_text())
        evidence = saved["evidence"]
        if ([doc["id"] for doc in evidence] != row["evidence_ids"]
                or saved["trace"]["required_inputs"] != row["required_inputs"]):
            raise ValueError(f"Evidence changed for {public['id']}")
        if any({"question_period", "period_match"} & doc.get("structured", {}).keys() for doc in evidence):
            raise ValueError(f"Unexpected synthetic row labels for {public['id']}")
        frozen.append({"public": public, "evidence": evidence, "required_inputs": row["required_inputs"],
                       "evidence_hash": stable_hash(evidence)})
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "inputs.jsonl", frozen)
    write_json(output / "sample.json", {"seed": 596, "source": str(source), "replay": str(replay),
                                       "retrieval_arm": "financial_dates", "arms": ARMS,
                                       "example_ids": [row["public"]["id"] for row in frozen]})


def generate(source: Path, output: Path, system: str, inputs_path: Path, arms: tuple[str, ...] = ARMS,
             *, family: str = "llama") -> None:
    cfg = load_config(source / "config.yaml", output=str(output))
    (saved_manifest,) = (source / "results/manifests").glob(f"{family}-*.json")
    saved = json.loads(saved_manifest.read_text())
    cfg["models"]["checkpoints"][family] = saved["checkpoint"]["path"]
    cfg["models"]["gguf"]["server_path"] = saved["inference_backend"]["path"]
    cfg["experiments"].update(verified_table_answers=False, verified_table_findings=False)
    checkpoint = resolve_checkpoint(cfg, family)
    model = LocalLLM(checkpoint, cfg, cache=False)
    if (checkpoint["identity"] != saved["checkpoint"]["identity"]
            or model.backend_info["sha256"] != saved["inference_backend"]["sha256"]):
        raise ValueError(f"Checkpoint or backend differs from the focused {family} pilot")
    frozen = read_jsonl(inputs_path)
    if (len(frozen) != 10 or any(stable_hash(row["evidence"]) != row["evidence_hash"] for row in frozen)):
        raise ValueError("Expected 10 intact frozen inputs")
    output.mkdir(parents=True, exist_ok=True)
    specs = manifest(cfg, {"checkpoint": checkpoint, "backend": model.backend_info, "pilot_arms": arms,
                           "evidence_check_instruction": EVIDENCE_CHECK,
                           "forced_answer_system_prompt": FORCED_ANSWER_SYSTEM_PROMPT,
                           "input_hash": stable_hash(frozen)})
    write_json(output / "manifest.json", specs)
    path = output / "responses.jsonl"
    if path.exists():
        raise FileExistsError(path)
    failures = 0
    try:
        for arm in arms:
            cfg["experiments"]["news_yes_no_guidance"] = arm == "news_guidance"
            cfg["experiments"]["force_final_answer"] = arm == "forced_answer"
            runner = ResearchSystems(EvidenceCheck(model) if arm == "evidence_check" else model, cfg)
            for row in frozen:
                result = runner.run(system, row["public"], row["evidence"], required_inputs=tuple(row["required_inputs"]))
                result.update(model=family, cohort_id=arm, evidence_hash=row["evidence_hash"])
                append_jsonl(path, result)
                failures += result["status"] != "ok"
                print(f"{family}/{system}/{arm} {result['example_id']} {result['status']}", flush=True)
    finally:
        model.close()
    if failures:
        raise RuntimeError(f"{failures} generation errors in {path}")


def grade(source: Path, output: Path) -> None:
    examples = {row["id"]: row for row in read_jsonl(source / "data/processed/examples.jsonl")}
    aliases = load_aliases(source / "data/processed/documents.jsonl")
    verdicts = []
    for result in read_jsonl(output / "responses.jsonl"):
        frozen = freeze_record(result)
        example = examples[frozen["example_id"]]
        verdict = grade_record(frozen, example, aliases)
        explanation = result.get("final", {}).get("parsed_answer", {}).get("explanation") or ""
        verdict.update(arm=result["cohort_id"], task=example["task"],
                       strict_point=grade_assertion(result, example)["assertion_point"],
                       evidence_hash=result["evidence_hash"], latency_s=result["observed_latency_s"],
                       declared_guess=explanation.lstrip().casefold().startswith("best guess:"),
                       invalid_citation_count=len(result["invalid_citations"]))
        verdicts.append(verdict)
    write_jsonl(output / "verdicts.jsonl", verdicts)
    counts = {}
    for arm in dict.fromkeys(row["arm"] for row in verdicts):
        rows = [row for row in verdicts if row["arm"] == arm]
        counts[arm] = {**Counter(row["verdict"] for row in rows),
                       "declared_guesses": sum(row["declared_guess"] for row in rows),
                       "answers_with_invalid_citations": sum(row["invalid_citation_count"] > 0 for row in rows)}
    write_json(output / "summary.json", counts)
    print(json.dumps(counts, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "generate", "grade"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--system", choices=("baseline", "multiagent"))
    parser.add_argument("--model", choices=MODEL_FAMILIES, default="llama")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--arm", action="append", choices=ARMS, help="Repeat to run selected prompt arms")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.step == "freeze":
        if not args.replay:
            parser.error("freeze requires --replay")
        freeze_inputs(source, args.replay.resolve(), output)
    elif args.step == "generate":
        if not args.system or not args.inputs:
            parser.error("generate requires --system and --inputs")
        arms = tuple(dict.fromkeys(args.arm)) if args.arm else ARMS
        generate(source, output, args.system, args.inputs.resolve(), arms, family=args.model)
    else:
        grade(source, output)


if __name__ == "__main__":
    main()

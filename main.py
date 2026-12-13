"""One CLI. No commands run on import. Download requires prepare --download."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from models import RunDeadlineReached, check_run_deadline
from utils import (append_jsonl, load_config, manifest, read_jsonl,
                   seed_everything, stable_hash, write_json)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Local financial hallucination experiments (no paid APIs)")
    commands = p.add_subparsers(dest="command", required=True)
    for command in ("inspect", "prepare", "index", "smoke", "run", "evaluate", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", default="config.yaml", help="YAML path, relative to repository root")
        sub.add_argument("--seed", type=int, help="Override project seed")
        sub.add_argument("--output", help="Artifacts root; relative to repository root")
        if command in {"run", "smoke", "evaluate", "report"}:
            sub.add_argument("--model", choices=["qwen", "llama", "phi", "all"],
                             default="qwen" if command in {"run", "smoke"} else "all")
        if command in {"run", "smoke"}:
            sub.add_argument("--system", choices=["baseline", "guard", "multiagent", "retry", "all"],
                             default="all", help="all = experiments.systems if set (e.g. C1 to C4), else baseline and multiagent")
            sub.add_argument("--limit", type=int, help="Fixed seeded subset, including explicit exclusions")
            sub.add_argument("--no-cache", action="store_true", help="Bypass generation caches and result resumption")
            sub.add_argument("--retry-errors", action="store_true", help="Retry failed/unavailable rows on resume")
        if command == "prepare":
            sub.add_argument("--download", action="store_true", help="Explicitly download official benchmark JSON files")
        if command == "evaluate":
            sub.add_argument("--human-labels", type=Path, help="Genuine completed review CSV; never generated labels")
    return p


def seed_generation_cache(cfg: dict, family: str) -> int:
    """Link an earlier run's cached generations for this model family into this run's cache.

    experiments.generation_cache_seeds maps a family to an earlier run's cache/generations folder, or to a list of
    them (linked in order; an entry already linked from an earlier folder is kept).
    The cache key covers the checkpoint, server build, generation code (models.py and utils.py),
    settings, prompt and question id, so a linked entry is replayed only for a call identical to one
    the earlier run made; anything else misses and is generated. Entries already present are kept.
    Hard links leave the earlier run's files untouched, because cache writes replace files and
    never modify them in place. Returns the number of entries added.
    """
    seeds = cfg.get("experiments", {}).get("generation_cache_seeds") or {}
    if not isinstance(seeds, dict):
        raise ValueError("experiments.generation_cache_seeds must map model families to cache folders")
    if not seeds.get(family):
        return 0
    sources = [Path(p) for p in ([seeds[family]] if isinstance(seeds[family], (str, Path)) else seeds[family])]
    for source in sources:
        if not source.is_dir():
            raise FileNotFoundError(f"Generation cache seed for {family} not found: {source}")
    target = Path(cfg["paths"]["artifacts"]) / "cache/generations"
    target.mkdir(parents=True, exist_ok=True)
    added = 0
    for source in sources:
        with os.scandir(source) as entries:
            for entry in entries:
                if not entry.name.endswith(".json") or not entry.is_file(follow_symlinks=False):
                    continue
                destination = target / entry.name
                if destination.exists():
                    continue
                try:
                    os.link(entry.path, destination)
                except OSError:
                    shutil.copy2(entry.path, destination)
                added += 1
    return added


def run_experiments(cfg: dict, args: argparse.Namespace) -> dict:
    from data import (inference_input, load_source_predictions, load_task_predictions, retrieval_input,
                      source_retrieval_input)
    from models import LocalLLM, resolve_checkpoint
    from retrieval import Retriever
    from systems import ResearchSystems
    examples = read_jsonl(Path(cfg["paths"]["data"]) / "processed/examples.jsonl")
    invalid = read_jsonl(Path(cfg["paths"]["data"]) / "processed/invalid_examples.jsonl")
    examples.extend({**r, "task": "invalid", "dataset_version": None} for r in invalid)
    if not examples:
        raise ValueError("No prepared examples. Run prepare first.")
    if not any(e.get("eligibility") == "eligible" for e in examples):
        raise ValueError("No eligible prepared examples. Re-run python main.py prepare with the updated "
                         "schema adapter and inspect data/processed/dataset_report.json before inference.")
    examples.sort(key=lambda e: stable_hash([cfg["project"]["seed"], e["id"]]))
    limit = args.limit if args.limit is not None else cfg["experiments"]["smoke_examples"] if args.command == "smoke" else None
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        examples = examples[:limit]
    experiments = cfg.get("experiments", {})
    expose_task = experiments.get("expose_task_label", True)
    task_predictions, min_task_confidence = None, float(experiments.get("retrieval_task_min_confidence", 0.5))
    if experiments.get("retrieval_task_predictions"):
        if expose_task:
            raise ValueError("retrieval_task_predictions requires experiments.expose_task_label: false")
        task_predictions = load_task_predictions(experiments["retrieval_task_predictions"])
        missing = [e["id"] for e in examples if e.get("eligibility") == "eligible" and e["id"] not in task_predictions]
        if missing:
            raise ValueError(f"{len(missing)} eligible questions have no task prediction, e.g. {missing[:3]}")
    source_predictions = None
    min_source_confidence = float(experiments.get("retrieval_source_min_confidence", 0.5))
    source_policy = experiments.get("retrieval_source_policy", "replace")
    if experiments.get("retrieval_source_predictions"):
        if expose_task:
            raise ValueError("retrieval_source_predictions requires experiments.expose_task_label: false")
        if source_policy == "union" and task_predictions is None:
            raise ValueError("retrieval_source_policy: union adds to task-classifier routing; set retrieval_task_predictions")
        source_predictions = load_source_predictions(experiments["retrieval_source_predictions"])
        missing = [e["id"] for e in examples if e.get("eligibility") == "eligible" and e["id"] not in source_predictions]
        if missing:
            raise ValueError(f"{len(missing)} eligible questions have no source prediction, e.g. {missing[:3]}")
    retriever = Retriever(cfg)
    index = retriever.build()
    families = cfg["models"]["enabled"] if args.model == "all" else [args.model]
    from systems import SYSTEMS
    # "all" runs experiments.systems when the config lists them (a C1-C4 sweep), else C1 and C3.
    # train.sh and utils.begin_run_attempt only know "all", so the list lives in the config.
    systems = (list(cfg.get("experiments", {}).get("systems") or ["baseline", "multiagent"])
               if args.system == "all" else [args.system])
    if unknown := [s for s in systems if s not in SYSTEMS]:
        raise ValueError(f"Unknown systems in experiments.systems: {unknown}")
    receipts = []
    for family in families:
        try:
            checkpoint = resolve_checkpoint(cfg, family)
        except (ValueError, FileNotFoundError) as exc:
            if args.model != "all":
                raise
            receipt = {"model": family, "status": "unavailable", "error": str(exc)}
            append_jsonl(Path(cfg["paths"]["artifacts"]) / "results/unavailable_models.jsonl", receipt)
            receipts.append(receipt)
            continue
        from models import hardware
        if not args.no_cache and (added := seed_generation_cache(cfg, family)):
            print(f"{family}: linked {added} cached generations from an earlier run (exact-key replay only)",
                  flush=True)
        llm = LocalLLM(checkpoint, cfg, cache=not args.no_cache)
        spec = manifest(cfg, {"checkpoint": checkpoint, "dataset_versions": sorted(
            {e["dataset_version"] for e in examples if e.get("dataset_version")}),
            "example_ids": [e["id"] for e in examples], "retrieval": index,
            "generation_cache_enabled": not args.no_cache,
            "inference_backend": getattr(llm, "backend_info", {"kind": "mock"})})
        identity = {k: v for k, v in spec.items() if k != "created_utc"}
        cohort = stable_hash(identity)[:20]
        spec["cohort_id"] = cohort
        spec["hardware"] = hardware()  # Memory availability varies; do not put it in the cohort hash.
        manifest_path = Path(cfg["paths"]["artifacts"]) / "results/manifests" / f"{family}-{cohort}.json"
        previous_systems = json.loads(manifest_path.read_text()).get("systems", []) if manifest_path.exists() else []
        spec["systems"] = sorted(set(systems).union(previous_systems))
        write_json(manifest_path, spec)
        runner = ResearchSystems(llm, cfg)
        if "guard" in systems:
            runner.guard_detector(load=True)  # Fail now, not after the other systems, if C2's detector cannot start.
        saved = 0
        try:
            for system in systems:
                path = Path(cfg["paths"]["artifacts"]) / "results" / system / family / f"{cohort}.jsonl"
                existing = {r["example_id"]: r for r in read_jsonl(path, tolerate_partial=True)}
                for i, ex in enumerate(examples):
                    old = existing.get(ex["id"])
                    if old and not args.no_cache and (old["status"] in {"ok", "excluded", "invalid"} or not args.retry_errors):
                        continue
                    check_run_deadline()
                    common = {"cohort_id": cohort, "model": family, "system": system,
                              "example_id": ex["id"], "dataset_version": ex.get("dataset_version"), "task": ex["task"]}
                    if ex["eligibility"] != "eligible":
                        output = {**common, "status": ex["eligibility"],
                                  "exclusion_reasons": ex.get("exclusion_reasons", [ex.get("error")])}
                    else:
                        started = time.perf_counter()
                        public = inference_input(ex, expose_task=expose_task)
                        try:
                            retrieval_trace = {}
                            # A predicted question type may steer retrieval; the prompt input never carries it.
                            search_input, task_route = public, None
                            if task_predictions is not None:
                                search_input, task_route = retrieval_input(
                                    public, task_predictions[ex["id"]], min_task_confidence)
                            source_route = None
                            if source_predictions is not None:
                                search_input, source_route = source_retrieval_input(
                                    public, search_input, source_predictions[ex["id"]], min_source_confidence,
                                    source_policy)
                            documents = retriever.search(public["question"], search_input, trace=retrieval_trace)
                            if cutoff := retrieval_trace.get("extended_cutoff"):
                                public["cutoff"] = cutoff
                            required_inputs = tuple(retrieval_trace.get("required_inputs", ()))
                            output = runner.run(system, public, documents, required_inputs=required_inputs)
                            # Count the shared initial retrieval as one for EVERY architecture.
                            output["retrieval_calls"] += 1
                            output["observed_latency_s"] = time.perf_counter() - started
                            output["initial_evidence"] = documents
                            if retrieval_trace:
                                output["retrieval_trace"] = retrieval_trace
                            output["context_status"] = "available" if documents else "empty"
                            if task_route is not None:
                                output["retrieval_task"] = task_route
                            if source_route is not None:
                                output["retrieval_source"] = source_route
                            output.update(common)
                        except RunDeadlineReached:
                            raise
                        except Exception as exc:
                            output = {**common, "status": "error", "error": f"{type(exc).__name__}: {exc}",
                                      "observed_latency_s": time.perf_counter() - started}
                    append_jsonl(path, output)
                    if output["status"] in {"ok", "excluded", "invalid"}:
                        saved += 1
                    print(f"{family}/{system} {i + 1}/{len(examples)} {ex['id']}: {output['status']}", flush=True)
                from collections import Counter
                latest = {r["example_id"]: r for r in read_jsonl(path, tolerate_partial=True)}
                receipts.append({"model": family, "system": system, "cohort_id": cohort, "results": str(path),
                                 "status_counts": dict(Counter(r["status"] for r in latest.values()))})
        except RunDeadlineReached as exc:
            if not saved:
                raise ValueError("Checkpoint deadline reached without new saved questions") from exc
            raise
        finally:
            llm.close()
    return {"runs": receipts, "systems": systems,
            "note": "Generation only; run evaluate separately after releasing model memory."}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        cfg = load_config(args.config, args.seed, args.output)
        seed_everything(cfg["project"]["seed"])
        if args.command == "inspect":
            from models import discover_checkpoints, hardware
            result = {"model_root": cfg["paths"]["models"], "hardware": hardware(),
                      "checkpoints": discover_checkpoints(cfg["paths"]["models"], cfg["models"]["discovery_depth"])}
        elif args.command == "prepare":
            from data import prepare_dataset
            result = prepare_dataset(cfg, args.download)
        elif args.command == "index":
            from retrieval import Retriever
            result = Retriever(cfg).build()
        elif args.command in {"run", "smoke"}:
            result = run_experiments(cfg, args)
            if args.command == "smoke":
                from evaluation import evaluate
                result["evaluated_rows"] = len(evaluate(cfg, args.model))
                result["note"] = "Smoke generation and scoring finished; inspect status_counts and unavailable measurements."
        elif args.command == "evaluate":
            from evaluation import evaluate
            rows = evaluate(cfg, args.model, args.human_labels)
            result = {"evaluated_rows": len(rows), "summaries": str(Path(cfg["paths"]["artifacts"]) / "results/summaries")}
        else:
            from evaluation import report
            result = report(cfg, args.model)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    except RunDeadlineReached as exc:
        print(f"{exc}. Saved progress is ready to resume.", file=sys.stderr, flush=True)
        return 75
    except (ValueError, FileNotFoundError, ImportError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

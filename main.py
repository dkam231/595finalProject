"""One CLI. No commands run on import. Download requires prepare --download."""
from __future__ import annotations

import argparse
import json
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
            sub.add_argument("--system", choices=["baseline", "multiagent", "all"], default="all")
            sub.add_argument("--limit", type=int, help="Fixed seeded subset, including explicit exclusions")
            sub.add_argument("--no-cache", action="store_true", help="Bypass generation caches and result resumption")
            sub.add_argument("--retry-errors", action="store_true", help="Retry failed/unavailable rows on resume")
        if command == "prepare":
            sub.add_argument("--download", action="store_true", help="Explicitly download official benchmark JSON files")
        if command == "evaluate":
            sub.add_argument("--human-labels", type=Path, help="Genuine completed review CSV; never generated labels")
    return p


def run_experiments(cfg: dict, args: argparse.Namespace) -> dict:
    from data import inference_input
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
    retriever = Retriever(cfg)
    index = retriever.build()
    families = cfg["models"]["enabled"] if args.model == "all" else [args.model]
    systems = ["baseline", "multiagent"] if args.system == "all" else [args.system]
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
                        public = inference_input(ex)
                        if cfg["experiments"].get("hide_task", False):
                            public.pop("task", None)
                        try:
                            retrieval_trace = {}
                            documents = retriever.search(public["question"], public, trace=retrieval_trace)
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
    return {"runs": receipts, "note": "Generation only; run evaluate separately after releasing model memory."}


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

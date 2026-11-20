"""
Configuration 1: single-agent baseline.

Every model answers every question of the subset, using all of the question's
(oracle) contexts. One record per question, in the shared format of records.py:

    outputs/results/baseline/<model>/<cohort_id>.jsonl

    python run_baseline.py                                  # all models, default subset
    python run_baseline.py --subset subsets/all_text.json   # all 5,255 text questions
    python run_baseline.py --models qwen3.5:4b              # one model
    python run_baseline.py --limit 3                        # quick test on 3 questions
    python run_baseline.py --per-type 4                     # pilot: first 4 of each type

The run can be stopped at any time. Running it again skips questions that already
have an answer; a question that failed (status "error") is retried.
"""
import argparse
import subprocess
import time

from answer_format import ANSWER_SCHEMA
from data import SUBSET_PATH, build_contexts, load_corpus, load_subset
from models import MODELS, OPTIONS, generate
from prompts import HEADER_PARENS, JSON_OUTPUT, PROMPT_VERSION, single_agent_input
from records import (RESULTS_ROOT, append, build_record, cohort_id, error_record,
                     evidence_from, generation_record, load_done, results_path)

SYSTEM = "baseline"

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=MODELS)
parser.add_argument("--subset", default=str(SUBSET_PATH))
parser.add_argument("--out-dir", default=str(RESULTS_ROOT),
                    help="results root; files go to <out-dir>/baseline/<model>/<cohort>.jsonl")
parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
parser.add_argument("--per-type", type=int, default=None,
                    help="only the first N questions of each question type (for mixed pilots)")
args = parser.parse_args()

items = load_subset(args.subset)
if args.per_type:
    seen = {}
    items = [it for it in items
             if seen.setdefault(it["type"], 0) < args.per_type
             and not seen.__setitem__(it["type"], seen[it["type"]] + 1)]
items = items[:args.limit]
load_corpus()        # load once now, so it is not counted in the first question's latency
num_ctx = OPTIONS["num_ctx"]

for model in args.models:
    cohort = cohort_id(args.subset, model)          # includes the model's Ollama digest
    out_path = results_path(args.out_dir, SYSTEM, model, cohort)
    done = load_done(out_path, PROMPT_VERSION)
    todo = [it for it in items if it["uuid"] not in done]
    print(f"\n=== {model} (prompt {PROMPT_VERSION}): {len(done)} done, {len(todo)} to go -> {out_path}")

    # Warm-up: load the model into GPU memory first, so the first recorded
    # question doesn't include model loading time in its latency.
    if todo:
        generate(model, "Hello", options={"num_predict": 1})

    failed = 0
    for i, item in enumerate(todo, 1):
        started = time.perf_counter()
        prompt, ctx_info = single_agent_input(item["question"], build_contexts(item), num_ctx)
        shown = ctx_info.pop("contexts")                     # contexts as the model saw them
        try:
            r = generate(model, prompt, schema=ANSWER_SCHEMA if JSON_OUTPUT else None)
        except Exception as e:                               # recorded; retried next run
            failed += 1
            append(out_path, error_record(system=SYSTEM, model=model, item=item, cohort=cohort,
                                          prompt_version=PROMPT_VERSION, error=e,
                                          observed_latency_s=time.perf_counter() - started))
            print(f"[{i}/{len(todo)}] ERROR {item['uuid']}: {e}")
            continue

        gen = generation_record(r, prompt, [c["source_id"] for c in shown], role="single")
        record = build_record(system=SYSTEM, model=model, item=item, cohort=cohort,
                              prompt_version=PROMPT_VERSION, final=gen, generations=[gen],
                              evidence=evidence_from(shown, HEADER_PARENS), extra={"ctx_info": ctx_info},
                              observed_latency_s=time.perf_counter() - started)
        append(out_path, record)

        warn = "  WARNING: prompt truncated by Ollama" if gen["truncated"] else ""
        if ctx_info.get("context_cut"):
            warn += (f"  (context shortened to {ctx_info['context_chars_kept']}"
                     f"/{ctx_info['context_chars_original']} chars)")
        if gen["parsed_answer"]["parse_status"] != "json":
            warn += f"  WARNING: {gen['parsed_answer']['parse_status']}"
        print(f"[{i}/{len(todo)}] {item['type']:16s} {r['latency_s']:6.2f}s "
              f"{r['prompt_tokens']}+{r['output_tokens']} tok{warn}")

    print(f"{model}: finished, {failed} failed" + (" (run again to retry)" if failed else ""))
    # Unload the model so the next one gets the whole GPU (otherwise Ollama keeps
    # it loaded for 5 minutes and the next model may spill onto the CPU).
    subprocess.run(["ollama", "stop", model], capture_output=True)

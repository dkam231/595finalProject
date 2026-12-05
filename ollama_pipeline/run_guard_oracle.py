"""
Configuration 2: single agent + LettuceDetect guard with re-prompting.

For each question:
  attempt 1   reused from Config 1 (same prompt, model, seed and settings), so Config 1
              and Config 2 start from the identical answer and any difference comes
              from the guard. Its generation tokens and time are copied from Config 1.
  detect      LettuceDetect checks answer + explanation against the evidence the model saw,
              after writing numbers and dates in one canonical form on both sides
              (normalize.py), so "$683 million" matches "683000000".
  retry       if flagged (or the answer is empty), re-prompt with the previous answer and
              the unsupported spans (prompts.GUARD_REPROMPT_R1), at most --max-retries times;
              stop at the first attempt that passes.
  final       the retry that passed; if none passed, attempt 1 (= the Config 1 answer).
              A noisy detector therefore never replaces an answer with one that is
              also flagged.

Config 1 must be run first on the same subset with the same settings (same cohort_id):

    python run_baseline.py --subset subsets/baseline_subset.json
    python run_guard_oracle.py    --subset subsets/baseline_subset.json

Output, in the shared format of records.py:

    outputs/results/guard/<model>/<cohort_id>.jsonl

The run can be stopped at any time; running it again continues where it stopped.
"""
import argparse
import copy
import subprocess
import time

from answer_format import ANSWER_SCHEMA, claim_text
from data import SUBSET_PATH, build_contexts, load_corpus, load_subset
from guard import DETECTOR_MODEL, MIN_CONFIDENCE, detect, get_detector
from normalize import NORMALIZE_VERSION
from models import MODELS, OPTIONS, generate
from prompts import (HEADER_PARENS, PROMPT_VERSION, REPROMPT_VERSION, guard_feedback,
                     guard_reprompt_input)
from records import (RESULTS_ROOT, append, build_record, cohort_id, error_record,
                     evidence_from, generation_record, load_done, read_records, results_path)

SYSTEM = "guard"
FINAL_POLICY = "passing_retry_else_first"   # a retry is used only if it passes detection

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=MODELS)
parser.add_argument("--subset", default=str(SUBSET_PATH))
parser.add_argument("--out-dir", default=str(RESULTS_ROOT),
                    help="results root; files go to <out-dir>/guard/<model>/<cohort>.jsonl")
parser.add_argument("--baseline-dir", default=None,
                    help="results root of the Config 1 run to reuse (default: same as --out-dir)")
parser.add_argument("--max-retries", type=int, default=2, help="re-prompts per question (default 2)")
parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE)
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
num_ctx = OPTIONS["num_ctx"]
baseline_root = args.baseline_dir or args.out_dir

GUARD_SETTINGS = {"detector": DETECTOR_MODEL, "min_confidence": args.min_confidence,
                  "max_retries": args.max_retries, "reprompt_version": REPROMPT_VERSION,
                  "final_policy": FINAL_POLICY, "attempt_1": "reused_from_baseline",
                  "normalize": NORMALIZE_VERSION}

load_corpus()          # load once now, so it is not counted in the first question's latency
get_detector()         # load LettuceDetect on the GPU (with its warm-up) before timing anything


def check_settings(path) -> None:
    """Refuse to mix guard settings (retries, threshold, re-prompt) in one results file."""
    for r in read_records(path):
        if r.get("status") == "ok" and {k: r["guard"].get(k) for k in GUARD_SETTINGS} != GUARD_SETTINGS:
            raise SystemExit(f"{path} has answers made with other guard settings "
                             f"({ {k: r['guard'].get(k) for k in GUARD_SETTINGS} }). "
                             f"Use another --out-dir.")


def run_detection(evidence: list[dict], question: str, gen: dict) -> dict:
    claim = claim_text(gen["parsed_answer"])
    d = detect(evidence, question, claim, min_confidence=args.min_confidence, normalize=True)
    d["empty_answer"] = not claim.strip()
    d["needs_retry"] = d["flagged"] or d["empty_answer"]
    return d


def answer_question(model: str, item: dict, base: dict) -> tuple[dict, float]:
    """Returns (record fields for build_record, seconds spent here)."""
    started = time.perf_counter()
    question = item["question"]

    # Attempt 1: Config 1's answer, unchanged.
    gen = copy.deepcopy(base["final"])
    gen.update(role="attempt_1", reused_from_baseline=True, ctx_info=base.get("ctx_info"))
    evidence = base["evidence"]
    gen["detection"] = run_detection(evidence, question, gen)
    generations = [gen]

    # Retries, each built from the latest attempt.
    while generations[-1]["detection"]["needs_retry"] and len(generations) <= args.max_retries:
        prev = generations[-1]
        feedback = guard_feedback(prev, prev["detection"])
        prompt, ctx_info = guard_reprompt_input(question, build_contexts(item), feedback, num_ctx)
        shown = ctx_info.pop("contexts")
        r = generate(model, prompt, schema=ANSWER_SCHEMA)
        gen = generation_record(r, prompt, [c["source_id"] for c in shown],
                                role=f"attempt_{len(generations) + 1}")
        gen["ctx_info"] = ctx_info
        gen["evidence"] = evidence_from(shown, HEADER_PARENS)     # dropped below unless final
        gen["detection"] = run_detection(gen["evidence"], question, gen)
        generations.append(gen)

    # FINAL_POLICY: the loop stops at the first passing attempt, so the last attempt
    # is final if it passed; otherwise keep attempt 1 (the Config 1 answer).
    passed = not generations[-1]["detection"]["needs_retry"]
    final_idx = len(generations) - 1 if passed else 0
    final = generations[final_idx]
    final_evidence = final.get("evidence", evidence)
    for g in generations:                         # keep only the final attempt's evidence
        g.pop("evidence", None)
    guard_info = {
        **GUARD_SETTINGS,
        "attempts": len(generations),
        "final_attempt": final_idx + 1,
        "retried": len(generations) > 1,
        "answer_changed": final_idx > 0,
        "flagged_first": generations[0]["detection"]["needs_retry"],
        "flagged_final": final["detection"]["needs_retry"],
        "stop_reason": "passed" if passed else "max_retries",
        "detection_latency_s": round(sum(g["detection"]["latency_s"] for g in generations), 3),
    }
    fields = {"final": final, "generations": generations, "evidence": final_evidence,
              "extra": {"ctx_info": final.get("ctx_info"), "guard": guard_info}}
    return fields, time.perf_counter() - started


for model in args.models:
    cohort = cohort_id(args.subset, model)          # includes the model's Ollama digest
    base_path = results_path(baseline_root, "baseline", model, cohort)
    baseline = {r["example_id"]: r for r in read_records(base_path) if r["status"] == "ok"}
    versions = {r.get("prompt_version") for r in baseline.values()}
    if versions - {PROMPT_VERSION}:
        raise SystemExit(f"{base_path} was made with prompt {sorted(map(str, versions))}, "
                         f"but prompts.py is {PROMPT_VERSION}.")

    out_path = results_path(args.out_dir, SYSTEM, model, cohort)
    check_settings(out_path)
    done = load_done(out_path, PROMPT_VERSION)
    todo = [it for it in items if it["uuid"] not in done]
    missing = [it for it in todo if it["uuid"] not in baseline]
    todo = [it for it in todo if it["uuid"] in baseline]
    print(f"\n=== {model} (prompt {PROMPT_VERSION}, re-prompt {REPROMPT_VERSION}, "
          f"max {args.max_retries} retries): {len(done)} done, {len(todo)} to go -> {out_path}")
    if missing:
        print(f"  {len(missing)} question(s) have no successful Config 1 answer in {base_path}; "
              f"skipped. Run run_baseline.py on the same subset first.")

    if todo:
        generate(model, "Hello", options={"num_predict": 1})        # warm-up (load the model)
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
        print("  " + "\n  ".join(l for l in ps.splitlines() if l.startswith(("NAME", model))))
        print("  (PROCESSOR should be 100% GPU; LettuceDetect shares the GPU)")

    failed = retried = changed = still_flagged = 0
    for i, item in enumerate(todo, 1):
        base = baseline[item["uuid"]]
        try:
            fields, spent = answer_question(model, item, base)
        except Exception as e:                                       # recorded; retried next run
            failed += 1
            append(out_path, error_record(system=SYSTEM, model=model, item=item, cohort=cohort,
                                          prompt_version=PROMPT_VERSION, error=e,
                                          observed_latency_s=0.0))
            print(f"[{i}/{len(todo)}] ERROR {item['uuid']}: {e}")
            continue

        record = build_record(system=SYSTEM, model=model, item=item, cohort=cohort,
                              prompt_version=PROMPT_VERSION, final=fields["final"],
                              generations=fields["generations"], evidence=fields["evidence"],
                              extra=fields["extra"],
                              # Config 1's time for attempt 1 + detection and retries here
                              observed_latency_s=(base.get("observed_latency_s") or 0) + spent)
        append(out_path, record)

        g = fields["extra"]["guard"]
        retried += g["retried"]
        changed += g["answer_changed"]
        still_flagged += g["flagged_final"]
        trace = " -> ".join("flagged" if x["detection"]["needs_retry"] else "ok"
                            for x in fields["generations"])
        trace += f"  [final: attempt {g['final_attempt']}]"
        warn = "  WARNING: prompt truncated by Ollama" if record["truncated"] else ""
        print(f"[{i}/{len(todo)}] {item['type']:16s} {trace:58s} {spent:6.2f}s{warn}")

    print(f"{model}: finished; {retried} retried, {changed} answers replaced by a passing retry, "
          f"{still_flagged} kept attempt 1 still flagged, {failed} failed"
          + (" (run again to retry)" if failed else ""))
    subprocess.run(["ollama", "stop", model], capture_output=True)

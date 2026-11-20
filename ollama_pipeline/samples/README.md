# Sample results for evaluation

Real outputs of Config 1 (`baseline`) and Config 2 (`guard`), in the shared record format, so the
evaluation code can be written and tested before the final runs. **These are not experiment results.**

Field reference: [README section 7](../README.md#7-output-format).

## Contents

| Path | What |
|---|---|
| `results/<system>/<model>/<cohort_id>.jsonl` | 66 records, same layout as `outputs/results/`: 3 models x 2 configs x (10 questions from `baseline_subset` + 1 from `long_context`) |
| `record_baseline.pretty.json`, `record_guard.pretty.json` | One question (Qwen, ASML) in both configs, indented for reading. In Config 2 the first answer's explanation contradicted itself, was flagged, and the third attempt fixed it and passed |
| `read_results.py` | Loader for evaluation (standard library only): latest record per question, and `eval_view()` with prediction, claim, premise, gold and cost. `python samples/read_results.py [results root]` |

Made with prompt v5, re-prompt r1, normalization n1, `OPTIONS` as in `models.py`:

```
python run_baseline.py --per-type 2 --out-dir outputs/sample
python run_guard.py --per-type 2 --out-dir outputs/sample
python run_baseline.py --subset subsets/long_context.json --limit 1 --out-dir outputs/sample
python run_guard.py --subset subsets/long_context.json --limit 1 --out-dir outputs/sample
```

The `cohort_id`s are the same as the final runs on these subsets will have (`--per-type` selects
questions from the same subset file). Keep the sample out of `outputs/results` so it is never mixed in.

## Cases covered

- 3 models, all 5 question types, 2 cohorts per model (`baseline_subset-...`, `long_context-...`)
- refusals (`"insufficient evidence"`), including the long-context question for all models
- Config 2: flagged and retried; a retry that passed and became the final answer (8 questions);
  retries that never passed, so attempt 1 was kept
- long context: evidence shortened (`ctx_info.context_cut`, passages ending in `[truncated]`), detector
  input over 4K tokens (`detection.over_limit`)
- one question whose evidence differs between the two configs (see below)

Not in the sample: a failed question. It is written as

```json
{"cohort_id": "...", "system": "baseline", "model": "...", "model_digest": "...", "example_id": "...",
 "task": "...", "question": "...", "gold": [...], "status": "error",
 "error": "ResponseError: ...", "observed_latency_s": 0.0, "...": "other common fields"}
```

and has no `final`, `generations` or `evidence`. A later successful record for the same question
replaces it (latest wins).

## Notes for evaluation

- **Systems** are `baseline`, `guard` (Config 2) and later `multiagent`. The root `evaluation.py` only
  reads `baseline` and `multiagent`; add `guard`.
- **Pair** records by `(cohort_id, model, example_id)`. One cohort per model.
- **Prediction** = `final.parsed_answer.answer`; **claim for HHEM** = answer + explanation.
- **Premise for HHEM** = the record's own `evidence`, never the gold. Evidence can differ between
  configs for the same question: a Config 2 retry on a long question sees slightly shorter evidence
  (its prompt is longer). In the sample, the Qwen long-context question shows this. Merging evidence by
  ID across systems (as the root `evaluate()` does) overwrites one version with the other.
- **Long premises**: long-context questions have ~57K characters of evidence. Check how HHEM handles
  input of that length.
- **Gold** is a list (some questions have two gold answers); many are sentences, not values (e.g.
  `51000000 USD` vs. "Increased from 683 million USD to 734 million USD"). See `DISCUSSION.md` item 5.
- `retrieval_calls` is 0 and `cache_hits` is 0 (oracle evidence, no generation cache).
- **Cost** of Config 2 includes Config 1's first attempt: its `llm_calls`, tokens and
  `observed_latency_s` already add attempt 1 + detection + retries.

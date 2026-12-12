# Sample results for evaluation

Real outputs of Config 1 (`baseline`) and Config 2 (`guard`), in the shared record format, so the
evaluation code can be written and tested before the final runs. **These are not experiment results.**

Field reference: [ORACLE_PIPELINE section 7](../docs/ORACLE_PIPELINE.md#7-output-format).

## Contents

| Path | What |
|---|---|
| `results/<system>/<model>/<cohort_id>.jsonl` | 66 records, same layout as `outputs/results/`: 3 models x 2 configs x (10 questions from `baseline_subset` + 1 from `long_context`) |
| `record_baseline.pretty.json`, `record_guard.pretty.json` | One question (Qwen, ASML) in both configs, indented for reading. In Config 2 the first answer's explanation contradicted itself, was flagged, and the third attempt fixed it and passed |
| `read_results.py` | Loader for evaluation (standard library only): latest record per question, and `eval_view()` with prediction, claim, premise, gold and cost. `python samples/read_results.py [results root]` |

Made with prompt v5, re-prompt r1, normalization n1, `OPTIONS` as in `models.py`:

```
python run_baseline.py --per-type 2 --out-dir outputs/sample
python run_guard_oracle.py --per-type 2 --out-dir outputs/sample
python run_baseline.py --subset subsets/long_context.json --limit 1 --out-dir outputs/sample
python run_guard_oracle.py --subset subsets/long_context.json --limit 1 --out-dir outputs/sample
```

The `cohort_id`s are the same as the final runs on these subsets will have (`--per-type` selects
questions from the same subset file). Keep the sample out of `outputs/results` so it is never mixed in.

## Fields evaluation needs

Paths are into one record (one JSON line). Complete field list: [ORACLE_PIPELINE section 7](../docs/ORACLE_PIPELINE.md#7-output-format).

| Purpose | Field | Notes |
|---|---|---|
| Pair configs on the same question | `cohort_id`, `model`, `example_id` | `example_id` = QA.json `uuid`; one cohort per model (includes the model's Ollama digest) |
| Which config | `system` | `baseline` (Config 1), `guard` (Config 2), later `multiagent` (Config 3) |
| Question type | `task`, `subtask` | `task` = FinTMMBench type (FinancialTable, StockPrice, ...) |
| Completed or failed | `status` | `ok` or `error`; `error` records have no `final`, `generations`, `evidence` |
| Answer to score | `final.parsed_answer.answer` | e.g. `"Q2 2022 and Q3 2022"`, `"51000000 USD"`, `"insufficient evidence"` |
| Text for HHEM | `final.parsed_answer.answer` + `" "` + `final.parsed_answer.explanation` | same as the root `claim_text` |
| Premise for HHEM | `evidence[].id`, `evidence[].text` | what the final answer was based on, as the model saw it; join as `"[id] text"` (`read_results.premise`) |
| Gold answers | `gold[].answer` (`gold[].explanation`) | a list; any gold answer can match. Never shown to a model |
| Refusal | `final.parsed_answer.answer` contains `insufficient evidence` | |
| Answer format problems | `final.parsed_answer.parse_status` | `json` / `plain_text` / `unfinished_reasoning` / `empty` |
| Citation errors | `invalid_citations` | cited evidence IDs that match no evidence shown |
| Cost: calls and tokens | `llm_calls`, `input_tokens`, `output_tokens` | summed over all calls for the question |
| Cost: time | `observed_latency_s` (`generation_latency_s` = LLM time only) | Config 2 includes Config 1's first attempt, detection and retries |
| Long evidence | `ctx_info.context_cut`, `ctx_info.context_chars_kept` | evidence was shortened to fit `num_ctx` |
| Config 2 outcome | `guard.attempts`, `guard.final_attempt`, `guard.answer_changed`, `guard.flagged_first`, `guard.flagged_final`, `guard.stop_reason`, `guard.detection_latency_s` | `answer_changed` = the final answer is a retry, not attempt 1 |
| Run settings (for the report) | `prompt_version`, `options`, `model_digest`, `dataset_version`, `evidence_mode`, `backend`; Config 2: `guard.reprompt_version`, `guard.normalize`, `guard.max_retries`, `guard.min_confidence` | constant within a cohort file |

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

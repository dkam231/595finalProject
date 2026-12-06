# FinTMMBench run history

Recorded November 28, 2026. C1 is the single-call baseline. C3 uses three source specialists and a final aggregator. A full run has 4,439 eligible questions out of 5,676 records.

Confirmed accuracy is the share of saved eligible questions that the current deterministic grader marked correct. Truncations, abstentions, and answers awaiting judgment stay in the denominator. Partial runs and pilots cover different samples. The numbers document each run and cannot isolate the effect of a single change.

## Numbered runs

| Run | Model and system | Confirmed accuracy | Settings and outcome |
|---|---|---:|---|
| `run_0001` | C1, all three requested | — | Initial 8,192-token context and 1,024 output cap. GGUF GPU preflight failed before generation. |
| `run_0002` | Qwen C1 | 0.07% (1 / 1,367) | Interrupted baseline with the 1,024-token cap. 1,355 generations hit the cap. |
| `run_0003` | Qwen C1 | 0.02% (1 / 4,439) | Full lexical baseline, top 4, 8,192 context, 1,024 output cap. Qwen hit the cap on 4,405 questions. |
| `run_0003` | Phi C1 | 2.57% (114 / 4,439) | Same full lexical baseline. Phi hit the cap on 1,979 questions. |
| `run_0003` | Llama C1 | 3.36% (149 / 4,439) | Same full lexical baseline. Llama abstained on 3,314 questions. |
| `run_0004` | Qwen C3 | — | First C3 pilot, 8,192 context, 4,096 output cap, automatic retrieval selection. The run failed before saving answers. |
| `run_0005` | Qwen C3 | 0% (0 / 8) | Switched to lexical retrieval at 8,192 context and a 4,096 cap. All eight eligible attempts returned runtime errors. |
| `run_0006` | Qwen C3 | 12.5% (1 / 8) | Completed the lexical C3 pilot at 8,192 context and a 4,096 output cap. Five outputs hit the cap. |
| `run_0007` | Qwen C1 | 20.0% (3 / 15) | Raised context to 32,768 with `auto` output, which uses the remaining context. The run stopped after 15 eligible attempts. |
| `run_0008` | Qwen C1 | 5.41% (2 / 37) | Grouped GPU baseline with lexical retrieval, 32,768 context, and `auto` output. The Qwen worker stopped before completion. |
| `run_0008` | Phi C1 | 2.25% (4 / 178) | Same grouped baseline. The Phi worker stopped before completion. The Llama worker has zero saved answers. |

The original `run_0003` report used exact match. It recorded Qwen at 0.05% (2 / 4,439), Phi at 1.10% (49 / 4,439), and Llama at 2.21% (98 / 4,439). The table uses scores recalculated from saved answers with the current grader. [Original baseline report](artifacts/runs/run_0003/results/summaries/summary-all.csv)

## Retrieval and generation pilots

Cells show confirmed correct / eligible. Each pilot used eight eligible questions from a ten-record selection.

| Run | Change | Qwen C1 / C3 | Phi C1 / C3 | Llama C1 / C3 |
|---|---|---|---|---|
| `multiagent-array-66907791` | Lexical C3 with 131,072 context and 8,192-token caps for specialists and aggregator. | — / 3 of 8 | — / 3 of 8 | — / 3 of 8 |
| `bm25-pilot-sTvvFR` | BM25 changed ranking and evidence selection. Routed by source, date, company, and metric, with a 30-candidate shortlist, up to 12 passages, and a 12,000-character evidence budget. | 3 of 8 / 4 of 8 | 4 of 8 / 4 of 8 | 3 of 8 / 3 of 8 |
| `r2-pilot-nG3i2q` | Generic stock-price questions admitted open, high, low, and close rows. Explicit closing-price questions kept the close field. | 3 of 8 / 3 of 8 | 4 of 8 / 5 of 8 | 3 of 8 / 3 of 8 |
| `focused-pilot-ph29Rt` | Reserved evidence for required company, metric, and period combinations. Sent the relevant table fields and short company-focused news excerpts. | 4 of 8 / 4 of 8 | 5 of 8 / 4 of 8 | 3 of 8 / 3 of 8 |

Three questions in the original pilot were flagged for benchmark defects. The table keeps those questions in the published denominators. [Benchmark item flags](annotations/item_flags.json)

## Prompt pilots

The later prompt pilots used a separate ten-question sample. These are the confirmed counts in their saved grading summaries.

| Run and variant | Qwen C1 / C3 | Phi C1 / C3 | Llama C1 / C3 |
|---|---|---|---|
| `llama-prompt-pilot-ur0YvJ`, control | — | — | 1 of 10 / 0 of 10 |
| `llama-prompt-pilot-ur0YvJ`, evidence check | — | — | 1 of 10 / 0 of 10 |
| `llama-prompt-pilot-ur0YvJ`, news guidance | — | — | 1 of 10 / 1 of 10 |
| `llama-forced-answer-NkDgok`, forced final answer | — | — | 1 of 10 / 0 of 10 |
| `all-models-forced-answer-2iSqhD`, forced final answer | 3 of 10 / 3 of 10 | 5 of 10 / 2 of 10 | 1 of 10 / 0 of 10 |

The forced-answer variants asked the final model to give its best answer when evidence was incomplete. The evidence-check and news-guidance variants tested instructions before forcing an answer. [Llama prompt pilot C3 scores](artifacts/runs/llama-prompt-pilot-ur0YvJ/multiagent/summary.json)

## Current full comparison

`routing-full-bw4trdi4` uses the focused pilot’s prepared data, 131,072-token context, 8,192-token generation caps, and BM25 with a 30-candidate shortlist, 12 passages, and a 12,000-character evidence budget. The frozen configuration uses the standard prompts and disables rule-based answers, verified findings, news guidance, and forced answers. [Frozen settings](artifacts/runs/routing-full-bw4trdi4/source/config.yaml)

The full comparison enables these retrieval changes:

1. Expand derived metrics into their required financial inputs, including working capital, ROE, ROA, book value per share, and leverage.
2. Match metric-name variants such as buybacks, debt, and plural forms. Admit related dividend and continuing-operations rows.
3. Retrieve quarters individually for explicit quarter-by-quarter questions.
4. Recognize spelled-out quarter and half-year phrases.
5. Extend the financial cutoff through the end of the referenced year when the question explicitly asks about subsequent quarters or the rest of that year.

It also uses the earlier fixes for selecting the latest eligible report on or before a requested date and retaining extra evidence when a source is missing a required candidate. In the seed-597 retrieval replay, the combined changes retrieved every benchmark-cited passage for 141 of 200 questions, up from 139 of 200. The FinancialTable subset went from 19 of 40 to 21 of 40. The replay measured evidence retrieval. [Replay summary](artifacts/runs/routing-full-bw4trdi4/validation/summary.csv)

The current GPU jobs save C1 and C3 together for each model so the evaluator can pair by question ID. [Job IDs and run locations](artifacts/runs/routing-full-bw4trdi4/jobs.json)

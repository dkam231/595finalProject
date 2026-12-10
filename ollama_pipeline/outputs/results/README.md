# Results: early Config 1 and Config 2 runs (oracle evidence, 100-question subset + 10 long-context questions)

> **The final results are in [C2_FULL_RUN.md](C2_FULL_RUN.md):** C2 on the team's final C1 baseline
> (`calcrules-full-SjCv7juX`, retrieved evidence, llama-server), all 4,439 eligible questions per
> model, graded with the team's graders. This file documents the earlier runs with oracle evidence
> and Ollama, which were used to develop Config 2; their settings (prompt v5, re-prompt r1,
> normalization n1) differ from the final run's.

Run notes for the evaluation. They describe **what was run and how Config 2 behaved**; accuracy and hallucination rates are left to the evaluation (manual review + HHEM-2.1-Open). Field reference: [README section 7](../../README.md#7-output-format); loader: [`samples/read_results.py`](../../samples/read_results.py).

## 1. What was run

- **Date / machine:** 2026-12-01, laptop with an 8 GB NVIDIA GPU, Ollama, one model at a time.
- **Prompt** v5; **Config 2:** at most 2 retries, `min_confidence` 0.5, re-prompt r1, number/date normalization n1, final policy `passing_retry_else_first`, attempt 1 reused from Config 1.
- **Options:** `temperature 0.7, top_p 0.8, top_k 20, seed 42, num_ctx 20480, num_predict 1024`; `think=False` for Qwen. Evidence: oracle (gold sources), shortened to fit `num_ctx`.

| Model | Ollama digest | Cohort: 100-question subset | Cohort: long context |
| --- | --- | --- | --- |
| `qwen3.5:4b` | `d8b0f5e9760c` | `baseline_subset-bef39469` | `long_context-1c754280` |
| `phi4-mini:3.8b` | `78fad5d182a7` | `baseline_subset-cb5f65c4` | `long_context-8fe35900` |
| `llama3.2:3b` | `a80c4f17acd5` | `baseline_subset-4f819829` | `long_context-7eaeb00e` |

Files: `outputs/results/{baseline,guard}/<model>/<cohort_id>.jsonl`. Commands (inside `ollama_pipeline`):

```
python run_baseline.py && python run_guard_oracle.py
python run_baseline.py --subset subsets/long_context.json && python run_guard_oracle.py --subset subsets/long_context.json
```

## 2. Run status

- **All 330 questions x 2 configs completed** (`status: ok`): 100 + 10 per model.
- **Phi: 4 Config 1 failures, retried.** Four NewsEvent questions failed at 19:41 (Ollama: *"model runner has unexpectedly stopped, this may be due to resource limitations"*); a second run answered only those 4. The Phi Config 1 file therefore has 104 lines: 4 `error` records followed by their successful records. **Read the latest record per question** (the root `load_results` and `read_results.py` do). The error records are kept on purpose (failures are reportable).
- **Pairing:** every Config 2 record has its Config 1 record in the same cohort, and Config 2's attempt 1 equals the Config 1 answer for all 330 questions.
- No answer failed JSON parsing; no prompt was truncated by Ollama; all 10 long-context questions had their evidence shortened (`ctx_info.context_cut`).

## 3. Config 1 (100-question subset)

| Model | Refusals (`insufficient evidence`) | Answers with an invalid citation | Mean time per question (s) | Mean tokens in / out |
| --- | --- | --- | --- | --- |
| `qwen3.5:4b` | 47 | 2 | 3.58 | 1866 / 160 |
| `phi4-mini:3.8b` | 51 | 3 | 1.99 | 1659 / 113 |
| `llama3.2:3b` | 27 | 8 | 1.72 | 1701 / 121 |

Refusals by question type:

| Model | FinancialTable | MultiPriceTable | StockPrice | NewsEvent | NewsSentiment |
| --- | --- | --- | --- | --- | --- |
| `qwen3.5:4b` | 8 | 14 | 16 | 3 | 6 |
| `phi4-mini:3.8b` | 8 | 16 | 15 | 2 | 10 |
| `llama3.2:3b` | 1 | 7 | 8 | 2 | 9 |

Refusals concentrate on StockPrice and MultiPriceTable, where many questions lack the needed data in their own sources (`DISCUSSION.md` item 4); many refusals are therefore expected to be correct. Manual review should separate correct refusals from missed answers.

## 4. Config 2 behaviour

### 100-question subset

| Model | Flagged at attempt 1 | Questions with 1 / 2 / 3 attempts | Final answer is a retry | Kept attempt 1, still flagged | Answer text changed | Answer→refusal / refusal→answer | LLM calls per question | Mean time C1 → C2 (s) | Mean input tokens C1 → C2 | Detection time per question (s) | Detector input over 4K tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:4b` | 42/100 | 58 / 10 / 32 | 18 | 24 | 4 | 1 / 0 | 1.74 | 3.58 → 5.95 | 1866 → 3531 | 0.25 | 12 |
| `phi4-mini:3.8b` | 43/100 | 57 / 10 / 33 | 14 | 29 | 4 | 0 / 2 | 1.76 | 1.99 → 3.48 | 1659 → 3169 | 0.24 | 12 |
| `llama3.2:3b` | 52/100 | 48 / 10 / 42 | 13 | 39 | 5 | 0 / 1 | 1.94 | 1.72 → 3.42 | 1701 → 3553 | 0.29 | 12 |

### 10 long-context questions

| Model | Flagged at attempt 1 | Questions with 1 / 2 / 3 attempts | Final answer is a retry | Kept attempt 1, still flagged | Answer text changed | Answer→refusal / refusal→answer | LLM calls per question | Mean time C1 → C2 (s) | Mean input tokens C1 → C2 | Detection time per question (s) | Detector input over 4K tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:4b` | 9/10 | 1 / 3 / 6 | 3 | 6 | 0 | 0 / 0 | 2.50 | 6.32 → 18.63 | 14740 → 37066 | 2.75 | 10 |
| `phi4-mini:3.8b` | 6/10 | 4 / 1 / 5 | 1 | 5 | 1 | 1 / 0 | 2.10 | 6.66 → 15.83 | 13599 → 29247 | 2.32 | 10 |
| `llama3.2:3b` | 7/10 | 3 / 1 / 6 | 1 | 6 | 0 | 0 / 0 | 2.30 | 5.52 → 14.01 | 13832 → 32338 | 2.70 | 10 |

Reading the table:

- **"Final answer is a retry"** counts questions where a retry passed detection and replaced attempt 1 (`guard.answer_changed`). In most of them only the explanation changed; the **answer text** changed for 13 of 300 subset questions and 1 of 30 long-context questions (section 5).
- **Cost:** Config 2 makes about 1.7–1.9 LLM calls per question on the subset (2.1–2.5 on long context) and roughly doubles input tokens; time per question is 1.7–2x Config 1's on the subset and 2.4–3x on long context. Detection itself is small (about 0.25 s per question; about 2.5 s on long context, where the detector chunks inputs over 4K tokens).
- **Refusals:** on the subset, 57 refusals were flagged at attempt 1 (their explanations say the evidence lacks something, which LettuceDetect cannot verify). Their retries used 92 of the 244 extra generations (38%), and 3 of them became an answer. Skipping retries for refusals (`DISCUSSION.md` item 3) would save most of this cost.
- **Computed values** (differences, ratios) are still flagged after normalization, so these questions use both retries and keep attempt 1 ("Kept attempt 1, still flagged").

## 5. Every question whose answer text changed in Config 2

For manual review. Correctness is for the evaluation to judge; two cases are clear from the gold answer.

| Model | Set | Type | Question | Config 1 answer | Config 2 answer | Gold (first) | example_id | Final attempt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:4b` | subset | FinancialTable | During which quarters did ASML Holding's longTermInvestments show growth above 950000000 E… | Q2 2022 and Q3 2022 | Q1 2022, Q2 2022, and Q3 2022 | Q2 2022 and Q3 2022 | `9c014dc49e8d` | 3 |
| `qwen3.5:4b` | subset | FinancialTable | How has Apple Inc.'s total shareholder equity changed from Q1 2022 to Q2 2022 and what imp… | $9,292,000,000 decrease | -$9,292,000,000 | The total shareholder equity of Apple Inc. decreased from 67399000000  | `a8ae597d5a04` | 3 |
| `qwen3.5:4b` | subset | MultiPriceTable | How do the price-to-sales ratios of Datadog and Lam Research compare, considering their re… | Datadog's price-to-sales ratio is approximately 24 times hig | insufficient evidence | Datadog has a much lower price-to-sales ratio than Lam Research. | `b54179944ace` | 3 |
| `qwen3.5:4b` | subset | NewsSentiment | What aspects of DexCom have been covered in the news between 2022-05-24 and 2022-10-27, Ri… | M&A, Stock | M&A, Stock, Product | M&A | `a6b3dbfbe619` | 2 |
| `phi4-mini:3.8b` | subset | FinancialTable | How has Airbnb's Current Ratio changed from March 31, 2022, to December 31, 2022, and what… | The Current Ratio for Airbnb (ABNB) as of December 31, 2022, | 1.85 | The Current Ratio dropped from 1.61 to 1.86. | `8774858d9375` | 3 |
| `phi4-mini:3.8b` | subset | FinancialTable | Which company among Cognizant, Electronic Arts, Monster Beverage, and NXP Semiconductors h… | insufficient evidence | Cognizant | Cognizant | `274cdeb42f96` | 2 |
| `phi4-mini:3.8b` | subset | FinancialTable | What is the trend in Amgen's shortTermInvestments from Q1 2022 to Q4 2022? | Increase from Q1 to Q3, slight decrease from Q3 to Q4, no ch | Increase from Q1 to Q4 | The trend in Amgen's shortTermInvestments increased from Q1 2022 to Q3 | `766b2b133160` | 3 |
| `phi4-mini:3.8b` | subset | StockPrice | How does the stock price of Biogen on November 2, 2022, reflect its market performance? | insufficient evidence | 277.88 USD | The stock price indicates stable market performance for Biogen on the  | `a44193149206` | 2 |
| `llama3.2:3b` | subset | FinancialTable | Which company had the highest current ratio as of the latest reporting quarter? | 4764897000 / 1001978000 = 4.7649 | 4764897000 / 1001978000 | Monster Beverage had the highest current ratio. | `9d8c82da1468` | 2 |
| `llama3.2:3b` | subset | MultiPriceTable | What would be the effect on the P/E ratio of O'Reilly Automotive if its EPS was increased … | 700.74 / 1.1 = 636.36 | 700.74 / 1.1 | The P/E ratio would increase to approximately 18.64. | `5b77044c8b1d` | 3 |
| `llama3.2:3b` | subset | MultiPriceTable | What stock price is needed for Marriott International to achieve a P/E ratio of 50.00 on 2… | 3991000000 / 50000 = 79800000 | That cannot be calculated with the provided evidence | 199.55 | `95c1dd8145bf` | 2 |
| `llama3.2:3b` | subset | MultiPriceTable | How do the P/B ratios of Autodesk and Roper Technologies compare, taking into account thei… | Autodesk: 4.48, Roper Technologies: 37.21 | ${849000000 / 188.07} / ${16037800000 / 430.34} | When comparing the P/B ratios of Autodesk and Roper Technologies, Auto | `c49bbc5f7272` | 3 |
| `llama3.2:3b` | subset | StockPrice | What factors could impact Onsemi's P/B ratio compared to Take-Two Interactive's on 2022-09… | insufficient evidence | Yes | Market perception, revenue growth, and future earnings forecasts signi | `1c3136ae8be8` | 3 |
| `phi4-mini:3.8b` | long | NewsEvent | What role did Onsemi play in discussions at legislative forums on April 6, 2022? | David Lawrence, CEO of Onsemi | insufficient evidence | Onsemi participated in discussions at various legislative and security | `fae61d51a5b3` | 2 |

Clear cases:

- **Worse:** Qwen, ASML long-term investments above 950 million EUR. Config 1 answered correctly ("Q2 2022 and Q3 2022"); a retry answered "Q1 2022, Q2 2022, and Q3 2022" and **passed detection**, because every number it quotes appears in the evidence. LettuceDetect checks support, not reasoning (Q1 was 940 million, below the threshold).
- **Better:** Phi, the comparison of Cognizant, Electronic Arts, Monster Beverage and NXP Semiconductors. Config 1 refused; the retry answered "Cognizant", which matches the gold answer.
- Several Llama changes only rewrite a formula (e.g. dropping "= 636.36"), leaving an answer without a final value.

## 6. Notes for the evaluation

- **Automatic exact match is not usable as an accuracy number.** The root `score_answer` (exact match or 1% numeric tolerance against each gold answer) gives only 14–22% correct per model, because most gold answers are sentences ("Monster Beverage had the highest current ratio.") and many questions ask for descriptions. On an earlier 18-question pilot (prompt v5), manual checks found 15, 14 and 6 correct for Qwen, Phi and Llama. Accuracy needs manual review or a more lenient matching rule.
- **HHEM premise:** use each record's own `evidence` (what that answer was based on). For long-context questions it is about 57K characters; check how HHEM handles that length. When Config 2's final answer is a retry on a long question, its evidence is slightly shorter than Config 1's (the retry prompt is longer).
- **Claim for HHEM** = answer + explanation. In Config 2 the explanation often changed even when the answer did not.
- **Invalid citations** (cited IDs that match no evidence) are rare: at most 11 answers per model.
- `gold` is a list; any gold answer can match.

## 7. Status since these runs

- **Full runs:** the final runs use the root pipeline instead of these oracle runs. Config 1 and
  Config 3 were run by teammates (`calcrules-full-SjCv7juX`); Config 2 was run on top of that
  Config 1 with `run_guard.py`. Results: [C2_FULL_RUN.md](C2_FULL_RUN.md).
- **Accuracy:** graded with the root `grading.py` (rules, Qwen judge, xVerify, consensus) instead of
  exact match (section 6).
- **Not done:** HHEM evidence support, manual review and answerability labels (`DISCUSSION.md` items 4
  and 5) were not run on these or on the final results.

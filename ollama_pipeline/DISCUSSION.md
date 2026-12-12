# Team Discussion Items (archived)

**Archived.** This was the team's agenda during development, and all of its items have been decided.
The final experiments ran on the root pipeline instead of the oracle pipeline discussed here: Config 1
and Config 3 by teammates, and Config 2 with `run_guard.py` ([README](README.md), results in
[RESULTS.md](RESULTS.md)). The oracle pipeline discussed here is in [docs/ORACLE_PIPELINE.md](docs/ORACLE_PIPELINE.md). The file is kept for the observations in items 4
(answerable questions and gold quality), 10 (LettuceDetect on our data) and 11 (oracle context vs.
retrieval).

## Agenda

### Already decided (for the record)

| Decision | Where |
|---|---|
| Long contexts are still given to the models (shortened to fit, see below); not handling them well is a limitation we report | `data.fit_contexts`, ORACLE_PIPELINE 8.2 |
| Runs: all 5,255 non-Chart questions, the 100-question subset, and 10 extra long-context questions | `subsets/` |
| Answers use the JSON format of the root code (`answer`, `explanation`, `evidence_ids`, `"insufficient evidence"`) | `answer_format.py` |

### Part 1: Must discuss at this meeting (in this order)

| # | Item | Decision needed |
|---|---|---|
| 1 | [Merge plan: one generation pipeline](#1-merge-plan-one-generation-pipeline) | Config 3 on Ollama + oracle evidence; oracle vs. retrieval; Phi variant; `deterministic_findings` |
| 2 | [Freeze prompt v5](#2-freeze-prompt-v5) | Use v5 for the final runs |
| 3 | [Config 2: remaining choices](#3-config-2-remaining-choices) | Skip retries for refusals; detector threshold; re-prompt text |
| 4 | [Answerable questions and gold quality](#4-answerable-questions-and-gold-quality) | Label or replace; who labels |
| 5 | [Evaluation on the shared records](#5-evaluation-on-the-shared-records) | Adapter owner; answer matching; HHEM check |

### Part 2: Decide soon (before the final Config 3 runs)

| # | Item | Decision needed |
|---|---|---|
| 6 | [Config 3 details](#6-config-3-details) | Agents without data; aggregator context budget |
| 7 | [Inference settings](#7-inference-settings) | Shared sampling; repeated seeds |
| 8 | [Context formatting](#8-context-formatting) | Sort by date; deduplicate |
| 9 | [Results in git](#9-results-in-git) | Commit full results or share them elsewhere |
| 9b | [Machine for the final runs](#9b-machine-for-the-final-runs) | One machine for all configs; whose |

### Part 3: For information

| # | Item |
|---|---|
| 10 | [LettuceDetect on our data](#10-lettucedetect-on-our-data) |
| 11 | [Oracle context vs. retrieval](#11-oracle-context-vs-retrieval) |
| 12 | [Latency and cost measurement](#12-latency-and-cost-measurement) |
| 13 | [Run plan and time estimates](#13-run-plan-and-time-estimates) |

---

## Background: the three configurations

All three configurations answer the same questions with the same three local models
(`qwen3.5:4b`, `phi4-mini:3.8b`, `llama3.2:3b`) run through Ollama.

- **Config 1: Single agent (baseline).** One model gets the question plus all of its contexts and answers directly.
- **Config 2: Single agent + guard.** Config 1's answer is checked by **LettuceDetect**; a flagged answer is re-prompted with the unsupported parts (at most 2 times). A retry replaces the answer only if it passes detection. The "post-hoc validation" approach.
- **Config 3: Multi-agent.** A sentiment agent (news), a technical agent (stock prices) and a financial agent (financial tables), then an aggregator writes the final answer. The "multi-agent decomposition" approach.

**Evaluation (all configs):** accuracy against the FinTMMBench gold answers, exact match and numerical error for numeric questions, an automatic hallucination rate from an **independent** detector (**HHEM-2.1-Open**) plus manual review, and latency / token usage for cost.

## Current status

- **Config 1** (`run_baseline.py`) and **Config 2** (`run_guard_oracle.py`) are implemented and tested on 20 mixed questions x 3 models (no failures, no truncation, all answers valid JSON). Final runs are next.
- All configs write one shared record format (`records.py`), with the field names and folder layout of the root `evaluation.py` (ORACLE_PIPELINE section 7).
- Prompt **v5** is the proposed final version (item 2).
- Every question can be run: we shorten very long contexts ourselves so Ollama never truncates (ORACLE_PIPELINE 8.2).
- **Config 3** exists in the root `systems.py` but is not yet ported (item 1). **Evaluation** is not yet connected to the shared records (item 5).

---

## Part 1: Must discuss at this meeting

### 1. Merge plan: one generation pipeline

Details: ORACLE_PIPELINE section 2. Of the differences from the root code, only the ones below need a decision; the others follow from them (no date filter, whole sources
instead of 2,400-character windows, `retrieval_calls` 0 all follow from oracle evidence) or are
bookkeeping (no generation cache, subset file order, model digest in `cohort_id`).

**Proposal:** all three configs generate their answers in `ollama_pipeline/`, with the same backend (Ollama), the same evidence (oracle sources, shortened the same way) and the same settings. Otherwise a difference between Config 1 and Config 3 could come from the backend or the retrieval instead of the architecture.

| Root code | `ollama_pipeline/` | Why |
|---|---|---|
| llama.cpp + GGUF on Slurm | Ollama | Ollama also runs GGUF Q4_K_M models (same quantization as the root's GGUF files); already measured and tested on the laptop GPU; easy for everyone to reproduce (`ollama pull`) |
| TF-IDF retrieval | oracle evidence (each question's gold sources) | isolates generation, where hallucination happens (item 11) |
| Phi-4-mini-reasoning | `phi4-mini:3.8b` (instruct) | reasoning output conflicts with the JSON answer and costs many tokens; Qwen runs with thinking off, so instruct models keep all three comparable |

**Oracle evidence vs. retrieval: the trade-off.** This is the largest difference from the root code.

The root README (section 8) says only: C1 "does not receive oracle evidence selected from answer
reasoning. This explicit condition avoids claiming a no-retrieval baseline when source material actually
comes from the common retriever." Its design also keeps every gold annotation out of inference
(`inference_input()` allowlist) and filters evidence by company and date.

| | Oracle (gold sources), used here | Retrieval (root TF-IDF, top 4) |
|---|---|---|
| What the results mean | Does the model hallucinate **when it has the right evidence**? Generation only | How a full local assistant behaves; retrieval and generation errors mixed |
| Use of gold annotations | The source IDs come from `answers[*].source` in QA.json, i.e. **part of the answer annotation**. The answer text is never shown, but the model gets perfect retrieval | None: gold is used for evaluation only |
| Missing evidence | Only where the dataset itself lacks it (item 4) | Also when retrieval misses: ~9% of questions need more than 4 records (e.g. 5 quarters for ASML), and table records are ~160K near-identical single-value rows, where TF-IDF may pick the wrong quarter or indicator (not measured) |
| Temporal leakage | Not an issue: only the records the question was written from | Needs the root code's date filters |
| Status | Configs 1 and 2 implemented and tested | Root code written; not yet run (per its README) |

**Proposed compromise:** oracle evidence for the main experiments (all three configs), reported as
"the generation stage of a RAG pipeline with oracle retrieval"; then, if time allows, **Config 1 with the
root TF-IDF retrieval on the 100-question subset** as an extension, to show how much retrieval changes
accuracy and hallucination. The retrieved passages would go into the same record format
(`evidence_mode: "tfidf"`, a separate `cohort_id`).

**Config 3 port** (`run_multiagent.py`): `ROLES`, specialist prompts and aggregator from `systems.py`, using `data.group_by_type`, `data.fit_contexts`, `ANSWER_SCHEMA` and `records.py`. Run it on `subsets/baseline_subset.json` so it gets the same `cohort_id` as Configs 1 and 2.

**Decide:**

- Agree on the single pipeline (Ollama + oracle) for all three configs.
- Oracle for the main experiments + retrieval extension on the subset (above), or retrieval for everything.
- Phi instruct (proposed) or reasoning.
- Keep `deterministic_findings` (pre-computed changes given to the specialists) or not. It gives Config 3 help that Configs 1 and 2 do not get; if kept, report it as part of Config 3.

### 2. Freeze prompt v5

The prompt is shared by Configs 1 and 2 (and Config 3 should follow the same rules). History in `prompts.py`.

| Version | Change |
|---|---|
| v1 | strict "use ONLY the context", free text. Full run: refusals Qwen 51%, Phi 64%, Llama 46%, mostly correct refusals (item 4) |
| v2 | calculations allowed. Llama refused less but invented calculations; "copy numbers exactly" was ignored |
| v3 | JSON answer in the root-code format, evidence IDs shown in front of each item |
| v4 | instructions after the evidence (Ollama drops the *beginning* of a too-long prompt); own context shortening; explanation before answer; English only |
| v5 | date-range questions: evidence within the range counts; header `(News, date)` so the ID is the only `[...]` |

Pilot, 18 mixed questions, correct answers (rough):

| | Qwen | Phi | Llama |
|---|---|---|---|
| v3 | 15 | 14 | 11 |
| v4 | 14 | 13 | 11 |
| v5 | 15 | 14 | 6 |

Llama is noisy at this size (it sometimes invents calculations); the v5 drop is a few questions on a small pilot.

**Decide:** freeze v5 for all final runs. Changing it later means re-running Configs 1 and 2.

### 3. Config 2: remaining choices

Implemented (`run_guard_oracle.py`, ORACLE_PIPELINE 5.2):

- **Attempt 1 = Config 1's answer**, reused unchanged (same prompt, model, seed, settings), so any difference between Config 1 and 2 comes from the guard. Its tokens and time are copied from Config 1.
- **Normalization before detection** (`normalize.py`): numbers and dates written in one form on both sides (`5,018,000,000` / `$683 million` / `June 30, 2022` → `5018000000` / `683000000` / `2022-06-30`), only in the detector's copies.
- **At most 2 retries**; re-prompt **r1** = the v5 prompt plus the previous answer and the unsupported spans, and one instruction to fix or remove them. The retry prompt counts against the context budget.
- **Final answer**: the retry that passed; if none passed, attempt 1.

Why normalization and "keep attempt 1": in the first real test (5 FinancialTable questions, Qwen), LettuceDetect flagged **4 of 5 correct answers**, whole sentences at ~0.99, only because numbers and dates were written differently from the evidence. Retries could not fix that, and "keep the last attempt" turned a corrected explanation back into a wrong one. After both changes, only truly computed values were still flagged, and a self-contradictory explanation was fixed by a retry.

**Pilot with the current rules** (4 questions per type x 3 models = 61 questions, `outputs/test`, not kept):

| | Result |
|---|---|
| Flagged at attempt 1 | 34 / 61 (56%) |
| Final answer is a retry | 13 |
| Answer text actually changed | **2**: Llama "2.55 million USD" (invented conversion) → "51,500,000" (correct, gold 51.5 million pesos); Llama P/E wrong → wrong. The other 11 rewrote only the explanation (several better: a self-contradiction fixed, a wrong year removed) |
| Correct answer replaced by a refusal | 0 |
| Extra generations | 59 (Config 2 makes about 2x the generations of Config 1) |
| Detection time | ~1.5 s per check on NewsSentiment (long articles, chunked), ~0.1 s otherwise |

**Findings that need a decision:**

- **Refusals:** 25 answers were refusals at attempt 1; 12 were flagged (their explanations say "the evidence does not include X", which LettuceDetect cannot verify). Retrying them cost **19 generations and none became an answer**: about a third of all retry cost. Option: skip retries for refusals (saves time; loses explanation rewrites of refusals).
- **Computed values** (differences, ratios, per-share values) are still flagged after normalization; LettuceDetect only checks whether text appears in the evidence. These questions always use both retries and keep attempt 1: cost without change. A limitation to report.
- **Low-confidence spans** such as the `2` and `22` of "Q2 2022" (0.56, 0.69): raise `--min-confidence` (e.g. 0.7)? Too few questions to decide yet.
- **Re-prompt text r1**: please read it (`prompts.GUARD_REPROMPT_R1`).

**Decide:** skip refusals or not; threshold 0.5 or higher; r1 as is. All are fixed before the final Config 2 run (changing them later means a new run).

### 4. Answerable questions and gold quality

Affects every accuracy and hallucination number, for all configs.

Many questions **cannot be answered from their own context**, and some gold answers are questionable:

| Question (shortened) | Problem |
|---|---|
| Debt-to-Equity, DoorDash and 3 others (`notes/Problematic_Question.json`) | Gold uses DoorDash's total liabilities, not in the sources; only equity is given, twice |
| Dividend yield difference, Moderna vs. Texas Instruments | No Texas Instruments stock price |
| P/E effect of a 10% EPS increase, O'Reilly | No EPS in the context |
| Dividend yields of AMD, Analog Devices, Constellation Energy | Only stock prices, no dividends |
| Rate of increase on 2022-03-04, Coca-Cola Europacific vs. Datadog | One price per company; gold says "both 0.00%" |
| Highest P/E among Alphabet, Idexx, MercadoLibre | Gold computes "EPS" from gross profit |
| Airbnb current ratio change | Gold "dropped from 1.61 to 1.86" contradicts itself |
| Lululemon news question | Matched to "Lulu Group" news |
| Biogen vs. "another company" | Gold itself is "Insufficient data to compare" |

For an unanswerable question, **refusing is the correct, grounded answer**, and a computed number is a hallucination. In the Config 2 pilot, models refused exactly these questions (O'Reilly, Moderna, Coca-Cola/Datadog).

**Proposal:** manually label the 100 + 10 subset questions **answerable / partially / not answerable** (+ questionable gold); report accuracy on answerable questions and refusal vs. hallucination rate on unanswerable ones. Labelling all 5,255 is not feasible; for the full run, report accuracy as is and use the labelled subset to show how much unanswerable questions affect it.

**Decide:** label or replace; who labels which question types.

### 5. Evaluation on the shared records

The root `evaluation.py` functions can be reused (`score_answer`, `financial_number`, `period_consistency`, `paired_comparison`, `detectors.HHEMDetector`) with a small adapter:

- read `outputs/results/**.jsonl` (`records.read_records`); gold is in each record;
- HHEM premise = the record's `evidence` (what the model saw), never the gold answer;
- `load_results` and `report` only accept `baseline` / `multiagent`: add `guard`;
- `evaluate` merges evidence across systems by ID: if configs shorten a passage differently, use each record's own `evidence`.

**Answer matching problems seen in the pilots:**

- `51,500,000` vs. gold `51.5 million pesos`: exact match 0, but correct.
- Computed answers vs. descriptive gold: `51000000 USD` vs. "Increased from 683 million USD to 734 million USD"; `-1745200000 USD` vs. "decreased".
- `$67.2879` vs. `67.29 USD` (within tolerance, fine).
- NewsSentiment gold is mostly "Yes", so always answering "Yes" scores well; report this.

**Decide:** who writes the adapter; numeric/unit normalization and a manual check for descriptive gold answers; **test HHEM-2.1-Open on the 21 hand-written cases** (`tests/test_detector_cases.py`) before trusting its automatic hallucination rate.

---

## Part 2: Decide soon

### 6. Config 3 details

- ~86% of questions have only one source type (only MultiPriceTable combines FinancialTable + StockPrice; no question combines news with numbers), so most of the time only one specialist gets data. Agents without data: skip the call, or reply "no relevant data"? Skipping saves cost but changes `llm_calls`.
- The aggregator sees all evidence plus the specialist reports: its context budget must leave room for the reports (same approach as the Config 2 re-prompt).
- Same prompt rules as v5 (abstention wording, JSON, English).

### 7. Inference settings

`temperature 0.7, top_p 0.8, top_k 20, seed 42, num_ctx 20480` for all models, `think=False` for Qwen.

- One shared sampling setting (current) or each model's recommended one?
- More than one seed (e.g. 3) on the 100-question subset to report variance? Llama's pilot accuracy moved a lot between prompt versions.

### 8. Context formatting

- Contexts follow the source-list order, not date order (e.g. Q1, Q3, Q4, Year, Q2). Sort by date?
- Quarterly and annual records with the same date and value both appear. Deduplicate?
- Either change alters the prompt for all configs, so decide before the final runs or leave as is.

### 9. Results in git

Each record stores the evidence the model saw. For all 5,255 questions a results file is about **30 MB per model** (fine for GitHub's 100 MB limit), so 3 models x 3 configs is ~270 MB. Commit only the 100 + 10 subsets and share the full runs another way (e.g. a shared drive)?

### 9b. Machine for the final runs

Not decided yet. Whatever machine is chosen, **all configs should run in the same environment**:

- **Latency** depends on the hardware, so cost can only be compared between runs on the same machine.
- **Same model weights**: `cohort_id` includes each model's Ollama digest, so runs with different
  weights (e.g. pulled at different times) are never paired. Pull the models once and do not pull again.
- **Exact outputs**: the same seed can still give slightly different text on another GPU or driver.
- Config 2 reuses Config 1's answers, so the two should run on the same machine.

Options: the laptop GPU used so far (8 GB; closer to local deployment; all settings measured there) or
the cluster (faster; needs Ollama installed there and `tests/check_ctx.py` re-run, since GPU memory and
speed differ). If the work must be split, keep each config's runs on one machine, check that `ollama list`
shows the same digests, and compare latency only within a machine.

---

## Part 3: For information

### 10. LettuceDetect on our data

- **Literal matching on numbers and dates.** 21 hand-written answers (`tests/test_detector_cases.py`): 11 OK, 8 false alarms, 2 missed. `940,000,000 EUR`, `940 million EUR`, `Q2 2022`, `June 30, 2022` were all flagged (1.00) against `940000000 EUR` / `2022-06-30`; correct calculations were flagged; a wrong direction ("decreased") and a wrong judgment ("no positive news") were missed. Normalization (item 3) removes the format false alarms; calculations and reasoning errors remain.
- **Long inputs.** The detector reads 4K tokens; auto-chunking never splits a passage, so a long article is cut and its end is never checked. Sentences from the start of the longest article: 0/3 flagged; from its end: 2/3 flagged. Each detection records `over_limit` and `n_chunks` (2 of 20 pilot questions per model).
- **On the v1 baseline answers** (300): 26% flagged; answers with a reformatted or calculated number 80% vs. 32% for verbatim numbers; truncated news 53–63% vs. 6–13% within 4K.
- Likely cause: domain shift (trained on RAGTruth, mostly general text).

### 11. Oracle context vs. retrieval

Each question gets only its own gold source records; there is no retrieval step. This matches "a financial question paired with the relevant contexts" in the proposal. In the report: "we simulate the generation stage of a RAG pipeline with oracle retrieval". The trade-off against the root code's retrieval and the proposed compromise are in item 1. Distractor contexts (e.g. same company, other dates) would be a cheaper middle ground.

### 12. Latency and cost measurement

- A warm-up call loads each model before timing; each model is unloaded after its run; compare only runs on the same machine.
- Config 2 cost = Config 1's attempt 1 + detection + retries (`observed_latency_s`); detection time is also stored separately.
- LettuceDetect and the model share the GPU; `run_guard_oracle.py` prints `ollama ps` (should be `100% GPU`; Phi is the largest).

### 13. Run plan and time estimates

Estimates from the pilots on the laptop GPU (8 GB):

| Subset | Config 1 | Config 2 (after Config 1) |
|---|---|---|
| 100 questions | ~15 min | ~30 min |
| 10 long-context | a few minutes | a few minutes |
| All 5,255 | ~8–9 h | ~8 h more |

Config 1 can start now (its settings do not depend on the open items). Config 2 runs after item 3 is decided. `python run_baseline.py --subset X && python run_guard_oracle.py --subset X` runs both in one go.

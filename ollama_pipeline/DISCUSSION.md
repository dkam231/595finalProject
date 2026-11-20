# Team Discussion Items

## Agenda

### Part 1: Must discuss at this meeting (in this order)

| # | Item | Decision needed |
|---|---|---|
| 1 | [Answerable questions and gold quality](#1-answerable-questions-and-gold-quality) | How to evaluate questions that cannot be answered from their context (label or replace) |
| 2 | [Prompt version and refusals](#2-prompt-version-and-refusals) | Keep v1, use v2, or one last v3, then freeze |
| 3 | [Experiment subset](#3-experiment-subset) | Option A (fit 4K detector) or B (keep); size; multi-source questions |
| 4 | [Is LettuceDetect suitable for this data?](#4-is-lettucedetect-suitable-for-this-data) | What Config 2 is meant to show; test HHEM too |
| 5 | [Config 2: owner and retry rules](#5-config-2-owner-and-retry-rules) | Who builds it; max retries; re-prompt text |
| 6 | [Machine for the final experiments](#6-machine-for-the-final-experiments) | Whose machine runs all configs |

### Part 2: Decide soon (only if time allows)

| # | Item | Decision needed |
|---|---|---|
| 7 | [Config 3 and agents without data](#7-config-3-and-agents-without-data) | Agent behavior with no data; same prompt rules as Config 1 |
| 8 | [Evaluation details](#8-evaluation-details) | Refusal categories; answer matching |
| 9 | [Inference settings](#9-inference-settings) | Shared sampling or per-model; repeated seeds |
| 10 | [Context formatting](#10-context-formatting) | Sort by date; deduplicate |

### Part 3: For information

| # | Item |
|---|---|
| 11 | [Oracle context vs. retrieval](#11-oracle-context-vs-retrieval) |
| 12 | [Latency and cost measurement](#12-latency-and-cost-measurement) |
| 13 | [Repo housekeeping](#13-repo-housekeeping) |

---

## Background: the three configurations

All three configurations answer the same questions, from the same fixed subset, with the same three local models (`qwen3.5:4b`, `phi4-mini:3.8b`, `llama3.2:3b`) run through Ollama.

- **Config 1: Single agent (baseline).** One model gets the question plus all of its contexts (news, financial table and stock price records) and answers directly. No checking, no retries. Every other configuration is compared against it.
- **Config 2: Single agent + guard.** Same as Config 1, but each answer is checked by **LettuceDetect**, a small hallucination detector that flags parts of the answer not supported by the context. If something is flagged, the model is re-prompted until the warning goes away (or a retry limit is reached). The "post-hoc validation" approach.
- **Config 3: Multi-agent.** A **sentiment agent** reads the news, a **technical agent** reads stock prices, a **financial agent** reads financial table data, and an **aggregator agent** combines their findings into one final answer. The "multi-agent decomposition" approach.

**Evaluation (all configs):** accuracy against the FinTMMBench gold answers, exact match and numerical error for numeric questions, an automatic hallucination rate from an **independent** detector (**HHEM-2.1-Open**) plus manual review, and latency / token usage to compare cost.

## Current status

- Local inference works for all three models, all 100% on GPU (`num_ctx 20480`, 8 GB GPU).
- Shared modules: `models.py` (`generate()`), `data.py`, `prompts.py` (versioned), `guard.py` (LettuceDetect wrapper), `make_subset.py`, `run_baseline.py`, plus checks in `tests/` and analysis in `analysis/`.
- **Full Config 1 run with prompt v1 is done:** 100 questions x 3 models, in `outputs/baseline_prompt_v1/`. No truncation.
- LettuceDetect run on all 300 v1 answers (`outputs/detection/`, results in item 4c).
- Two 20-question pilots with prompt v2: `outputs/pilot_prompt_v2/` (FinancialTable only) and `outputs/pilot_prompt_v2_mixed/` (4 per type).
- The README matches the proposal.

---

## Part 1: Must discuss at this meeting

These block further experiments or change all results. Items 1 to 3 change the prompt or the subset, which means **re-running the baseline**, so please settle them first.

### 1. Answerable questions and gold quality

This affects every accuracy and hallucination number we report, for all three configs.

Many subset questions **cannot be answered from their own context**, and some gold answers are questionable. Examples found so far:

| Question (shortened) | Problem |
|---|---|
| Debt-to-Equity: least reliant on debt among DoorDash and 3 others (`notes/Problematic_Question.json`) | Gold uses DoorDash's total liabilities (6,585,000,000), which is not in the sources; only DoorDash equity is given, twice |
| Difference in dividend yield, Moderna vs. Texas Instruments | No Texas Instruments stock price in the context |
| P/E effect of a 10% EPS increase for O'Reilly | No EPS in the context |
| Compare dividend yields of AMD, Analog Devices, Constellation Energy | Only stock prices; no dividend data at all |
| Rate of increase on 2022-03-04, Coca-Cola Europacific vs. Datadog | One price per company, so no rate can be computed; gold says "both 0.00%" |
| Highest P/E among Alphabet, Idexx, MercadoLibre | Gold computes "EPS" as gross profit / shares, which is not the standard definition |
| Airbnb current ratio change | Gold says it "dropped from 1.61 to 1.86", which contradicts itself |
| Biogen vs. "another company" | Gold itself is "Insufficient data to compare" |

In the mixed pilot, only **2 of the 8** StockPrice / MultiPriceTable questions were answerable (both need numbers given in the question). A rough automatic check flags 9/20 FinancialTable and 5/20 StockPrice subset questions whose gold uses numbers missing from the context.

**Consequences:**

- For an unanswerable question, **refusing is the correct, grounded answer**, and a computed number is a hallucination. Scoring against gold would reward the hallucination and penalise the honest refusal.
- The high refusal rates with prompt v1 (item 2) are **mostly correct refusals**, not an over-strict prompt.

**Proposal:**

- Manually label every subset question **answerable / partially answerable / not answerable** from its context (+ question), and flag questionable gold answers. 100 questions, a few hours; can be split among us.
- Report accuracy on answerable questions, and **refusal rate vs. hallucination rate** on unanswerable ones. Unanswerable questions become a useful test of hallucination in their own right.
- Or replace unanswerable questions in the subset (fewer usable StockPrice / MultiPriceTable questions; the pool may be small).

**Decide:** label or replace; who labels which question types.

### 2. Prompt version and refusals

The prompt is shared by all configs; changing it means re-running the baseline (~300 answers, quick).

**Prompt v1** (strict "use ONLY the context", 1–2 sentences). Full run: refusals were **Qwen 51%, Phi 64%, Llama 46%**, concentrated in StockPrice and MultiPriceTable. Item 1 shows most of these are correct.

**Prompt v2** (`prompts.py`, current): allows calculations and standard financial formulas, asks to copy numbers/dates exactly as in the context, up to 3 sentences.

| Pilot (20 questions per model) | Qwen refusals | Phi refusals | Llama refusals |
|---|---|---|---|
| FinancialTable only: v1 → v2 | 10 → 11 | 14 → 15 | 10 → 4 |
| Mixed, 4 per type: v1 → v2 | 11 → 15 | 13 → 16 | 10 → 3 |

What changed with v2:

- **Qwen** started calculating correctly on FinancialTable questions (Amgen trend, Biogen change −1,745,200,000, MongoDB book value per share 67.29, ASML current ratio, Intel vs. MongoDB equity), and explains what is missing. But on news questions it became **over-cautious**, e.g. it gave the correct GE revenue ($19.1 billion) but opened with "The context does not provide this information". It also **ignored numbers given in the question** (share counts, dividend payouts).
- **Llama** refuses much less, but on unanswerable questions it **invents calculations**: 100x wrong equity (317,870,000,000 vs. 3,178,700,000), dividend yield multiplied by share count, inverted P/E, EPS = price / 365. These are new hallucinations. Some answers are long (up to 440 tokens).
- **Phi** barely changed; it still refuses easy questions, and misread Intel's equity by 1,000x.
- **"Copy numbers exactly as written" was mostly ignored**: all models still write `940,000,000` for `940000000`.

**Options:**

- **Keep v1**: simple, refusals mostly correct; Qwen calculates less.
- **Use v2**: more calculation and more hallucination to study; Qwen over-cautious on news.
- **One last v3, then freeze**: answer directly when possible; refuse only if nothing can be answered; numbers in the question may be used; drop the ignored "copy numbers" line. Pilot on 4 per type, then run the full baseline.

Whatever we pick, Config 3's agent prompts should follow the same rules. Note: counting refusals as "answer contains *does not provide*" over-counts partial answers (item 8).

### 3. Experiment subset

Any change means re-running the replaced questions for all configs.

Current subset (`subsets/baseline_subset.json`): 100 questions, 20 per type, seed 42. Excluded: Chart questions (images; Phi and Llama can't read them) and prompts over 60,000 characters (126 news questions in the full dataset).

**3a. Fit the LettuceDetect detector (4K tokens)?** Exact counts with the detector's tokenizer (`tests/check_detector_fit.py`, 200 tokens reserved for the answer):

| | Fit in 4K |
|---|---|
| Full dataset, non-Chart | 4,700 / 5,255 (555 dropped, all news) |
| FinancialTable, MultiPriceTable, StockPrice | 100% |
| NewsEvent | 438 / 597 (73%) |
| NewsSentiment | 581 / 977 (59%) |
| **Current subset** | **87 / 100** (drops 8 NewsEvent, 5 NewsSentiment; 4,105 to 14,444 tokens) |

Questions citing more news articles are dropped much more often: 1 article 70% kept, 2 articles 52%, 3 articles 45%, 4+ articles **23%**. The kept news questions are mostly single-article ones.

- **Option A: restrict to questions that fit in 4K.** Config 2 gets no truncation false alarms (item 4); `num_ctx` could drop to ~8192 (less GPU memory, faster). Costs: no long or multi-article news; conclusions limited to short contexts. 20 per type is still possible (pools: NewsEvent 438, NewsSentiment 581). Only the 13 replaced questions need new runs.
- **Option B: keep the subset**, report `over_limit` questions separately, and state the truncation issue as a limitation.
- Evidence from real answers (item 4c): news answers on truncated inputs are flagged 53–63% of the time vs. 6–13% within 4K, which favours Option A.

**3b. Size and balance:** is 20 per type enough? Subtasks are uneven (e.g., Counting is rare); stratify by subtask?

**3c. Multi-source questions:** only 14/100 (MultiPriceTable: FinancialTable + StockPrice); **none combine News with numbers**, so for ~86% of questions only one Config 3 agent gets data and Config 3 ≈ "single agent + aggregator". Oversample multi-source questions?

**3d. Answerability** (item 1): replace unanswerable questions, or keep and label them?

### 4. Is LettuceDetect suitable for this data?

Decides what Config 2 can show.

**4a. Number and format problems** (`tests/test_detector_cases.py`: 21 hand-written answers with known labels, 3 short questions, no truncation): **11 OK, 8 false alarms, 2 missed.**

| Category | Example | Result |
|---|---|---|
| Number format | Context `940000000 EUR`; answers `940,000,000 EUR`, `940 million EUR`, `EUR 0.94 billion` | **All flagged (1.00)**; only the verbatim value passed |
| Date format | Context `Quarter 2022-06-30`; answers `Q2 2022`, `June 30, 2022` | **Both flagged (1.00)** |
| Comparison | "Above 950 million EUR in Q2 2022 and Q3 2022" (correct) | **Flagged (0.93)** |
| Calculation | "Increased by 51 million USD", "rose by about 7.5%" (correct) | **Both flagged** |
| Direction error | "Net income **decreased**" (it increased) | **Missed** |
| Wrong judgment | "**No** positive news articles" (there is one) | **Missed** |
| Correct | Refusal, paraphrase, correct sentiment | Not flagged (correct) |
| Extra claim | "...driven by strong automotive chip demand" | Flagged (correct) |

- For numbers and dates it behaves like **literal matching**; flagging the wrong-number controls is not evidence it detects wrong numbers (`950 million`, wrong: 0.97; `940 million`, correct: 1.00).
- Models reformat numbers all the time, and asking them not to (prompt v2) did not work. Derived values are flagged, and FinTMMBench has 3,022 Calculation questions. Reasoning errors pass.
- Likely cause: domain shift (trained on RAGTruth, mostly general text).

**4b. Truncation of long inputs** (only matters with Option B in item 3). The detector reads 4K tokens; LettuceDetect's auto-chunking never splits a single passage, it truncates it (`truncation="only_first"` cuts the end of the context), and merges chunks with `max()`. Test on the longest subset article (10,687 tokens), sentences copied verbatim:

| Sentences from | Seen by the detector? | Flagged |
|---|---|---|
| Start of the article (control) | Yes | **0/3** |
| End of the article | No (truncated) | **2/3** |

**4c. On the real baseline answers** (prompt v1, 300 answers, `analysis/analyze_baseline_detection.py`): **78/300 flagged (26%)**, i.e. Config 2 would retry about a quarter of the answers. Qwen 38%, Llama 26%, Phi 14% (Phi refuses most).

| Group | Flagged |
|---|---|
| Answers whose numbers are all copied verbatim from the context | 30/95 (32%) |
| Answers with a number **not** written as in the context (reformatted or calculated) | **20/25 (80%)** |
| NewsEvent within 4K / over 4K (truncated) | 2/36 (6%) / **15/24 (63%)** |
| NewsSentiment within 4K / over 4K (truncated) | 6/45 (13%) / **8/15 (53%)** |

- Both problems from 4a and 4b show up on real answers: reformatted/calculated numbers and truncated long articles are flagged far more often.
- Even a plain one-line refusal was flagged on a truncated article.
- Detection is fast (mean 0.13 s per answer), so its cost is small next to generation.
- Flagged answers are listed in `outputs/detection/flagged_for_review.csv` for manual true / false-alarm labelling.

**Likely Config 2 outcome:** correct reformatted or calculated answers keep getting flagged (retries that may never pass), while reasoning errors pass: **higher cost without fewer hallucinations**. That is a legitimate finding, but we should agree on it as the expected story and measure it.

**Decide:**

- Run `analysis/analyze_baseline_detection.py` on the final baseline answers to measure flag rates (by model, type, number format, length) and label a sample of flags as true / false alarm.
- **Test HHEM-2.1-Open on the same 21 cases** before trusting the automatic hallucination rate.
- Optional mitigation: reformat the context in `data.py` (e.g., `940.0 million EUR`, `Q1 2022 (quarter ending 2022-03-31)`) so it is closer to how models write; changes the context for all configs.
- Alternatives, if we want them (keep LettuceDetect as the main Config 2 guard per the proposal):
  - **Rule-based number checker** (no model): normalise numbers in the answer (`940,000,000` = `940 million` = `940000000`) and check each against the context, the question, or simple differences / ratios of those values. Targets exactly the false alarms above; could be a "Config 2b" next to LettuceDetect.
  - **Lynx 8B** (Patronus AI): PASS/FAIL with reasoning, evaluated on FinanceBench. Too big to sit next to the generator on an 8 GB GPU in a retry loop, but usable as a second **evaluator** after all answers are generated.
  - The guard and the evaluator must be different tools (e.g., don't use HHEM for both).

### 5. Config 2: owner and retry rules

The proposal does not say who builds Config 2. `guard.py` exists; the retry loop (`run_guard.py`) does not.

- **Who owns Config 2?**
- Max retries? What if the warning never goes away: keep the last answer, the answer with the fewest flagged spans, or refuse?
- Re-prompt text: include the flagged spans, or just regenerate with a new seed?
- Trigger: any flagged span, or a confidence threshold? (False alarms in item 4 have confidence ~1.00, so a threshold won't remove them.)
- Config 2's first attempt equals Config 1 (same prompt and seed), so the baseline answers can be reused.

### 6. Machine for the final experiments

Latency depends on hardware, so all compared runs must be on the **same machine**. Whose machine runs the final Config 1, 2 and 3 experiments? Current settings assume an 8 GB GPU.

---

## Part 2: Decide soon (before the final runs)

Not blocking today. Bring them up only if there is time left.

### 7. Config 3 and agents without data

- What should an agent do when it gets no data: skip, or reply "no relevant data"? (Common: ~86% of questions have one source type.)
- Agents should use `data.group_by_type()` and follow the same prompt rules as Config 1 (item 2).
- Will the aggregator need longer outputs? Its answers must stay short enough for evaluation.

### 8. Evaluation details

- Separate **full refusals**, **partial answers** ("the context only provides X ... it does not provide Y") and **wrong answers**. The current check (answer contains "does not provide") over-counts refusals.
- Accuracy needs manual or rule-based matching: answers are free-form (e.g., "Quarter 2022-06-30" vs. gold "Q2 2022").
- HHEM-2.1-Open evaluates all configs; LettuceDetect is only part of Config 2, so the method is not evaluated by itself.
- NewsSentiment gold answers are mostly "Yes" (always answering "Yes" scores well); report this.

### 9. Inference settings

Current, the same for all models: `temperature 0.7, top_p 0.8, top_k 20, seed 42, num_ctx 20480`, `think=False` for Qwen.

- One shared sampling setting (current) or each model's recommended settings?
- `num_ctx 20480`: at 32768 phi4-mini needed 7.5 GB and partly ran on the CPU; at 16384 the longest Qwen prompt used 91%. With Option A (item 3) it could drop to ~8192.
- Ollama silently truncates prompts longer than `num_ctx` (to about half) and reports the truncated count; `run_baseline.py` detects this and records `truncated`.
- Run each question with more than one seed (e.g., 3) to report variance?

### 10. Context formatting

- Contexts are in source-list order, not date order (e.g., Q1, Q3, Q4, Year, Q2). Sort by date?
- Quarterly and annual records with the same date and value both appear. Keep or deduplicate?
- `data.py` is a temporary version. Whoever takes it over, please keep the function names and the context format (`type`, `source_id`, `text`), since all configs import it.

---

## Part 3: For information

No discussion needed; just object if you disagree.

### 11. Oracle context vs. retrieval

Each question gets **only its own gold source records**; there is no retrieval step.

- Matches "a financial question paired with the relevant contexts" in the proposal and keeps the comparison clean (errors come from the model, not retrieval). Easier than a real agent that must find the data itself.
- The proposal also says "locally deploy an RAG system", which is not implemented. In the report: "we simulate the generation stage of a RAG pipeline with oracle retrieval".
- Full retrieval on FinTMMBench is hard (160K single-value records, date-range filters, GPU memory, extra evaluation). Suggested extension if time allows: add distractor contexts (e.g., same company, other dates).

### 12. Latency and cost measurement

- Latency is measured per call; a warm-up call before each model excludes load time; each model is unloaded after its run.
- `guard.py` reports detection time separately and warms up the detector on load (the first GPU prediction takes ~15 s).
- Config 2 cost = all generation attempts + detection time.

### 13. Repo housekeeping

- Commit `subsets/` and `outputs/`; add `__pycache__/` and `.venv/` to `.gitignore`.
- `requirements.txt` is UTF-16 (from PowerShell `>`). Regenerate: `python -m pip freeze | Out-File -Encoding utf8 requirements.txt`. Install PyTorch first (README).
- Prompt versions: `prompts.py` keeps every version; `run_baseline.py` records `prompt_version` and refuses to mix versions in one output folder. v1 results: `outputs/baseline_prompt_v1/`.
- Old prototype files (`test_first_qa.py`, `test.ipynb`) were removed.

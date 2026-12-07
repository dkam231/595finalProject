# EECS 595 final project: results, step by step

**Question.** On financial questions, does splitting the work across specialist agents (**C3**) answer more
questions correctly than one model call over the same retrieved evidence (**C1**), and what does it cost?

**Benchmark.** FinTMMBench has 5,676 questions. 1,237 are excluded for every system because they need a chart
image or lack the company or cutoff date that retrieval needs, which leaves **4,439 eligible questions**.
There are five question types: FinancialTable, StockPrice, NewsSentiment, NewsEvent and MultiPriceTable.

**Models.** Three small open models run locally on one A40 GPU as GGUF checkpoints on llama.cpp, with greedy
decoding: **Qwen3.5-4B, Phi-4-mini and Llama-3.2-3B-Instruct**. Phi was the reasoning variant until step 7 and the
instruct variant from step 8 on.

**Systems.**
- **C1** makes one call per question over the retrieved evidence.
- **C3** consults a technical, a sentiment and a financial specialist, each only when evidence of its type was
  retrieved, then makes one aggregator call.
- Both systems use exactly the same retrieved evidence.

**Accuracy** is correct answers divided by all eligible questions. Refusals, answers cut off at the token
limit and missing answers all count as wrong.

## At a glance

Accuracy at each milestone. Full runs show the consensus grader's low end (Section "How answers are scored").
The first baseline predates the model graders and is scored by the deterministic rules alone.

| Step | Run | Qwen C1 | Qwen C3 | Phi C1 | Phi C3 | Llama C1 | Llama C3 |
|---|---|---|---|---|---|---|---|
| 2. First full baseline (rules only) | `run_0003` | 0.02% | — | 2.57% | — | 3.36% | — |
| 7. First full C1 vs C3 | `routing-full-bw4trdi4` | 28.3% | 33.5%* | 34.9% | 33.5% | 22.0% | 22.8% |
| 8. Task label removed, thinking off | `notask-full-y6wzt4qr` | 36.6% | 35.3% | 29.9% | 24.3% | 20.6% | 20.7% |
| 9. Retrieval routed by a trained classifier | `taskclf-full-4jjdhaa8` | 38.0% | 36.3% | 30.8% | 25.1% | 22.2% | 22.9% |
| 10. Calculation rules in the prompt | `calcrules-full-SjCv7juX` | **43.7%** | **42.5%** | **35.3%** | **28.1%** | **25.3%** | **25.6%** |
| 12. Better evidence | `bundles-full-g19sLgKl` | **44.4%** | **43.3%** | **35.8%** | **28.7%** | **25.2%** | **26.0%** |
| 13. C3 aggregator answers from all evidence | `aggdirect-full-Db7xrzM5` | (C1 unchanged) | pending | (C1 unchanged) | pending | (C1 unchanged) | pending |

\* Qwen C3 in step 7 covers only 2,019 questions: that run was stopped when the setup was changed.
Step 13 was submitted on Dec 6 and only changes C3. Its results are pending.

The jump from the first baseline mixes better systems with a better grader. On the rules alone, which is
the same yardstick as the first baseline, Qwen C1 went from 0.02% to 30.7%. With the model graders added it
reaches 43.7–50.5%.

## How answers are scored

Every answer first goes through **deterministic rules** (number and entity matching). The rules decide what
they can; a model grader decides the rest. There are three graders:

| Grader | What decides an answer the rules cannot |
|---|---|
| **Qwen judge** | Qwen3.5-4B with a written rubric (v2). Lenient: it sometimes accepts the wrong company or direction. |
| **xVerify** | xVerify-3B-Ib, a model trained only to check answers against references. Strict: it rejects some correct paraphrases. |
| **Consensus** | Correct only when both model graders agree. The low end counts their disagreements as wrong, the high end as right. |

Both model graders must pass contract test cases before grading anything. All full runs from step 7 onward
use the same grader versions (IDs `772b356a479f87fc`, `20a8329849541bad`, `ab23a1e6379e2713`), so their scores are
directly comparable.

The first baseline and the pilots used only the rules, which undercount badly. In the Nov 27 pilot, the
original strict scorer gave 4 of 24 correct where the improved rules gave 10 of 24.

Rules-only accuracy, the one yardstick that spans every full run (the rules have been extended since the first
baseline, so its line is approximate):

| Run | Qwen C1 | Qwen C3 | Phi C1 | Phi C3 | Llama C1 | Llama C3 |
|---|---|---|---|---|---|---|
| `run_0003` (rules as of Nov 28) | 0.02% | — | 2.57% | — | 3.36% | — |
| `routing-full` | 19.6% | 23.4% | 20.6% | 20.6% | 11.0% | 9.1% |
| `notask-full` | 26.2% | 25.7% | 13.0% | 4.7% | 10.5% | 8.3% |
| `taskclf-full` | 27.0% | 26.3% | 13.6% | 4.8% | 11.3% | 8.8% |
| `calcrules-full` | 30.7% | 29.8% | 14.9% | 4.7% | 11.8% | 9.4% |

## Step by step

### Step 1. Setup (Nov 12–13)

We set up the pipeline: data preparation, retrieval over about 177,000 passages (financial-statement rows, daily
price rows and news-article chunks), local GGUF inference, C1 and C3, and a scorer.

`run_0001` failed its GPU preflight before generating anything. `run_0002`, an early Qwen C1 baseline, was
interrupted after 1,367 questions with 1 correct. 1,355 of its answers hit the 1,024-token output cap.

### Step 2. First full baseline: `run_0003` (Nov 23–26)

The first complete run, C1 only, over all 4,439 eligible questions:

- **Settings:** TF-IDF retrieval of the top 4 passages, an 8,192-token context and a 1,024-token output cap.
- **Models:** Qwen3.5-4B with thinking on, Phi-4-mini-reasoning and Llama-3.2-3B-Instruct.

| Model | Exact match (original report) | Rules (recomputed Nov 28) | What went wrong |
|---|---|---|---|
| Qwen C1 | 0.05% (2) | **0.02%** (1) | Thinking used up the 1,024-token cap on 4,405 of 4,439 questions, so almost no answers were produced |
| Phi C1 | 1.10% (49) | **2.57%** (114) | Reasoning hit the cap on 1,979 questions |
| Llama C1 | 2.21% (98) | **3.36%** (149) | Refused ("insufficient evidence") on 3,314 questions |

**Lessons:**
- The output cap was far too small for models that think first.
- Four passages of TF-IDF retrieval rarely held the needed rows.
- Exact match is the wrong scorer for free-text financial answers.

### Step 3. Getting C3 to run and raising the budgets (`run_0004`–`run_0008`, Nov 27)

| Run | Change | Result |
|---|---|---|
| `run_0004` | First C3 pilot (Qwen), 8,192 context, 4,096 output cap | Failed before saving answers |
| `run_0005` | Switched to lexical retrieval | 0 of 8: every attempt hit a runtime error |
| `run_0006` | Fixed C3 | 1 of 8; five outputs still hit the cap |
| `run_0007` | Context raised to 32,768, output uses the remaining context | Qwen C1 3 of 15 before stopping |
| `run_0008` | Grouped GPU baseline at 32,768 context | Qwen C1 2 of 37, Phi C1 4 of 178; workers stopped early |

These runs fixed the plumbing rather than measured anything; the samples are tiny.

### Step 4. Retrieval pilots (Nov 27; 8 eligible questions each)

| Run | Change | Qwen C1 / C3 | Phi C1 / C3 | Llama C1 / C3 |
|---|---|---|---|---|
| `multiagent-array-66907791` | 131,072 context, 8,192-token caps | — / 3 | — / 3 | — / 3 |
| `bm25-pilot-sTvvFR` | BM25 ranking, routing by source, date, company and metric; 30-candidate shortlist, up to 12 passages, 12,000 characters | 3 / 4 | 4 / 4 | 3 / 3 |
| `r2-pilot-nG3i2q` | A generic "stock price" admits open, high, low and close rows | 3 / 3 | 4 / 5 | 3 / 3 |
| `focused-pilot-ph29Rt` | Reserve evidence for each required company, metric and period; send only relevant table fields and short company-focused news excerpts | 4 / 4 | 5 / 4 | 3 / 3 |

The focused BM25 retrieval from these pilots is still the retrieval used today. An audit of the pilot found
three benchmark items with defective references (`annotations/item_flags.json`). It also showed that the
strict scorer undercounted correct answers, which motivated step 6.

### Step 5. Prompt pilots (Nov 27–28; 10 questions)

| Variant | Qwen C1 / C3 | Phi C1 / C3 | Llama C1 / C3 |
|---|---|---|---|
| Llama control | — | — | 1 / 0 |
| Evidence check before answering | — | — | 1 / 0 |
| News guidance | — | — | 1 / 1 |
| Forced final answer (Llama only) | — | — | 1 / 0 |
| Forced final answer (all models) | 3 / 3 | 5 / 2 | 1 / 0 |

None of these changed much on ten questions, so the full runs kept the standard prompt.

### Step 6. A grader we can trust (Nov 28 – Dec 2)

We built the three-grader pipeline described above:
- deterministic rules first;
- then a blind Qwen judge with rubric v2;
- then xVerify as a second opinion and as a grader of every answer;
- then a consensus range.

Each model grader must pass contract test cases before it grades anything. Some rubric v2 fixes and three of
xVerify's test cases came from errors seen while grading step 7's answers. Neither grader was tuned to favour
C1 or C3.

### Step 7. First full C1 vs C3: `routing-full-bw4trdi4` (graded Dec 2)

**What changed:**
- Retrieval from step 4.
- 131,072-token context and 8,192-token output caps.
- Retrieval rules that expand derived metrics (working capital, ROE, ROA, book value per share, leverage) into
  their inputs, match metric-name variants, retrieve quarters individually, read spelled-out periods, and extend
  the cutoff for "following quarters" questions.

**Three problems discovered afterwards:**
- **The benchmark's task label leaked in.** It steered retrieval and appeared in the prompt, which is an oracle a
  real system would not have.
- **Qwen ran with thinking on.** That took ~135 s per question, and 39.6% of Qwen C1 answers were cut off at the
  8,192-token limit.
- **Phi was the reasoning variant.** 16.2% of Phi C1 answers were cut off.

| | Qwen judge | xVerify | Consensus | Refused | Cut off |
|---|---|---|---|---|---|
| Qwen C1 | 31.3% | 28.7% | 28.3–31.8% | 18.9% | 39.6% |
| Qwen C3 (2,019 q) | 36.7% | 34.0% | 33.5–37.3% | 20.9% | 30.8% |
| Phi C1 | 41.3% | 35.5% | 34.9–42.5% | 11.0% | 16.2% |
| Phi C3 | 39.2% | 34.1% | 33.5–40.3% | 17.8% | 12.7% |
| Llama C1 | 26.8% | 23.0% | 22.0–28.2% | 49.5% | 0.8% |
| Llama C3 | 29.2% | 23.9% | 22.8–30.5% | 53.2% | 0.1% |

Results are archived in `artifacts/analysis/final-routing-full-bw4trdi4/`.

### Step 8. Removing the oracle: `notask-full-y6wzt4qr` (Dec 2–3)

**Decision:** neither retrieval nor the prompt sees the task label, and no model thinks before answering. Qwen
runs with thinking off, and Phi-4-mini-reasoning was replaced by Phi-4-mini-instruct. Company, period and
cutoff are still passed.

| | Qwen judge | xVerify | Consensus | Refused | Cut off |
|---|---|---|---|---|---|
| Qwen C1 | 40.8% | 37.2% | 36.6–41.6% | 41.9% | 0.4% |
| Qwen C3 | 38.2% | 35.7% | 35.3–38.8% | 47.8% | 0.1% |
| Phi C1 | 39.3% | 30.2% | 29.9–40.1% | 36.6% | 0.5% |
| Phi C3 | 33.6% | 24.9% | 24.3–34.8% | 39.3% | 0.2% |
| Llama C1 | 24.6% | 21.4% | 20.6–25.8% | 52.7% | 0.7% |
| Llama C3 | 25.6% | 21.8% | 20.7–26.8% | 59.0% | 0.1% |

**What changed in the results:**
- **Cut-off answers almost vanished**, which lifted Qwen.
- **Refusals rose sharply:** Qwen C1 went from 18.9% to 41.9%.
- **Not a single-change comparison:** this run changed three things at once relative to step 7, so the two
  should not be compared directly.

From here on every run is a clean, one-change comparison with the previous one. Results are archived in
`artifacts/analysis/final-notask-full-y6wzt4qr/`.

### Step 9. Retrieval routed by a trained classifier: `taskclf-full-4jjdhaa8` (Dec 3)

We wanted retrieval to know the question type without hand-written wording rules and without the benchmark's
label. So we trained a **TF-IDF + logistic-regression question-type classifier**, scored out of fold (96.5%
accurate). Its prediction steers retrieval only when it is at least 50% confident, and **prompts never see it**.

**Effect on evidence:** the share of questions that get every cited document went from 63.0% (no type) to 64.1%
(predicted type); the true label would give 64.7%. NewsEvent rose from 62.8% to 76.7%, and MultiPriceTable fell
from 46.3% to 41.8%.

| | Qwen judge | xVerify | Consensus | Refused |
|---|---|---|---|---|
| Qwen C1 | 41.8% | 38.6% | 38.0–42.7% | 40.0% |
| Qwen C3 | 39.3% | 36.7% | 36.3–39.9% | 46.5% |
| Phi C1 | 40.2% | 31.2% | 30.8–41.0% | 35.5% |
| Phi C3 | 34.6% | 25.7% | 25.1–35.9% | 38.2% |
| Llama C1 | 26.4% | 23.2% | 22.2–27.9% | 51.5% |
| Llama C3 | 28.4% | 23.9% | 22.9–29.6% | 55.1% |

Against step 8, the gain is **+0.8 to +2.2 consensus points**, and it is statistically significant for all six model ×
system combinations. Most of it comes from NewsEvent questions (+8 to +15 points). An embedding-based classifier was also tried; it was less accurate (90.7%) and retrieved
worse, so it was dropped.

### Step 10. Fewer refusals: calculation rules, `calcrules-full-SjCv7juX` (Dec 4–5)

**Diagnosis.** Refusals were 52–73% of all lost points. Every eligible question has a reference answer, so a refusal always scores
zero. Even with every cited document packed, models refused 26–48% of the time. Reading their explanations
showed two causes:
- **Values stated in the question were rejected.** Share counts, prices and hypothetical figures given in the
  question were refused as "not in evidence"; Qwen refused 73% of these questions.
- **Ratios were declared missing.** P/E, P/S, P/B and dividend yield were reported as missing instead of being
  computed from their components.

**Change.** A short addition to the system prompt:
- treat values stated in the question as given facts;
- compute ratios from their components with textbook formulas (P/E, P/S, P/B, dividend yield, market cap,
  per-share values);
- show the arithmetic.

**Pilot (300 questions, xVerify, all models pooled).**
- **Calculation rules:** accuracy rose from 29.6% to 34.8%.
- **Rules plus a forced final answer:** 37.7%, but wrong answers jumped from 25.3% to 46.6%. The forced answer
  mostly turned refusals into wrong answers, so it was not adopted.

**Full run:**

| | Qwen judge | xVerify | Consensus | Refused | Correct when answered |
|---|---|---|---|---|---|
| Qwen C1 | 49.6% | 44.3% | **43.7–50.5%** | 24.4% | 58.7% |
| Qwen C3 | 47.1% | 42.9% | **42.5–48.0%** | 32.4% | 63.0% |
| Phi C1 | 46.3% | 35.9% | **35.3–47.2%** | 25.3% | 47.8% |
| Phi C3 | 39.1% | 29.0% | **28.1–40.5%** | 30.9% | 40.9% |
| Llama C1 | 30.0% | 26.3% | **25.3–31.6%** | 38.8% | 45.4% |
| Llama C3 | 31.9% | 27.0% | **25.6–33.6%** | 42.1% | 45.4% |

**Against step 9:**
- **Accuracy:** +5.7 (Qwen C1), +6.2 (Qwen C3), +4.5 (Phi C1), +3.0 (Phi C3), +3.1 (Llama C1) and +2.7 (Llama C3)
  consensus points. All six are statistically significant under both the judge and consensus.
- **Refusals fell:** Qwen C1 went from 40.0% to 24.4%.
- **Precision fell somewhat:** among answered questions, Qwen C1 dropped from 63.6% to 58.7% correct, because
  some former refusals became wrong answers.

This is the current headline result. The notebook `notebooks/final_results.ipynb` is built from this run.

### Step 11. Error analysis of step 10 (Dec 5)

For Qwen C1: 43.7% right, 24.4% refused, 24.4% wrong, 6.4% graders disagree, 1.1% cut off. Even with all cited
evidence, only 53.5% were right. Findings:

1. **The answer contradicts its own explanation.** 39% of Qwen C1's wrong numeric answers contain the correct
   number in their own explanation. The model writes the answer before working it out. An
   `explanation_first` option (explanation before answer) is built but not yet tested.
2. **Arithmetic slips.** Phi and Llama make arithmetic slips in roughly 30–40% of answers that show their
   working (Qwen about 5%). A calculator step would address this.
3. **A benchmark quirk we chose not to exploit.** All 776 Yes/No NewsSentiment references are "Yes". Nudging
   models toward "Yes" would be fitting the benchmark, so we left it alone.
4. **C3's losses are mostly refusals** (Qwen) **and hedged sentiment answers** (Phi). Giving C3's final step C1's
   instructions is a candidate fix.
5. **More benchmark quirks.** 37 StockPrice references say "only one data point". 111 "which company"
   references are defective: 104 contradict the benchmark's own explanation and 7 name a company that is not in the
   question. These are reported, not fixed.

### Step 12. Better evidence: `retrieval.metric_bundles` (Dec 6)

Only 64% of questions get every cited document. With full evidence, Qwen C1 is right 53.5% of the time; with
partial or no evidence, 24–28%.

The largest fixable cause is that retrieval never requests some lines the answer needs:
- the neighbouring statement lines a ratio uses, such as gross profit for a margin question;
- lines named only by a concept such as "liquidity" or "debt";
- every company and date pairing in questions about several companies at several dates.

Fix 1 packs these as optional evidence after the required rows. The model only receives gap notices for
required evidence.

**Evidence coverage over all 4,439 questions:** 64.1% → **67.4%** of questions get every cited document
(FinancialTable 51.7% → 60.6%). 159 questions gain full coverage and 13 lose it. The gain is the same on two
fixed halves of the questions, so it is not tuned to the questions inspected.

**Measured accuracy:** +0.4 points pooled for C1 and +0.6 for C3, about half the +1.0 to +1.8 estimated from
coverage. Qwen and Phi gain in both systems and Llama C3 gains (five of six cells significant, exact McNemar
p < 0.05); Llama C1 is flat. All of the gain is on FinancialTable questions. Questions that newly got every cited
document rose only from about 8% to 15% correct: they are hard multi-step calculations, so evidence was not their
only problem. Only the 732 questions whose evidence changed were regenerated; answers elsewhere replayed
identically from step 10's cache. Full details: `RETRIEVAL_FIXES.md`.

### Step 13. C3's aggregator answers from all the evidence: `aggdirect-full-Db7xrzM5` (submitted Dec 6)

In step 12, C3's aggregator copies a specialist's answer on 78–88% of questions. Each specialist sees only one
source type, so for a question that needs prices and financial rows together (P/E, P/S, P/B), every specialist
says "insufficient evidence" and the aggregator repeats it. Where C1 answered such a question correctly, C3
refused 47–57% of the time, against 5–6% on questions needing one source type.

`experiments.aggregator_answers_directly` tells the aggregator that each specialist saw only its own type and asks
it to answer from all of the evidence, still cross-checking the specialists' facts and calculations. C1 and the
specialist calls replay from step 12's cache, so only aggregator calls are new. Expect fewer refusals and some
more wrong answers: on questions where C3 refused and C1 answered, C1 was right about as often as wrong.

## What it costs: C1 vs C3 (step 10)

| Model | Calls per question, C1 / C3 | Tokens per question, C1 / C3 | GPU hours for all questions, C1 / C3 |
|---|---|---|---|
| Qwen | 1.00 / 2.07 | 1,882 / 4,562 | 4.9 / 9.0 |
| Phi | 1.00 / 2.07 | 1,465 / 3,637 | 2.4 / 4.8 |
| Llama | 1.00 / 2.07 | 1,604 / 4,035 | 2.8 / 5.5 |

C3 makes about twice the calls, spends about 2.4× the tokens, and takes about twice the GPU time.

## Where C1 vs C3 stands now

- **Qwen and Phi:** C3 scores *below* C1 (Qwen 42.5% vs 43.7%; Phi 28.1% vs 35.3%) while costing about twice as
  much. Qwen C3 is more precise when it answers (63.0% vs 58.7% correct), but it refuses more often.
- **Llama:** C3 and C1 are tied (25.6% vs 25.3%).
- **Every step since step 8 has lifted C1 and C3 together**, so the comparison between them has stayed stable
  while overall accuracy rose by about 7 points (Qwen C1 36.6% → 43.7%).

## Caveats

- **No grader is ground truth.** Read the consensus range as the plausible span. Trust a C3 − C1 difference only
  where all graders agree on its sign.
- **Pilots used 8–10 questions** (300 for the calculation-rules pilot). Treat them as direction-finding, not
  results.
- **Steps 7 and 8 are not a one-change comparison.** Steps 8 → 9 → 10 → 12 each change one thing and are paired
  question by question.
- **Some benchmark references are defective or use non-standard formulas.** For example, EPS is computed from gross
  profit. The prompt keeps textbook definitions, and the denominators keep every question.

## Where to find things

| What | Where |
|---|---|
| Early runs and pilots in detail | `RUN_HISTORY.md` |
| Evidence analysis and fix 1 | `RETRIEVAL_FIXES.md` |
| Results notebook (step 10) | `notebooks/final_results.ipynb`; `FIN_RUN=<run>` rebuilds it for another run |
| Exported tables and figures | `artifacts/analysis/final/` (step 10), `final-notask-full-y6wzt4qr/`, `final-routing-full-bw4trdi4/` |
| Each run's settings, code and job IDs | `artifacts/runs/<run>/source/` and `jobs.json` |

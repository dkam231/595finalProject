# EECS 595 final project: results log, step by step

The chronological record of every run, through step 21 (Dec 10). [595_RESULTS.md](595_RESULTS.md) presents the
same results by topic and is kept current; this log is not extended further.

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
- **C4** (from step 19) is C1 plus one retry when an answer refuses although retrieval found every input the
  question requires. C1 keeps its meaning, and C3 never retries.
- All systems use exactly the same retrieved evidence.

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
| 13. C3 aggregator answers from all evidence | `aggdirect-full-Db7xrzM5` | 44.4% | **44.2%** | 35.8% | 28.8% | 25.2% | 25.9% |
| 18. Calculator (Qwen) and arithmetic recheck | `arithfix-full-rGwXLa5A` | **49.3%** | 44.0% | 36.0% | **29.2%** | 25.4% | 25.8% |
| 19. Refusal retry (C4); C3 specialist fix for Qwen and Phi | `c4retry-full-buW1X2E9` | **50.2%** (C4) | **45.5%** | 36.0% (C4) | **35.5%** | **27.8%** (C4) | 25.8% |
| 21. Retry v2: evidence table, no previous answer (C4) | `c4table-full-7WosVUqx` | **49.7%** (C4) | 45.5% | **39.4%** (C4) | 35.5% | **31.4%** (C4) | 25.8% |

\* Qwen C3 in step 7 covers only 2,019 questions: that run was stopped when the setup was changed.
Step 13 only changes C3; its C1 answers are step 12's. Steps 16 and 17 are 300-question pilots, so they are not in
this table; see their sections. In steps 19 and 21 the C1 columns show C4, which is step 18's C1 plus one retry
of refusals; C1 itself is unchanged from step 18. Step 21 only changes C4; its C3 answers are step 19's.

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

The notebook `notebooks/final_results.ipynb` is built from this run and has not yet been rebuilt for later steps.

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

### Step 13. C3's aggregator answers from all the evidence: `aggdirect-full-Db7xrzM5` (graded Dec 8)

In step 12, C3's aggregator copies a specialist's answer on 78–88% of questions. Each specialist sees only one
source type, so for a question that needs prices and financial rows together (P/E, P/S, P/B), every specialist
says "insufficient evidence" and the aggregator repeats it. Where C1 answered such a question correctly, C3
refused 47–57% of the time, against 5–6% on questions needing one source type.

`experiments.aggregator_answers_directly` tells the aggregator that each specialist saw only its own type and asks
it to answer from all of the evidence, still cross-checking the specialists' facts and calculations. C1 and the
specialist calls replay from step 12's cache, so only aggregator calls are new.

**Measured (consensus low, all 4,439 questions):** Qwen C3 rose from 43.3% to 44.2% (56 gained, 18 lost;
p < 0.001), 0.2 points below Qwen C1, mostly on MultiPriceTable questions. Phi C3 (28.7% → 28.8%) and Llama C3
(26.0% → 25.9%) did not change (p ≈ 0.5): their aggregators still copied a specialist on 76–87% of questions.

### Step 14. Where the remaining points go (Dec 8)

`scripts/analysis/failure_report.py` gives every answer that is not right one primary cause, checked in a fixed
order. Points of C1 accuracy lost to each cause, averaged over the three models (step 13):

| Cause | Points |
|---|---|
| Not every cited document was retrieved | 25.1 |
| Wrong reasoning with all cited evidence | 11.0 |
| Refused with all cited evidence | 8.5 (Llama 14.9) |
| Graders disagree | 4.5 |
| Benchmark defects | 3.7 |
| Broken JSON or cut off | 3.2 (Llama 6.8) |
| The answer contradicts its own explanation | 2.5 |
| A retrieval-gap notice led to a refusal | 2.4 |
| News judgment | 2.3 |

Retrieval is the largest cause but not the largest opportunity: questions missing a cited document are also the
hard ones, and perfect retrieval would add only about 4.6 to 9 points. Two findings led to steps 16–18:
- **Arithmetic.** 60–63% of the Phi and Llama answers that write out their working contain a wrong step (Qwen
  25%), and those answers are right about half as often.
- **C3 hedging.** Phi's C3 trails its C1 by 21.7 points on NewsSentiment. Its specialists were told to "identify
  what evidence would resolve the question", so they hedge ("positive news ... is limited"), and the aggregator
  copies them.

### Step 15. Routing retrieval by source type instead of question type (Dec 8)

A second classifier, trained like the one in step 9, predicts which sources a question needs: prices, financial
statements, news, or prices and statements together ("multi", 211 questions). It is 96.7% accurate out of fold;
multi recall is 73.9%. A CPU job retrieved evidence for all 4,439 questions three ways:
- The current routing reproduces step 13's evidence exactly.
- Routing by the source class alone changes the evidence on 30 questions: 4 gain every cited document and 4 lose
  it. On multi questions, full coverage falls from 33.6% to 31.8%.
- Keeping the current routing and adding both sources for multi questions changes 2 questions.

**Conclusion:** not worth a GPU run. Multi-source questions miss prices for another reason: the price lookup needs
the exact date, and many asked dates (such as 2022-12-31) are not trading days.

### Step 16. Calculator pilot (Dec 8; C1, 300 questions)

`experiments.calculator` offers an exact calculator in the prompt. The model either answers directly or returns
`{"calculations": [...]}`: formulas written with numbers from the evidence. Python evaluates them (`calculator.py`,
which walks an allowlist of syntax and never calls `eval`), and a second call answers with the results. Compared with
step 12's C1 answers to the same 300 questions (consensus low):

| Model | Without | With calculator | Change | Used the calculator |
|---|---|---|---|---|
| Qwen | 44.0% | **49.7%** | **+5.7** (33 gained, 16 lost; p = 0.02) | 50% of questions |
| Phi | 40.3% | 31.0% | −9.3 (p < 0.001) | 0 of 300 |
| Llama | 27.3% | 16.7% | −10.7 (p < 0.001) | 6 of 300 |

- **Qwen uses it as intended.** Refusals halve (20.7% → 10.3%); wrong answers rise (28.0% → 33.7%). 35 of its 390
  formulas could not be evaluated, mostly comparisons (`a > b`) and references to an earlier formula's label.
- **Phi and Llama do not use it, and the extra instructions alone hurt them.** Phi hedges more on news questions
  (refusals 24.7% → 30.7%). Llama's answers double in length, cut-offs rise from 6% to 10%, and 43 of 300 answers
  are not valid JSON. NewsSentiment, which needs no arithmetic, falls 10.4 points across the three models.

**Conclusion:** offer the calculator to Qwen only. Phi and Llama need help that does not change their prompt
(step 18).

### Step 17. C3 specialists answer under C1's rules: pilot (Dec 8; C3, 300 questions)

`experiments.specialist_direct_answers` replaces the end of the specialist prompt. Instead of "identify what
evidence would resolve the question", it gives C1's rules: answer when the evidence supports an answer, say
insufficient evidence only when it does not, and report what partial evidence establishes. Compared with step 13's
C3 answers to the same 300 questions (consensus low):

| Model | Step 13 C3 | Pilot C3 | Change | C1 on these questions |
|---|---|---|---|---|
| Qwen | 42.3% | 45.3% | +3.0 (16 gained, 7 lost; p = 0.09) | 44.0% |
| Phi | 31.0% | **37.7%** | **+6.7** (33 gained, 13 lost; p = 0.005) | 40.3% |
| Llama | 27.3% | 23.0% | −4.3 (13 gained, 26 lost; p = 0.05) | 27.3% |

NewsSentiment rises 10.8 points across the three models (p < 0.001), which is what the change targeted. On these
questions Qwen C3 now beats C1, and Phi's C3 gap to C1 narrows from 9.3 to 2.6 points. Llama gets worse: more of
its answers are cut off (1.7% → 4.7%) and fewer of its answers are right (precision 48.5% → 40.6%).

### Step 18. Arithmetic help: `arithfix-full-rGwXLa5A` (graded Dec 9)

The `experiments` flags now take either `true` or a list of model families. This run turns on two of them:
- **Qwen keeps the calculator** (`calculator: [qwen]`), in C1 and in C3's aggregator. It now also evaluates
  comparisons, `x if test else y`, references to an earlier formula's label, and `min`/`max` of a single value. 19
  of the 35 failed formulas from step 16 now evaluate. The other 16 contain words or variable names instead of
  numbers, ranges written as "a to b", labels that were never defined, or a division by zero.
- **All three get a recheck** (`arithmetic_check`). The first prompt is unchanged. Python recomputes every
  `expression = result` step the answer writes out. Only an answer with a wrong step gets one more call, which shows
  the model its previous answer and the correct results. Offline, on step 13's answers, rechecked answers were right
  16–25% of the time, against 32–37% for answers whose steps check out. If the recheck brought them level, Phi would
  gain about 0.8 points and Llama about 1.5.

The step checker skips steps it cannot trust:
- arithmetic on years;
- a right-hand side that is itself an expression;
- a correction that would change the scale when the step names no unit;
- a result that appears in the question or evidence as a reported figure.

The last guard matters: Llama often copies a reported total and then writes "a + b + c = <reported total>" with
the wrong parts. Without the guard, six correct answers became wrong in the offline check.

A third option, rewriting the number without a call (`arithmetic_repair`), is built and tested but left off. On
step 13's answers it changes only 1–4% of them, grading's rules can confirm few of those, and it cannot fix a
company choice, a Yes/No answer or a direction word that rests on the wrong number.

**Measured against step 13 (consensus low, all 4,439 questions):**

| | Step 13 | Step 18 | Change | Refused | Correct when answered |
|---|---|---|---|---|---|
| Qwen C1 | 44.4% | **49.3%** | **+4.9** (443 gained, 227 lost; p < 0.001) | 22.8% → 12.1% | 58.3% → 56.2% |
| Qwen C3 | 44.2% | 44.0% | −0.2 (p = 0.5) | 28.2% → 28.9% | 61.7% → 62.3% |
| Phi C1 | 35.8% | 36.0% | +0.2 (p = 0.45) | 24.2% → 24.3% | 47.6% → 47.9% |
| Phi C3 | 28.8% | **29.2%** | **+0.4** (25 gained, 5 lost; p < 0.001) | 29.5% → 29.5% | 41.0% → 41.7% |
| Llama C1 | 25.2% | 25.4% | +0.2 (p = 0.3) | 38.2% → 38.3% | 44.9% → 45.4% |
| Llama C3 | 25.9% | 25.8% | −0.1 (p = 0.8) | 41.3% → 41.4% | 46.1% → 46.2% |

- **Qwen C1 gains 4.9 points from the calculator.** It used the calculator on 50.3% of questions (74% of
  FinancialTable, 90% of MultiPriceTable and 68% of StockPrice questions); on those questions accuracy rose from
  31.3% to 40.7%. As in step 16, refusals halved and some became wrong answers, so precision dipped. 308 of 6,375
  formulas (4.8%) still failed to evaluate.
- **Qwen's C3 aggregator rarely uses it** (10.8% of questions). Its other answers changed anyway, because the
  prompt text changed, and lost slightly (13 gained, 31 lost; p = 0.01), so C3 is flat. Qwen's C1 − C3 gap widens
  from 0.2 to 5.3 points.
- **The recheck fires as estimated and helps little.** It fired on 7.9% of Phi's and 9.2% of Llama's C1 answers
  (C3: 3.6% and 6.8%), as the offline estimate predicted. Every other Phi and Llama answer replayed identically from
  step 13. Among rechecked answers, accuracy rose about 2 points in C1 (not significant); only Phi C3's rechecked
  answers gained significantly (18.8% → 31.2%).
- **Why Phi and Llama barely move.** They cannot use the calculator (step 16), and arithmetic is a small part of
  their losses: only 12–18% of their answers write out steps, and those are right only about 30% of the time even
  when every step checks out. Llama's largest loss is refusals: it refuses 38% of C1 questions, and refusals with
  every cited document packed cost it 14.9 points (Phi 6.8). Step 19 targets these.

### Step 19. C4, a second look at refusals: `c4retry-full-buW1X2E9` (graded Dec 10)

**Goal.** After step 18 we set a goal for every model and system: accuracy at least 6% higher, relative, than in
step 13. Qwen C1 already met it.

**C4.** C4 is step 18's C1 pipeline plus one more call when the answer refuses. The name keeps C1 meaning the
answer without a retry. C3 never retries.

The retry is gated. It fires only when the answer is a refusal, by the same rule grading uses, and retrieval
reported no missing required input. On step 18's answers, Qwen was right on 55% of the questions where a Llama
refusal passes this gate and on 36% of Phi's, against about 22% where retrieval had reported a gap. Retrying every
refusal was rejected: forcing an answer in step 10's pilot pushed Llama's wrong answers from 23% to 56%.

The retry repeats the original prompt and adds the refused answer ("YOUR PREVIOUS ANSWER") and a "SECOND LOOK"
note:
- retrieval found every input this question requires;
- values stated in the question are given facts;
- compute ratios, changes and per-share values from their components;
- answer a Yes/No question from what the evidence shows;
- say insufficient evidence only if a needed value is in neither the evidence nor the question, and name it.

**C3 in the same run** gets step 17's specialist change for Qwen and Phi only, because it hurt Llama in the pilot.
Llama's C3 answers are step 18's.

Two checks pass. C4 answers that were not retried are identical to step 18's C1 answers, and Llama C3 is identical
to step 18's.

**Measured (consensus low, all 4,439 questions).** The goal is step 13's accuracy × 1.06.

| | Step 18 | Step 19 | Change | Goal | Met |
|---|---|---|---|---|---|
| Qwen C4 | 49.3% (C1) | **50.2%** | **+0.9** (39 gained, 0 lost; p < 0.001) | 47.1% | yes |
| Phi C4 | 36.0% (C1) | 36.0% | 0.0 (1 gained, 0 lost) | 37.9% | no |
| Llama C4 | 25.4% (C1) | **27.8%** | **+2.4** (105 gained, 0 lost; p < 0.001) | 26.7% | yes |
| Qwen C3 | 44.0% | **45.5%** | **+1.5** (185 gained, 121 lost; p < 0.001) | 46.9% | no |
| Phi C3 | 29.2% | **35.5%** | **+6.3** (466 gained, 188 lost; p < 0.001) | 30.5% | yes |
| Llama C3 | 25.8% | 25.8% | not changed | 27.5% | no |

- **The retry cannot lose points, but most retries refuse again.** A retried answer was a refusal, which already
  scored zero. The retry fired on 267 Qwen, 626 Phi and 1,291 Llama answers (6%, 14% and 29% of questions), as the
  offline count predicted. It ended right for 39 of Qwen's retries (15%), 105 of Llama's (8%) and 1 of Phi's.
  Refusals fell from 12.1% to 9.9% for Qwen and from 38.3% to 32.1% for Llama; Phi's stayed at 24.2%. Step 20
  looks at why.
- **Llama's gain is mostly NewsSentiment.** 95 of its 105 gains are NewsSentiment questions. Its retries answered
  237 of them: all 95 "Yes" answers were right and all 142 "No" answers wrong, because every Yes/No NewsSentiment
  reference is "Yes" (step 11). The retry prompt does not favour either answer. Qwen's gains are mostly
  FinancialTable (20) and StockPrice (16).
- **The specialist change holds for Phi on the full set.** Phi C3 gains 6.3 points, all on NewsSentiment (22.3% →
  52.2%; 314 gained, 24 lost), the type the change targeted. Its sentiment answers changed from hedged text to Yes
  or No: "Yes" answers rose from 53 to 481 of 971. Correct when answered rose from 41.7% to 53.3%. Phi C3 is now 0.5
  points behind Phi C1 (36.0%), down from 7.0 points in step 13.
- **Qwen C3 gains 1.5 points** (NewsSentiment +2.0, FinancialTable +1.4), short of its goal.

### Step 20. Why Phi refuses again, and where the points go now (Dec 10)

`scripts/analysis/refusal_audit.py` reads every retry and every refusal that names a missing value. The step 14
loss budget was rebuilt for step 19.

1. **Phi copies the answer it is shown.** The retry prompt places the refused answer, as JSON, just before "Return
   the final JSON answer". 68% of Phi's 626 retries are byte-identical to the refused answer, and 99.5% give the
   same answer. Llama (74% same answer) and Qwen (63%) copy less, but still often. The gate judged these questions
   answerable because Qwen answers them, not because the retrying model could: Qwen's C4 is right on 40% of the
   questions Phi retried and 56% of Llama's, some of them Yes/No news questions.
2. **Refusals call packed values missing.** We checked refusals that say a stock price, share count or dividend is
   missing against the evidence that was packed. A row of that kind was packed for every named company in 179 Phi
   C1 refusals (4.0% of all its answers), 171 Llama C1 (3.9%), 191 Qwen C3 (4.3%), 244 Phi C3 (5.5%) and 285 Llama
   C3 (6.4%); Qwen C1 has only 12. These are upper bounds, because the check does not match dates. Refusals saying
   the question needs more trading days than given are mostly true (381 of 470): the evidence holds one day, and the
   reference relies on a convention the question does not state. We leave those alone.
3. **Qwen's C3 aggregator does not compute what C4 computes.** On 234 questions C4 is right and C3 refuses. C4 used
   the calculator on 85% of them and C3's aggregator on none: it repeats the specialists' "stock price missing",
   although each specialist saw only one source type.
4. **Checked and set aside:**
   - wrong numeric comparisons in explanations, which are rare and do not predict wrong answers;
   - "stock price on a date" questions whose reference is a different price field from the one answered, a
     benchmark ambiguity;
   - Llama's broken JSON: formulas left unquoted as the answer, 66 C1 and 33 C3 answers that repeat until the
     8,192-token limit, and nested objects. Together they cost Llama 7.0 C1 points, split among several small
     causes.

Points of accuracy by cause, averaged over the three models (step 19; compare step 14):

| Cause | C4 | C3 |
|---|---|---|
| Right | 38.0 | 35.6 |
| Not every cited document was retrieved | 24.2 | 25.1 |
| Wrong reasoning with all cited evidence | 11.9 | 10.8 |
| Refused with all cited evidence | 6.2 (Llama 10.7) | 10.3 (Llama 14.9) |
| Graders disagree | 4.8 | 4.5 |
| Benchmark defects | 3.6 | 3.7 |
| Broken JSON or cut off | 3.2 (Llama 7.0) | 1.8 |
| News judgment | 2.9 | 2.4 |
| The answer contradicts its own explanation | 2.2 | 1.5 |
| A retrieval-gap notice led to a refusal | 2.0 | 2.3 |
| Refused for wanting more days or a stricter date than the benchmark gives | 0.9 | 2.0 |

Against step 14's C1, refusals with all cited evidence fell from 8.5 to 6.2 points. Llama's news-judgment loss
roughly doubled (2.3 → 4.4) because some retried refusals became wrong "No" answers. Refusals with all cited
evidence are still the largest cause a prompt change can reach, especially in C3.

### Step 21. Retry v2 and an evidence table for C3's aggregator (graded Dec 10)

Both changes use a new function, `evidence_table`, which restates the packed evidence as one line per company and
date, for example `Illumina, Inc. | 2022-03-03 (day) | closePrice 331.95 USD`. Large values are also written out
(`2070000000 USD (= 2.07 billion)`), and each news excerpt becomes the sentence that first names the company.
- **C4 retry v2** (`experiments.refusal_retry_table`; full run `c4table-full-7WosVUqx`). The retry no longer shows
  the refused answer. It shows the table and the question, with the same instructions.
- **C3 aggregator table** (`experiments.aggregator_evidence_table`; 300-question C3 pilot
  `c3table-pilot-zrrSdz4v`). The aggregator gets the table after the specialist reports, with a note that a
  specialist reporting a value missing saw only its own type of evidence. C3 still never retries.

With both flags off, 3,684 stored answers from step 19 (8,154 model calls) replay with identical prompts. With each
flag on, only the retry or aggregator calls change, so everything else replays from step 19's cache. Checks after
grading: the same 267, 626 and 1,291 answers were retried; every C4 answer that was not retried, and every C3 answer
in the full run, is identical to step 19's; in the pilot, every specialist call is identical to step 19's.

**C4 retry v2 (consensus low, all 4,439 questions):**

| | Step 19 (v1) | Step 21 (v2) | Change | Goal | Met |
|---|---|---|---|---|---|
| Qwen C4 | 50.2% | 49.7% | −0.5 (6 gained, 28 lost; p < 0.001) | 47.1% | yes |
| Phi C4 | 36.0% | **39.4%** | **+3.4** (149 gained, 1 lost; p < 0.001) | 37.9% | yes |
| Llama C4 | 27.8% | **31.4%** | **+3.6** (192 gained, 33 lost; p < 0.001) | 26.7% | yes |

- **Phi stops copying.** None of its retries is byte-identical to the refused answer (68% in step 19), and 33%
  give the same answer (99.5%). 24% of its retries are now right. The gains are spread across question types:
  StockPrice +64, NewsSentiment +40, MultiPriceTable +23, FinancialTable +18.
- **Llama answers more, and part of its gain is the Yes-only news references.** 20% of its retries are right and
  35% wrong. On NewsSentiment it now answers almost every retried question: all 137 "Yes" answers are right and all
  317 "No" answers wrong, a net +45 questions there (76 gained, 31 lost). Its other gains are StockPrice (+67),
  FinancialTable (+31) and MultiPriceTable (+11). 9% of its retries are cut off.
- **Qwen does worse with v2.** 88% of its retries refuse again (64% in step 19), and it loses 26 of step 19's
  FinancialTable and StockPrice gains. Its retried questions are the hardest: only 46% have every cited document,
  against 64–69% for Phi and Llama.
- **Refusals with all cited evidence halve**, from 6.2 to 3.1 points on average (Llama 10.7 → 5.0, Phi 6.8 →
  3.0). Refusals that call a packed value missing fall from 179 to 104 for Phi C4 and from 171 to 105 for Llama.

**C3 aggregator table (pilot, 300 questions, against step 19's C3 on the same questions):**

| Model | Step 19 C3 | With table | Change |
|---|---|---|---|
| Qwen | 45.7% | 47.7% | +2.0 (7 gained, 1 lost; p = 0.07) |
| Phi | 37.7% | 37.3% | −0.4 (2 gained, 3 lost; p = 1.0) |
| Llama | 27.0% | 27.3% | +0.3 (3 gained, 2 lost; p = 1.0) |

The aggregator changed its answer on 56–73% of questions, but almost never from wrong to right or back. Only Qwen
shows a hint of a gain, and it is not significant at this size.

## What it costs

Step 10, when every system made plain calls:

| Model | Calls per question, C1 / C3 | Tokens per question, C1 / C3 | GPU hours for all questions, C1 / C3 |
|---|---|---|---|
| Qwen | 1.00 / 2.07 | 1,882 / 4,562 | 4.9 / 9.0 |
| Phi | 1.00 / 2.07 | 1,465 / 3,637 | 2.4 / 4.8 |
| Llama | 1.00 / 2.07 | 1,604 / 4,035 | 2.8 / 5.5 |

C3 makes about twice the calls, spends about 2.4× the tokens, and takes about twice the GPU time.

From step 18 on, every system can make extra calls: Qwen's calculator, the arithmetic recheck and, in C4, the
retry. Per question in steps 18 and 19:

| Model | Calls, C1 / C4 / C3 | Tokens, C1 / C4 / C3 |
|---|---|---|
| Qwen | 1.51 / 1.57 / 2.19 | 2,886 / 3,024 / 5,435 |
| Phi | 1.08 / 1.22 / 2.11 | 1,651 / 1,915 / 3,891 |
| Llama | 1.09 / 1.39 / 2.14 | 1,867 / 2,640 / 4,530 |

The retry adds 0.06 (Qwen) to 0.30 (Llama) calls per question. C3 still costs about 1.4–2× C1's calls and
1.9–2.4× its tokens.

## Where C1 vs C3 stands now

As of step 19 (full runs; C1 is step 18's):
- **Qwen:** C3 trails C1 by 3.8 points (45.5% vs 49.3%). The calculator widened the gap from 0.2 to 5.3 points in
  step 18, because C1 uses it and C3's aggregator rarely does; the specialist change narrowed it again.
- **Phi:** C3 has nearly caught up with C1 (35.5% vs 36.0%), up from a 7-point gap in step 13, thanks to the
  specialist change.
- **Llama:** C3 and C1 are tied (25.8% vs 25.4%).
- **C4** (step 21's retry) adds 0.4 points over C1 for Qwen, 3.4 for Phi and 6.0 for Llama, at 0.06–0.30 extra
  calls per question. Every C4 model meets its goal.
- **Steps 8 to 12 lifted C1 and C3 together**, so the comparison between them stayed stable while overall
  accuracy rose by about 8 points (Qwen C1 36.6% → 44.4%). Steps 18 and 19 moved them apart for Qwen and together
  for Phi.

Two goals are still missed: Qwen C3 (45.5%, goal 46.9%) and Llama C3 (25.8%, goal 27.5%). The aggregator table
pilot (step 21) shows a non-significant +2.0 for Qwen and nothing for Llama.

## Caveats

- **No grader is ground truth.** Read the consensus range as the plausible span. Trust a C3 − C1 difference only
  where all graders agree on its sign.
- **Pilots used 8–10 questions** (300 for the calculation-rules, calculator and C3 specialist pilots). Treat them as
  direction-finding, not results. With 300 questions per model, only changes of about 3 points or more are
  reliable.
- **Steps 7 and 8 are not a one-change comparison.** Steps 8 → 9 → 10 → 12 → 13 → 18 each change one thing and
  are paired question by question. Step 19 changes two things, but each system sees only one: C4 gets the retry
  and C3 the specialist change.
- **Some benchmark references are defective or use non-standard formulas.** For example, EPS is computed from gross
  profit. The prompt keeps textbook definitions, and the denominators keep every question.
- **Gains on Yes/No news questions are inflated by the benchmark.** Every Yes/No NewsSentiment reference is "Yes",
  so any change that turns refusals or hedged answers into Yes/No answers gains there, whichever way the model
  leans. Most of Llama's C4 gain and all of Phi's C3 gain in step 19 are on NewsSentiment, as is over a quarter
  of Llama's step 21 gain (45 of 159 questions). No prompt favours Yes, and Llama's retries answer "No" more often than "Yes", but on a
  benchmark with "No" references these gains would likely be smaller.
- **C4 is not C1.** C4 makes a second call on some refusals, so C1 vs C3 compares step 18's C1 answers, without a
  retry, against C3.

## Where to find things

| What | Where |
|---|---|
| Early runs and pilots in detail | `RUN_HISTORY.md` |
| Evidence analysis and fix 1 | `RETRIEVAL_FIXES.md` |
| Results notebook (step 10) | `notebooks/final_results.ipynb`; `FIN_RUN=<run>` rebuilds it for another run |
| Exported tables and figures | `artifacts/analysis/final/` (step 10), `final-notask-full-y6wzt4qr/`, `final-routing-full-bw4trdi4/` |
| Each run's settings, code and job IDs | `artifacts/runs/<run>/source/` and `jobs.json` |
| Run against run, question by question | `scripts/analysis/compare_graded_runs.py --control <run> --treatment <run>` |
| Loss budget and failure causes (step 14) | `scripts/analysis/failure_table.py`, `failure_report.py` → `artifacts/analysis/failures-<run>/` |
| Source classifier and its retrieval check (step 15) | `scripts/task_classifier/train_source_classifier.py`, `compare_source_routing.py` |
| Calculator pilot report (step 16) | `scripts/analysis/calculator_pilot.py` → `artifacts/analysis/calculator-calc-pilot-xCB0n8St/` |
| Offline estimate of the arithmetic checker (step 18) | `scripts/analysis/repair_estimate.py` → `artifacts/analysis/repair-<run>/` |
| Step 18 and 19 comparisons | `artifacts/analysis/compare-aggdirect-full-Db7xrzM5-vs-arithfix-full-rGwXLa5A/`, `compare-arithfix-full-rGwXLa5A-vs-c4retry-full-buW1X2E9/`, `compare-aggdirect-full-Db7xrzM5-vs-c4retry-full-buW1X2E9/` (ignore section 4 of each report: it compares step 10's evidence with step 12's) |
| Retry and false-refusal audit (step 20) | `scripts/analysis/refusal_audit.py --run <run>` → `artifacts/analysis/refusal-audit-<run>/` |
| Loss budgets for steps 18, 19 and 21 | `artifacts/analysis/failures-arithfix-full-rGwXLa5A/`, `failures-c4retry-full-buW1X2E9/`, `failures-c4table-full-7WosVUqx/` |
| Step 21 comparisons | `artifacts/analysis/compare-c4retry-full-buW1X2E9-vs-c4table-full-7WosVUqx/`, `compare-aggdirect-full-Db7xrzM5-vs-c4table-full-7WosVUqx/`, `compare-c4retry-full-buW1X2E9-vs-c3table-pilot-zrrSdz4v/`; retry audit in `refusal-audit-c4table-full-7WosVUqx/` |

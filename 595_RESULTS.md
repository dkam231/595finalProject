# EECS 595 final project: results

**Question.** On financial questions, does splitting the work across specialist agents (**C3**) answer more
questions correctly than one model call over the same retrieved evidence (**C1**)? Do two cheaper add-ons to the
single call do better: a hallucination guard (**C2**) and a second look at refusals (**C4**)? And what does each
cost?

**Benchmark.** FinTMMBench has 5,676 questions. 1,237 are excluded for every system because they need a chart
image or lack the company or cutoff date that retrieval needs, which leaves **4,439 eligible questions**.
There are five question types: FinancialTable, StockPrice, NewsSentiment, NewsEvent and MultiPriceTable.

**Models.** Three small open models run locally on one A40 GPU as GGUF checkpoints on llama.cpp, with greedy
decoding: **Qwen3.5-4B, Phi-4-mini-instruct and Llama-3.2-3B-Instruct**. Qwen runs with thinking off. (The first
full comparison, `routing`, used Phi-4-mini-reasoning and Qwen with thinking on; see Section 3.)

**Systems.** All four see exactly the same retrieved evidence. C2 and C4 start from C1's own first call.
- **C1** makes one call per question over the retrieved evidence. Since `arithfix`, Qwen may ask for a
  calculator and get a second call with the results, and any model gets one more call when Python finds a wrong
  arithmetic step in its answer (Section 7).
- **C2** is C1 plus a hallucination guard. LettuceDetect checks the answer against the evidence, and a flagged
  answer is re-prompted with the unsupported spans, at most twice (Section 9).
- **C3** consults a technical, a sentiment and a financial specialist, each only when evidence of its type was
  retrieved, then makes one aggregator call.
- **C4** is C1 plus one retry when an answer refuses although retrieval found every input the question requires
  (Section 6). C3 never retries.

**Accuracy** is correct answers divided by all 4,439 eligible questions, under the consensus grader's low end
(Section 2). Refusals, answers cut off at the token limit and missing answers all count as wrong.

**How the comparisons work.** From `notask` on, each full run changes one thing and is paired question by
question with the run before it. "Gained" and "lost" count questions that went from wrong to right and back, and
p-values are exact McNemar tests on those counts. Calls a change does not touch replay from the previous run's
generation cache, so every answer it does not touch is byte-identical; each comparison below checked this. Runs
are named by the prefix of their folder in `artifacts/runs/`; Appendix A lists them in order, and
[595_RESULTS_LOG.md](595_RESULTS_LOG.md) has the chronological log.

## 1. Main results

Accuracy (consensus low, all 4,439 questions) in the C1–C4 sweep `sweep-full-CZIqVO3l`, which runs all four
systems in one run folder. Brackets show the change from C1 in points, and * marks p < 0.05 on an exact McNemar
test against C1 on the same questions.

| Model | C1 | C2 | C3 | C4 |
|---|---|---|---|---|
| Qwen | 49.3% | 48.4% (−0.9*) | 46.7% (−2.6*) | **49.7%** (+0.4*) |
| Phi | 36.0% | 35.1% (−0.9*) | 35.3% (−0.7) | **39.4%** (+3.4*) |
| Llama | 25.4% | 25.2% (−0.2) | 25.8% (+0.4) | **31.4%** (+5.9*) |
| Mean | 36.9% | 36.2% | 35.9% | **40.1%** |

The sweep's C1 and C4 answers are byte-identical to `arithfix`'s C1 and `c4table`'s C4 (0 differences each), so
those numbers did not move. C3's specialists replay `c4retry`'s, and its aggregator now also gets the evidence
table (Section 8). Only C2 and the C3 aggregator are new generations.

Under every grader, C4 is the best system for every model and C2 is below C1; C3 is below C1 for Qwen and Phi
and above it for Llama:

| Model | Grader | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| Qwen | Qwen judge | 57.5% | 55.8% | 52.1% | **57.9%** |
| Qwen | xVerify | 49.8% | 49.0% | 47.2% | **50.2%** |
| Qwen | Consensus high | 58.5% | 56.9% | 52.9% | **58.9%** |
| Phi | Qwen judge | 47.6% | 45.7% | 42.8% | **51.2%** |
| Phi | xVerify | 36.7% | 35.9% | 36.2% | **40.1%** |
| Phi | Consensus high | 48.5% | 46.7% | 43.8% | **52.2%** |
| Llama | Qwen judge | 30.0% | 29.7% | 32.3% | **36.5%** |
| Llama | xVerify | 26.6% | 26.4% | 27.0% | **32.6%** |
| Llama | Consensus high | 31.6% | 31.4% | 33.8% | **38.4%** |

- **C4 is the best system for every model under every grader.** It adds 0.4 (Qwen), 3.4 (Phi) and 5.9 (Llama)
  points over C1 and never loses a question C1 got right (17, 149 and 264 gained, 0 lost), because it only
  re-asks refusals. It costs 0.06–0.31 extra calls per question. Part of Llama's gain comes from the benchmark's
  Yes-only news references (Section 10).
- **C2, the hallucination guard, lowers accuracy for every model and under every grader** (−0.9, −0.9 and −0.2
  points; significant for Qwen and Phi). It re-prompts 13–15% of answers, and of the 899 answers it changes, 487
  become refusals. Precision rises by 0.4–1.7 points: the guard makes the models more cautious, not more accurate
  (Section 9).
- **C3 does not beat C1 for Qwen or Phi** (−2.6 and −0.7) and is level for Llama (+0.4, p = 0.42), for 1.5–2× the
  calls and 2.1–2.6× the tokens (Sections 8 and 11). The aggregator's evidence table lifted Qwen's C3 by 1.2 points
  over `c4table`'s C3 (p < 0.001) and left Phi and Llama unchanged.

**Goals.** After `arithfix` we set a goal for every model and system: accuracy at least 6% higher, relative, than
in `aggdirect` (that run's accuracy × 1.06). C2 and C4 are measured against C1's goal.

| Model | C1/C2/C4 goal | C1 | C2 | C4 | C3 goal | C3 |
|---|---|---|---|---|---|---|
| Qwen | 47.1% | 49.3% (met) | 48.4% (met) | 49.7% (met) | 46.9% | 46.7% (missed by 0.2) |
| Phi | 37.9% | 36.0% (missed) | 35.1% (missed) | 39.4% (met) | 30.5% | 35.3% (met) |
| Llama | 26.7% | 25.4% (missed) | 25.2% (missed) | 31.4% (met) | 27.5% | 25.8% (missed) |

**By question type.** Same run and grader. Brackets show the change from C1, and * marks p < 0.05 on an exact
McNemar test against C1. Changes are computed before rounding, so a few differ by 0.1 from the rounded
accuracies.

*Qwen*

| Type | n | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| FinancialTable | 1,560 | 47.1% | 45.6% (−1.5*) | 45.3% (−1.8) | 47.7% (+0.6*) |
| StockPrice | 1,189 | 41.9% | 40.7% (−1.2*) | 36.6% (−5.3*) | 42.3% (+0.4) |
| NewsSentiment | 971 | 66.8% | 67.1% (+0.3) | 67.0% (+0.2) | 66.9% (+0.1) |
| NewsEvent | 425 | 47.3% | 46.8% (−0.5) | 46.8% (−0.5) | 47.5% (+0.2) |
| MultiPriceTable | 294 | 35.7% | 35.0% (−0.7) | 27.2% (−8.5*) | 36.1% (+0.3) |
| All | 4,439 | 49.3% | 48.4% (−0.9*) | 46.7% (−2.6*) | 49.7% (+0.4*) |

*Phi*

| Type | n | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| FinancialTable | 1,560 | 35.9% | 34.4% (−1.5*) | 31.3% (−4.6*) | 37.1% (+1.2*) |
| StockPrice | 1,189 | 31.1% | 30.4% (−0.7) | 31.0% (−0.1) | 36.5% (+5.4*) |
| NewsSentiment | 971 | 44.1% | 44.0% (−0.1) | 51.5% (+7.4*) | 48.2% (+4.1*) |
| NewsEvent | 425 | 43.1% | 42.1% (−0.9) | 40.9% (−2.1) | 44.0% (+0.9) |
| MultiPriceTable | 294 | 19.4% | 18.4% (−1.0) | 12.6% (−6.8*) | 27.2% (+7.8*) |
| All | 4,439 | 36.0% | 35.1% (−0.9*) | 35.3% (−0.7) | 39.4% (+3.4*) |

*Llama*

| Type | n | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| FinancialTable | 1,560 | 28.5% | 28.4% (−0.1) | 29.9% (+1.4) | 30.8% (+2.2*) |
| StockPrice | 1,189 | 26.8% | 26.5% (−0.3) | 25.5% (−1.3) | 32.6% (+5.8*) |
| NewsSentiment | 971 | 17.5% | 17.5% (±0.0) | 20.9% (+3.4*) | 31.9% (+14.4*) |
| NewsEvent | 425 | 35.1% | 34.8% (−0.2) | 32.0% (−3.1) | 36.9% (+1.9*) |
| MultiPriceTable | 294 | 15.3% | 15.0% (−0.3) | 12.6% (−2.7) | 19.4% (+4.1*) |
| All | 4,439 | 25.4% | 25.2% (−0.2) | 25.8% (+0.4) | 31.4% (+5.9*) |

- **C3 loses most where a question needs prices and statements together**: MultiPriceTable (Qwen −8.5, Phi
  −6.8) and, for Qwen, StockPrice (−5.3). Each specialist sees one source type, so they report values missing and
  the aggregator repeats them (Section 8). The evidence table about halved Qwen's MultiPriceTable loss (−16.0 in
  `c4table`'s C3).
- **C3's only gains are on NewsSentiment** (Phi +7.4, Llama +3.4), where every Yes/No reference is "Yes"
  (Section 10).
- **C4 never loses to C1 on a question type.** Phi and Llama gain on almost every type, most on StockPrice (+5 to
  +6) and Phi's MultiPriceTable (+7.8). Llama's +14.4 on NewsSentiment carries the same Yes-only caveat. Qwen's
  C4 is level with C1 on every type, because only 6% of its answers are retried.
- **C2 never gains significantly on a type.** Its losses are largest on FinancialTable (Qwen and Phi −1.5) and
  Qwen's StockPrice (−1.2), where the answers it loses are mostly derived values and comparisons that the
  evidence does not state word for word (Section 9).
- **Question type matters as much as the model.** NewsSentiment is Qwen's easiest type (66.8%) and one of Llama's
  hardest (17.5% in C1). MultiPriceTable is the hardest type for every model.

**How accuracy rose.** Full runs, consensus low:

| Run | Change | Qwen C1 | Qwen C3 | Phi C1 | Phi C3 | Llama C1 | Llama C3 |
|---|---|---|---|---|---|---|---|
| `run_0003` | First full baseline (rules only) | 0.02% | — | 2.57% | — | 3.36% | — |
| `routing` | First full C1 vs C3 | 28.3% | 33.5%* | 34.9% | 33.5% | 22.0% | 22.8% |
| `notask` | Task label removed, thinking off | 36.6% | 35.3% | 29.9% | 24.3% | 20.6% | 20.7% |
| `taskclf` | Retrieval routed by a trained classifier | 38.0% | 36.3% | 30.8% | 25.1% | 22.2% | 22.9% |
| `calcrules` | Calculation rules in the prompt | 43.7% | 42.5% | 35.3% | 28.1% | 25.3% | 25.6% |
| `bundles` | Better evidence | 44.4% | 43.3% | 35.8% | 28.7% | 25.2% | 26.0% |
| `aggdirect` | C3 aggregator answers from all evidence | 44.4% | 44.2% | 35.8% | 28.8% | 25.2% | 25.9% |
| `arithfix` | Calculator (Qwen) and arithmetic recheck | 49.3% | 44.0% | 36.0% | 29.2% | 25.4% | 25.8% |
| `c4retry` | C4 retry v1; C3 specialist fix (Qwen, Phi) | 50.2% (C4) | 45.5% | 36.0% (C4) | 35.5% | 27.8% (C4) | 25.8% |
| `c4table` | C4 retry v2 | 49.7% (C4) | 45.5% | 39.4% (C4) | 35.5% | 31.4% (C4) | 25.8% |
| `sweep` | C1–C4 in one run; C2 guard; aggregator evidence table | 49.3% | 46.7% | 36.0% | 35.3% | 25.4% | 25.8% |

\* Qwen C3 in `routing` covers only 2,019 questions: that run was stopped when the setup changed (Section 3).
In the `c4retry` and `c4table` rows the C1 columns show C4; C1 itself stays `arithfix`'s. `aggdirect` changes only
C3, and `c4table` only C4. The `sweep` row shows C1 again: its C1 is `arithfix`'s, and its C2 and C4 are in the
first table of this section.

The jump from the first baseline mixes better systems with a better grader. On the rules alone, the yardstick of
the first baseline, Qwen C1 went from 0.02% to 30.7% by `calcrules`.

## 2. How answers are scored

Every answer first goes through **deterministic rules** (number and entity matching). The rules decide what they
can; a model grader decides the rest. There are three graders:

| Grader | What decides an answer the rules cannot |
|---|---|
| **Qwen judge** | Qwen3.5-4B with a written rubric (v2). Lenient: it sometimes accepts the wrong company or direction. |
| **xVerify** | xVerify-3B-Ib, a model trained only to check answers against references. Strict: it rejects some correct paraphrases. |
| **Consensus** | Correct only when both model graders agree. The low end counts their disagreements as wrong, the high end as right. |

Both model graders must pass contract test cases before grading anything. Some rubric fixes and three xVerify
test cases came from errors seen while grading `routing`; neither grader was tuned to favour any system. All full
runs from `routing` on use the same grader versions (IDs `772b356a479f87fc`, `20a8329849541bad`,
`ab23a1e6379e2713`), so their scores are directly comparable. A grader verdict is cached by answer text and
reference, so an unchanged answer keeps its verdict across runs.

The graders disagree enough to matter. In `calcrules` the consensus range is 5.5–12.4 points wide:

| | Qwen judge | xVerify | Consensus | Refused | Correct when answered |
|---|---|---|---|---|---|
| Qwen C1 | 49.6% | 44.3% | 43.7–50.5% | 24.4% | 58.7% |
| Qwen C3 | 47.1% | 42.9% | 42.5–48.0% | 32.4% | 63.0% |
| Phi C1 | 46.3% | 35.9% | 35.3–47.2% | 25.3% | 47.8% |
| Phi C3 | 39.1% | 29.0% | 28.1–40.5% | 30.9% | 40.9% |
| Llama C1 | 30.0% | 26.3% | 25.3–31.6% | 38.8% | 45.4% |
| Llama C3 | 31.9% | 27.0% | 25.6–33.6% | 42.1% | 45.4% |

The rules alone undercount badly. In the Nov 27 pilot, the original strict scorer gave 4 of 24 correct where the
improved rules gave 10 of 24. Rules-only accuracy is the one yardstick that spans every early full run (the rules
were extended after the first baseline, so its line is approximate):

| Run | Qwen C1 | Qwen C3 | Phi C1 | Phi C3 | Llama C1 | Llama C3 |
|---|---|---|---|---|---|---|
| `run_0003` (rules as of Nov 28) | 0.02% | — | 2.57% | — | 3.36% | — |
| `routing` | 19.6% | 23.4% | 20.6% | 20.6% | 11.0% | 9.1% |
| `notask` | 26.2% | 25.7% | 13.0% | 4.7% | 10.5% | 8.3% |
| `taskclf` | 27.0% | 26.3% | 13.6% | 4.8% | 11.3% | 8.8% |
| `calcrules` | 30.7% | 29.8% | 14.9% | 4.7% | 11.8% | 9.4% |

## 3. What had to be fixed before the numbers meant anything

- **Output caps.** In the first full baseline (`run_0003`, 1,024-token output cap), thinking used up the cap on
  4,405 of Qwen's 4,439 questions and reasoning on 1,979 of Phi-4-mini-reasoning's, while Llama refused 3,314.
  Four passages of TF-IDF retrieval rarely held the needed rows, and exact match was the wrong scorer for
  free-text answers. Runs `run_0004` to `run_0008` and the retrieval pilots after them fixed the plumbing: C3,
  a 131,072-token context and 8,192-token caps.
- **An oracle in the first full comparison.** `routing` let the benchmark's task label steer retrieval and appear
  in the prompt, which a real system would not have. Qwen also ran with thinking on (about 135 s per question,
  39.6% of C1 answers cut off at 8,192 tokens), and Phi was the reasoning variant (16.2% cut off).
- **`notask` removed all three.** Neither retrieval nor the prompt sees the task label (company, period and cutoff
  are still passed), Qwen runs with thinking off, and Phi-4-mini-instruct replaces the reasoning variant. Cut-off
  answers almost vanished (Qwen C1 0.4%), and refusals rose sharply (Qwen C1 18.9% → 41.9%). It changed three
  things at once, so it should not be compared with `routing` directly. Every later run changes one thing.
- **Prompt pilots** on 10 questions (an evidence check before answering, news guidance, a forced final answer)
  changed little, so the full runs kept the standard prompt.

## 4. Where the points go

`scripts/analysis/failure_report.py` gives every answer that is not right one primary cause, checked in a fixed
order. Points of accuracy, averaged over the three models:

| Cause | C1 (`aggdirect`) | C4 (`c4retry`) | C3 (`c4retry`) |
|---|---|---|---|
| Right | 35.1 | 38.0 | 35.6 |
| Not every cited document was retrieved | 25.1 | 24.2 | 25.1 |
| Wrong reasoning with all cited evidence | 11.0 | 11.9 | 10.8 |
| Refused with all cited evidence | 8.5 (Llama 14.9) | 6.2 (Llama 10.7) | 10.3 (Llama 14.9) |
| Graders disagree | 4.5 | 4.8 | 4.5 |
| Benchmark defects | 3.7 | 3.6 | 3.7 |
| Broken JSON or cut off | 3.2 (Llama 6.8) | 3.2 (Llama 7.0) | 1.8 |
| News judgment | 2.3 | 2.9 | 2.4 |
| The answer contradicts its own explanation | 2.5 | 2.2 | 1.5 |
| A retrieval-gap notice led to a refusal | 2.4 | 2.0 | 2.3 |
| Refused for wanting more days or a stricter date than the benchmark gives | not separated | 0.9 | 2.0 |

- **Retrieval is the largest cause but not the largest opportunity** (Section 5): the questions missing a cited
  document are also the hard ones.
- **Refusals with every cited document packed** are the largest cause a prompt change can reach. They led to the
  calculation rules and to C4 (Section 6). C4 v2 halves them again, from 6.2 to 3.1 points.
- **Wrong reasoning** includes arithmetic slips (Section 7).
- **Llama's broken JSON** is spread over several small causes: formulas left unquoted as the answer, 66 C1 and 33
  C3 answers that repeat until the 8,192-token limit, and nested objects.

## 5. Retrieval

Retrieval is focused BM25 from the Nov 27 pilots. It routes by source type, date, company and metric, reserves
evidence for each required company, metric and period, and sends only relevant table fields and short
company-focused news excerpts (at most 12 passages and 12,000 characters). Rules expand derived metrics (working
capital, ROE, ROA, book value per share, leverage) into their inputs, match metric-name variants, retrieve
quarters individually, read spelled-out periods, and extend the cutoff for "following quarters" questions.

**Routing by a trained question-type classifier (`taskclf`).** After the task label was removed, retrieval still
needed the question type. A TF-IDF + logistic-regression classifier is 96.5% accurate out of fold. Its prediction
steers retrieval only when it is at least 50% confident, and prompts never see it.
- Evidence: the share of questions that get every cited document rose from 63.0% (no type) to 64.1%; the true
  label would give 64.7%. NewsEvent rose from 62.8% to 76.7%, and MultiPriceTable fell from 46.3% to 41.8%.
- Accuracy: +0.8 to +2.2 consensus points, significant for all six model × system pairs, mostly on NewsEvent
  (+8 to +15).
- An embedding-based classifier was less accurate (90.7%) and retrieved worse, so it was dropped.

**Packing the lines a calculation needs (`bundles`, `retrieval.metric_bundles`).** Retrieval never requested some
lines the answer needs: the neighbouring statement lines a ratio uses (gross profit for a margin question), lines
named only by a concept such as "liquidity", and every company and date pairing in questions about several
companies at several dates. The fix packs these as optional evidence after the required rows; gap notices still
cover only required evidence.
- Evidence: 64.1% → 67.4% of questions get every cited document (FinancialTable 51.7% → 60.6%); 159 questions
  gain full coverage and 13 lose it. The gain is the same on two fixed halves of the questions, so it is not tuned
  to the questions inspected.
- Accuracy: +0.4 points pooled for C1 and +0.6 for C3, about half the +1.0 to +1.8 estimated from coverage. Five
  of six model × system pairs gain significantly (Llama C1 is flat), all on FinancialTable. Questions that newly
  got every cited document rose only from about 8% to 15% correct: they are hard multi-step calculations.

**Routing by source type instead (not adopted).** A second classifier predicts which sources a question needs
(prices, statements, news, or prices and statements together); it is 96.7% accurate out of fold. Routing by it
changes the evidence on 30 questions (4 gain full coverage, 4 lose it); adding both sources for "multi" questions
changes 2. Multi-source questions miss prices for another reason: the price lookup needs the exact date, and many
asked dates (such as 2022-12-31) are not trading days.

**The ceiling.** Not every cited document is retrieved for 24–25 points of questions (Section 4). With full
evidence, Qwen C1 was right 53.5% of the time (`calcrules`), against 24–28% with partial or no evidence. But the
questions missing a document are also the hard ones: perfect retrieval would add only about 4.6 to 9 points.

## 6. Refusals, and C4

Every eligible question has a reference answer, so a refusal always scores zero.

**Calculation rules (`calcrules`).** In `taskclf`, refusals were 52–73% of all lost points, and models refused
26–48% of questions even with every cited document packed. Their explanations showed two causes: values stated in
the question (share counts, prices, hypothetical figures) were rejected as "not in evidence" (Qwen refused 73% of
these questions), and ratios such as P/E, P/S, P/B and dividend yield were reported missing instead of computed. A
short addition to the system prompt treats values in the question as given, computes ratios from their components
with textbook formulas, and asks for the arithmetic.
- Pilot (300 questions, xVerify, pooled): 29.6% → 34.8%. Adding a forced final answer reached 37.7%, but wrong
  answers jumped from 25.3% to 46.6%, so it was not adopted.
- Full run: +5.7 (Qwen C1), +6.2 (Qwen C3), +4.5 (Phi C1), +3.0 (Phi C3), +3.1 (Llama C1) and +2.7 (Llama C3)
  points, all significant. Qwen C1 refusals fell from 40.0% to 24.4%, and its precision from 63.6% to 58.7%,
  because some former refusals became wrong answers.

**Retrieval-gap notices.** When retrieval cannot find a required input, the prompt lists it under RETRIEVAL GAPS
and asks the model to explain any gap that prevents an answer. With every cited document packed, answers that got
a gap notice refused 67–70% of the time, against 12–30% without one: 2.4 points (Section 4).

**C4 v1: a gated second look (`c4retry`).** C4 is C1 plus one more call when the answer refuses. The retry fires
only when the answer is a refusal, by the rule grading uses, and retrieval reported no missing required input. On
`arithfix`'s answers, Qwen was right on 55% of the questions where a Llama refusal passes this gate and 36% of
Phi's, against about 22% where retrieval had reported a gap. Retrying every refusal was rejected because forcing
an answer had pushed Llama's wrong answers from 23% to 56%. The retry repeats the original prompt with the refused
answer ("YOUR PREVIOUS ANSWER") and a "SECOND LOOK" note: retrieval found every required input, values in the
question are given facts, compute ratios and per-share values from their components, answer a Yes/No question
from what the evidence shows, and say insufficient evidence only if a needed value is in neither the evidence nor
the question, naming it.

**Why most retries refused again.** `scripts/analysis/refusal_audit.py` read every retry and every refusal that
names a missing value.
1. **Phi copies the answer it is shown.** The refused answer sat, as JSON, just before "Return the final JSON
   answer". 68% of Phi's 626 retries were byte-identical to it, and 99.5% gave the same answer (Llama 74%, Qwen
   63%). The gate judged these questions answerable because Qwen answers them, not because the retrying model
   could.
2. **Refusals call packed values missing.** A stock price, share count or dividend row was packed for every named
   company in 179 Phi C1 refusals (4.0% of its answers), 171 Llama C1 (3.9%), 191 Qwen C3 (4.3%), 244 Phi C3
   (5.5%) and 285 Llama C3 (6.4%); Qwen C1 has only 12. These are upper bounds, because the check does not match
   dates.
3. **Refusals that want more trading days are mostly right** (381 of 470): the evidence holds one day, and the
   reference relies on a convention the question does not state. We leave those alone.

**C4 v2: an evidence table instead of the previous answer (`c4table`).** The retry no longer shows the refused
answer. It restates the packed evidence as a compact table (`evidence_table`: one line per company and date, such
as `Illumina, Inc. | 2022-03-03 (day) | closePrice 331.95 USD`, large values also written out, and each news
excerpt cut to the sentence that first names the company), followed by the question and the same instructions.

| | No retry (C1) | C4 v1 | C4 v2 | v2 vs v1 | Goal |
|---|---|---|---|---|---|
| Qwen | 49.3% | 50.2% (39 gained, 0 lost) | 49.7% | −0.5 (6 gained, 28 lost; p < 0.001) | 47.1% |
| Phi | 36.0% | 36.0% (1 gained, 0 lost) | **39.4%** | **+3.4** (149 gained, 1 lost; p < 0.001) | 37.9% |
| Llama | 25.4% | 27.8% (105 gained, 0 lost) | **31.4%** | **+3.6** (192 gained, 33 lost; p < 0.001) | 26.7% |

- **Both versions retry the same answers**: 267 Qwen, 626 Phi and 1,291 Llama (6%, 14% and 29% of questions), as
  the offline count predicted. Every answer that is not retried is identical to C1's.
- **Phi stops copying.** None of its v2 retries is byte-identical to the refused answer, 33% give the same answer,
  and 24% are right. Its gains are spread over question types: StockPrice +64, NewsSentiment +40, MultiPriceTable
  +23, FinancialTable +18.
- **Llama answers more**, 20% of its retries right and 35% wrong; 9% are cut off. Its gains are StockPrice +67,
  FinancialTable +31, MultiPriceTable +11 and NewsSentiment net +45, where all 137 "Yes" answers are right and all
  317 "No" answers wrong (Section 10). In v1, 95 of its 105 gains were NewsSentiment.
- **Qwen does slightly worse with v2.** 88% of its retries refuse again (64% in v1), and it loses 26 of v1's
  FinancialTable and StockPrice gains. Its retried questions are the hardest: only 46% have every cited document,
  against 64–69% for Phi and Llama.
- **Refusals with every cited document packed** fall from 8.5 points (C1, `aggdirect`) to 6.2 (v1) and 3.1 (v2);
  Llama 10.7 → 5.0, Phi 6.8 → 3.0. Refusals that call a packed value missing fall from 179 to 104 for Phi and
  from 171 to 105 for Llama.
- Giving Qwen v1 and the others v2 would score higher, but that choice would be made after seeing these test
  results, so it was not taken.

## 7. Arithmetic and the calculator

**The problem.** In `calcrules`, 39% of Qwen C1's wrong numeric answers contain the correct number in their own
explanation: the model writes the answer before working it out. And 60–63% of the Phi and Llama answers that write
out their working contain a wrong step (Qwen 25%); those answers are right about half as often.

**Calculator pilot (C1, 300 questions, against `bundles`).** `experiments.calculator` offers an exact calculator.
The model either answers or returns `{"calculations": [...]}`, formulas written with numbers from the evidence;
Python evaluates them (`calculator.py` walks an allowlist of syntax and never calls `eval`), and a second call
answers with the results.

| Model | Without | With calculator | Change | Used the calculator |
|---|---|---|---|---|
| Qwen | 44.0% | **49.7%** | **+5.7** (33 gained, 16 lost; p = 0.02) | 50% of questions |
| Phi | 40.3% | 31.0% | −9.3 (p < 0.001) | 0 of 300 |
| Llama | 27.3% | 16.7% | −10.7 (p < 0.001) | 6 of 300 |

Qwen uses it as intended: refusals halve (20.7% → 10.3%), and wrong answers rise (28.0% → 33.7%). Phi and Llama do
not use it, and the extra instructions alone hurt them. Phi hedges more on news (refusals 24.7% → 30.7%), and
Llama's answers double in length, with 43 of 300 not valid JSON. NewsSentiment, which needs no arithmetic, falls
10.4 points across the three.

**`arithfix`: the calculator for Qwen, a recheck for all.** Experiment flags now take `true` or a list of
families.
- `calculator: [qwen]`, in C1 and in C3's aggregator. It now also evaluates comparisons, `x if test else y`,
  references to an earlier formula's label, and `min`/`max` of a single value, which fixes 19 of the pilot's 35
  failed formulas.
- `arithmetic_check` for all three. The first prompt is unchanged. Python recomputes every `expression = result`
  step the answer writes out, and only an answer with a wrong step gets one more call, which shows the correct
  results. The checker skips arithmetic on years, right-hand sides that are themselves expressions, corrections
  that would change the scale when the step names no unit, and results that appear in the question or evidence as
  reported figures. That last guard matters: Llama often copies a reported total and then writes "a + b + c =
  <total>" with the wrong parts, and without the guard six correct answers became wrong offline.

| | `aggdirect` | `arithfix` | Change | Refused | Correct when answered |
|---|---|---|---|---|---|
| Qwen C1 | 44.4% | **49.3%** | **+4.9** (443 gained, 227 lost; p < 0.001) | 22.8% → 12.1% | 58.3% → 56.2% |
| Qwen C3 | 44.2% | 44.0% | −0.2 (p = 0.5) | 28.2% → 28.9% | 61.7% → 62.3% |
| Phi C1 | 35.8% | 36.0% | +0.2 (p = 0.45) | 24.2% → 24.3% | 47.6% → 47.9% |
| Phi C3 | 28.8% | **29.2%** | **+0.4** (25 gained, 5 lost; p < 0.001) | 29.5% → 29.5% | 41.0% → 41.7% |
| Llama C1 | 25.2% | 25.4% | +0.2 (p = 0.3) | 38.2% → 38.3% | 44.9% → 45.4% |
| Llama C3 | 25.9% | 25.8% | −0.1 (p = 0.8) | 41.3% → 41.4% | 46.1% → 46.2% |

- **Qwen C1 gains 4.9 points from the calculator.** It used it on 50.3% of questions (74% of FinancialTable, 90%
  of MultiPriceTable, 68% of StockPrice); on those, accuracy rose from 31.3% to 40.7%. 308 of 6,375 formulas
  (4.8%) still failed to evaluate.
- **The recheck fires as estimated and helps little.** It fired on 7.9% of Phi's and 9.2% of Llama's C1 answers
  (C3: 3.6% and 6.8%). Among rechecked answers, accuracy rose about 2 points in C1 (not significant); only Phi C3's
  rechecked answers gained significantly (18.8% → 31.2%).
- **Why Phi and Llama barely move.** They cannot use the calculator, and arithmetic is a small slice of their
  losses: only 12–18% of their answers write out steps, and those are right only about 30% of the time even when
  every step checks out. Their larger loss is refusals (Section 6).

**Built but not used.** `arithmetic_repair` rewrites the number without a call; offline it changes only 1–4% of
answers, the grading rules confirm few of those, and it cannot fix a company choice, a Yes/No answer or a
direction word that rests on the wrong number. `explanation_first` (explanation before answer) is built but
untested.

## 8. C3: why the specialists trail one call

How far C3 is from C1 (C3 − C1, consensus low points):

| Run | Qwen | Phi | Llama | What changed for C3 |
|---|---|---|---|---|
| `notask` | −1.3 | −5.6 | +0.1 | |
| `taskclf` | −1.7 | −5.7 | +0.7 | |
| `calcrules` | −1.2 | −7.2 | +0.3 | |
| `bundles` | −1.1 | −7.1 | +0.8 | |
| `aggdirect` | −0.2 | −7.0 | +0.7 | Aggregator answers from all evidence |
| `arithfix` | −5.3 | −6.8 | +0.4 | Calculator in C1 and C3 (Qwen) |
| `c4retry` | −3.8 | −0.5 | +0.4 | Specialists answer under C1's rules (Qwen, Phi) |
| `sweep` | −2.6 | −0.7 | +0.4 | Aggregator gets the evidence table (all three) |

Retrieval and prompt changes lifted C1 and C3 together (Qwen C1 rose 7.8 points from `notask` to `bundles`, while
its gap stayed at 1–2). The gap moved only with changes to C3's own calls, or with a C1 change C3 could not use.
Three problems account for it.

**1. The aggregator copies specialists who each see one source.** In `bundles`, the aggregator copied a
specialist's answer on 78–88% of questions. For a question that needs prices and statements together (P/E, P/S,
P/B), every specialist says "insufficient evidence" and the aggregator repeats it: where C1 answered such a question
correctly, C3 refused 47–57% of the time, against 5–6% on single-source questions.
- `aggdirect` tells the aggregator that each specialist saw only its own type and asks it to answer from all the
  evidence. Qwen C3 gains 0.9 points (56 gained, 18 lost; p < 0.001), mostly on MultiPriceTable, and refuses
  C1-right multi-source questions 30% of the time instead of 57%. Phi and Llama do not change (p ≈ 0.5): their
  aggregators still copy a specialist on 76–87% of questions.
- An evidence table for the aggregator (the C4 v2 table, plus a note that a specialist reporting a value missing
  saw only its own evidence type) was piloted on 300 questions against `c4retry`'s C3. The aggregator changed its
  answer on 56–73% of questions, but almost never between right and wrong: Qwen +2.0 (7 gained, 1 lost; p = 0.07),
  Phi −0.4, Llama +0.3. On all questions in the sweep, against `c4table`'s C3, it lifts Qwen by 1.2 points (75
  gained, 22 lost; p < 0.001), mostly on MultiPriceTable (+7.5) and StockPrice (+1.9), the multi-source questions
  it was meant for, and cuts Qwen's C3 refusals from 26.2% to 23.6%. Phi (−0.2; 25 gained, 32 lost; p = 0.43) and
  Llama (±0.0; 42 gained, 42 lost) do not change.

**2. Specialists were told to hedge.** The specialist prompt asked them to "identify what evidence would resolve
the question". Phi's specialists hedged ("positive news ... is limited"), the aggregator copied them, and Phi's C3
trailed its C1 by 21.7 points on NewsSentiment. `specialist_direct_answers` gives the specialists C1's rules
instead: answer when the evidence supports an answer, and say insufficient evidence only when it does not.

| Model | Pilot (300 q): before → after | Full run (`c4retry`): before → after |
|---|---|---|
| Qwen | 42.3% → 45.3% (+3.0; p = 0.09) | 44.0% → **45.5%** (+1.5; 185 gained, 121 lost; p < 0.001) |
| Phi | 31.0% → 37.7% (+6.7; p = 0.005) | 29.2% → **35.5%** (+6.3; 466 gained, 188 lost; p < 0.001) |
| Llama | 27.3% → 23.0% (−4.3; p = 0.05) | not applied |

Phi's full-run gain is all NewsSentiment (22.3% → 52.2%): its sentiment answers changed from hedged text to Yes or
No ("Yes" answers rose from 53 to 481 of 971), which the Yes-only references reward (Section 10). Llama got worse
in the pilot (more answers cut off, 1.7% → 4.7%; precision 48.5% → 40.6%), so it keeps the old specialist prompt.

**3. Qwen's aggregator does not compute.** With the calculator offered in both, Qwen's C1 used it on 50.3% of
questions and its C3 aggregator on 10.8%. The aggregator's other answers changed anyway, because its prompt text
changed, and lost slightly (13 gained, 31 lost; p = 0.01), so C3 stayed flat while C1 gained 4.9 points. On 234
questions C4 is right and C3 refuses; C4 used the calculator on 85% of them, C3's aggregator on none, repeating the
specialists' "stock price missing".

## 9. C2: a hallucination guard

**Design.** C2 ports a teammate's guard (version 3, branch `ollama-pipeline`) into `guard.py` on top of the
current C1:
- Attempt 1 is C1's answer. Answers whose call failed, that were cut off, or that had no evidence are kept
  unchecked.
- If no final answer can be read from attempt 1, it is re-prompted for the answer format. An abstention passes
  unchecked.
- LettuceDetect (`lettucedect-base-modernbert-en-v1`, a ModernBERT token classifier; minimum confidence 0.5)
  marks spans of the answer field that the evidence does not support, after numbers and dates in every text are
  normalised to one format.
- A calculation check clears flagged spans whose numbers appear in the evidence, or are computed from verified
  numbers written earlier in the answer (one operation on two of them, or a sum or average of a run of them).
- A flagged answer is re-prompted with its own prompt, the previous answer and the unsupported spans, at most
  twice. The first retry that passes becomes the answer; otherwise attempt 1 stands. A retry that is cut off, is
  not JSON when attempt 1 was, or has no final answer does not count.

**Results (`sweep-full-CZIqVO3l`).** Consensus low; p-values are exact McNemar tests against C1.

| | Qwen | Phi | Llama |
|---|---|---|---|
| Answers checked (not skipped) | 4,265 (96.1%) | 4,251 (95.8%) | 4,202 (94.7%) |
| Re-prompted (flagged, or no readable answer) | 647 (14.6%) | 565 (12.7%) | 675 (15.2%) |
| …of them for format only | 1 | 3 | 172 |
| A retry passed: final answer changed | 276 (6.2%) | 326 (7.3%) | 297 (6.7%) |
| No retry passed: C1's answer kept | 371 | 239 | 378 |
| Accuracy, C1 → C2 | 49.3% → 48.4% | 36.0% → 35.1% | 25.4% → 25.2% |
| Questions gained / lost | 7 / 46 (p < 0.001) | 9 / 49 (p < 0.001) | 16 / 24 (p = 0.27) |
| Refused, C1 → C2 | 12.1% → 15.4% | 24.3% → 28.7% | 38.3% → 41.6% |
| Precision (right among answered), C1 → C2 | 56.2% → 57.4% | 47.9% → 49.6% | 45.4% → 45.8% |
| Calls per question, C1 → C2 | 1.51 → 1.75 | 1.08 → 1.27 | 1.09 → 1.34 |
| Detector time per question (CPU) | 0.68 s | 0.52 s | 0.30 s |

Where the 899 changed answers went (C1's answer → C2's):

| Model | Wrong → refused | Right → refused | Right → wrong | Wrong → right | Other moves |
|---|---|---|---|---|---|
| Qwen | 82 | 32 | 4 | 4 | 154 |
| Phi | 136 | 28 | 14 | 2 | 146 |
| Llama | 40 | 17 | 5 | 7 | 228 |

- **The guard mostly turns answers into refusals.** 487 of the 899 changed answers (54%) are refusals. Shown the
  spans the detector could not find in the evidence, a model usually withdraws its answer rather than correcting
  it. Turning a wrong answer into a refusal (258 times) does not change accuracy, but turning a right one into a
  refusal (77 times) does, and corrections are rare (13 wrong → right).
- **The detector flags right answers built on derived values.** Of the 119 questions C2 loses, 68 are
  FinancialTable and 36 StockPrice. In half of them the flagged span holds a number the evidence does not state as
  written (a P/E ratio, a dividend-yield comparison, a computed change), and in the other half words the evidence
  does not contain (a comparison such as "higher than", an interpretation, a company name). 77 of the 119 end as
  refusals.
- **Llama's format re-prompts** (172) are answers with no readable final answer; 70 of Llama's C1 answers that were
  cut off or missing a final answer became refusals, 5 became right.
- **It matches the teammate's result.** On an earlier C1 in their pipeline the same guard changed accuracy by +0.2,
  −1.0 and −0.2 points with 1.18–1.24 calls per question; here −0.9, −0.9 and −0.2 with 0.19–0.25 more calls per
  question than C1.
- **History.** The first sweep, `sweep-full-7wTn44rF`, completed C1, C3 and C4, but C2 failed on every answer its
  detector had to check: the detector could not open the GPU, which llama-server holds in exclusive-process mode.
  The detector now runs on CPU. The second sweep, `sweep-full-CZIqVO3l`, first died in a home-filesystem outage on
  the compute nodes (Dec 11, 01:16; not a code error), was resubmitted unchanged, and finished and was graded the
  same day. It replays everything else from earlier caches, so C2 and about 400 Llama C3 aggregator calls were the
  only new work (1–2 hours per model).

## 10. Benchmark issues we chose not to exploit

- **Every Yes/No NewsSentiment reference is "Yes"** (776 questions). Any change that turns refusals or hedged
  answers into Yes/No answers gains there, whichever way the model leans. Most of Llama's C4 v1 gain, over a quarter
  of its v2 gain (45 of 159 questions net), and all of Phi's specialist-fix gain are on NewsSentiment. No prompt
  favours Yes, and Llama's retries answer "No" more often than "Yes"; on a benchmark with "No" references these
  gains would likely be smaller.
- **Non-standard formulas.** In 29 of 30 EPS questions that state a share count, the reference divides gross
  profit, not net income, by shares. The prompt keeps textbook definitions.
- **Arbitrary price fields.** References to "the stock price on a date" match a cited row's low (10 of 33), high
  (8), close (5) or open (5).
- **Defective references.** 37 StockPrice references say "only one data point". 111 "which company" references are
  defective: 104 contradict the benchmark's own explanation and 7 name a company that is not in the question.
  Three more were found in the pilot audit (`annotations/item_flags.json`).
- Together, benchmark defects cost about 3.6–3.7 points (Section 4). They are reported, not fixed, and every
  question stays in the denominator.

## 11. What it costs

When every system made plain calls (`calcrules`):

| Model | Calls per question, C1 / C3 | Tokens per question, C1 / C3 | GPU hours for all questions, C1 / C3 |
|---|---|---|---|
| Qwen | 1.00 / 2.07 | 1,882 / 4,562 | 4.9 / 9.0 |
| Phi | 1.00 / 2.07 | 1,465 / 3,637 | 2.4 / 4.8 |
| Llama | 1.00 / 2.07 | 1,604 / 4,035 | 2.8 / 5.5 |

All four systems in the sweep (per completed question; model seconds are generation time as recorded when each call
was first made, without C2's detector):

| Model | Calls, C1 / C2 / C3 / C4 | Tokens, C1 / C2 / C3 / C4 | Model seconds, C1 / C2 / C3 / C4 |
|---|---|---|---|
| Qwen | 1.51 / 1.75 / 2.27 / 1.57 | 2,886 / 3,427 / 6,036 / 3,009 | 4.2 / 5.1 / 8.8 / 4.4 |
| Phi | 1.08 / 1.27 / 2.11 / 1.22 | 1,651 / 1,923 / 4,136 / 1,934 | 2.1 / 2.4 / 3.8 / 2.4 |
| Llama | 1.09 / 1.34 / 2.14 / 1.40 | 1,867 / 2,362 / 4,834 / 2,875 | 2.6 / 3.5 / 5.8 / 4.7 |

C3 costs 1.5–2× C1's calls and 2.1–2.6× its tokens, for lower accuracy. C2 adds 0.19–0.25 calls, 17–27% more
tokens and 0.3–0.7 s of CPU detector time per question, also for lower accuracy. C4 adds 0.06–0.31 calls per
question and is the most accurate system.

## 12. Caveats

- **No grader is ground truth.** Read the consensus range as the plausible span, and trust a difference between
  systems only where all graders agree on its sign.
- **Pilots are small.** The early pilots used 8–10 questions; the calculation-rules, calculator, specialist and
  aggregator-table pilots used 300. With 300 questions per model, only changes of about 3 points or more are
  reliable.
- **`routing` and `notask` are not a one-change comparison** (Section 3). From `notask` on, each run changes one
  thing per system. `c4retry` changes two things, but each system sees only one: C4 gets the retry, C3 the
  specialist change.
- **C4 is not C1.** C4 makes a second call on some refusals, so C1 vs C3 compares C1's answers without a retry.
- **All four systems come from one run folder**, `sweep-full-CZIqVO3l`. Calls that earlier runs had already made
  replay from their generation caches, checked byte for byte, so only C2 and the C3 aggregator are new
  generations.
- **Gains on Yes/No news questions are inflated by the benchmark** (Section 10).

## 13. Where to find things

| What | Where |
|---|---|
| Chronological log of every run (steps 1–21) | [595_RESULTS_LOG.md](595_RESULTS_LOG.md) |
| Early runs and pilots in detail | `RUN_HISTORY.md` |
| Evidence analysis and the metric-bundles fix | `RETRIEVAL_FIXES.md` |
| Results notebook (`calcrules`) | `notebooks/final_results.ipynb`; `FIN_RUN=<run>` rebuilds it for another run |
| Exported tables and figures | `artifacts/analysis/final/` (`calcrules`), `final-notask-full-y6wzt4qr/`, `final-routing-full-bw4trdi4/` |
| Each run's settings, code and job IDs | `artifacts/runs/<run>/source/` and `jobs.json` |
| Run against run, question by question | `scripts/analysis/compare_graded_runs.py --control <run> --treatment <run>`; `--map-a baseline=retry` pairs an older run's C4 with the sweep's |
| Accuracy by question type (Section 1) | `artifacts/analysis/failures-<run>/answers.pkl`: consensus low is `cons_verdict == "match"`, type is `task` |
| Loss budget and failure causes | `scripts/analysis/failure_table.py`, `failure_report.py` → `artifacts/analysis/failures-<run>/` (`aggdirect`, `arithfix`, `c4retry`, `c4table`) |
| Retry and false-refusal audit | `scripts/analysis/refusal_audit.py --run <run>` → `artifacts/analysis/refusal-audit-<run>/` |
| Source classifier and its retrieval check | `scripts/task_classifier/train_source_classifier.py`, `compare_source_routing.py` |
| Calculator pilot report | `scripts/analysis/calculator_pilot.py` → `artifacts/analysis/calculator-calc-pilot-xCB0n8St/` |
| Offline estimate of the arithmetic checker | `scripts/analysis/repair_estimate.py` → `artifacts/analysis/repair-<run>/` |
| Run comparisons | `artifacts/analysis/compare-<control>-vs-<treatment>/` (for the `arithfix` and `c4retry` comparisons, ignore section 4: it compares `calcrules`'s evidence with `bundles`'s) |
| C2 guard | `guard.py`, `tests/test_guard.py`; settings under `experiments.guard` |
| C1–C4 sweep tables (Section 1, 9, 11) | `scripts/analysis/sweep_report.py --run <run>` → `artifacts/analysis/sweep-<run>/` (`vs_c1`, `where`, `by_type`, `costs`, `guard`, `guard_moves`) |
| Sweep checks against earlier runs | `artifacts/analysis/compare-arithfix-full-rGwXLa5A-vs-sweep-full-CZIqVO3l/` (C1), `compare-c4table-full-7WosVUqx-vs-sweep-full-CZIqVO3l/` (C3 and C4, with `--map-a baseline=retry multiagent=multiagent --map-b retry=retry multiagent=multiagent`) |
| Settings of the sweep | [configs/sweep-full.yaml](configs/sweep-full.yaml) |

## Appendix A. Full runs and pilots, in order

| Run | Graded | Change from the run before | New calls |
|---|---|---|---|
| `run_0003` | Nov 26 | First full C1 baseline: TF-IDF top 4, 8,192 context, 1,024-token cap | all |
| `routing-full-bw4trdi4` | Dec 2 | Focused BM25, 131,072 context, 8,192-token caps, derived-metric rules; first C3; task label in use | all |
| `notask-full-y6wzt4qr` | Dec 3 | Task label removed; Qwen thinking off; Phi-4-mini-instruct | all |
| `taskclf-full-4jjdhaa8` | Dec 3 | Retrieval routed by the question-type classifier | all |
| `calcrules-full-SjCv7juX` | Dec 5 | Calculation rules in the system prompt | all |
| `bundles-full-g19sLgKl` | Dec 6 | `retrieval.metric_bundles` | the 732 questions whose evidence changed |
| `aggdirect-full-Db7xrzM5` | Dec 8 | `aggregator_answers_directly` | C3 aggregator |
| `calc-pilot-xCB0n8St` | Dec 8 | `calculator`, 300-question C1 pilot | C1 |
| `c3direct-pilot-epbMl1S8` | Dec 8 | `specialist_direct_answers`, 300-question C3 pilot | C3 |
| `arithfix-full-rGwXLa5A` | Dec 9 | `calculator: [qwen]`, `arithmetic_check` | Qwen's C1 and aggregator calls; rechecks |
| `c4retry-full-buW1X2E9` | Dec 10 | C4 `refusal_retry`; `specialist_direct_answers: [qwen, phi]` | retries; Qwen and Phi C3 |
| `c4table-full-7WosVUqx` | Dec 10 | `refusal_retry_table` (C4 v2) | retries |
| `c3table-pilot-zrrSdz4v` | Dec 10 | `aggregator_evidence_table`, 300-question C3 pilot | C3 aggregator |
| `sweep-full-7wTn44rF` | failed | C1–C4 in one run; C2 guard; aggregator table for all three. C2 failed (detector could not open the GPU) | C3 aggregator |
| `sweep-full-CZIqVO3l` | Dec 11 | Same, with C2's detector on CPU | C2; about 400 Llama C3 aggregator calls |

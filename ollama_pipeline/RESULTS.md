# Results: C2 on the final baseline

## TL;DR

Every version of C2 works the same way: it takes C1's answer as attempt 1 (reused unchanged), checks
it with LettuceDetect against the retrieved evidence, and re-prompts a flagged answer with its
unsupported spans, at most twice; the first retry that passes becomes the final answer. The versions
differ only in what is checked and what passes; the retry prompt, model settings and graders are
the same.

- **v1** checked the answer and its explanation. The flags mostly hit computed or rounded numbers
  and the explanation's reasoning, so about half of the answers were retried, and most retries that
  changed the outcome turned an answer into an abstention: fewer wrong answers, but lower accuracy.
- **v2** checks only the answer field and clears every number the answer accounts for (calculation
  check). Retries fall to 13-17%, the flags are more precise, accuracy stays close to C1, and phi_1
  (a correct answer +1, a wrong one -1, an abstention 0) improves significantly for all three models.
  v2 was chosen after seeing v1's results on the same questions, so its gain over v1 is likely
  optimistic ([section 8](#8-caveats)).
- **v3 (final)** adds a format check that follows the graders' answer extractor: answers the graders
  cannot read are re-prompted for format, and abstentions are recognized as the graders read them.
  This fixes two v2 bugs, mostly affecting Llama's unreadable answers.
- Two variants were tested on top of v3. **fail_closed** is the same run with another final-answer
  rule: when no retry passes, abstain instead of keeping C1's answer. It is the reliability-first
  operating point. The **abstention challenge** retries C1's abstentions; it was piloted and not
  adopted, because the models abstain again.

C2 is a selective-answering layer: it improves reliability (fewer wrong answers) rather than
accuracy, at about 1.2 model calls per question in v3. Its limits are the detector's precision and
the small models' ability to fix an answer when re-prompted ([section 7](#7-findings)).

**What each version changes:**

| Version | What changes | Details |
| --- | --- | --- |
| C1 (baseline) | The team's final answers; attempt 1 of every C2 version | [Section 1](#1-setup) |
| C2 v1 | LettuceDetect on the answer and its explanation; flagged answers are re-prompted with the unsupported spans, up to 2 retries | [Sections 2](#2-detector-flags-attempt-1), [3](#3-overall-results-consensus-grader), [4](#4-by-task-consensus-c2---c1) |
| C2 v2 | Answer field only; the calculation check clears numbers the answer accounts for; abstentions pass unchecked | [Section 5](#5-c2-v2-answer-field-only-with-a-calculation-check) |
| **C2 v3 (final)** | v2 + format check: unreadable answers are re-prompted for format; abstentions and the detector use the graders' extracted answer | [Section 6](#6-c2-v3-v2-plus-a-format-check-final-version) |
| v3 fail_closed | The same run; when no retry passes, abstain instead of keeping C1's answer (simulated exactly) | [Fail-closed](#fail-closed-abstain-when-no-retry-passes) |
| Abstention challenge (pilot) | v3 + one retry for each C1 abstention, accepted only if it passes every check; first 1,500 records per model, not run on the full set | [Abstention challenge](#abstention-challenge-pilot-not-adopted) |

**Results against C1** (consensus grader, all 4,439 eligible questions per model; accuracy and phi_1
are differences from C1; n.s. = the 95% confidence interval includes 0; C1 makes 1.00 model call per
question):

| Model | Version | Retried | Accuracy vs C1 (points) | phi_1 vs C1 | Model calls per question |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | [v1](#3-overall-results-consensus-grader) | 56.2% | -1.8 | +0.016 | 1.94 |
| | [v2](#5-c2-v2-answer-field-only-with-a-calculation-check) | 13.0% | +0.2 (n.s.) | +0.030 | 1.17 |
| | **[v3](#6-c2-v3-v2-plus-a-format-check-final-version)** | 13.1% | +0.2 (n.s.) | +0.030 | 1.18 |
| | [v3 fail_closed](#fail-closed-abstain-when-no-retry-passes) | 13.1% | -1.4 | +0.028 | 1.18 |
| Phi | [v1](#3-overall-results-consensus-grader) | 40.8% | -4.9 | -0.009 (n.s.) | 1.63 |
| | [v2](#5-c2-v2-answer-field-only-with-a-calculation-check) | 14.7% | -1.1 | +0.026 | 1.19 |
| | **[v3](#6-c2-v3-v2-plus-a-format-check-final-version)** | 15.0% | -1.0 | +0.031 | 1.20 |
| | [v3 fail_closed](#fail-closed-abstain-when-no-retry-passes) | 15.0% | -2.2 | +0.044 | 1.20 |
| Llama | [v1](#3-overall-results-consensus-grader) | 48.6% | -1.8 | +0.008 | 1.81 |
| | [v2](#5-c2-v2-answer-field-only-with-a-calculation-check) | 17.3% | -0.3 | +0.015 | 1.27 |
| | **[v3](#6-c2-v3-v2-plus-a-format-check-final-version)** | 16.3% | -0.2 (n.s.) | +0.012 | 1.24 |
| | [v3 fail_closed](#fail-closed-abstain-when-no-retry-passes) | 16.3% | -1.4 | +0.037 | 1.24 |

In the [abstention challenge pilot](#abstention-challenge-pilot-not-adopted) the models abstained
again 82-99% of the time; 15 new answers were accepted out of 870 challenges, 4 of them correct.

## Overview

C2 adds a LettuceDetect hallucination check with re-prompting on top of the team's final C1 answers
(`calcrules-full-SjCv7juX`), and is graded with the same graders as C1. (In code and file names C2 is
still called `guard`: the `guard/` folders, `system: "guard"`, `run_guard.py`, `grade_guard.py`.) All numbers below are from
the full run (4,439 eligible questions per model) unless marked otherwise. Sections 1-4 describe C2
as first run (v1); section 5 describes **C2 v2**, which checks only the answer field and clears
numbers the answer accounts for; section 6 describes **C2 v3**, v2 plus a format check, the final
version; section 7 gathers the findings across versions. How to run C2 is in the [README](README.md); the oracle pipeline used during development is in
[docs/ORACLE_PIPELINE.md](docs/ORACLE_PIPELINE.md).

## 1. Setup

| | |
| --- | --- |
| Baseline | `calcrules-full-SjCv7juX` C1, from the export zip (`records/<model>/C1.jsonl`); Qwen3.5-4B, Phi-4-mini-instruct, Llama-3.2-3B-Instruct (unsloth Q4_K_M GGUF), 131,072-token context, up to 8,192 new tokens, temperature 0, Qwen thinking off |
| Attempt 1 | The C1 answer, reused unchanged (never regenerated) |
| Skipped | Excluded questions (1,237), C1 answers cut off at the token limit (Qwen 47, Phi 28, Llama 64), and questions with no retrieved evidence (163 per model): nothing to check or no evidence a retry could use |
| Detector | LettuceDetect `lettucedect-base-modernbert-en-v1`, min confidence 0.5, on answer + explanation against the evidence exactly as the C1 prompt showed it; numbers and dates normalized on both sides (`normalize.py` n2) |
| Retry | The C1 prompt + the previous answer + the unsupported spans + one instruction (`prompts.external_reprompt`, e1), same system prompt and settings, generated by the root `LocalLLM` (llama.cpp b9148 `llama-server`, A40); at most 2 retries |
| Final answer | The first retry that passes the detector. A retry cut off at the token limit, one that broke the JSON format attempt 1 kept, or one too long for the detector to check does not pass (`invalid_retry`). If none passes, attempt 1 |
| Grading | Root `grading.py`: rules, Qwen3.5-4B judge (thinking off, 1,024 tokens), xVerify-3B-Ib Q8_0 on every answer, and consensus (judge verdict only where xVerify agrees). Answers C2 left unchanged keep C1's exported verdicts; only changed answers are graded anew (`grade_guard.py`) |

**Reproduction checks.** Regenerating 10 C1 answers from their stored prompts reproduced them
character for character for Qwen and Phi. Our judge and xVerify reproduced the exported C1 verdicts
and raw grader outputs on 90 of 90 answers each (30 per model) and passed `grading.py`'s contract
cases (10/10, 13/13). `grading.summarize` on the exported C1 verdicts reproduces the team's report
exactly (54 rows).

## 2. Detector flags (attempt 1)

| | Qwen | Phi | Llama |
| --- | --- | --- | --- |
| Checked | 4,229 | 4,248 | 4,212 |
| Flagged (retried) | 2,379 (56%) | 1,735 (41%) | 2,049 (49%) |
| xVerify accuracy of answered C1 answers: flagged vs not flagged | 47.6% vs 73.7% | 41.0% vs 54.7% | 40.8% vs 57.2% |

Flags carry some signal: flagged answers are less often correct. But 85-89% of flagged answered
spans contain a number, mostly computed values (ratios, differences) or rounded figures that appear
nowhere in the evidence; number normalization cannot match those (n2's K/M/B suffixes changed 10 flags).
The accuracy split above is from the dry run before n2 and the no-evidence skip.

**As a detector of wrong answers** (attempt-1 flags on C1's answered answers graded correct or wrong
by consensus; grader disagreements left out; AUROC ranks answers by their highest span confidence):

| | Qwen | Phi | Llama |
| --- | ---: | ---: | ---: |
| Answers | 3,004 | 2,754 | 2,185 |
| Share wrong (precision of a random flag) | 0.354 | 0.431 | 0.487 |
| Flag rate | 0.528 | 0.429 | 0.593 |
| Precision | 0.474 | 0.499 | 0.563 |
| Recall | 0.707 | 0.497 | 0.685 |
| F1 | 0.567 | 0.498 | 0.618 |
| AUROC | 0.653 | 0.560 | 0.590 |

*AUROC* (area under the ROC curve) measures how well a score ranks wrong answers above correct ones,
independent of the 0.5 flag threshold: it is the probability that a randomly chosen wrong answer gets
a higher score than a randomly chosen correct one (ties count half). The score here is the highest
confidence among the answer's flagged spans (0 if none). 0.5 is chance, 1.0 is a perfect ranking.
Precision, recall and F1 above depend on the threshold; AUROC shows whether any threshold could do
much better.

The detector is only modestly better than chance on this benchmark, and for Phi close to chance.

**Raising the threshold** (simulated from the saved run with `analysis/threshold_sweep.py`). A span's
confidence is the highest hallucination probability among its tokens, and LettuceDetect forms the
spans before it filters them by min_confidence, so the saved spans give the attempt-1 flags at any
threshold of 0.5 or more exactly. Retry rate = flagged / checked; precision and recall as in the
table above (wrong answers among C1's answered answers graded correct or wrong):

| Threshold | Qwen: retry rate / P / R | Phi: retry rate / P / R | Llama: retry rate / P / R |
| --- | --- | --- | --- |
| 0.5 (as run) | 56.2% / 0.474 / 0.707 | 40.8% / 0.499 / 0.497 | 48.6% / 0.562 / 0.685 |
| 0.7 | 48.8% / 0.486 / 0.640 | 33.3% / 0.507 / 0.412 | 42.0% / 0.573 / 0.619 |
| 0.9 | 35.7% / 0.503 / 0.503 | 20.8% / 0.501 / 0.256 | 30.2% / 0.575 / 0.463 |
| 0.95 | 27.7% / 0.504 / 0.392 | 14.1% / 0.501 / 0.173 | 24.0% / 0.560 / 0.362 |

A higher threshold lowers the retry rate (Qwen 56% -> 28% at 0.95; retries per eligible question
0.94 -> 0.39), but precision hardly moves (Qwen 0.47 -> 0.50, Phi and Llama flat) while recall falls
(Qwen 0.71 -> 0.39). The flags it removes belong to correct and wrong answers in about the same
proportion: the detector is as confident about correct calculations as about wrong answers. A higher
threshold is therefore a cost setting, not a better detector. Its effect on accuracy cannot be read
from the saved run: at a higher threshold some retries would be prompted with fewer spans, and some
earlier retries would pass that were never graded (the `approx` and `unknown` columns of
`threshold_sweep.csv`); measuring it needs a rerun.

## 3. Overall results (consensus grader)

Accuracy = correct / 4,439. *Wrong* = answered and graded wrong; *review* = the two graders disagree
(counted as not correct). *Answered* = eligible - abstained - answers without a usable final answer
(see below). *Precision* = correct / answered. *Recall* = correct / eligible. *F1* = harmonic mean of
precision and recall.

**Why recall equals accuracy here.** Recall divides the correct answers by the questions that should
have been answered correctly. Every eligible question has a gold answer and none is meant to be
abstained on, so that denominator is all 4,439 questions, the same as accuracy's. Under this
definition the two coincide even though the policies abstain: an abstention (or an invalid answer) is
a miss in both, and abstaining raises only precision, whose denominator is the answered questions.
They would differ if the benchmark had unanswerable questions (abstaining on one counts toward
accuracy as a true negative but never toward recall), or under other definitions of recall, such as
per-class or partial-credit recall. The recall in section 2 is such a different quantity: the share
of wrong answers the detector flags.

| Model | Policy | Accuracy | Correct | Wrong | Review | Abstained | Answered | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | C1 | 43.7% | 1,940 | 1,064 | 303 | 1,085 | 3,307 | 58.7% | 43.7% | 50.1% |
| | C2 | 41.9% | 1,861 | 916 | 273 | 1,342 | 3,050 | 61.0% | 41.9% | 49.7% |
| | keep_answer | 44.2% | 1,960 | 1,041 | 307 | 1,084 | 3,308 | 59.3% | 44.2% | 50.6% |
| Phi | C1 | 35.3% | 1,568 | 1,186 | 528 | 1,125 | 3,282 | 47.8% | 35.3% | 40.6% |
| | C2 | 30.4% | 1,349 | 1,007 | 404 | 1,646 | 2,760 | 48.9% | 30.4% | 37.5% |
| | keep_answer | 34.8% | 1,544 | 1,239 | 498 | 1,125 | 3,281 | 47.1% | 34.8% | 40.0% |
| Llama | C1 | 25.3% | 1,121 | 1,065 | 281 | 1,724 | 2,467 | 45.4% | 25.3% | 32.5% |
| | C2 | 23.5% | 1,041 | 948 | 246 | 1,955 | 2,235 | 46.6% | 23.5% | 31.2% |
| | keep_answer | 25.3% | 1,125 | 1,067 | 278 | 1,720 | 2,470 | 45.5% | 25.3% | 32.6% |

**The rows do not add up to 4,439.** Correct + wrong + review + abstained leaves out the questions
without a usable final answer, which the graders score as no answer (`NO_ANSWER_OUTCOMES` in
`grading.py`) and so count as not correct:

| | Qwen | Phi | Llama |
| --- | --- | --- | --- |
| Cut off at the token limit (`truncated`, all policies) | 47 | 28 | 64 |
| No readable final answer (`missing_final`), C1 / C2 and keep_answer | 0 / 0 | 4 / 5 | 184 / 185 |
| Total left out, C1 / C2 and keep_answer | 47 / 47 | 32 / 33 | 248 / 249 |

The C1 counts are the `outcome_truncated_n` and `outcome_missing_final_n` columns of the team's
consensus report. For C2 and keep_answer they are the remainder: C2 keeps every cut-off attempt 1
(section 1) and never accepts a cut-off retry, so the cut-off count is unchanged and the one extra
question for Phi and Llama is a retry without a readable final answer.

`missing_final` means `extract_final_assertion` found no answer even after its two repairs (code
fences and escapes; the `"answer"` field alone). In C1 they are answers in a form the extractor does not accept:

| C1 `missing_final` | Phi | Llama |
| --- | ---: | ---: |
| `"answer": insufficient evidence` without quotes (a meant abstention) | 0 | 94 |
| `"answer"` is an object, e.g. one value per company | 4 | 82 |
| `"answer"` is an unevaluated formula, e.g. `(a - b) / c`, or `2.1e9` | 0 | 8 |

These questions count as not correct in accuracy and recall, so the two still match, and they are
left out of precision's denominator (answered). Had Llama's 94 unquoted abstentions been parsed, its
abstained count would be 94 higher; correct would not change.

F1 counts an abstention as a miss, so it rewards coverage: C2 lowers it for all three models
(Qwen -0.4, Phi -3.1, Llama -1.3 points), because its precision gain is smaller than its recall loss.

*keep_answer* is simulated from the saved verdicts: a retry that abstains where C1 answered is not
taken, and the C1 answer stays. A real run under that rule could try a second retry instead, so this
is a conservative estimate. The Qwen judge and xVerify alone show the same direction
(`outputs/external/grading/summary.csv`; Qwen: judge 49.6% -> 47.2%, xVerify 44.3% -> 42.4%).

### Paired against C1 (exact McNemar)

Questions in a state only under C1 vs only under the policy.

| Model | Policy | Correct: C1 only / policy only (p) | Wrong: C1 only / policy only (p) |
| --- | --- | --- | --- |
| Qwen | C2 | 112 / 33 (p < 0.001) | 158 / 10 (p < 0.001) |
| | keep_answer | 13 / 33 (p = 0.0045) | 33 / 10 (p = 0.0006) |
| Phi | C2 | 225 / 6 (p < 0.001) | 236 / 57 (p < 0.001) |
| | keep_answer | 30 / 6 (p < 0.001) | 4 / 57 (p < 0.001) |
| Llama | C2 | 91 / 11 (p < 0.001) | 129 / 12 (p < 0.001) |
| | keep_answer | 7 / 11 (p = 0.48) | 10 / 12 (p = 0.83) |

### Where the changed answers went (C1 -> C2)

| | Qwen | Phi | Llama |
| --- | ---: | ---: | ---: |
| wrong -> abstained | 125 | 232 | 119 |
| correct -> abstained | 99 | 195 | 84 |
| review -> abstained | 34 | 94 | 32 |
| wrong -> correct | 27 | 1 | 4 |
| review -> correct | 5 | 5 | 4 |
| correct or review -> wrong | 10 | 56 | 10 |

### Selective-answering metrics

*Coverage* = answered / eligible; *risk* = wrong / answered;
phi_c = (correct - c * wrong) / eligible, where c is how much worse a wrong answer is than no answer
(abstentions and grader disagreements score 0). This is the effective-reliability score used for
models that may abstain (Whitehead et al., 2022, "Reliable Visual Question Answering: Abstain Rather
Than Answer Incorrectly").

In other words, each correct answer scores +1, each wrong answer -c, and each abstention 0, averaged
over all eligible questions. Accuracy alone treats a wrong answer and an abstention the same (both 0),
so it can only punish abstaining; phi_c also rewards avoiding a wrong answer. c sets the price of a
mistake: phi_0.5 is lenient, phi_1 weighs a mistake as much as a correct answer, phi_2 assumes
mistakes are costly (as in financial QA, where a wrong figure can be acted on).

C2 changes phi_c by (change in correct - c * change in wrong) / 4,439. For Qwen it gives up 79
correct answers and removes 148 wrong ones, so phi_1 rises by (-79 + 148) / 4,439 = +0.0155. C2 beats
C1 whenever c exceeds correct lost / wrong removed: 0.53 for Qwen (79 / 148), 0.68 for Llama
(80 / 117) and 1.22 for Phi (219 / 179). That is why all three improve at phi_2, Qwen and Llama at
phi_1, and none at phi_0.5.

| Model | System | Coverage | Accuracy (low-high) | Selective accuracy | Risk | phi_0.5 | phi_1 | phi_2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | C1 | 0.745 | 0.437-0.505 | 0.587 | 0.322 | 0.317 | 0.197 | -0.042 |
| | C2 | 0.687 | 0.419-0.481 | 0.610 | 0.300 | 0.316 | 0.213 | 0.006 |
| Phi | C1 | 0.739 | 0.353-0.472 | 0.478 | 0.361 | 0.220 | 0.086 | -0.181 |
| | C2 | 0.622 | 0.304-0.395 | 0.489 | 0.365 | 0.191 | 0.077 | -0.150 |
| Llama | C1 | 0.556 | 0.253-0.316 | 0.454 | 0.432 | 0.133 | 0.013 | -0.227 |
| | C2 | 0.503 | 0.234-0.290 | 0.466 | 0.424 | 0.128 | 0.021 | -0.193 |

C2 - C1, paired bootstrap 95% CI over questions (2,000 resamples):

| Model | Accuracy | Wrong / eligible | phi_1 |
| --- | --- | --- | --- |
| Qwen | -0.0178 [-0.0230, -0.0126] | -0.0333 [-0.0392, -0.0279] | **+0.0155 [+0.0072, +0.0241]** |
| Phi | -0.0493 [-0.0556, -0.0428] | -0.0403 [-0.0482, -0.0331] | -0.0090 [-0.0194, +0.0018] |
| Llama | -0.0180 [-0.0225, -0.0137] | -0.0264 [-0.0320, -0.0212] | **+0.0083 [+0.0014, +0.0160]** |

### What the retries did

| | Qwen | Phi | Llama |
| --- | ---: | ---: | ---: |
| Retried (flagged) | 2,379 | 1,735 | 2,049 |
| A retry passed (answer replaced) | 865 (36%) | 797 (46%) | 689 (34%) |
| No retry passed (attempt 1 kept) | 1,514 | 938 | 1,360 |
| Mean attempts when retried | 2.76 | 2.61 | 2.76 |
| Invalid retries: cut off / not JSON | 7 / 0 | 11 / 6 | 72 / 18 |
| Fixed (C1 not correct -> C2 correct) | 33 | 6 | 11 |
| Broken (C1 correct -> C2 not correct) | 112 | 225 | 91 |
| New abstentions (C1 answered) | 258 | 521 | 235 |
| ... that replaced a wrong answer | 125 (48%) | 232 (45%) | 119 (51%) |
| ... that replaced a correct answer | 99 | 195 | 84 |

The rest of the new abstentions replaced answers the graders disagreed on. For comparison, the share
of wrong answers among C1's answered, graded answers is 35% (Qwen), 43% (Phi) and 49% (Llama).

### Cost (per eligible question)

| Model | Model calls | Input tokens | Output tokens | Generation s | Detection s | Seconds per question: median / p95 | Seconds per correct answer |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| Qwen | 1.00 -> 1.94 | 1,425 -> 2,982 | 457 -> 820 | 4.00 -> 7.43 | 0.10 | 2.7 / 7.0 -> 5.2 / 18.9 | 9.1 -> 18.0 |
| Phi | 1.00 -> 1.63 | 1,222 -> 1,996 | 242 -> 372 | 1.95 -> 3.00 | 0.07 | 1.3 / 3.1 -> 2.3 / 6.3 | 5.5 -> 10.1 |
| Llama | 1.00 -> 1.81 | 1,260 -> 2,296 | 344 -> 645 | 2.26 -> 4.32 | 0.08 | 1.4 / 2.9 -> 2.4 / 8.2 | 9.0 -> 18.8 |

All per eligible question, C1 -> C2. Generation seconds are the A40 model time of each call (C1's
attempt 1 as run by the team; C2's retries on the same GPU type); C2's seconds per question and per
correct answer include detection. Retrieval and other pipeline time are not included. Every retry
resends the full C1 prompt with the evidence, so input tokens grow with the retries: C2 v1 adds
63-109% input tokens and 53-88% output tokens.

## 4. By task (consensus, C2 - C1)

Correct / wrong / abstained.

| Task | n | Qwen | Phi | Llama |
| --- | ---: | --- | --- | --- |
| FinancialTable | 1,560 | -35 / -81 / +125 | -102 / -121 / +300 | -44 / -63 / +129 |
| StockPrice | 1,189 | -25 / -41 / +76 | -74 / -36 / +140 | -20 / -38 / +67 |
| MultiPriceTable | 294 | -17 / -21 / +43 | -18 / -15 / +42 | -11 / -9 / +22 |
| NewsEvent | 425 | -2 / -5 / +11 | -10 / -9 / +21 | -3 / -7 / +10 |
| NewsSentiment | 971 | 0 / 0 / +2 | -15 / +2 / +18 | -2 / 0 / +3 |

Under keep_answer, Qwen gains in FinancialTable (+10 correct, -13 wrong) and StockPrice (+7, -10);
Phi loses in both (+27 and +21 wrong).

## 5. C2 v2: answer field only, with a calculation check

Sections 2 and 3 show that the detector is the bottleneck. v2 changes only what counts as a flag; the
retry prompt, settings, number of retries, final-answer rule and grading are those of v1.

### Choosing the change

Attempt-1 flags (retry rate = flagged / checked; precision and recall as in section 2). The
calculation check alone is applied to v1's saved spans (`analysis/calc_check_eval.py`), which gives
its flags exactly:

| Attempt-1 flags | Qwen: retry / P / R | Phi: retry / P / R | Llama: retry / P / R |
| --- | --- | --- | --- |
| v1 (answer + explanation) | 56.2% / 0.474 / 0.707 | 40.8% / 0.499 / 0.497 | 48.6% / 0.562 / 0.685 |
| v1 + calculation check | 45.1% / 0.498 / 0.571 | 33.7% / 0.528 / 0.427 | 41.9% / 0.584 / 0.613 |
| **v2: answer field only + calculation check** | **13.0% / 0.652 / 0.274** | **14.7% / 0.737 / 0.304** | **17.3% / 0.655 / 0.372** |

- **Calculation check** (`calc_check.py`). A flagged span is cleared if every number in it is
  accounted for: in the evidence or the question (as written, rounded, truncated, or in thousands /
  millions / billions), computed from such numbers that the answer writes just before it (+, -, *,
  /, (a-b)/b, sums and means, also as a percentage), or a repeat of a verified value. Spans without
  numbers stay flagged. On its own it is about as good as raising the threshold to 0.7 (section 2):
  many wrong answers do correct arithmetic on the wrong values, and most spans left flagged contain
  no number at all (Qwen 4,088 of 5,558, Phi 2,387 of 3,791, Llama 3,442 of 5,241), mostly words of
  the explanation's reasoning.
- **Answer field only.** LettuceDetect checks the answer field instead of answer + explanation, so
  the explanation's reasoning is no longer flagged; the calculation check may still take its operands
  from the explanation. One fix came from a detection-only dry run: on the answer field alone the
  detector flagged "Insufficient evidence" itself (Qwen 849 spans; 877 of Qwen's 1,434 flagged
  answers were C1 abstentions). An abstention makes no claim, so in v2 it passes unchecked.

Options: `run_guard.py --detect-scope answer --calc-check` (defaults reproduce v1); output in
`outputs/external/v2/`.

### Results (consensus grader)

| Model | Policy | Accuracy | Correct | Wrong | Review | Abstained | Precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | C1 | 43.7% | 1,940 | 1,064 | 303 | 1,085 | 58.7% |
| | C2 v1 | 41.9% | 1,861 | 916 | 273 | 1,342 | 61.0% |
| | **C2 v2** | **43.9%** | 1,949 | 941 | 271 | 1,231 | 61.7% |
| | C2 v2 keep_answer | 44.7% | 1,986 | 1,020 | 301 | 1,085 | 60.1% |
| Phi | C1 | 35.3% | 1,568 | 1,186 | 528 | 1,125 | 47.8% |
| | C2 v1 | 30.4% | 1,349 | 1,007 | 404 | 1,646 | 48.9% |
| | **C2 v2** | **34.3%** | 1,521 | 1,023 | 474 | 1,391 | 50.4% |
| | C2 v2 keep_answer | 35.0% | 1,555 | 1,219 | 510 | 1,125 | 47.3% |
| Llama | C1 | 25.3% | 1,121 | 1,065 | 281 | 1,724 | 45.4% |
| | C2 v1 | 23.5% | 1,041 | 948 | 246 | 1,955 | 46.6% |
| | **C2 v2** | **25.0%** | 1,108 | 985 | 269 | 1,827 | 46.9% |
| | C2 v2 keep_answer | 25.3% | 1,122 | 1,056 | 287 | 1,724 | 45.5% |

C2 v2 - C1, paired bootstrap 95% CI over questions (2,000 resamples), with v1's phi_1 for comparison:

| Model | Accuracy | Wrong / eligible | phi_1 (v2) | phi_1 (v1) |
| --- | --- | --- | --- | --- |
| Qwen | +0.0020 [-0.0027, +0.0065] | -0.0277 [-0.0331, -0.0225] | **+0.0297 [+0.0214, +0.0385]** | +0.0155 |
| Phi | -0.0106 [-0.0142, -0.0070] | -0.0367 [-0.0439, -0.0297] | **+0.0261 [+0.0176, +0.0347]** | -0.0090 |
| Llama | -0.0029 [-0.0054, -0.0005] | -0.0180 [-0.0230, -0.0135] | **+0.0151 [+0.0095, +0.0212]** | +0.0083 |

| Model | System | Coverage | Selective accuracy | Risk | phi_0.5 | phi_1 | phi_2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | C1 | 0.745 | 0.587 | 0.322 | 0.317 | 0.197 | -0.042 |
| | C2 v1 | 0.687 | 0.610 | 0.300 | 0.316 | 0.213 | 0.006 |
| | C2 v2 | 0.712 | 0.617 | 0.298 | 0.333 | 0.227 | 0.015 |
| Phi | C1 | 0.739 | 0.478 | 0.361 | 0.220 | 0.086 | -0.181 |
| | C2 v1 | 0.622 | 0.489 | 0.365 | 0.191 | 0.077 | -0.150 |
| | C2 v2 | 0.680 | 0.504 | 0.339 | 0.227 | 0.112 | -0.118 |
| Llama | C1 | 0.556 | 0.454 | 0.432 | 0.133 | 0.013 | -0.227 |
| | C2 v1 | 0.503 | 0.466 | 0.424 | 0.128 | 0.021 | -0.193 |
| | C2 v2 | 0.532 | 0.469 | 0.417 | 0.139 | 0.028 | -0.194 |

With the break-even cost of section 3 (correct answers lost / wrong answers removed), v2 beats C1
for every c above 0.29 for Phi (47 / 163) and 0.16 for Llama (13 / 80); Qwen gains correct answers
(+9) while removing 123 wrong ones, so it is ahead at any c. v1 needed c above 0.53, 1.22 and 0.68.

### What the retries did (v1 -> v2)

| | Qwen | Phi | Llama |
| --- | --- | --- | --- |
| Retried | 2,379 -> 549 | 1,735 -> 623 | 2,049 -> 729 |
| A retry passed (answer replaced) | 865 -> 388 (71% of retried) | 797 -> 443 (71%) | 689 -> 315 (43%) |
| Mean attempts when retried | 2.76 -> 2.40 | 2.61 -> 2.35 | 2.76 -> 2.65 |
| Invalid retries in v2: cut off / not JSON | 3 / 1 | 0 / 16 | 9 / 47 |
| Fixed (C1 not correct -> C2 correct) | 33 -> 60 | 6 -> 9 | 11 -> 9 |
| Broken (C1 correct -> C2 not correct) | 112 -> 51 | 225 -> 56 | 91 -> 22 |
| New abstentions (C1 answered) | 258 -> 146 | 521 -> 266 | 235 -> 103 |
| ... that replaced a wrong answer | 48% -> 54% (79) | 45% -> 74% (196) | 51% -> 69% (71) |

Base rates of wrong answers among C1's answered, graded answers: 35% (Qwen), 43% (Phi), 49% (Llama).
Qwen's fixes are mostly wrong -> correct (51; v1: 27). Phi's non-abstaining retries still add errors
(correct -> wrong 17, review -> wrong 23), as in v1.

### Cost (per eligible question)

| Model | System | Model calls | Input tokens | Output tokens | Generation s | Detection s | Seconds per question: median / p95 | Seconds per correct answer |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Qwen | C1 | 1.00 | 1,425 | 457 | 4.00 | - | 2.7 / 7.0 | 9.1 |
| | C2 v1 | 1.94 | 2,982 | 820 | 7.43 | 0.10 | 5.2 / 18.9 | 18.0 |
| | C2 v2 | 1.17 | 1,671 | 523 | 4.62 | 0.04 | 3.0 / 10.1 | 10.6 |
| Phi | C1 | 1.00 | 1,222 | 242 | 1.95 | - | 1.3 / 3.1 | 5.5 |
| | C2 v1 | 1.63 | 1,996 | 372 | 3.00 | 0.07 | 2.3 / 6.3 | 10.1 |
| | C2 v2 | 1.19 | 1,408 | 274 | 2.20 | 0.04 | 1.6 / 3.8 | 6.5 |
| Llama | C1 | 1.00 | 1,260 | 344 | 2.26 | - | 1.4 / 2.9 | 9.0 |
| | C2 v1 | 1.81 | 2,296 | 645 | 4.32 | 0.08 | 2.4 / 8.2 | 18.8 |
| | C2 v2 | 1.27 | 1,537 | 413 | 2.73 | 0.03 | 1.7 / 4.2 | 11.0 |

Measured as in section 3. Over C1, v2 adds 15-22% input tokens, 13-20% output tokens and 15-22% time
per question (v1: 63-109%, 53-88% and 58-94%); the 95th percentile of the time per question rises
23-45% (v1: 105-183%), because only the 13-17% of questions that are retried take longer.

### What v2 shows

1. **A narrower check is a better detector.** Checking the answer field instead of the explanation's
   reasoning, and clearing numbers the answer accounts for, cuts retries 3-4 times and raises the
   precision of the flags from 0.47-0.56 to 0.65-0.74. Raising the threshold could not do this
   (section 2): it lowered the retry rate without raising precision.
2. **The accuracy loss is mostly gone, the reliability gain is larger.** Accuracy changes by +0.2
   (Qwen, not significant), -1.1 (Phi) and -0.3 points (Llama), against -1.8, -4.9 and -1.8 in v1,
   while wrong answers drop by 2.8, 3.7 and 1.8 points. phi_1 improves significantly for all three
   models, about twice v1's gain for Qwen and Llama, and from no gain to +2.6 points for Phi; even the
   lenient phi_0.5 now improves.
3. **Abstentions are better aimed, and Qwen's retries correct more.** 54-74% of the new abstentions
   replace a wrong answer, well above each model's base rate; Qwen fixes 60 answers and breaks 51.
4. **The cost is small.** 1.17-1.27 model calls per question instead of 1.63-1.94; 15-22% more
   input tokens and time per question than C1, against 58-109% in v1.
5. **keep_answer repeats v1's pattern.** On top of v2 it gives Qwen the best accuracy, 44.7%
   (+46 correct, -44 wrong, both significant), changes nothing significant for Llama and hurts Phi
   (+33 wrong).

## 6. C2 v3: v2 plus a format check (final version)

In v2, none of the C1 answers that the graders cannot read (`missing_final`, section 3) was
repaired: of Llama's 184, 137 passed as abstentions because the raw output contains "insufficient
evidence" (the abstention test looked at the whole output when the JSON did not parse), 31 were
retried but the accepted retry was still unreadable, 6 were not flagged and 10 had no evidence. v3
adds `--format-check` (`run_guard.py`, retry prompt `prompts` f1):

- An answer in which the graders' extractor (root `grading.extract_final_assertion`) finds no final
  answer is retried with a format prompt (the raw output, then: `"answer"` must be one quoted string
  or one number, not an object, list or formula) instead of being checked.
- An abstention is what the graders read as one (`grading._ABSTAIN` on the extracted answer), and the
  detector checks the extracted answer, not the raw output.
- A retry in which the graders find no final answer does not pass (`invalid_retry: no_final_answer`).

These rules come from the graders' extractor and from v2's two bugs, not from which answers are
correct. In the dry run they marked exactly the expected answers as format errors (Qwen 0, Phi 4,
Llama 174). Llama's other retries fell from about 698 to 513: v2 had checked Llama's raw JSON text
when it did not parse, and flagged its syntax (`"evidence_ids": [`, `":`). Qwen (+4) and Phi (+15)
retry a few more answers that v2 had passed as abstentions, such as one company's value plus
"insufficient evidence" for another.

### Results (consensus grader)

| Model | Policy | Accuracy | Correct | Wrong | Review | Abstained | Precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | C1 | 43.7% | 1,940 | 1,064 | 303 | 1,085 | 58.7% |
| | C2 v2 | 43.9% | 1,949 | 941 | 271 | 1,231 | 61.7% |
| | **C2 v3** | **43.9%** | 1,949 | 941 | 271 | 1,231 | 61.7% |
| | C2 v3 keep_answer | 44.7% | 1,986 | 1,020 | 301 | 1,085 | 60.1% |
| Phi | C1 | 35.3% | 1,568 | 1,186 | 528 | 1,125 | 47.8% |
| | C2 v2 | 34.3% | 1,521 | 1,023 | 474 | 1,391 | 50.4% |
| | **C2 v3** | **34.4%** | 1,525 | 1,007 | 475 | 1,404 | 50.7% |
| | C2 v3 keep_answer | 35.1% | 1,560 | 1,208 | 515 | 1,128 | 47.5% |
| Llama | C1 | 25.3% | 1,121 | 1,065 | 281 | 1,724 | 45.4% |
| | C2 v2 | 25.0% | 1,108 | 985 | 269 | 1,827 | 46.9% |
| | **C2 v3** | **25.1%** | 1,113 | 1,006 | 271 | 1,909 | 46.6% |
| | C2 v3 keep_answer | 25.4% | 1,127 | 1,084 | 289 | 1,799 | 45.1% |

C2 v3 - C1, paired bootstrap 95% CI over questions (2,000 resamples), with v2's phi_1 for comparison:

| Model | Accuracy | Wrong / eligible | phi_1 (v3) | phi_1 (v2) |
| --- | --- | --- | --- | --- |
| Qwen | +0.0020 [-0.0027, +0.0065] | -0.0277 [-0.0331, -0.0228] | **+0.0297 [+0.0212, +0.0385]** | +0.0297 |
| Phi | -0.0097 [-0.0133, -0.0063] | -0.0403 [-0.0475, -0.0336] | **+0.0306 [+0.0225, +0.0390]** | +0.0261 |
| Llama | -0.0018 [-0.0045, +0.0007] | -0.0133 [-0.0189, -0.0083] | **+0.0115 [+0.0054, +0.0180]** | +0.0151 |

| Model | System | Coverage | Selective accuracy | Risk | phi_0.5 | phi_1 | phi_2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | C1 | 0.745 | 0.587 | 0.322 | 0.317 | 0.197 | -0.042 |
| | C2 v3 | 0.712 | 0.617 | 0.298 | 0.333 | 0.227 | 0.015 |
| Phi | C1 | 0.739 | 0.478 | 0.361 | 0.220 | 0.086 | -0.181 |
| | C2 v3 | 0.677 | 0.507 | 0.335 | 0.230 | 0.117 | -0.110 |
| Llama | C1 | 0.556 | 0.454 | 0.432 | 0.133 | 0.013 | -0.227 |
| | C2 v3 | 0.538 | 0.466 | 0.421 | 0.137 | 0.024 | -0.203 |

v3 beats C1 for every c above 0.24 for Phi (43 / 179) and 0.14 for Llama (8 / 59); Qwen is ahead at
any c. Qwen has no unreadable answers, so its v3 run equals v2.

### The answers the graders could not read (C1 `missing_final` -> v3)

| | Phi | Llama |
| --- | ---: | ---: |
| C1 answers with no readable final answer | 4 | 184 |
| -> abstained | 3 | 75 |
| -> correct | 1 | 5 |
| -> wrong | 0 | 26 |
| -> grader disagreement | 0 | 2 |
| still unreadable (format retries failed, or no evidence: skipped) | 0 | 76 (66 + 10) |

Most unreadable answers were meant abstentions (`"answer": insufficient evidence` without quotes).
Pressed for a readable answer, Llama gave far more wrong answers (26) than correct ones (5). An
unreadable answer scores 0 in phi_c and a wrong one -1, so these 26 lower Llama's phi_1 against v2
although accuracy rises by 5 answers.

### Detector and retries (v2 -> v3)

| | Qwen | Phi | Llama |
| --- | --- | --- | --- |
| Precision of the attempt-1 flags | 0.652 -> 0.655 | 0.737 -> 0.743 | **0.655 -> 0.795** |
| Recall | 0.274 -> 0.278 | 0.304 -> 0.315 | 0.372 -> 0.323 |
| AUROC | 0.595 -> 0.597 | 0.613 -> 0.618 | 0.590 -> 0.623 |
| Retried | 549 -> 553 | 623 -> 638 | 729 -> 687 |
| A retry passed (answer replaced) | 388 -> 387 | 443 -> 409 | 315 -> 366 |
| Mean attempts when retried | 2.40 -> 2.40 | 2.35 -> 2.42 | 2.65 -> 2.58 |
| Invalid retries in v3: cut off / not JSON / no final answer | 3 / 1 / 0 | 1 / 17 / 0 | 21 / 30 / 98 |
| Fixed / broken | 60 / 51 -> 59 / 50 | 9 / 56 -> 10 / 53 | 9 / 22 -> 13 / 21 |
| New abstentions that replaced a wrong answer | 54% -> 54% | 74% -> 73% | 69% -> 71% |

The detector rows cover C1's answered answers graded correct or wrong (section 2), so they exclude
the unreadable answers; Llama's higher precision comes from no longer checking raw JSON text.

### Cost (per eligible question)

| Model | System | Model calls | Input tokens | Output tokens | Generation s | Detection s | Seconds per question: median / p95 | Seconds per correct answer |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Qwen | C2 v2 | 1.17 | 1,671 | 523 | 4.62 | 0.04 | 3.0 / 10.1 | 10.6 |
| | C2 v3 | 1.18 | 1,673 | 523 | 4.62 | 0.04 | 3.0 / 10.1 | 10.6 |
| Phi | C2 v2 | 1.19 | 1,408 | 274 | 2.20 | 0.04 | 1.6 / 3.8 | 6.5 |
| | C2 v3 | 1.20 | 1,426 | 279 | 2.24 | 0.04 | 1.6 / 4.0 | 6.6 |
| Llama | C2 v2 | 1.27 | 1,537 | 413 | 2.73 | 0.03 | 1.7 / 4.2 | 11.0 |
| | C2 v3 | 1.24 | 1,567 | 437 | 2.90 | 0.02 | 1.6 / 4.9 | 11.6 |

C1 as in section 5. v3 costs about the same as v2.

### Fail-closed: abstain when no retry passes

As run, a flagged answer whose retries all fail (still flagged, unreadable, cut off) keeps attempt 1,
the C1 answer: the guard fails open. *fail_closed* abstains instead. Only the choice of final answer
changes; the retries are the same (temperature 0, same prompts), so simulating it from the v3 records
(`analysis/analyze_guard.py`) gives what a run would give. An abstention scores 0 in accuracy and
phi_c, so the policy trades the correct answers among these for the wrong ones.

| Model | Policy | Accuracy | Correct | Wrong | Review | Abstained | Precision | phi_0.5 | phi_1 | phi_2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | C1 | 43.7% | 1,940 | 1,064 | 303 | 1,085 | 58.7% | 0.317 | 0.197 | -0.042 |
| | C2 v3 | 43.9% | 1,949 | 941 | 271 | 1,231 | 61.7% | 0.333 | 0.227 | 0.015 |
| | C2 v3 fail_closed | 42.3% | 1,878 | 879 | 238 | 1,397 | 62.7% | 0.324 | 0.225 | 0.027 |
| Phi | C1 | 35.3% | 1,568 | 1,186 | 528 | 1,125 | 47.8% | 0.220 | 0.086 | -0.181 |
| | C2 v3 | 34.4% | 1,525 | 1,007 | 475 | 1,404 | 50.7% | 0.230 | 0.117 | -0.110 |
| | C2 v3 fail_closed | 33.1% | 1,469 | 891 | 418 | 1,633 | 52.9% | 0.231 | 0.130 | -0.070 |
| Llama | C1 | 25.3% | 1,121 | 1,065 | 281 | 1,724 | 45.4% | 0.133 | 0.013 | -0.227 |
| | C2 v3 | 25.1% | 1,113 | 1,006 | 271 | 1,909 | 46.6% | 0.137 | 0.024 | -0.203 |
| | C2 v3 fail_closed | 23.8% | 1,058 | 840 | 237 | 2,230 | 49.6% | 0.144 | 0.049 | -0.140 |

phi_1 minus C1's, paired bootstrap 95% CI: fail_closed **+0.0277 [+0.0178, +0.0374]** (Qwen),
**+0.0442 [+0.0342, +0.0538]** (Phi), **+0.0365 [+0.0275, +0.0455]** (Llama), against +0.0297,
+0.0306 and +0.0115 for v3 as run. Against C1, fail_closed removes 17%, 25% and 21% of the wrong
answers (185, 295 and 225) and loses 1.4, 2.2 and 1.4 accuracy points (McNemar p < 0.001 for both).

The answers it turns into abstentions (kept after failed retries):

| | Qwen | Phi | Llama |
| --- | ---: | ---: | ---: |
| Kept after failed retries | 166 | 229 | 321 |
| ... correct | 71 | 56 | 55 |
| ... wrong | 62 | 116 | 166 |
| ... grader disagreement | 33 | 57 | 34 |
| ... unreadable (format retries failed) | 0 | 0 | 66 |
| Wrong share of the graded ones | 47% | 67% | 75% |
| fail_closed beats v3 for c above | 1.15 | 0.48 | 0.33 |

Whether failing closed pays depends on how many of these answers are wrong. For Phi and Llama most
are, so phi_1 rises well above v3's. For Qwen about half are correct, so fail_closed only pays when a
wrong answer costs more than a correct one gains (phi_2 0.015 -> 0.027, phi_1 slightly lower). The two
policies are two operating points of the same run, fail-open keeping accuracy and fail-closed
removing more wrong answers; choosing one per model from these numbers would tune on the test
questions.

### Abstention challenge (pilot, not adopted)

C2 never touches C1's abstentions, and many of them look unnecessary: all three models receive the
same retrieved evidence for every question, and another model answers correctly from that same
evidence for 91 (Qwen), 227 (Phi) and 725 (Llama) of the C1 abstentions that had evidence. These
counts use the grades, so they only served to decide whether the idea was worth trying.

`run_guard.py --challenge-abstentions` (prompts a1) gives an attempt-1 abstention one retry that
reminds the model where the values may be (another name or date, or their components, such as
market capitalization = stock price * outstanding shares) and still allows it to abstain again. The
new answer replaces the abstention only if it is valid and readable, does not abstain, is not
flagged, and every number in its answer field is accounted for (`calc_check.verify`). Pilot: v3 plus
the challenge on the first 1,500 records per model (1,176 eligible questions), in
`outputs/external/v4-pilot/`.

| | Qwen | Phi | Llama |
| --- | ---: | ---: | ---: |
| Abstentions challenged | 214 | 243 | 413 |
| ... abstained again | 195 (91%) | 242 (>99%) | 340 (82%) |
| ... rejected: flagged | 6 | 0 | 1 |
| ... rejected: cut off / not JSON | 0 / 0 | 1 / 0 | 37 / 33 |
| ... accepted | 13 | 0 | 2 |
| Accepted -> correct / wrong / grader disagreement | 4 / 7 / 2 | - | 0 / 2 / 0 |

The models keep their abstentions: asked to look again, they abstain again 82-99% of the time, so
the gate is rarely reached, and the few answers it accepts are more often wrong than correct. That
another model answers these questions from the same evidence reflects a difference in ability, not
something a retry of the same model recovers. The challenge was not run on the full set and is not
part of v3.

### What v3 shows

1. **The format check repairs what v2 missed, but most of it was abstentions.** Of the 188 answers the
   graders could not read, 112 are now readable: 78 abstentions, 6 correct, 26 wrong, 2 disputed.
2. **Checking what the graders read also makes the detector more precise.** Llama's flags go from
   0.655 to 0.795 precision once the raw JSON text of unparsed answers is no longer checked.
3. **The net effect is small.** Against v2, phi_1 rises for Phi (+0.026 -> +0.031), falls slightly for
   Llama (+0.015 -> +0.012; the intervals overlap) and is unchanged for Qwen; Llama's accuracy loss is
   no longer significant. All three still improve phi_1 significantly over C1, at about the same cost
   as v2.
4. **v3 is the final version** because its rules follow the graders' extractor rather than which
   answers are correct, and it removes v2's two bugs.
5. **Failing closed is the reliability-first operating point.** Abstaining when no retry passes
   removes 17-25% of C1's wrong answers at a cost of 1.4-2.2 accuracy points, and raises phi_1 to
   +0.044 (Phi) and +0.037 (Llama); for Qwen it pays only when wrong answers are costly.
6. **Retries cannot recover unnecessary abstentions.** Challenged to look at the evidence again, the
   models abstain again 82-99% of the time; a pilot accepted 15 new answers out of 870 challenges,
   4 of them correct.

## 7. Findings

Across the three versions; the per-version details are in ["What v2 shows"](#what-v2-shows) and ["What v3 shows"](#what-v3-shows)
(sections [5](#5-c2-v2-answer-field-only-with-a-calculation-check) and [6](#6-c2-v3-v2-plus-a-format-check-final-version)).

1. **The detector is the bottleneck, and what it checks matters more than its threshold.** On the
   answer and its explanation (v1), LettuceDetect's flags separate wrong from correct C1 answers only
   modestly (AUROC 0.65 Qwen, 0.59 Llama, 0.56 Phi): most flagged spans are numbers it cannot verify,
   such as computed or rounded values, so correct calculations are flagged about as often as wrong
   answers. Raising the threshold lowers the retry rate (Qwen 56% -> 28% at 0.95) but not the
   precision (0.47 -> 0.50). Checking only the answer field and clearing the numbers it accounts for
   (v2) cuts retries to 13-17% and raises the precision to 0.65-0.74; checking what the graders read
   (v3) raises Llama's to 0.80 (sections [2](#2-detector-flags-attempt-1), [5](#5-c2-v2-answer-field-only-with-a-calculation-check) and [6](#6-c2-v3-v2-plus-a-format-check-final-version)).
2. **Re-prompting rarely corrects an answer; it mostly makes the model abstain.** In v1 most of the
   answers whose graded state changed became abstentions (Qwen 258 of 315, Phi 521 of 593, Llama 235
   of 268), and fixed answers (33, 6, 11) were far fewer than broken ones (112, 225, 91). An
   abstention contains no claim for the detector to flag, so it passes. C2 therefore works as
   selective answering: its gain is fewer wrong answers, not more correct ones. Only Qwen's retries
   in v2 and v3 fix about as many answers as they break (59 and 50 in v3) (sections [3](#3-overall-results-consensus-grader), [5](#5-c2-v2-answer-field-only-with-a-calculation-check) and [6](#6-c2-v3-v2-plus-a-format-check-final-version)).
3. **With a more precise detector, selective answering pays without losing accuracy.** v1 cost
   1.8-4.9 accuracy points and improved phi_1 significantly only for Qwen (+0.016) and Llama
   (+0.008). v3 keeps accuracy within about 1 point of C1 (+0.2, -1.0, -0.2) while removing 2.8, 4.0
   and 1.3 points of wrong answers, and improves phi_1 significantly for all three models (+0.030,
   +0.031, +0.012). It beats C1 for any cost of a wrong answer for Qwen, and above 0.24 (Phi) and 0.14
   (Llama) times the value of a correct one. Because v2 was designed on v1's results for the same
   questions, the gain over v1 is likely optimistic; see [section 8](#8-caveats) (sections [3](#3-overall-results-consensus-grader), [5](#5-c2-v2-answer-field-only-with-a-calculation-check) and [6](#6-c2-v3-v2-plus-a-format-check-final-version)).
4. **How well the abstentions are aimed follows the detector's precision.** In v1 the new
   abstentions replaced a wrong answer 48% of the time for Qwen, well above its 35% base rate, but
   only 45% for Phi and 51% for Llama, close to their base rates of 43% and 49%; Phi, whose flags are
   closest to chance, lost the most. In v3 the shares are 54%, 73% and 71% (sections [3](#3-overall-results-consensus-grader), [5](#5-c2-v2-answer-field-only-with-a-calculation-check) and [6](#6-c2-v3-v2-plus-a-format-check-final-version)).
5. **The effect sits in the numerical tasks.** FinancialTable, StockPrice and MultiPriceTable
   account for nearly all of v1's changes; NewsSentiment is almost untouched (section [4](#4-by-task-consensus-c2---c1)).
6. **Keeping C1's answer when a retry abstains is model dependent.** keep_answer gives Qwen the best
   accuracy (44.7% on v2 and v3; +46 correct, -44 wrong against C1), changes nothing significant for
   Llama and hurts Phi, whose non-abstaining retries add calculation errors (+53 wrong in v1, +22 in
   v3) (sections [3](#3-overall-results-consensus-grader), [5](#5-c2-v2-answer-field-only-with-a-calculation-check) and [6](#6-c2-v3-v2-plus-a-format-check-final-version)).
7. **The cost fell from about double to about a fifth more.** In v1 flagged questions used 2.6-2.8
   attempts and every retry resends the full prompt: 1.63-1.94 model calls per question, 63-109% more
   input tokens and 58-94% more time per question. v3 needs 1.18-1.24 model calls, about 15-22% more
   input tokens and time; the detector itself adds under 0.1 s per question (sections [3](#3-overall-results-consensus-grader), [5](#5-c2-v2-answer-field-only-with-a-calculation-check) and [6](#6-c2-v3-v2-plus-a-format-check-final-version)).
8. **Failing closed is a second operating point of the same run.** Abstaining when no retry passes
   removes 17-25% of C1's wrong answers at a cost of 1.4-2.2 accuracy points, and raises phi_1 to
   +0.044 (Phi) and +0.037 (Llama). For Qwen about half of the answers it drops are correct, so it
   pays only when a wrong answer costs more than a correct one gains ([fail-closed](#fail-closed-abstain-when-no-retry-passes)).
9. **A retry cannot add what the model lacks.** Re-prompted with the same evidence, the same model
   rarely produces a better answer: challenged to look at the evidence again, the models
   abstain again 82-99% of the time (15 new answers out of 870 challenges, 4 of them correct), and
   pressed for a readable answer, Llama gives far more wrong answers than correct ones (26 vs 5). C2's
   lever is deciding when not to answer, not making the model answer better ([abstention challenge](#abstention-challenge-pilot-not-adopted), [unreadable answers](#the-answers-the-graders-could-not-read-c1-missing_final---v3)).

## 8. Caveats

- Consensus counts grader disagreements as not correct (its low end); `report-consensus.csv` also has
  the high end.
- keep_answer and fail_closed are simulations (sections 3 and 6); fail_closed changes only which
  attempt is final, so a run would give the same answers. phi_c is not one of the team's metrics; it
  is computed from the same verdicts.
- The by-task results describe where C2 acts; choosing the tasks to apply C2 to from them would tune
  the method on the test questions.
- Evidence support (HHEM) is not measured: `evaluation.py` supports it, but no HHEM checkpoint was
  used in the team's runs either.
- **v2 was designed after seeing v1's results on the same questions.** The offline analyses used to
  choose it (`analysis/calc_check_eval.py`, which also estimated the answer-field check from v1's
  spans) use the graded verdicts, so choosing the answer-field check and the calculation check from
  them is a choice made on the test questions, and v2's gain over v1 is likely optimistic. The
  abstention rule came from the dry run's detector output, not from the grades. Confirming v2 needs
  questions not used to design it. v3's format check follows the graders' extractor and was found
  from the outcome counts (which answers cannot be read), not from which answers are correct.

## 9. Files and commands

On Great Lakes, under `ollama_pipeline/outputs/external/` (not in git); C2 v2's and v3's files have the
same layout under `outputs/external/v2/` and `outputs/external/v3/`:

| Path | Contents |
| --- | --- |
| `guard/<model>/<cohort>.jsonl` | C2 records, root record format, `system: "guard"`, every attempt with its detection |
| `grading/<model>/{qwen_judge,xverify,consensus}.jsonl`, `responses.jsonl` | One verdict per C2 record per grader; C2's frozen answers |
| `grading/summary.csv`, `grading/report-<grader>.csv` | C1 vs C2 per model and grader; the team's report format (`grading.summarize`) for C1 and C2 |
| `analysis/{metrics,mcnemar,phi,transitions,by_task}.csv` | Sections 3 (policies, McNemar, transitions) and 4; for v3 also fail_closed (section 6) |
| `analysis/{answers,deltas,detector,retries,cost}.csv` | Section 2 (detector) and section 3 (selective answering, retries, cost) |
| `analysis/threshold_sweep.csv` | Section 2 (raising the threshold) |
| `analysis/calc_check.csv`, `calc_check_samples.jsonl` | Section 5 (calculation check on v1's spans) |
| `v4-pilot/` (same layout) | Section 6 (abstention challenge pilot: v3 + `CHALLENGE=1`, `LIMIT=1500`) |

```bash
sbatch --export=ALL,MODE=full,BASELINE_ROOT=$B,CLUSTER_CONFIG=$C cluster/guard.slurm                 # C2
sbatch --array=0 --export=ALL,MODE=grade,BASELINE_ROOT=$B,CLUSTER_CONFIG=$C cluster/guard.slurm      # grading
python analysis/analyze_guard.py --export $B                                                         # analysis
python analysis/c2_metrics.py --export $B                                                            # more metrics
python analysis/threshold_sweep.py --export $B                                                       # threshold sweep
python analysis/calc_check_eval.py --export $B                                                       # section 5 calculation check
# C2 v2: the same jobs with DETECT_SCOPE=answer,CALC_CHECK=1,OUT_DIR=outputs/external/v2 (cluster/README.md),
# C2 v3: add FORMAT_CHECK=1 with OUT_DIR=outputs/external/v3;
# then the analysis scripts with --guard-root / --grading / --out-dir under that folder
```

`$B` is the unpacked export, `$C` the cluster config ([cluster/README.md](cluster/README.md)).

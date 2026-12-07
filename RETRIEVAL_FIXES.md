# Retrieval fixes: getting the cited evidence to the model

All numbers come from `calcrules-full-SjCv7juX`, the latest full run, and cover all **4,439 eligible questions**.
FinTMMBench has 5,676 questions. The other 1,237 are excluded for every system because they depend on a chart
image or lack the company or cutoff date that retrieval needs. "Cited evidence" means the documents the
benchmark lists in `evidence_refs`. Accuracy is the consensus grader's low end, the same as in
`notebooks/final_results.ipynb`.

## 1. How much missing evidence costs

Only 64% of questions (2,847) get every document the benchmark cites. Models do far better when they have it:

| Qwen C1 | All cited evidence | Some | None |
|---|---|---|---|
| Correct | 53.5% | 28.0% | 23.9% |
| Abstained | 15.0% | 34.3% | 50.1% |

Suppose every question reached its task's accuracy with full evidence. That would add about **+10 points for Qwen C1, +9 for
Phi C1 and +6.5 for Llama C1**. This is a rough, correlational ceiling, because questions with full evidence may
also be easier. It also shows that evidence is not the whole problem: with every cited document packed, Qwen C1 still
gets 46.5% wrong or abstains.

## 2. Why cited evidence is missed

Each missed document is assigned one reason. "Value" is the gain in Qwen C1 accuracy if the questions with
only that kind of miss reached full-evidence accuracy. It is a rough guide for ranking the fixes, not a forecast.

| Cause | Questions | Value (pts) | Status |
|---|---|---|---|
| Lines the answer needs are never requested (e.g. gross profit for a margin question; "liquidity", "debt" or "equity" with no metric name; several companies at several dates) | 568 | 3.8 | **Fix 1, below** |
| The company's news is packed, but not the cited article | 300 | 1.7 | Open |
| Company names not matched (hidden non-breaking space in "Alphabet Inc. (Class C)", tickers such as `ZS`, "Tesla, Inc.") | 86 | 0.6 | Open |
| Q4 and year-end: retrieval packs either the quarter row or the annual row, often not the one the benchmark cites | 243 | 0.4 | Open |
| Ranges such as "Q1 to Q4" request only the end quarters | 175 | 0.4 | Open |
| "The quarters in 2022" is read as one annual period | 71 | 0.3 | Open |
| The 12-passage cap binds while only ~3,100 of 12,000 characters are used | 88 | 0.15 | Open |
| The benchmark cites data dated after the question's date | 127 | 0.9 | Not fixed: using it would show the model the future |
| The benchmark cites an unrelated company (e.g. a Coca-Cola Europacific article for a Micron question) | 216 | 0.9 | Not fixed: benchmark error |

## 3. Fix 1: request the lines a question needs (`retrieval.metric_bundles`)

The setting is off by default, so earlier runs reproduce exactly. When it is on, retrieval packs three kinds
of extra evidence after the required rows:

- **Lines a concept names.** "Liquidity" or "short-term liabilities" brings in current assets, current
  liabilities, cash and inventory. "Debt" or "borrowings" brings in the debt lines, "equity" brings in shareholder equity, and
  "profit" brings in net income. Each concept applies only when the question names none of its lines.
- **Every company and date pairing.** These are now requested when a question covers several companies at several dates. Before, such
  questions got no evidence plan at all.
- **Neighbouring lines on the same statement.** A margin, EPS or P/E question also gets revenue, cost of revenue,
  gross profit, operating income and net income. A question about one debt line gets the other debt lines.

All extra lines are **optional**. They are packed only when the 12-passage and 12,000-character budgets
allow. The model only receives gap notices for required evidence.
Rows of the requested line inside the question's date range are packed before the neighbouring lines.

Code: `evidence_routing.py` (`_STATEMENT_BUNDLES`, `_CONCEPT_INPUTS`, `EvidenceRoute.optional_slots`) and
`retrieval.py`. Four new tests are in `tests/test_pipeline.py`, and all 133 tests pass.

## 4. Result: evidence coverage over the whole dataset

This is the full-corpus retrieval check (CPU job 381936) over all 4,439 eligible questions. With the setting off,
retrieval reproduces the calcrules run exactly: 0 of 4,439 questions differ.

| Task | Questions | All cited evidence, off → on | Cited documents packed | Gained / lost full coverage | Evidence changed |
|---|---|---|---|---|---|
| FinancialTable | 1,560 | 51.7% → **60.6%** | 59.7% → 68.9% | 152 / 12 | 675 |
| StockPrice | 1,189 | 82.1% → 82.1% | 85.3% → 85.3% | 0 / 0 | 24 |
| NewsSentiment | 971 | 63.4% → 63.4% | 68.8% → 68.8% | 0 / 0 | 0 |
| NewsEvent | 425 | 76.7% → 76.7% | 76.7% → 76.7% | 0 / 0 | 2 |
| MultiPriceTable | 294 | 41.8% → 43.9% | 62.5% → 65.8% | 7 / 1 | 31 |
| **All** | **4,439** | **64.1% → 67.4%** | **68.1% → 72.7%** | **159 / 13** | **732** |

- **Not tuned to the questions inspected.** The gain is the same on two fixed halves of the questions (+3.4 and
  +3.1 points), including questions never looked at while designing the change.
- **Small evidence cost.** FinancialTable evidence grows from a median of 567 to 1,140 characters, well within the
  12,000 budget.
- **The 13 losses** are questions about several companies over a range (e.g. three companies, Q1 to Q4) at the
  12-passage cap. Without the fix, leftover passages happened to hold the cited rows. Fixing ranges and raising
  the passage cap for small table rows would address them.

## 5. Accuracy change: estimated, then measured

**Measured on 2026-12-06** (`bundles-full-g19sLgKl` graded, compared with calcrules question by question by
`scripts/analysis/compare_graded_runs.py`; outputs in
`artifacts/analysis/compare-calcrules-full-SjCv7juX-vs-bundles-full-g19sLgKl/`). The gain is real but about half
the estimate. Questions that newly got all cited evidence went from about 8% to 15% right, not to their task's
full-evidence accuracy, so the "Value" column in §2 overstates fixes by roughly 2×. Llama C1 did not improve.
See step 12 in [595_RESULTS.md](595_RESULTS.md).

The estimate moved each question that gains full coverage to its task's full-evidence accuracy, and each question
that loses it to the partial-evidence accuracy:

| Model | System | Before (calcrules) | Estimated change | Measured change | Measured accuracy | Gained / lost questions (p) |
|---|---|---|---|---|---|---|
| Qwen | C1 | 43.7% | +1.5 | **+0.7** | 44.4% | +56 / −24 (p < 0.001) |
| Qwen | C3 | 42.5% | +1.8 | **+0.8** | 43.3% | +65 / −26 (p < 0.001) |
| Phi | C1 | 35.3% | +1.4 | **+0.5** | 35.8% | +46 / −24 (p = 0.01) |
| Phi | C3 | 28.1% | +1.3 | **+0.6** | 28.7% | +46 / −22 (p = 0.005) |
| Llama | C1 | 25.3% | +1.0 | **−0.1** | 25.2% | +33 / −34 (p = 1) |
| Llama | C3 | 25.6% | +1.0 | **+0.4** | 26.0% | +46 / −28 (p = 0.047) |

p is an exact McNemar test on the paired answers. Before the measurement, the estimate's known risks were:

- **Too high:** much of the new coverage is gross profit for EPS and P/E questions. The benchmark computes those
  from gross profit, while the prompt keeps the textbook formula (net income), so some of those questions may
  stay wrong even with the row packed.
- **Too low:** it counts only questions that move to *full* coverage. Another 560 questions also get different
  evidence without gaining or losing full coverage, and some of it is closer to what they need.

**How it was measured:** the three models ran with the setting on. Only the 732 questions whose evidence changed
got new model calls; every other answer replayed unchanged from the calcrules generation cache. The run was
graded with the usual chain and compared with calcrules question by question.

**Run on 2026-12-06** as `artifacts/runs/bundles-full-g19sLgKl` (details in its `jobs.json`):

- GPU jobs: Qwen 401167 (`cse595f26_class`, 4 h, requeues itself if needed), Phi 401168 and Llama 401169
  (`eecs542f26s001_class`, 8 h; Llama starts when Phi finishes).
- Grading: judge 401173, then second opinion 401174, then xVerify on every answer 401175. Each starts only
  after the previous jobs succeed.

## 6. Reproducing

The analysis scripts use pandas in addition to `requirements.txt`. Run the commands from the project root
with the calcrules run artifacts available.

```bash
# Where evidence is missed, and the value of each fix (login node, ~10 s)
python scripts/analysis/evidence_gap.py --run calcrules-full-SjCv7juX

# FinancialTable-only replay, off vs on (login node, ~15 s, financial rows only)
python scripts/analysis/replay_financial_retrieval.py --run calcrules-full-SjCv7juX --work "$(mktemp -d)"

# Full-corpus check, off vs on (CPU Slurm job, ~4 min, ~2 GB per task)
sbatch --array=0-1 scripts/analysis/check_metric_bundles.slurm
python scripts/analysis/compare_metric_bundles_check.py
```

Outputs: `artifacts/analysis/evidence_gap-calcrules-full-SjCv7juX/`,
`artifacts/analysis/metric_bundles-replay-calcrules-full-SjCv7juX/` and `artifacts/analysis/metric_bundles-check/`.

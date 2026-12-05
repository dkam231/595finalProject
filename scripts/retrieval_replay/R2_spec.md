# R2: admit OHLC rows for generic "stock price" questions (pre-registered 2026-11-27, before the confirmation run)

Single change: when routing leaves technical metrics = {closeprice} and the question does not say
"close"/"closing", admit {open, high, low, close} rows for the routed dates.

Fixed settings (both arms): dataset_version 5ccdc227...; BM25 scorer; focused routing; news mention filter on;
financial metric filter on; wide pool candidate_k=30; top_k=12; max_evidence_chars=12,000. Arms: B0 (control) vs R2.

Samples: pilot 8 (debug only); dev = seed 595, 40/task (already inspected while diagnosing);
CONFIRM = seed 596, 40/task, eligible, disjoint from pilot and dev. Decision is made on CONFIRM only.

Primary metric: all cited parents in prompt ("all required inputs") on StockPrice + MultiPriceTable.
Success (all must hold on CONFIRM):
  1. StockPrice + MultiPriceTable all-cited rate improves by >= 10 points over B0.
  2. No task loses more than 1 question (of 40) on all-cited status versus B0.
  3. Mean prompt chars rise by <= 25% on StockPrice + MultiPriceTable.
  4. Pilot 8: no question loses cited parents versus B0.
If it passes, the next GPU run is one model (qwen) x C1 on CONFIRM for B0 vs R2, graded by grading.py.

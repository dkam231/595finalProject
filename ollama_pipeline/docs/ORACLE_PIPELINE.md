# Oracle pipeline (development)

This is the pipeline used while developing the project: three small models run through **Ollama** on
a laptop GPU, with each question's **gold sources as evidence** (oracle evidence). The final
experiments did not use it. Config 1 and Config 3 were run by teammates on the root pipeline
(retrieved evidence, llama-server), and Config 2 is `run_guard.py` on that Config 1, described in the
[README](../README.md) with results in [RESULTS.md](../RESULTS.md). This document is kept as a
reference for the code below and for what the development runs found.

Paths are relative to `ollama_pipeline/`; run the commands from inside that folder.

## Contents

1. [Files](#1-files)
2. [Relationship to the repository root](#2-relationship-to-the-repository-root)
3. [Setup](#3-setup)
4. [Dataset](#4-dataset)
5. [Running the oracle pipeline](#5-running-the-oracle-pipeline)
6. [Shared modules (how to use them)](#6-shared-modules-how-to-use-them)
7. [Output format](#7-output-format)
8. [Experimental settings and why](#8-experimental-settings-and-why)
9. [Known data issues](#9-known-data-issues)
10. [Checks](#10-checks)

---

## 1. Files

```
ollama_pipeline/
├── models.py                  # MODELS, OPTIONS, generate()            <- every config calls this
├── data.py                    # questions, oracle contexts, fit_contexts, group_by_type
├── prompts.py                 # prompt templates, versioned (PROMPT_VERSION = v5)
├── answer_format.py           # JSON answer schema, parse_answer(), evidence-ID matching
├── records.py                 # shared output record format for all configs (section 7)
├── guard.py                   # LettuceDetect wrapper for Config 2: detect()
├── normalize.py               # canonical numbers and dates before detection (Config 2)
├── make_subset.py             # creates the subsets (run once; refuses to overwrite)
├── run_baseline.py            # Config 1 (oracle)
├── run_guard_oracle.py        # Config 2 on the oracle Config 1
├── analysis/analyze_baseline_detection.py   # LettuceDetect on saved Config 1 answers: flag rates
├── tests/                     # checks (section 10)
├── subsets/
│   ├── baseline_subset.json   # 100 questions, 20 per type (main subset, shared by every config)
│   ├── long_context.json      # 10 news questions whose context must be shortened
│   ├── all_text.json          # all 5,255 non-Chart questions
│   └── detector_tokens.json   # LettuceDetect input length per question
├── samples/                   # sample records + loader for the evaluation code (samples/README.md)
├── notes/
│   └── Problematic_Question.json  # a question whose gold answer needs data not in its sources
├── data/                      # FinTMMBench repo (section 4, not in git)
└── outputs/                   # local results (not in git): results/<system>/<model>/<cohort_id>.jsonl,
                               # prompt pilots (baseline_prompt_v1/, pilot_prompt_v2/ ... v5/, long_v5/),
                               # detection/ (LettuceDetect on saved answers)
```

---

## 2. Relationship to the repository root

The repository root holds the first version of the project code (`systems.py`, `evaluation.py`,
`retrieval.py`, `models.py`, ...): llama.cpp with GGUF models on a Slurm cluster, TF-IDF retrieval,
and a `prepare` step that builds `examples.jsonl`. The final Config 1 and Config 3 runs were made
with it by teammates. `ollama_pipeline/` is the oracle pipeline that runs end to end on a laptop GPU.

### 2.1 Merge plan (not adopted)

The plan was to generate all three configurations here, with the same backend, evidence and
settings. The team ran the final experiments on the root pipeline instead (Config 2 with
`run_guard.py`, see the [README](../README.md)), so 2.2 describes the oracle pipeline only.

### 2.2 Already taken over from the root code

| From the root code | Here |
|---|---|
| JSON answer `{"answer", "explanation", "evidence_ids"}` and the abstention wording `"insufficient evidence"` (`systems.SYSTEM_PROMPT`) | `answer_format.py`; prompts v3 to v5 ask for exactly this format, enforced with a JSON schema |
| `utils.parse_answer` | `answer_format.parse_answer` (same logic, plus `parse_status`) |
| `claim_text` = answer + explanation (what hallucination checks read) | `answer_format.claim_text` |
| Result record fields and layout (`systems.ResearchSystems.run`, `evaluation.load_results`): `example_id`, `system`, `status`, `final.parsed_answer`, `evidence`, `llm_calls`, tokens, latencies, `invalid_citations`, `results/<system>/<model>/<cohort>.jsonl` | `records.py` (section 7) |
| A cohort hash over the run conditions, including the checkpoint identity, so incompatible runs are never paired | `records.cohort_id(subset, model)`: subset, dataset hash, `OPTIONS`, evidence mode, backend, context fitting and the model's **Ollama digest** |
| Gold answers and QA reference explanations never enter a prompt | same: gold is stored in each record for scoring only |

---

## 3. Setup

### 3.1 Prerequisites

- Windows 10/11 (macOS/Linux notes where they differ), Python 3.10+, Git
- NVIDIA GPU with an up-to-date driver. Our dev machine has an **8 GB** GPU.
- ~15 GB free disk space

```powershell
nvidia-smi
```

The `CUDA Version` shown is the **highest version your driver supports**, not an installed toolkit.
No separate CUDA Toolkit is needed: PyTorch and Ollama ship their own CUDA libraries.

### 3.2 Ollama and the models

Ollama is a standalone app (not a Python package), installed once per machine; all projects share its models.

```powershell
# Windows (PowerShell)
irm https://ollama.com/install.ps1 | iex
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh
```

Pull the three models. **Use these exact tags**: they must match `MODELS` in `models.py`
(check with `ollama list`).

```powershell
ollama pull qwen3.5:4b
ollama pull phi4-mini:3.8b
ollama pull llama3.2:3b
```

Models are stored in `%USERPROFILE%\.ollama\models`. To use another drive, set `OLLAMA_MODELS`
**before** pulling and restart Ollama.

### 3.3 Python environment

Create one venv at the **repository root** (`595finalProject/.venv`, ignored by git), in a path
**without spaces**. Do not rename or move it afterwards (it stores absolute paths; recreate it instead).
Run the setup commands in 3.3 and 3.4 from the repository root. Run all experiment commands
(sections 5 and 10) from **inside `ollama_pipeline`**, because their default output folders
(e.g. `outputs/...`) and subset paths are relative to the current folder:

```powershell
cd ollama_pipeline
python run_baseline.py --limit 3
```

```powershell
cd path\to\595finalProject
python -m venv .venv
```

| Terminal | Activate |
|---|---|
| PowerShell | `.venv\Scripts\Activate.ps1` |
| Command Prompt | `.venv\Scripts\activate.bat` |
| Git Bash | `source .venv/Scripts/activate` |
| macOS / Linux | `source .venv/bin/activate` |

PowerShell "running scripts is disabled": run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

Use `python -m pip ...` so packages go into the active Python.

### 3.4 Install packages (PyTorch first)

On Windows, plain `pip install torch` gives a **CPU-only** build. Install the CUDA build first, choosing a
CUDA version not higher than `nvidia-smi` shows ([PyTorch install page](https://pytorch.org/get-started/locally/)).
Example (CUDA 13.2 build, used on the dev machine):

**NVIDIA GPU with CUDA 13.2+ driver (one command):**

```powershell
python -m pip install -r ollama_pipeline/requirements-cu132.txt
```

**Any other machine:** install the right torch build first, then the rest:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/<your CUDA, e.g. cu126>
python -m pip install -r ollama_pipeline/requirements.txt
```

Do not run `pip install -r ollama_pipeline/requirements.txt` before torch is installed:
`lettucedetect` depends on torch, so pip would pull in a CPU-only build from PyPI.

Check: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` should print
a `+cuXXX` version and `True`.

`ollama_pipeline/requirements.txt` lists only the direct dependencies (`ollama`, `lettucedetect`,
`transformers`) at the versions used for the experiments. torch is deliberately not in it, because
the right build depends on each machine's GPU driver. Optional: `python -m pip install ipykernel`
for notebooks.

---

## 4. Dataset

[FinTMMBench](https://arxiv.org/abs/2503.05185): 5,676 temporal-aware QA pairs over NASDAQ-100 companies
(2022), built from news, financial tables, daily stock prices and candlestick charts.
Clone or download the dataset repo into `data/` (https://github.com/lijunfeng99/FinTMMBench):

```
data/
├── QA.json                     # 5,676 questions
└── data/
    ├── News.json               # Reuters articles (full text)
    ├── FinancialTable.json     # one financial indicator per record
    ├── StockPrice.json         # one daily price indicator per record
    ├── Chart/                  # candlestick chart PNGs
    └── Prompt/                 # templates used to generate the questions
```

How the files connect: each question has `answers[*].source`, a list of IDs such as
`News-4a7d...`. Each ID is the `uuid` of a record in `News.json`, `FinancialTable.json` or
`StockPrice.json`. Chart IDs (`Chart_AMD_2022-W16_Kline`) map to `Chart/AMD_2022-W16_Kline.png`.

Question types: FinancialTable 1,950, StockPrice 1,315, NewsSentiment 977, NewsEvent 597,
Chart 421, MultiPriceTable 416.

Check that everything resolves:

```powershell
python data.py
# ... Unresolved text sources: 0, missing chart files: 0
```

---

## 5. Running the oracle pipeline

### 5.1 Config 1, oracle (`run_baseline.py`)

Activate the venv, make sure Ollama is running, and work **inside `ollama_pipeline`**.

```powershell
cd ollama_pipeline
python models.py                     # 1. all three models answer a test question
python tests/check_ctx.py            # 2. longest prompts: no truncation, 100% GPU for every model
python run_baseline.py --limit 3 --out-dir outputs/test   # 3. quick test (delete outputs/test afterwards)
```

Full oracle runs, in this order:

```powershell
python run_baseline.py                                      # 100-question subset (~15 min)
python run_baseline.py --subset subsets/long_context.json   # 10 long news questions
python run_baseline.py --subset subsets/all_text.json       # all 5,255 questions (~8-9 h, estimate)
```

Config 2 afterwards, on the same subsets (it reuses the Config 1 answers, see 5.2):

```powershell
python run_guard_oracle.py
python run_guard_oracle.py --subset subsets/long_context.json
python run_guard_oracle.py --subset subsets/all_text.json
```

Both in one go (the second starts only if the first finished without error):

```cmd
python run_baseline.py --subset subsets/all_text.json && python run_guard_oracle.py --subset subsets/all_text.json
```

`run_guard_oracle.py` does not run Config 1 itself: questions without a Config 1 answer are skipped with a
message. Its settings (retries for refusals, threshold, re-prompt text) are discussed in
`DISCUSSION.md` item 3.

Each subset gets its own `cohort_id`, so each is a separate results file
(`outputs/results/baseline/<model>/<subset>-<hash>.jsonl`). The 100-question subset is run separately
even though `all_text` contains it: Config 3 is compared on that subset, and evaluation pairs answers
within one cohort.

- `run_baseline.py` can be stopped with `Ctrl+C` at any time; running it again continues where it stopped.
  A failed question is saved with `status: "error"` and retried by the next run.
- Options: `--models qwen3.5:4b` (subset of models), `--limit N` (first N questions),
  `--per-type N` (first N questions of each type, for pilots), `--subset PATH`, `--out-dir DIR`
  (results root, default `outputs/results`; see section 7). All scripts accept `--help`.
- **Prompt versions:** each answer records `prompt_version`. `run_baseline.py` refuses to add answers
  from another prompt version (or other `OPTIONS`) to an existing results file; use a new `--out-dir`.
- A pilot with `--limit` or `--per-type` on the same subset writes into the same file as the full run
  (the full run then skips those questions). Use a separate `--out-dir` for pilots and tests.
- **Do not re-run `make_subset.py`.** The subsets are shared; it refuses to overwrite without `--force`.
  Changing a subset means everyone must re-run their experiments.

Time per question on the dev machine (8 GB GPU): a few seconds, more for long news articles.
Models are run one after another (section 8.4).

### 5.2 Config 2, oracle (`run_guard_oracle.py`)

For each question:

1. **Attempt 1** is Config 1's answer, reused unchanged: same prompt, model, seed and settings, so
   both configurations start from the identical answer and every difference comes from the guard.
   Its tokens and generation time are copied from the Config 1 record, so the cost is still complete.
2. **Detect**: LettuceDetect checks answer + explanation (`claim_text`) against the evidence the model saw.
   Numbers and dates are first written in one canonical form in the evidence, question and answer
   (`normalize.py`: `5,018,000,000` / `$683 million` / `June 30, 2022` → `5018000000` / `683000000` /
   `2022-06-30`), only in the copies given to the detector. Without this, LettuceDetect flagged correct
   answers that wrote numbers or dates differently from the evidence (4 of 5 in the first real test).
3. **Retry** if flagged (or the answer is empty): a new prompt with the same evidence and question plus
   the previous answer and the unsupported spans (`prompts.GUARD_REPROMPT_R1`). At most `--max-retries`
   (default **2**) re-prompts, each built from the latest attempt; stop at the first attempt that passes.
4. **Final answer**: the retry that passed; if none passed, **attempt 1** (the Config 1 answer).
   In the first real test, "last attempt" turned a corrected explanation back into a wrong one, and the
   detector cannot verify computed values, so a still-flagged retry is not trusted over the original.

Known limits: LettuceDetect only checks whether text appears in the evidence, so **computed values**
(differences, ratios, per-share values) are still flagged after normalization. A refusal contains no
numbers and passes easily, so a correct computed answer can be replaced by `"insufficient evidence"`.
Count these cases (`guard.answer_changed` with a refusal as final) against the gold answers.

- Config 1 must be run first on the same subset with the same settings (same `cohort_id`). Questions
  without a successful Config 1 answer are skipped with a message. `--baseline-dir` points to another
  results root if needed.
- The retry prompt is longer (previous answer and spans); this is counted in the context budget, so for
  long news questions the retry sees slightly shorter evidence (about 1,000 characters less). Each
  attempt records its own `ctx_info`; the record's `evidence` is what the final attempt saw.
- The same seed with a different prompt gives a different answer, so retries do not need a new seed.
- A results file holds one set of guard settings (`--max-retries`, `--min-confidence`, re-prompt and
  normalization version, final policy); the script refuses to mix them. Use another `--out-dir` to try
  other settings.
- LettuceDetect and the Ollama model share the GPU. The script prints `ollama ps` after loading each
  model: PROCESSOR should be `100% GPU` (watch Phi, the largest at `num_ctx` 20480).

---

## 6. Shared modules (how to use them)

All configurations should import these instead of writing their own versions, so every configuration
sees the same data, prompts, model settings and output format.

### `models.py`

```python
from models import MODELS, OPTIONS, generate

r = generate("qwen3.5:4b", prompt)            # optional: generate(model, prompt, options={"seed": 1})
r = generate("qwen3.5:4b", prompt, schema=ANSWER_SCHEMA)   # JSON output (answer_format.py)
r["answer"], r["latency_s"], r["prompt_tokens"], r["output_tokens"]
```

- Sends the prompt as a single user message (same structure for all models; Ollama applies each model's
  chat template).
- Passes `think=False` only to Qwen (thinking models). Phi and Llama don't support the parameter.
- `options` overrides `OPTIONS` for one call (e.g. a different seed for a Config 2 retry).

### `data.py`

```python
from data import load_subset, build_contexts, join_contexts, group_by_type, gold_answers

for item in load_subset():                    # default: the fixed 100-question subset
    contexts = build_contexts(item)           # list of dicts, see below
    text = join_contexts(contexts)            # Config 1 and 2: one block of text
    groups = group_by_type(contexts)          # Config 3: {"News": [...], "StockPrice": [...], "FinancialTable": [...]}
    gold = gold_answers(item)                 # [{"answer": ..., "explanation": ...}]
```

Context format:

```python
{"type": "News" | "FinancialTable" | "StockPrice",
 "source_id": "News-4a7d...",
 "text": "[News, 2022-08-01] CDW Corp expected to ..."}
```

Table records hold one value each and are written as a sentence, e.g.
`[StockPrice] Adobe Inc. (ADBE), Date 2022-01-03: openPrice = 566.65 USD`.
Other helpers: `load_qa()`, `get_item(uuid)`, `source_ids(item)`, `chart_paths(item)`,
`fit_contexts(contexts, max_chars)` (shortens long passages, see 8.2) and
`join_contexts(contexts, with_ids=True, header_parens=True)` (the v5 evidence layout).
`group_by_type` always returns all three keys (empty list if the question has no such source).
Large files are loaded once per process (`functools.lru_cache`); treat returned data as read-only.

### `prompts.py`

```python
from prompts import PROMPT_VERSION, single_agent_input

prompt, info = single_agent_input(question, build_contexts(item), OPTIONS["num_ctx"])
info["contexts"]            # the contexts exactly as shown to the model (after shortening)
info["context_cut"], info["context_chars_original"], info["context_chars_kept"], info["passages_cut"]
```

Prompts are versioned: `PROMPT_VERSION` selects the active one, and every version stays in the file
with its history (docstring at the top of `prompts.py`).

| Version | Change | Results |
|---|---|---|
| v1 | strict "use ONLY the context", free text | `outputs/baseline_prompt_v1/` (100 x 3); 46-64% refusals, many on answerable calculations |
| v2 | calculations and standard formulas allowed | pilots `outputs/pilot_prompt_v2*` |
| v3 | JSON output (root-code format), source ID in front of each evidence item | `outputs/pilot_prompt_v3/` |
| v4 | instructions after the evidence; own context shortening; explanation before answer; English only | `outputs/pilot_prompt_v4/` |
| **v5** (current) | date-range questions: evidence within the range counts; header written as `(News, date)` so the ID is the only `[...]` | `outputs/pilot_prompt_v5/`, `outputs/long_v5/` |

The `outputs/` folders hold local results and are not in git.

Rough pilot accuracy (18 mixed questions, correct answers for Qwen / Phi / Llama): v3 15 / 14 / 11,
v4 14 / 13 / 11, v5 15 / 14 / 6 (Llama is noisy and sometimes invents calculations). Prompt v5 is the
proposed final version. The v5 instructions come **after** the evidence and the question, because
Ollama drops the beginning of a too-long prompt (`tests/check_truncation.py`).

All models get exactly the same prompt. If a prompt changes, bump `PROMPT_VERSION` and re-run the affected
experiments. Config 3 agent prompts should be added here too.

**Config 2 re-prompt** (`REPROMPT_VERSION`, versioned like the prompts): `guard_reprompt_input(question,
contexts, feedback, num_ctx)` with `feedback = guard_feedback(previous_generation, detection)`.
**r1** (current) is the v5 prompt with, between the question and the instructions, the previous answer and
the spans LettuceDetect marked as unsupported, plus one instruction to fix or remove them.

### `answer_format.py`

```python
from answer_format import ANSWER_SCHEMA, parse_answer, claim_text, is_refusal, normalize_evidence_ids

r = generate(model, prompt, schema=ANSWER_SCHEMA)   # Ollama constrains the output to this JSON
parsed = parse_answer(r["answer"])                  # answer, explanation, evidence_ids, parse_status
```

- Key order in the schema is `explanation`, `answer`, `evidence_ids` (reasoning before the answer).
- `normalize_evidence_ids` maps loosely written IDs (with brackets, without the `News-` prefix,
  shortened) onto the real source IDs and returns the ones that match nothing.
- `claim_text(parsed)` = answer + explanation: the text hallucination checks read.
- `is_refusal` recognises `"insufficient evidence"` (and the older free-text wording).

### `records.py`

Builds, writes and reads the shared output records (section 7). A run script needs three calls:

```python
from records import cohort_id, results_path, load_done, generation_record, build_record, append, evidence_from

cohort = cohort_id(subset_path, model)                       # one cohort per model
path = results_path("outputs/results", "multiagent", model, cohort)
done = load_done(path, PROMPT_VERSION)                         # example_ids already answered
gen = generation_record(generate(...), prompt, shown_ids, role="aggregator")   # one per LLM call
append(path, build_record(system="multiagent", model=model, item=item, cohort=cohort,
                          prompt_version=PROMPT_VERSION, final=gen, generations=[...],
                          evidence=evidence_from(shown_contexts), observed_latency_s=...))
```

`error_record(...)` saves a failed question; `read_records(path)` returns the latest record per question.
See `run_baseline.py` for a complete example.

### `guard.py` (Config 2)

```python
from guard import detect

r = detect(contexts, question, answer)        # contexts: dicts from build_contexts() or strings
r = detect(contexts, question, answer, normalize=True)   # Config 2: canonical numbers/dates first
r["flagged"], r["spans"], r["n_chunks"], r["input_tokens"], r["over_limit"], r["latency_s"]
```

- Uses `KRLabsOrg/lettucedect-base-modernbert-en-v1` (4K-token input), loaded once on the GPU with a
  warm-up call (the first GPU prediction takes ~15 s and is not counted in `latency_s`).
- Relies on LettuceDetect's built-in auto-chunking. Known issues on our data (truncated long articles,
  reformatted numbers and calculations flagged, reasoning errors missed): `DISCUSSION.md` item 10.
- `normalize=True` (`normalize.py`) writes numbers and dates in one form in the evidence, question and
  answer before detection, so format differences are not flagged; spans then refer to `checked_answer`.
- `over_limit` marks inputs over 4K tokens, so they can be analysed separately.

---

## 7. Output format

All configurations write the same record format, built by `records.py`. Field names follow the
teammate's evaluation code (`systems.py` / `evaluation.py` in the repository root), so one evaluation
script reads Config 1, 2 and 3.

```
outputs/results/<system>/<model folder>/<cohort_id>.jsonl
```

- `system`: `baseline` (Config 1), `guard` (Config 2) or `multiagent` (Config 3).
- `model folder`: the model name with `:` replaced by `-` (`qwen3.5-4b`); Windows does not allow `:`.
- `cohort_id`: `<subset name>-<hash>`, for example `all_text-1a2b3c4d`, one per model. The hash covers
  the run conditions: subset, dataset version, `OPTIONS`, oracle evidence, Ollama, context fitting, the
  model name and its **Ollama digest** (the ID `ollama list` shows, i.e. the exact weights). Every
  configuration run on the same subset with the same settings and weights gets the same `cohort_id`, so
  evaluation can pair them question by question. Prompt versions are not part of it (Config 3 has its own
  prompts).
- **Do not `ollama pull` a model again during the experiments.** If the tag now points to new weights,
  the digest and therefore the `cohort_id` change: new results go to a new file and no longer pair with
  the earlier configs. Record the digests (`ollama list`) with the results.

One JSON object per line, one line per question. A failed question is written with `status: "error"`
and retried by the next run; when reading, the **latest record of each `example_id` wins**
(`records.read_records`).

| Field | Meaning |
|---|---|
| `cohort_id`, `system`, `model`, `example_id`, `task`, `subtask`, `question` | which run, configuration, model and question (`example_id` = QA.json `uuid`, `task` = question type) |
| `model_digest` | Ollama digest of the model weights (part of `cohort_id`) |
| `dataset_version` | hash of QA.json |
| `prompt_version`, `evidence_mode` (`oracle`), `backend` (`ollama`), `options` | how the answer was made |
| `status` | `ok` or `error` (then `error` holds the message) |
| `final` | the generation whose answer counts (see below) |
| `generations` | every LLM call for this question: 1 for Config 1, one per attempt for Config 2, specialists + aggregator for Config 3 |
| `evidence` | `[{"id", "source_type", "text"}]`: the evidence **as the model saw it** (after shortening). HHEM uses this as the premise, never the gold answer |
| `gold` | gold answers with explanations (for scoring only; never shown to a model) |
| `llm_calls`, `input_tokens`, `output_tokens` | cost, summed over `generations` |
| `generation_latency_s` | time spent in LLM calls |
| `observed_latency_s` | wall-clock time for the whole question (includes detection and retries in Config 2) |
| `invalid_citations` | cited evidence IDs that match no evidence shown |
| `truncated` | `true` if Ollama cut any prompt (should never happen with v4+) |
| `ctx_info` | Config 1/2: how much context was kept (`context_chars_original`, `context_chars_kept`, `context_cut`, `passages_cut`) |
| `physical_llm_calls`, `inference_latency_s`, `cache_hits`, `retrieval_calls`, `malformed_citations` | kept for the teammate's evaluation code; constant here (no cache, no retrieval) |
| `timestamp` | local time the record was written |

Each generation (`final` and every item of `generations`):

| Field | Meaning |
|---|---|
| `role` | `single` (Config 1), `attempt_1`, `attempt_2`, ... (Config 2), `sentiment` / `technical` / `financial` / `aggregator` (Config 3) |
| `raw_output` | the model's text, unchanged |
| `parsed_answer` | `answer`, `explanation`, `evidence_ids` (matched to real IDs), `cited_evidence_ids` (as written), `invalid_evidence_ids`, `parse_status` (`json` / `plain_text` / `unfinished_reasoning` / `empty`) |
| `input_tokens`, `output_tokens`, `latency_s`, `prompt_chars`, `truncated` | per call |

**Config 2 additions.** Each generation has `detection` (`flagged`, `spans`, `n_chunks`, `input_tokens`,
`over_limit`, `latency_s`, `empty_answer`, `needs_retry`, `normalized`, `checked_answer` = the normalized
text the spans refer to) and `ctx_info`; attempt 1 has `reused_from_baseline: true`. The record has
`guard`: the settings (`detector`, `min_confidence`, `max_retries`, `reprompt_version`, `normalize`,
`final_policy: "passing_retry_else_first"`, `attempt_1: "reused_from_baseline"`) and the outcome
(`attempts`, `final_attempt`, `retried`, `answer_changed`, `flagged_first`, `flagged_final`,
`stop_reason`: `passed` / `max_retries`, `detection_latency_s`). `evidence` and `ctx_info` belong to the
final attempt. `observed_latency_s` = Config 1's time for attempt 1 + detection + retries.

**Samples:** [`samples/`](../samples/README.md) holds 66 real records (3 models x Config 1 and 2, short and
long-context questions), two indented examples and `samples/read_results.py`, a loader showing which
fields evaluation uses.

A new configuration only needs `records.generation_record`, `records.build_record` and
`records.append`; see the example at the top of `records.py` and `run_baseline.py`.

Older runs (`outputs/baseline_prompt_v1/`, `outputs/pilot_prompt_v*/`, `outputs/long_v5/`) use the
previous per-model format (`outputs/<run>/<model>.jsonl` with `uuid`, `answer` or `parsed_answer`).
They are local (not in git); `analysis/analyze_baseline_detection.py` reads both formats.

---

## 8. Experimental settings and why

### 8.1 Models (matched by size)

| Model | Params | Ollama tag | Notes |
|---|---|---|---|
| Qwen 3.5 | 4B | `qwen3.5:4b` | 2026; `think=False` |
| Phi-4-mini | 3.8B | `phi4-mini:3.8b` | 2025; instruct, not the reasoning variant |
| Llama 3.2 | 3B | `llama3.2:3b` | 2024; Llama 4 has no small dense model |

Default Ollama tags (4-bit quantization) for all three. The models are from different years; mention this
when comparing families.

### 8.2 Context window and shortening: `num_ctx = 20480`

`num_ctx` is Ollama's context window in **tokens** (prompt + answer). Three findings drove the setup:

1. **Ollama silently truncates** prompts longer than `num_ctx` (to about `num_ctx / 2`: 16384 → 8194,
   32768 → 16386 tokens), keeps the **end** of the prompt (`tests/check_truncation.py`) and reports the
   truncated count. FinTMMBench text is about 3.3–4.8 characters per token, so a prompt with more than
   6 characters per token is flagged as `truncated` in the output.
2. **GPU memory** for the context differs a lot between models. Measured with `ollama ps` on an 8 GB GPU:

   | num_ctx | qwen3.5:4b | phi4-mini:3.8b | llama3.2:3b |
   |---|---|---|---|
   | 16384 | 3.7 GB, 100% GPU | 4.8 GB, 100% GPU | 4.1 GB, 100% GPU |
   | 20480 | 3.8 GB, 100% GPU | 5.3 GB, 100% GPU | 4.6 GB, 100% GPU |
   | 32768 | 4.1 GB, 100% GPU | **7.5 GB, 18% CPU** | 5.9 GB, 100% GPU |

   Partly running on the CPU would make Phi slower for a reason unrelated to the model and distort the
   latency comparison.
3. Some news questions have very long contexts (up to ~400K characters, ~100K tokens), more than any
   setting fits. Since prompt v4 we **shorten the evidence ourselves** (`data.fit_contexts`) so Ollama
   never truncates: the budget is `(num_ctx - 1024) x 3.0` characters minus the prompt text; short
   passages are kept whole and long passages are cut to the same length, keeping their beginning and
   ending in `[truncated]`. The longest prompts are then ~58K characters (~12–18K tokens depending on the
   model), and no question is dropped. How much was kept is recorded in `ctx_info`.

All three models use the same `num_ctx` and the same shortening. Re-run `tests/check_ctx.py` after
changing it.

### 8.3 Sampling

`temperature 0.7, top_p 0.8, top_k 20, seed 42`, shared by all models.

| Parameter | Meaning |
|---|---|
| `temperature` | <1 sharpens, >1 flattens the next-token distribution; `0` always picks the top token |
| `top_k` | sample only from the k most likely tokens |
| `top_p` | sample only from the smallest set of tokens whose probabilities add up to p |
| `seed` | fixes the random generator, so the same input gives the same output on the same setup |

`temperature 0` is fine for debugging prompts, but real use samples, and the sampling settings change the
hallucination rate. Open question: one shared setting or each model's recommended settings.

### 8.4 Latency measurement

- A **warm-up call** loads each model before its first recorded question, so load time is not counted.
- Each model is **unloaded** (`ollama stop`) after its run, so the next model gets the whole GPU.
  (Ollama keeps models loaded for 5 minutes by default; without this, models competed for memory and
  runs slowed down or seemed to hang.)
- Latency depends on hardware: compare only runs made on the same machine.

---

## 9. Known data issues

### 9.1 Subsets

| File | Questions | How chosen |
|---|---|---|
| `subsets/baseline_subset.json` | 100 | 20 per type, seed 42; excludes Chart and prompts over 60,000 characters (so no shortened contexts). Main subset, shared by all three configs, and the one for manual review |
| `subsets/long_context.json` | 10 | 5 NewsEvent + 5 NewsSentiment whose context is shortened under v5 (pools of 29 and 101), seed 42, no overlap with the main subset. Reported separately as a long-context slice |
| `subsets/all_text.json` | 5,255 | every non-Chart question, no length limit |

Chart questions (421) are excluded everywhere: they need images, which Phi and Llama can't read.
Each file records how it was made.

### 9.2 Few multi-source questions

Only MultiPriceTable questions combine sources (FinancialTable + StockPrice): 14 of the 100.
No question combines News with numeric data. For most questions only one Config 3 agent gets data.

### 9.3 Gold answers that need data outside the context

Some gold explanations use values that are not in the question's sources. Example in
`notes/Problematic_Question.json`: the Debt-to-Equity question uses DoorDash's total liabilities
(6,585,000,000), but its two sources only contain total shareholder equity (the same value twice).
Answering `"insufficient evidence"` is then the correct, grounded behavior.
A rough automatic check flags 9/20 FinancialTable and 5/20 StockPrice subset questions, but many flags
are thresholds from the question or computed values, so this needs manual review.
Pilots with prompt v2 found more: questions missing a needed price or EPS, gold answers using non-standard
formulas, and self-contradictory gold answers. Later pilots added more examples (Lululemon matched to
"Lulu Group" news, an Airbnb current ratio without the needed values, a P/E ratio computed from
grossProfit). Many refusals are therefore correct (`DISCUSSION.md` item 4); accuracy should be reported
with this in mind.

### 9.4 Context formatting

- Contexts follow the source-list order, not date order (e.g. Q1, Q3, Q4, Year, Q2).
- Quarterly and annual records with the same date and value can both appear.

---

## 10. Checks

| Command | What it checks | Needs Ollama / GPU |
|---|---|---|
| `python data.py` | every source ID resolves, chart files exist | no |
| `python models.py` | all three models answer | Ollama |
| `python tests/check_ctx.py [--subset PATH]` | longest prompts: truncation, `100% GPU` per model | Ollama |
| `python tests/check_truncation.py` | which end of a too-long prompt Ollama keeps (the end) | Ollama |
| `python tests/test_lettucedetect.py` | LettuceDetect loads and flags a wrong number | GPU |
| `python normalize.py` | number and date normalization on 19 examples | no |
| `python guard.py` | `detect()` on short examples and on the end of a truncated long article | GPU |
| `python tests/check_detector_fit.py` | exact LettuceDetect input length per question; writes `subsets/detector_tokens.json` | tokenizer only |
| `python tests/test_detector_cases.py` | 21 answers with known labels: false alarms and misses | GPU |
| `python analysis/analyze_baseline_detection.py [--in-dir DIR]` | LettuceDetect on saved Config 1 answers (default `outputs/results/baseline`; also reads the older per-model format): flag rates by model, type, length, number format; writes `outputs/detection/` and a CSV of flagged answers for manual review | GPU |

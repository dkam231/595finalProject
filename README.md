# 595finalProject

## 1. Project overview and current status

This project compares two ways of answering financial questions with a frozen,
local language model: a single answer and three specialist analyses combined
by an aggregator. The same
Qwen, Llama, or Phi checkpoint is used for every agent in a comparison. There is
no training and no paid inference API.

**Status (December 7, 2026).** All three models (Qwen3.5-4B, Phi-4-mini-instruct and
Llama-3.2-3B-Instruct) have answered all 4,439 eligible FinTMMBench questions with both
systems, and every answer has been graded. The project went through a series of full runs.
Each one changes one thing, and each is compared with the run before it question by question.
The latest graded run reaches 44.4% (C1) and 43.3% (C3) with Qwen. Section 19 summarizes
what each run changed and what it fixed.
[595_RESULTS.md](595_RESULTS.md) tells the whole story step by step, with costs and caveats.
[RUN_HISTORY.md](RUN_HISTORY.md) lists every run and pilot, and
[notebooks/final_results.ipynb](notebooks/final_results.ipynb) has the tables and figures.

Financial answers can contain correct arithmetic applied to the wrong period,
unsupported sentiment claims, or invented evidence. We therefore measure answer
correctness separately from evidence support. Small local models make it possible
to study these behaviors without an inference service, while making memory,
context limits, and inference cost visible.

Research questions:

1. Do specialist roles improve correctness and evidence support?
2. Do their gains justify four generation calls?
3. Do the gains depend on model family or financial task?
4. How often do either architecture's responses abstain or fail?

These are hypotheses to test. HHEM independently scores saved outputs; its
support score does not establish answer correctness. LettuceDetect and the
guarded correction mode have been removed. C1 and C3 retain their existing IDs
so historical baseline and multiagent paths remain recognizable. Source changes
require a new numbered run; old run folders and results are preserved.

## 2. High-level architecture

```mermaid
flowchart LR
    Q[Question and temporal metadata] --> R[Shared initial evidence retrieval]
    R --> L[Same frozen local model]
    L --> C1[C1 single agent]
    L --> C3[C3 specialists and aggregator]
    C1 --> E[Saved traces]
    C3 --> E
    E --> A[Graders: rules, Qwen judge, xVerify]
    G[Gold labels: evaluation only] --> A
    A --> H[Human review and reports]
```

Only question metadata and source documents enter generation. Gold answers live
in a separate prepared file; `inference_input()` constructs an allowlist of fields
before retrieval or prompting. QA reasoning is never indexed or supplied.

```mermaid
flowchart LR
    E[Shared eligible evidence] --> T[Technical: stock records]
    E --> S[Sentiment: news]
    E --> F[Financial: tables]
    T --> A[Aggregator checks findings against original evidence]
    S --> A
    F --> A
    E --> A
    A --> O[Final answer, brief explanation, evidence IDs]
```

These are ordinary sequential Python calls, not concurrently running agent
services. Sequential execution keeps one base model in memory.

## 3. Directory structure and code map

The project directory and project name are both `595finalProject`.
Use this spelling on the case-sensitive filesystem.

```text
parent/
├── models/                           # Existing checkpoints; never modified by this code
└── 595finalProject/
    ├── main.py                       # Only required user-facing entry point
    ├── models.py
    ├── data.py
    ├── retrieval.py
    ├── evidence_routing.py           # Which rows, dates and companies a question needs
    ├── systems.py                    # C1 and C3 prompts and calls
    ├── grading.py                    # Rules, Qwen judge, xVerify and consensus grading
    ├── assertions.py                 # Extracts the final answer and checks it against the reference
    ├── detectors.py
    ├── evaluation.py
    ├── utils.py
    ├── config.example.yaml            # Copy to config.yaml before running
    ├── configs/                       # Settings of the published full runs (relative paths)
    ├── requirements.txt
    ├── README.md
    ├── 595_RESULTS.md                 # Results, step by step
    ├── RUN_HISTORY.md                 # Every run and pilot
    ├── RETRIEVAL_FIXES.md             # Evidence-gap analysis and the metric-bundles fix
    ├── baseline_summary.ipynb         # Walkthrough and saved baseline results
    ├── notebooks/final_results.ipynb  # Final graded results, tokens and latency (built from final_results.py)
    ├── scripts/build_results_notebook.py  # Rebuilds that notebook from saved files
    ├── scripts/full_routing_run.slurm # One model's full run (array task 0 Qwen, 1 Phi, 2 Llama)
    ├── scripts/judge_grading.slurm    # Qwen judge, then verify_grading.slurm for xVerify
    ├── scripts/task_classifier/       # Question-type classifier that routes retrieval
    ├── scripts/analysis/              # Run comparisons and error analysis (login-node friendly)
    ├── train.sh                       # Slurm/interactive GPU baseline launcher
    ├── scripts/monitor_progress.py    # Read-only live tqdm display for an existing run
    ├── .gitignore
    ├── tests/
    │   └── test_pipeline.py
    ├── data/                         # Created when preparing data
    │   ├── raw/
    │   │   ├── QA.json
    │   │   ├── data/
    │   │   │   ├── FinancialTable.json
    │   │   │   ├── News.json
    │   │   │   └── StockPrice.json
    │   │   └── download_manifest.json
    │   └── processed/
    │       ├── examples.jsonl         # Contains gold; evaluation-only access
    │       ├── documents.jsonl        # Gold-free corpus passages
    │       ├── invalid_examples.jsonl
    │       └── dataset_report.json
    └── artifacts/                    # Created lazily; all generated artifacts stay here
        ├── cache/
        │   ├── generations/          # Atomic JSON records keyed by request identity
        │   ├── retrieval/            # Sparse/dense matrices and retrieved-result JSON
        │   ├── hhem/                 # Only successful HHEM scores cached
        │   └── huggingface/          # Local HF runtime/module caches when used
        ├── results/
        │   ├── manifests/
        │   ├── baseline/<model>/<cohort>.jsonl
        │   ├── multiagent/<model>/<cohort>.jsonl
        │   ├── unavailable_models.jsonl
        │   └── summaries/
        └── plots/
```

The eight main modules deliberately keep related operations together:

| File | Important entry points | Inputs → outputs | Dependencies and consumers |
|---|---|---|---|
| `main.py` | `parser`, `run_experiments`, `main` | CLI/config → command receipts, traces, manifests | Dispatches all modules; no work on import |
| `models.py` | `discover_checkpoints`, `resolve_checkpoint`, `hardware`, `LocalLLM` | External paths and prompts → checkpoint metadata and generation dictionaries | Uses utils; used by systems through main |
| `data.py` | `download_dataset`, `records`, `normalize_example`, `prepare_dataset`, `inference_input` | Official JSON or existing files → audited examples/documents | Uses utils; used by prepare, retrieval, main |
| `retrieval.py` | `eligible_document`, `format_evidence`, `Retriever` | Documents, company, cutoff, query → ranked eligible passages | Uses data/utils; common input to both systems |
| `evidence_routing.py` | `route_evidence` (its route's `optional_slots` adds metric bundles) | Question text + metadata → required source types, companies, metrics and dates | Used by retrieval |
| `grading.py` | Stages `freeze`, `grade`, `report`, `calibrate` | Saved answers + references → versioned verdicts per grader | Runs after generation; never reruns a model |
| `systems.py` | `ResearchSystems`, `deterministic_findings`, `percent_change`, `claim_text` | Public example + shared evidence → C1/C3 trace | Uses model interface; no gold access |
| `detectors.py` | `detector_path`, `HHEMDetector` | Local checkpoint + claims/evidence → status/scores | HHEM only in evaluation |
| `evaluation.py` | `score_answer`, `evaluate`, `paired_comparison`, `report` | Saved outputs + gold + optional labels → CSV, JSON, figures | Uses utils/systems; runs after generation |
| `utils.py` | `load_config`, `financial_number`, `parse_answer`, JSONL helpers, `manifest` | Config/text/data → normalized values, hashes, persistent files | Shared infrastructure |

## 4. Server prerequisites

Use Python **3.10 or newer**, preferably a server-supported 3.11/3.12 environment.
The code uses `str | None` type syntax. The initial requirements file includes
configuration, array/math, retrieval, plotting, and test packages. Inference and
detector packages are optional so data preparation does not install GPU software.

| Capability | Additional packages |
|---|---|
| Existing GGUF models | Existing native CUDA `llama-server` (preferred); optional `llama-cpp-python` |
| Hugging Face causal checkpoints | `torch`, `transformers`, `accelerate`, `sentencepiece` |
| HHEM | PyTorch/Transformers plus local HHEM code, weights, and foundation tokenizer/config |
| Dense retrieval | `sentence-transformers`, `faiss-cpu`, local embedding checkpoint |

No minimum GPU memory has been measured. Memory includes weights, KV cache,
context, temporary buffers, and optional detectors. The local configuration requires
CUDA inference and sets `n_gpu_layers: -1` for full layer offload. The native
backend verifies its full-offload log before accepting requests. Set CPU threads
within your scheduler allocation; CPU orchestration still accompanies CUDA work.
Installing CUDA PyTorch alone does not enable CUDA in llama.cpp.

With `models.require_gpu: true`, HF loading requires CUDA and fails if unavailable.
It uses FP16 on CUDA without automatic quantization. Only one base LLM is held
at a time. Optional HHEM and dense embedding inference are configured for CUDA. `inspect` reports available RAM and, when PyTorch is present, GPU
availability/memory. It does not guarantee a particular model will fit. GPU
inspection via PyTorch is unavailable in a GGUF-only environment without torch.

Run inference and compilation in an allocated server/compute session, following
your site's scheduler instructions. Native GGUF execution owns a temporary
localhost-only backend process, which is stopped after its model, on startup
failure, and on handled termination; no permanent service is launched.
No scheduler account, partition, GPU type, or job size is guessed here.

## 5. Local model setup and the checkpoint audit

The implementation audit found these files, without loading their weights:

| Family | Actual path relative to this repository | Format | Loaded/tested? |
|---|---|---|---|
| Qwen | `../models/llm/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf` | GGUF | No |
| Llama | `../models/llm/Llama-3.2-3B-Instruct/Llama-3.2-3B-Instruct-Q4_K_M.gguf` | GGUF | No |
| Phi | `../models/llm/Phi-4-mini-reasoning/Phi-4-mini-reasoning-Q4_K_M.gguf` | GGUF | No |

This table is the original pre-run audit. All three families have since been loaded and run on the GPU.
From `notask-full-y6wzt4qr` on, Phi is Phi-4-mini-instruct Q4_K_M, loaded from `../models-phi-instruct`
through `MODEL_ROOT`, because the reasoning variant always thinks.

No HHEM or embedding checkpoint was found in the bounded audit.
These are absent dependencies, not executed experiments with negative results.
Backend compatibility, especially for the Qwen3.5 GGUF architecture/chat template,
must be checked with the installed llama.cpp version. The code does not substitute
a different model if a checkpoint cannot load.

```text
parent-directory/
├── models/
└── 595finalProject/
```

All relative configuration paths are resolved against the repository directory,
not the terminal's current directory. To move the existing checkpoints to another
server, keep this sibling layout or point to their existing location:

```bash
export MODEL_ROOT=/absolute/path/to/your/models
python main.py inspect
```

Discovery walks at most seven levels under that exact root, skips hidden/cache
directories, does not traverse directory symlinks, and does not cross filesystems.
HF checkpoints require `config.json` plus weight files or an index. GGUF projector
files containing `mmproj` in their name are excluded from LLM selection. A path
containing Qwen/Llama/Phi determines the family; multiple matches cause an error.
Select the intended checkpoint explicitly if needed:

```yaml
models:
  checkpoints:
    qwen: llm/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf
```

Keep the other `models` settings from `config.yaml` when editing; this is a
fragment, not a replacement file. HF checkpoint loading uses local files only.
Offline environment flags are also set inside the CLI. No model is downloaded by
`inspect`, `index`, `run`, `smoke`, `evaluate`, or `report`.

The implemented inference backends are GGUF via an owned native llama-server or
optional llama-cpp-python bindings, and HF causal models via Transformers.
Ollama registration/loading is **not implemented**:
there were no Ollama-only models in the audit. Images and vision projectors are
not loaded, even if checkpoint metadata advertises vision support.

## 6. Installation on your server

**These are instructions for you to execute later. None were run here.** Reuse a
compatible environment if one already exists. Otherwise:

```bash
cd ~/595finalProject
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp -n config.example.yaml config.yaml
```

Set `LLAMA_SERVER` to the absolute path to your CUDA-enabled `llama-server`,
or put that path in `models.gguf.server_path` in your local `config.yaml`.
The example config selects the native server backend. The launcher loads its
default CUDA module through `train.sh`; set `CUDA_MODULE` to match your build.

For the optional Python-binding backend, explicitly select
`models.gguf.backend: python`. CPU build:

```bash
python -m pip install --upgrade llama-cpp-python
```

CUDA, with the server's compiler and CUDA toolkit available in your environment:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" python -m pip install --upgrade --force-reinstall --no-cache-dir llama-cpp-python
```

Then set `models.gguf.n_gpu_layers: -1` in `config.yaml`. Build options follow the
[llama-cpp-python installation guide](https://github.com/abetlen/llama-cpp-python#installation).
Select server-specific CUDA modules through your site's instructions. For software
discovery on this shared host, use `module avail` or `module spider`, not filesystem
searches over shared software roots.

Optional detectors/HF loading:

```bash
python -m pip install torch transformers accelerate sentencepiece huggingface_hub
```

For a CUDA PyTorch build, use the installation command appropriate to your
server from the [official PyTorch installer](https://pytorch.org/get-started/locally/).
Optional HHEM and dense embeddings need a CUDA-enabled PyTorch installation.
The native GGUF CUDA backend works independently of PyTorch.

Optional dense retrieval:

```bash
python -m pip install sentence-transformers faiss-cpu
```

Verify only after you have the server allocation:

```bash
python --version
python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'
python main.py inspect
python -m pytest -q
```

Skip the torch command in a GGUF-only environment. The unit tests use mocked
inference and synthetic financial data; they do not load/download a checkpoint.
The suite passed **32 tests** on November 13, 2026. These are CPU unit/contract
checks, not real-model GPU validation. Capture exact resolved versions for reproduction:

```bash
mkdir -p artifacts
python -m pip freeze > artifacts/environment.txt
```

Version ranges in `requirements.txt` are initial compatibility bounds, not a
tested lockfile. Experiment manifests also record installed package versions.

## 7. Downloading and preparing FinTMMBench

The principal data source is the
[official FinTMMBench repository](https://github.com/lijunfeng99/FinTMMBench), with
[paper and benchmark motivation](https://arxiv.org/abs/2503.05185). The authors
report 5,676 questions across 10 tasks, with financial tables, news, stock prices,
and technical charts. Those are upstream claims, not counts verified on this
server. The actual preparation report records observed counts and exclusions.

### The download command

```bash
cd ~/595finalProject
source .venv/bin/activate
python main.py prepare --download
```

This command:

1. Resolves `data.revision` (`main` initially) to an official repository commit via
   GitHub's API.
2. Downloads only `QA.json`, `data/FinancialTable.json`, `data/News.json`, and
   `data/StockPrice.json` from that commit, retaining their relative paths.
3. Validates downloaded payloads as JSON before replacing a `.part` file.
4. Records the commit and SHA-256 values in `data/raw/download_manifest.json`.
   The manifest is updated after each file, allowing interrupted downloads to
   resume. A single partial file is downloaded again, not byte-range resumed.
5. Normalizes the examples and corpus and produces an audit report.

The downloader does not fetch chart PNGs, answer-generation prompts, schemas in
Excel, the HECKTOR ZIP, or any model weights. It does not extract arbitrary ZIPs.
Network access is required only while explicitly downloading. GitHub rate limits
or interrupted requests produce errors rather than fabricated data.

For repeated downloads, set `data.revision` to the recorded commit. An existing
download from another commit is not silently overwritten. Choose a new `paths.data`
directory to use another version. Existing files without a download manifest
must be prepared as existing local data, not silently adopted as a verified download.

### Existing data, without network access

Arrange your files exactly as shown in section 3, then run:

```bash
python main.py prepare
```

`prepare` alone never downloads anything. If the files are absent it prints the
missing path. Only the financial benchmark files listed above are used.

### Schema normalization and audit

The downloaded raw JSON files have now been inspected locally. QA records have
`question`, `answers`, `uuid`, `type` and `subtask`. Each `answers` element contains
an `answer`, reference `explanation`, and source UUIDs. The adapter keeps answer
annotations for evaluation and never copies reference explanations into inference.
One observed question has two answer annotations; either explicit reference can
match during evaluation. The original flat-answer assumption rejected every
question, so **re-run `python main.py prepare` with the updated adapter** before
baseline inference. Existing raw files do not need another download.

Stock/financial records are long-form indicator rows with company, symbol, date,
indicator name/value, unit, type and UUID. News records have text, date, UUID and
company/symbol lists, including multi-company articles. Actual raw row counts
were 35,038 financial indicators, 124,130 stock indicators and 3,143 news records;
indicator rows are not the same unit as whole tables or daily OHLCV observations.
The corrected adapter has since been run. Of its 5,676 questions, 4,439 are eligible. The other
1,237 need a chart image or lack the company or cutoff date that retrieval needs.

QA aliases in `data.fields` match keys ignoring case, underscores, and spaces.
`Question` and `question` match, for example. If the source calls the answer
`response`, add that alias under `data.fields.answer`; do not expose it to the
inference allowlist. Source-document aliases live in `source_document()` and
`records()` in `data.py`. If the actual corpus uses different date/company/content
keys, update those adapters using the observed schema rather than guessing.

Supported QA fields are ID, question, gold answer, category, company/ticker,
period, cutoff, evidence references, and source pointer. Missing IDs are derived
from the file pointer. Duplicate IDs are invalid. Explicit company names in the
question are matched against corpus names, including multi-company comparisons;
uppercase tickers can also match known source symbols. These rules use no gold
reasoning. Unrecognized aliases remain missing rather than being invented.
Explicit known chart references, image modalities,
or chart/image wording cause a conservative exclusion. Written-out dates such as
"July 15, 2022" become the exact day rather than the end of the whole year.

Inspect `data/processed/dataset_report.json` before running models. It contains
input hashes, recognized record counts, example keys, task distribution, eligible/
excluded/invalid counts, undated passage counts, and period-proxy counts. If these
do not match the actual file structure, fix the adapter before experiments. Gold
answers and full QA reasoning are not copied into the source-document index.

Illustrative normalized record, **not an actual benchmark example**:

```json
{
  "id": "illustration-1",
  "question": "What was ACME's closing price on 2023-06-30?",
  "gold_answer": "$110",
  "task": "Information Extraction",
  "company": "ACME",
  "period": "2023-Q2",
  "cutoff": "2023-06-30",
  "evidence_refs": ["source-record-id"],
  "source": {"file": "QA.json", "pointer": "/0"},
  "requires_chart": false,
  "eligibility": "eligible",
  "exclusion_reasons": [],
  "dataset_version": "hash assigned by preparation"
}
```

`inference_input()` excludes `gold_answer`, references, and source QA objects.
Examples remain in saved accounting even when excluded. Invalid normalization
records are saved separately and included as invalid rows in experiment selection.
No question with an absent cutoff is treated as temporally safe by default.

### Temporal and modality condition

Retrieval requires the same normalized company string and a source timestamp no
later than the question cutoff. Undated documents are excluded in strict mode.
Cutoffs come from explicit metadata, then reporting period, then unambiguous
dates/quarters/years in the question. Periods become period-end dates. This is a
retrospective **text/structured-data evaluation condition**, not the full visual
benchmark or a validated historical trading simulation.

A reporting period is not a publication date. When the corpus lacks a publication
date but supplies a period, it is marked `timestamp_basis: period_end_proxy`.
Such evidence can have been published after the stated period ended. Report this
limitation and proxy counts. For a strict point-in-time study, supply actual
publication dates or exclude proxy records in `eligible_document()` before running.
Do not claim publication-time leakage prevention from a period proxy.

Only upper temporal cutoffs are enforced; retrieval does not automatically infer
the lower endpoint of every requested date range. Prompts must still restrict
calculations to the question's reporting interval. The adapters do not implement
an official train/test split; the selected benchmark subset is an evaluation set.
Tune settings on a separately identified development subset, then freeze them.

## 8. Single-agent pipeline (C1 / E0)

`ResearchSystems.baseline()` uses the public example and the shared top-four
retrieved passages. This is a **single-agent, shared retrieved-context baseline**.
It has no detector or correction. It does not receive oracle evidence selected
from answer reasoning. This explicit condition avoids claiming a no-retrieval
baseline when source material actually comes from the common retriever.

The common system instruction requires evidence grounding, correct company,
period and units, and abstention when evidence is absent. `initial_prompt()`
places question metadata before formatted evidence. The requested final format is:

```json
{"answer": "110", "explanation": "The supplied record reports this close.", "evidence_ids": ["technical-example-0"]}
```

`parse_answer()` looks for a final JSON object containing `answer`. It removes
closed `<think>` sections and recognizes unfinished reasoning. Non-JSON output
falls back to plain text and is labeled accordingly. The original output,
prompt, parsing status, token usage, finish reason, model path and latency are
preserved. Reasoning models may need a larger output budget; truncation is not
silently reported as a validated answer.

## 9. Optional independent HHEM evaluation

The supported generation architectures are baseline and multiagent. HHEM scores
saved answers after generation and never participates in a correction loop.

### Download missing evaluator checkpoints later

Do not redownload the existing base LLMs. If you want independent HHEM evaluation,
download their missing dependencies on a network-enabled server. These explicit
commands use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
python -m pip install huggingface_hub
hf download vectara/hallucination_evaluation_model --local-dir ../models/detectors/hhem
hf download google/flan-t5-base --include config.json tokenizer.json tokenizer_config.json special_tokens_map.json spiece.model --local-dir ../models/detectors/hhem-foundation
```

Respect access/license requirements shown by the publisher. If authentication is
required, use `hf auth login` interactively. Record downloaded revision IDs and
file checksums for a reproducible study; specify `--revision COMMIT` for repeated
downloads. The main CLI never runs these commands automatically.

In the existing `detectors` section of `config.yaml`, set:

```yaml
hhem_path: detectors/hhem
hhem_foundation_path: detectors/hhem-foundation
device: cuda
trust_local_code: true
```

Enable `trust_local_code` **after reviewing the local checkpoint Python**.
HHEM's official implementation constructs a Flan-T5 model and tokenizer from
`config.foundation`. Our loader overrides that field in memory with the external
local foundation directory; it does not rewrite any checkpoint. Only the foundation
configuration/tokenizer are needed there, not another copy of Flan-T5 weights.
Without this local dependency HHEM would fail offline even with its own weights.

## 10. Multi-agent pipeline (C3 / E2)

All three specialists use the same loaded checkpoint, the same generation settings
and the shared initial evidence pool. Specialists see only their source type. A
specialist with no evidence of its type is skipped and listed as not consulted, so
C3 makes two to four calls. The aggregator sees all shared original passages and
the specialist reports.

| Role | Source | Implemented support |
|---|---|---|
| Technical | StockPrice | Closing-price endpoints, percentage change, reported volume; source-backed trends |
| Sentiment | News | Qualitative news interpretation, sentiment and corporate events; no causal proof inferred |
| Financial | FinancialTable | Revenue/earnings interpretation; deterministic net margin for recognized compatible scalar fields |
| Aggregator | All shared sources + specialist records | Cross-check numbers, conflicts, missing evidence and citations |

`deterministic_findings()` recognizes explicit scalar fields. An endpoint return
is `100 * (last - first) / abs(first)`, undefined for a zero initial value. Net
margin is `100 * net_income / revenue` when parsed dimensions match. Every result
retains evidence IDs and dates. Multiple chunks of the same source are deduplicated
for arithmetic. Currency and scale suffixes are parsed rather than stripped.

Calculations are explicitly scoped to the **retrieved sample**. They are not
asserted to cover the requested entire period. Arbitrary nested table layouts,
complete moving averages, RSI and full-period volume indicators are not implemented
as deterministic features. The model can interpret supplied evidence but must not
invent missing observations. No adaptive specialist router is implemented: every
specialist with evidence of its type is called, then the aggregator.

**Aggregator instruction (`experiments.aggregator_answers_directly`).** By default
the aggregator is told to cross-check the specialists and report conflicts and
unresolved gaps. In `bundles-full-g19sLgKl` it copied a specialist's answer on
78–88% of questions. Because each specialist sees only one source type, a question
that needs prices and financial rows together (P/E, P/S, P/B) leaves every
specialist without part of its inputs. Each one then says "insufficient evidence",
and the aggregator repeats that. Where C1 answered such a question correctly, C3
refused 47–57% of the time, against 5–6% on questions needing one source type.
With the flag on, the aggregator is told that each specialist saw only its own type.
It is asked to answer from all of the evidence under C1's rules, still using the
reports to cross-check facts and calculations, which is where C3 beats C1. Only the
aggregator prompt changes, so C1 and specialist calls replay from the generation
cache. The flag is off by default, so earlier runs are unchanged. Its full run,
`aggdirect-full-Db7xrzM5`, was submitted on Dec 6. `scripts/analysis/c3_vs_c1.py`
reproduces the diagnosis for any graded run.

Illustration only: for a question about ACME's price movement and news, the
technical agent reports supported price endpoints, the sentiment agent summarizes
dated news, and the financial agent notes that no table was supplied. The
aggregator can connect the supported findings while declining an unsupported
claim that the news caused the price move. This is an instruction, not an enforced
proof of faithful aggregation; HHEM and human review assess its outcome.

## 11. Financial retrieval

`Retriever` indexes only the three source JSON files. Each passage keeps its ID,
parent ID, source type, company, timestamp/basis, period, text, structured data,
and file/JSON-pointer provenance. Large documents are split into overlapping
character windows, initially 2,400 characters with 200 overlap. They are not
silently truncated to a single passage. The structured payload remains available
for recognizable deterministic scalar calculations.

The shared retriever uses the question to select news, stock records, financial
tables, or a combination. The benchmark's own question type (FinancialTable,
StockPrice, ...) is never used, because a real system would not have it. Instead a
classifier trained on question text predicts the type, and retrieval follows the
prediction when its confidence is at least 0.5. The classifier is TF-IDF with
logistic regression, model `tfidf-lr-d3e5fbb8e252` in `scripts/task_classifier/`,
96.5% accurate on held-out folds. The prediction steers retrieval only; prompts
never see it. Company names and ticker aliases
come from the corpus. The question's availability cutoff and any explicit
date range constrain the candidates before ranking. A request for a daily
stock metric targets the requested trading date and indicator. Financial
queries favor the requested metrics and reporting periods, while news
articles within a date range are ranked by their content.

The default evidence budget in `config.example.yaml` is four passages. The full
runs use BM25 with up to 12 passages and 12,000 characters (see `configs/`).
Ranking covers the requested source types, companies, and periods within that
budget and selects at most one passage per source record. Queries with no eligible
matches produce an empty evidence list. Dataset reference IDs are reserved for
evaluation.

`retrieval.metric_bundles` (on from `bundles-full-g19sLgKl`) also packs the rows a
calculation usually needs. Examples are current assets and current liabilities for
"liquidity", every company and date in a multi-company comparison, and neighbouring
lines on the same statement. These extra rows are optional and are never reported
to the model as missing. They raised the share of questions with every cited
document packed from 64.1% to 67.4%; see [RETRIEVAL_FIXES.md](RETRIEVAL_FIXES.md).

Without a local embedding checkpoint, TF-IDF cosine ranking is used. Matrix files
and per-query evidence/score results are saved under `cache/retrieval`. A local
sentence-transformers checkpoint can use normalized embeddings and inner-product
scoring on the routed candidates. Configure `retrieval.embedding_path` relative to
`MODEL_ROOT`.
`mode: auto` selects lexical when no embedding is present; an incompatible present
checkpoint or missing required dense package produces an error, not a hidden
checkpoint download. `mode: lexical` explicitly requests TF-IDF.

The lexical vocabulary/IDF uses the whole gold-free corpus. Date filtering blocks
future **document content** from prompts, but IDF statistics can reflect future
corpus composition. If that matters to a strict historical study, build
cutoff-specific indices as a separately documented extension. C1 and C3 receive
the same initial evidence pool.

## 12. Experiment methodology

| Model checkpoint | E0 / baseline | E2 / multiagent |
|---|---|---|
| Qwen3.5-4B Q4_K_M (thinking off) | Full runs complete (Section 19) | Full runs complete (Section 19) |
| Llama-3.2-3B-Instruct Q4_K_M | Full runs complete | Full runs complete |
| Phi-4-mini-instruct Q4_K_M (reasoning variant until `routing-full-bw4trdi4`) | Full runs complete | Full runs complete |

Controls are the base weights, question subset, initial evidence, seed, answer
format, generation limits and evaluator. Examples are sorted by a hash of seed
and ID, then `--limit` takes a stable prefix. Exclusions remain in this selection
and its accounting; a limit of 10 means 10 selected records, not necessarily 10
successful generations. To increase eligible coverage, inspect exclusions before
increasing the limit. No failed example is silently removed from result files.

The cohort hash includes config, package versions, source hashes, checkpoint
identity, index identity, selected example IDs and whether
generation caching is enabled. This keeps incompatible subsets/configurations
from being paired. The manifest also records measured hardware availability,
outside the hash because free memory varies. Each model's selected systems finish
before the next base model is created. Baseline-only and later multiagent invocations
pair when their recorded conditions and subset are identical.

Checkpoint identities currently use local names, sizes and modification times,
not full multi-gigabyte weight checksums. For archival reproduction, record model
publisher revisions and cryptographic weight checksums separately. Numerical
determinism across GPU libraries/hardware is not guaranteed by setting a seed.

C3 receives source-type subsets of the initial pool, which may leave some
specialists without evidence. Discuss these conditions when comparing methods.
Suggested future ablations include retrieval settings, top-k changes, and adaptive routing. They are not
implemented as extra CLI systems. Do not claim their results.

## 13. Evaluation metrics and human review

The primary metric is assertion accuracy. Each eligible question with a gold
answer contributes one point for a confirmed final-answer match. The grader reads
the JSON `answer` field from the final response. For text responses it tries the
last `FINAL_ANSWER:` line, then the last complete LaTeX box, then the last
`####` marker outside reasoning. Financial scalar comparisons retain units,
and Math-Verify checks supported arithmetic expressions. Derivations, specialist
reports and retrieved evidence contribute zero points to this accuracy.

| Metric | Definition and interpretation | Limits |
|---|---|---|
| Assertion accuracy | `correct_n / assertion_eligible_n`; failed, truncated and unstarted eligible questions stay in the denominator | The grader confirms only supported comparisons |
| Complete-answer accuracy | Uses the same eligible questions and also checks complete final answers saved before a response hit its token limit | An open JSON object, unfinished reasoning or unterminated bare answer line remains ungraded |
| Answer coverage | Fraction of eligible questions where final generation ran successfully and the model took the answer path | A response can take the answer path and still be ungraded |
| Exact match | Normalized text equality; equivalent scalar scales with the same dimension also match | Does not recognize arbitrary semantic paraphrases |
| Absolute error | `abs(prediction - gold)` after compatible scalar/unit parsing | Reported by unit; never pooled across currencies, shares and percentages |
| Relative error | `absolute_error / abs(gold)` | Unavailable when gold is zero |
| Numeric tolerance | Scalar error ≤ configured relative tolerance (initially 1%); zero gold requires zero error | Separate from exact match; not a financial materiality judgment |
| Period consistency | Whether explicit claimed year/quarter tokens agree with explicit expected period tokens | No mention/unclear period is unknown, not a pass; not full temporal understanding |
| Automatic unsupported rate | Fraction of HHEM-scored completed responses below the configured consistency threshold | Answer-level support proxy, not manually verified hallucination prevalence |
| Human hallucination rate | Mean genuine `human_hallucinated` binary labels | Only the reviewed set; no labels means unavailable |
| Labeled factual consistency | Mean genuine `human_factually_consistent` labels | Label quality and reviewer interpretation matter |
| Latency | Mean, median, p95 observed time per completed example | Includes processing and cache effects; first generation can include model loading |
| Tokens / LLM calls | Sum across all stages per example; logical and physical calls kept separately | Backend tokenizers differ; errors can leave token counts unknown |
| Retrieval frequency | Fraction of completed examples with ≥1 retrieval call | Includes common initial retrieval, therefore normally 1 for all systems |
| Assertion accuracy delta | Mean paired difference in confirmed correctness | Uses the same eligible question IDs within each compatible cohort and model |
| Hallucination reduction | Negative paired change in automatic unsupported indicators | Uses only pairs with both HHEM measurements |
| Computational overhead | Observed latency ratio to C1 on shared successful IDs; token/call totals also provided | Caches/hardware can dominate the wall-time ratio |

Examples: `$1 million` and `$1,000,000` normalize to the same USD scalar. `5%`
normalizes to 0.05 **with a percent dimension**, while bare `0.05` remains a
dimensionless number; they are not automatically judged equivalent. Percentage
points have their own dimension. Lists, ranges, scientific notation and numeric
claims embedded in prose are not extracted into scalar comparisons. The assertion
grader also recognizes a short company name when the reference restates the
question and an exact scalar stock price with an implied currency. Unsupported
qualitative comparisons remain ungraded.

`numeric_gold_n` counts attempted examples with scalar numeric references, and
`numeric_parsed_compatible_n` counts successful comparable parses. Numeric
accuracy uses the former denominator, counting invalid predictions, unit
mismatches and failed attempts as incorrect. Error magnitudes themselves remain
unavailable when there is no valid compatible number to compare.

`exact_match_over_attempted` includes failed eligible attempts as zero. Excluded,
invalid and entirely unavailable configurations are counted separately.
Assertion grades record `correct`, `scoring_success`, `scoring_mode`, and
`scoring_error`. A truncated or ungradable output has `correct: null`. An
explicit abstention on an eligible question receives zero and is tagged
`abstained`. Install the Math-Verify dependency from `requirements.txt` before
scoring arithmetic expressions.
Automatic support and human rates only use their measured/labeled denominators.
Consult `selected_n`, `attempted_n`, `completed_n`, `failed_n`, `unavailable_n`,
`hhem_scored_n` and `human_reviewed_n` together. Failures must accompany reported
accuracy, particularly if their rates differ between systems.

### Independent HHEM

The [official HHEM model card](https://huggingface.co/vectara/hallucination_evaluation_model)
defines a consistency score for an ordered `(evidence, claim)` pair; larger scores
mean stronger evidence support. The default threshold here is 0.5, a configurable
decision rule, not a calibrated financial error probability. We score the final
answer **and its explanation**. Missing/failed evaluations remain unavailable.

For a fixed cohort/model/example, the evaluator uses the union of evidence actually
exposed across the saved systems, in the same sorted order for every system.
This gives each system the same evaluation premise and does not use the answer
key as evidence. Re-evaluate after all systems finish, so that union includes evidence from all saved systems. This evaluates support relative to available retrieved
evidence, not all true statements in the world or in the full corpus. It cannot
recover support absent from retrieval. Official HHEM long-context handling and
memory use still require real-model validation on your allocation.

### Statistics

`paired_comparison()` performs a seeded paired-example bootstrap (2,000 resamples
initially), reporting 2.5/97.5 percentiles for mean accuracy differences. It also
reports improved/regressed counts and an exact binomial McNemar test on discordant
correctness pairs. HHEM differences get paired bootstrap intervals too. No multiple
comparison correction or company-cluster bootstrap is implemented. Questions
sharing a company/source need not be independent, so example bootstrap intervals
can be optimistic. Treat small changes and small smoke samples cautiously.

### Manual-review protocol

`evaluate` exports `human-review-<model>.csv` with question, prediction, reference
answer, shared evidence, identifiers and empty annotation fields. Nothing is
automatically labeled by a pretend human. Preserve a copy before annotating.

1. Review the question's company, period and requested quantity.
2. Check the answer and explanation against source evidence, including units and
   arithmetic. A gold mismatch alone does not establish unsupported content.
3. Set `human_hallucinated` to 1 for any unsupported material claim, or 0 if all
   material claims are supported. Leave blank if genuinely unjudgeable.
4. Set `human_factually_consistent` separately using your agreed rubric (0/1 or
   blank). Record `reviewer`, notes and error categories.
5. Categories should include unsupported number, incorrect calculation, wrong
   period, unsupported sentiment, misrepresented evidence, unsupported causality,
   detector false positive, and detector false negative.
6. Prefer independent double annotation and adjudicate disagreements before
   computing a final reported rate. The code imports final labels; inter-rater
   agreement and adjudication software are not implemented.

```bash
cp artifacts/results/summaries/human-review-qwen.csv artifacts/results/summaries/my-reviewed-qwen.csv
# Edit my-reviewed-qwen.csv with real annotations, leaving identifiers/predictions intact.
python main.py evaluate --model qwen --human-labels artifacts/results/summaries/my-reviewed-qwen.csv
python main.py report --model qwen
```

Rows are joined by cohort/model/system/example ID. Duplicate or non-binary labels
are rejected, and labels for a changed prediction are rejected. Existing review
templates are not overwritten. After a new run, use a fresh artifact root for a
new review template or archive the old one before exporting again.

## 14. Command cookbook

Options follow the subcommand; `--help` is available for each command:

```bash
python main.py --help
python main.py run --help
python main.py inspect
python main.py prepare --download
python main.py index
python main.py smoke --model qwen --limit 10
python main.py run --model qwen --system baseline --limit 100
python main.py run --model qwen --system multiagent --limit 100
python main.py run --model qwen --system all --limit 100
python main.py evaluate --model qwen
python main.py report --model qwen
python main.py run --model all --system all --limit 100
python main.py evaluate --model all
python main.py report --model all
```

`smoke` generates a small fixed subset and, after releasing the base model, scores
the saved traces. It does not certify real-model compatibility just because the
command exists. Check printed status counts and the actual traces. Missing
detector measurements stay unavailable, including in smoke mode. `run` generates
only; `evaluate` and `report` are separate steps for expanded experiments.

| Flag | Available on | Meaning |
|---|---|---|
| `--config PATH` | All commands | Repository-relative or absolute YAML config |
| `--seed INT` | All commands | Override seed for subset ordering, generations, bootstrap |
| `--output PATH` | All commands | Change artifacts root; data/model roots still come from config |
| `--limit N` | run, smoke | Stable prefix of selected records, including exclusions |
| `--model` | run, smoke, evaluate, report | qwen, llama, phi, all |
| `--system` | run, smoke | baseline, multiagent, all |
| `--download` | prepare only | Explicit official data download |
| `--no-cache` | run, smoke | Bypass generation cache and existing-result resumption |
| `--retry-errors` | run, smoke | Retry incomplete/unavailable rows when resuming |
| `--human-labels PATH` | evaluate | Import actual review labels |

`report --model qwen` reads `evaluation-qwen.csv`; `report` without `--model`
reads `evaluation-all.csv`. Use the same model selector in evaluate and report.
Missing base-model families in `--model all` are explicitly logged; a requested
single missing family produces an error. The removed guarded mode is rejected
by the CLI; --system all selects baseline and multiagent only.

## 15. Outputs, caching and failure inspection

Raw experiment traces are JSONL, one record per selected example per system.
Each stores identity, status, public inference input, final generation, all
generation attempts, raw prompts, specialist records, evidence
with scores/provenance, citations, tokens, calls, cache state and
timing. Excluded/invalid/unavailable rows retain their reasons and do not pretend
to have generation measurements.

Generation records contain text, parsed answer, checkpoint path/identity, input
and output tokens, settings, finish reason, error/status and timing. A model
loading failure, incompatible chat template or context overflow remains an error.
The implementation does not silently trim the question or overwrite the model.

Successful generation cache keys include model identity, prompt/system prompt,
question ID, dataset version, generation/loader settings, backend versions and
model-wrapper source identity. Evidence text/IDs are in the prompt. Errors are
not cached as successful generations. Retrieval and HHEM have separate keys.
Raw stage traces are JSONL; individual reusable cached generations are atomic
JSON files. Unsafe pickle files are not used for retrieval matrices.

Resuming skips existing rows by default. Use `--retry-errors` to retry errors or
unavailable rows; successful rows remain intact. If dependencies change, a new
cohort can be produced. JSONL readers can tolerate an incomplete trailing line;
the append helper repairs that tail before adding new records. Earlier malformed
lines remain hard errors. **Use one writer per result file**; concurrent processes
targeting the same model/system/cohort are not supported.

Repeated entries after retries are resolved to the latest row per example for
evaluation. Do not edit result identifiers to mix different cohorts. Keep the
matching processed dataset: evaluation refuses known dataset-version mismatches.

Generated summaries:

| File under `artifacts/results/summaries/` | Contents |
|---|---|
| `evaluation-<model>.csv` | Per-example predictions, assertion grades, exact match, numeric and support metrics, timing and labels |
| `evaluation-<model>.jsonl` | Per-example assertion grades, parser and scorer outcomes, and gold references |
| `human-review-<model>.csv` | Review template; blank human labels, evidence and references for reviewers only |
| `summary-<model>.csv` / `.json` | Per-cohort/model/system metrics and explicit counts |
| `paired-<model>.csv` | Accuracy/support deltas, bootstrap intervals, discordant counts and McNemar p-values |
| `breakdown-<model>.csv` | Task accuracy and numerical errors grouped by compatible unit |

Plots are `artifacts/plots/comparison-<model>-<cohort>.png`. They show measured
assertion accuracy and observed latency after evaluation and reporting. Missing metrics are blank
in CSV or null in JSON. For a failure, find its example ID in the system JSONL,
inspect `status`, `error`, prompts, evidence dates and all stage outputs, then
compare the same ID in baseline and the treatment **within the same cohort**.

## 16. Reproducing a study on the server

After environment installation and any missing detector downloads, use:

```bash
cd ~/595finalProject
source .venv/bin/activate
export MODEL_ROOT="$HOME/models"
python main.py inspect
python main.py prepare --download
# Inspect data/processed/dataset_report.json and correct/validate schema adapters first.
# Freeze data.revision to the commit in data/raw/download_manifest.json.
python -m pytest -q
python main.py index
python main.py smoke --model qwen --limit 10
python main.py report --model qwen
```

For expanded accuracy experiments with cached resumption:

```bash
python main.py run --model all --system all --limit 100 --output artifacts/study
python main.py evaluate --model all --output artifacts/study
python main.py report --model all --output artifacts/study
```

Remove `--limit` only after reviewing the smaller subset. Do not interpret a
selected sample of 100 as 100 eligible/completed records without checking counts.

For timing comparisons, perform a separately named run that bypasses generation
reuse:

```bash
python main.py run --model all --system all --limit 100 --no-cache --output artifacts/timing
python main.py evaluate --model all --output artifacts/timing
python main.py report --model all --output artifacts/timing
```

`--no-cache` bypasses generation/result reuse, not retrieval matrix/query caches.
Use a fresh output directory when you also want fresh retrieval artifacts. The
first model generation may be cold; report this separately and compare stored
`inference_latency_s` (generation only), `detector_latency_s`, and observed total
time. Cached outputs retain their original generation/inference latency alongside
zero generation serve time and a cache-hit flag. Do not present cached observed
latency as the cost of recomputing an answer. No timing result has been measured.

To rerun safely, choose a new `--output` directory. The code never deletes external
checkpoints. A full archival reproduction needs raw-data hashes/commit, the exact
models/revisions, configuration, manifest, environment freeze, source files and
results. Caches improve repeatability but do not replace those records.

## 17. Troubleshooting

| Problem | Specific next step |
|---|---|
| Model not found / wrong path | Run inspect; verify `MODEL_ROOT`; use an exact `models.checkpoints` override. Do not create project-local duplicate weights. |
| Multiple checkpoints for a family | Select one original external path explicitly in YAML. |
| GGUF unknown architecture or unsupported chat template | Install a backend supporting that checkpoint and inspect its model card. Do not rename a file or silently swap models. Qwen3.5 compatibility remains unverified. |
| CUDA unavailable | Check the allocated node, server CUDA setup, PyTorch build when used, and separately the llama.cpp CUDA build. |
| GPU out of memory | Reduce context/output limits or use a separately documented GPU/checkpoint condition. GPU-required mode rejects partial layer offload and CPU fallback. Limit size changes total work, not a single prompt's memory. |
| Slow CPU inference | Allocate appropriate CPU resources, set threads within the allocation, reduce the subset, or move to an allocated GPU. Do not run heavy inference on a shared login node. |
| Download failure | Check GitHub connectivity/rate limits. Reuse the pinned commit. `prepare --download` resumes known files; partial files are downloaded again. |
| Missing dataset / unknown schema | Verify the four raw paths; inspect dataset_report or the stated top-level failure; adjust explicit aliases/adapters and re-prepare. No official-schema validation was performed here. |
| Missing financial context | Check company strings/ticker mapping, dates, unknown timestamps, zero lexical scores, and source normalization. Inspect `context_status` and provenance. |
| HHEM unavailable/offline failure | Supply the HHEM checkpoint, its Flan-T5 foundation config/tokenizer, and reviewed local-code setting. Verify the official `predict` interface; support metrics remain null on failure. |
| FAISS installation failure | Set `retrieval.mode: lexical`; dense retrieval is optional and no embedding is fetched automatically. |
| Numerical parsing looks wrong | Check units/scales in the concise answer and gold. Prose/ranges are intentionally not guessed into a scalar; use the human review export. |
| Empty retrieval | Inspect company/cutoff and source timestamp basis first; strict mode excludes unknown dates. Do not disable temporal filters just to improve scores. |
| Context overflow | Reduce top-k or passage length and re-run as a new condition, or choose a validated larger context. Inputs are not silently truncated by our generation wrapper. |
| Unfinished Phi/Qwen reasoning | Inspect finish reason and parse status; increase output budget consistently for that model across systems and use a new cohort. |
| Corrupt/stale caches | Use a new output root and compare identities; investigate the original malformed file before deleting anything. Failed generations are not reusable cache successes. |
| Interrupted experiments | Re-run the same command; use `--retry-errors` for failed rows. Only torn final JSONL lines are repaired. |
| Empty/unavailable summary | Check completed/attempted/unavailable counts and HHEM status. Missing measurements are not a successful experiment. |
| Review labels rejected | Confirm cohort/ID and unchanged prediction; annotate the current export rather than reusing labels for another answer. |

## 18. Research limitations

The main limits are small-model capability, grader uncertainty and incomplete
financial source metadata. The text condition excludes known image/chart questions
and cannot be claimed as full FinTMMBench performance. Unknown image dependencies may need further schema-based exclusion.
Ambiguous company mapping and complex financial tables require explicit adapter
work, not silent heuristic success.

Period-end timestamp proxies do not establish publication-time availability.
Text-only evidence, synthetic benchmark questions, incomplete retrieval and
example-correlated statistics constrain the conclusions. EM undervalues valid
paraphrases; detector support can disagree with factual correctness and human
labels. Specialist instructions and citation checks do not guarantee faithful
aggregation or correct arithmetic. Multi-agent calls add compute, and missing
specialist evidence can reduce their usefulness. Qualitative and causal claims
still require careful review.

Measured limits from the full runs:

- **Graders disagree** on 6–12% of answers (most often on Phi's). The headline
  counts these as wrong, so accuracy is a lower bound; the consensus high end
  counts them as right.
- **Changes were chosen by studying errors on the same 4,439 questions** they are
  measured on. There is no held-out test split, so gains may be somewhat optimistic.
  To limit this, no change is aimed at the benchmark's answer patterns. Examples:
  all 776 yes/no NewsSentiment references are "Yes", but the prompts do not lean
  toward Yes; the benchmark's EPS uses gross profit, but the prompts use the
  textbook formula; and 37 StockPrice references that say "only one data point"
  are reported rather than matched.
- **Some cited evidence is unusable.** The benchmark sometimes cites documents dated
  after the question's cutoff, or about an unrelated company. Retrieval never uses
  these.
- **One seed with greedy decoding**, so run-to-run variance is not measured. The
  paired McNemar tests compare the same questions across runs.
- **Answering more questions can mean more wrong answers.** Calculation rules lowered
  refusals but also precision (right among answered), for example Qwen C1 63.6% → 58.7%.

The unit/contract suite has 134 tests (synthetic data and mocked inference).

## 19. Results and conclusions

**Accuracy** below is the share of all 4,439 eligible questions answered correctly under
the consensus grader's low end. An answer counts as correct when the rules accept it, or
when the Qwen judge and xVerify both do. Refusals and cut-off answers count as wrong.
Results under each grader separately are in [595_RESULTS.md](595_RESULTS.md).

### What each full run changed

| Run | What changed, in plain English | What it fixed | Qwen C1 / C3 | Phi C1 / C3 | Llama C1 / C3 |
|---|---|---|---|---|---|
| `routing-full-bw4trdi4` | First complete C1 vs C3 comparison. Models were told each question's benchmark category, and Qwen's slow "thinking" mode was on. | Nothing: the category is a hint a real system would not have, so this run is **not a fair test** and is not compared. | 28.3 / 33.5* | 34.9 / 33.5 | 22.0 / 22.8 |
| `notask-full-y6wzt4qr` | Removed the category from prompts and retrieval. Thinking off for every model; Phi switched to its instruct version. | Fairness and speed. This is the honest starting point. | 36.6 / 35.3 | 29.9 / 24.3 | 20.6 / 20.7 |
| `taskclf-full-4jjdhaa8` | A small classifier guesses the question type from its wording, only to decide where to search (news, prices or financial tables). | Searches in the wrong place, mostly on news-event questions (+8 to +15 points there). | 38.0 / 36.3 | 30.8 / 25.1 | 22.2 / 22.9 |
| `calcrules-full-SjCv7juX` | Prompt rules: numbers stated in the question are facts, and standard formulas for market cap, P/E, P/S, P/B and dividend yield. | Refusals on questions such as "assume 1 billion shares", where models said the number "was not in the evidence". The biggest single gain, though some former refusals became wrong answers. | 43.7 / 42.5 | 35.3 / 28.1 | 25.3 / 25.6 |
| `bundles-full-g19sLgKl` | Retrieval also packs the rows a calculation needs (`retrieval.metric_bundles`). | Missing rows on financial-table questions. Questions with every cited document rose from 64% to 67%, but the gain was small: those are hard multi-step calculations. | **44.4 / 43.3** | **35.8 / 28.7** | **25.2 / 26.0** |
| `aggdirect-full-Db7xrzM5` | C3's aggregator answers from all the evidence instead of repeating specialists that each saw only part of it (Section 10). | C3 refusing questions that C1 answers correctly, mostly ones that need prices and financials together. | submitted Dec 6, results pending | | |

\* Qwen C3 in the first run covers only the 2,019 questions answered before that run was stopped.

Every run after `notask-full` changes one thing and is compared with the run before it
on the same questions, with exact McNemar tests (`scripts/analysis/compare_graded_runs.py`).
The calcrules gain is significant in all six model × system cells. The bundles gain is
significant in five; Llama C1 is flat.

### Conclusions so far

1. **Specialists do not beat a single call overall.** C3 trails C1 for Qwen (−1.1 points)
   and Phi (−7.1), and is slightly ahead for Llama (+0.8). C3 wins where its aggregator
   redoes a calculation, and loses where it repeats a specialist's refusal or hedge.
2. **The extra calls are not worth it yet.** C3 makes about twice the calls, spends about
   2.4× the tokens, and takes about twice the GPU time of C1.
3. **The model matters more than the architecture.** Qwen leads Phi by about 9 points and
   Llama by about 19 under C1. Phi loses the most under C3, mostly through hedged news-sentiment answers.
4. **Refusals are the largest loss.** In the bundles run, refusals are 23% (C1) and 31% (C3) of Qwen's answers and
   38% / 41% of Llama's. Even with every cited document retrieved, Qwen C1 is right only 52% of the time.

The results notebook currently shows `calcrules-full-SjCv7juX`, with settings in
[configs/calcrules-full.yaml](configs/calcrules-full.yaml). The other published run settings are
[configs/bundles-full.yaml](configs/bundles-full.yaml) and
[configs/aggdirect-full.yaml](configs/aggdirect-full.yaml). Rebuild the notebook for another run with
`FIN_RUN=<run> python scripts/build_results_notebook.py --execute`. It overwrites
`artifacts/analysis/final/`, so copy that folder first.

## 20. Extending the implementation

To add a local base model, extend the CLI family selector and discovery family
mapping, or use a supported family's explicit checkpoint override when it really
is that family. Keep the unified generation dictionary and retain original
external paths. A new backend belongs in `models.py`; do not introduce a model
service just for orchestration.

To add a detector, implement its local checkpoint adapter in `detectors.py` with
status/error reporting. A new evaluator changes the measurement condition;
keep HHEM separate from generation. To change specialists,
edit `ROLES`, source routing and deterministic findings in `systems.py`, then add
mock contract tests and update the documented call count.

Add metrics in `evaluation.py` using saved traces and clearly defined denominators.
Keep unit-sensitive metrics separate. Retrieval top-k, mode, passage length,
seed and output budget are YAML settings. Changing one produces
a separate cohort; use it for a documented ablation, not a post-hoc replacement
of an unfavorable run. Tests live together in `tests/test_pipeline.py`; extend
them for actual upstream schemas after the server audit. Maintain this README
when supported behavior or validation status changes.

## 21. Baseline notebook and first run

Open [baseline_summary.ipynb](baseline_summary.ipynb) in Jupyter or VS Code. This
additional file is the requested analysis/reporting layer; it reuses saved CLI
artifacts and does not duplicate model execution. Its code cells never invoke
inference, detectors, downloads or shell commands. No cells were executed during
authoring. It includes a concise pipeline walkthrough, data readiness checks,
explicit cohort selection, accuracy/numerical/support/timing tables, task plots,
failure review, a worked evidence/prompt example, a generated baseline narrative,
and sections for later multi-agent comparisons. Missing measurements
remain N/A. Old/stale evaluation summaries are not used as current results.

The first baseline sequence, after activating your server environment, is:

```bash
cd ~/595finalProject
python main.py inspect
python main.py prepare
# Review dataset_report.json: the old failed preparation must be replaced.
python main.py index
python main.py run --model qwen --system baseline --limit 10 --output artifacts/study
python main.py evaluate --model qwen --output artifacts/study
python main.py report --model qwen --output artifacts/study
```

Use `prepare --download` only when raw files are absent. The present raw download
does not need to be repeated to fix normalization. Start with ten selected
examples; inspect completion/exclusion counts and traces before increasing the
limit. The current GGUF configuration requires full CUDA layer offload on an
allocated GPU. Baseline does not require HHEM. Missing
HHEM simply leaves independent support metrics unavailable.

The notebook now selects numbered Bash launches using `RUN_ID` (for example,
`run_0001`), then `MODEL` and optionally `COHORT_ID`. For the manual CLI commands
above, set `ARTIFACT_OVERRIDE = PROJECT_ROOT / "artifacts/study"` instead. The
notebook reads report files; rerun evaluate/report after changing experiment traces. To open it using a new notebook environment, if needed:

```bash
python -m pip install notebook ipykernel
python -m notebook baseline_summary.ipynb
```

Use the same Python environment as the project for its kernel. Run the notebook
interface only on a machine/allocation permitted by your site's policy, and stop
it when finished. No interface is started by the implementation author.

The future sections preview multi-agent commands without executing them
and show only results matching the selected cohort/model. Changes to detector
availability, code, packages or configuration can produce a new cohort: rerun
baseline under the final common settings before pairing those experiments.

## 22. Numbered Bash runs and automatic log/output routing

`train.sh` follows the allocation-aware launcher pattern from the 592 project.
Each **new** launch atomically reserves the next numbered directory under
`artifacts/runs`: `run_0001`, `run_0002`, and so on. Two simultaneous launches
cannot reserve the same number. Existing run directories and outputs are left
in place. The printed run ID is the experiment identifier to use in your notebook.
Keep numbered folders when archiving a study so their IDs remain visible to the
allocator; manually deleting the highest-numbered folders can permit number reuse.

Inside an allocated Slurm GPU terminal, activate your existing environment and run:

```bash
cd ~/595finalProject
bash train.sh --limit 10
```

This tests **Qwen, Phi and Llama** sequentially on the same selected records and
runs preparation, retrieval indexing, generation, evaluation and reporting. A
later call gets a new run number even if its arguments are identical. To run one
model, add `--model qwen`, `--model phi` or `--model llama`; that launch likewise
gets its own number. These are frozen-model experiments, with no weight training.

### Folder layout

```text
artifacts/
├── logs/                              # Scheduler bootstrap logs, numbered by Slurm job ID
│   ├── 595-baseline-123456.out
│   └── 595-baseline-123456.err
└── runs/
    ├── run_0001/
    │   ├── run.json                    # Requested models, status, attempts and per-model counts
    │   ├── config.yaml                 # Saved runtime config; original project config untouched
    │   ├── environment.json            # Source/package/model identities for this condition
    │   ├── dataset_report.json         # Original preparation summary/version for this run
    │   ├── download_manifest.json      # Raw-source provenance when available
    │   ├── data/
    │   │   ├── raw -> original/raw     # Read existing download; no duplicate raw dataset
    │   │   └── processed/              # This run's prepared examples/documents and gold labels
    │   ├── logs/
    │   │   ├── attempt_0001/
    │   │   │   ├── status.log          # Stage paths and exit status timeline
    │   │   │   ├── slurm.out          # Optional link to scheduler bootstrap stdout
    │   │   │   ├── slurm.err          # Optional link to scheduler bootstrap stderr
    │   │   │   ├── shared/
    │   │   │   │   ├── 00_environment.log
    │   │   │   │   ├── 01_preflight.log
    │   │   │   │   ├── 02_inspect.log
    │   │   │   │   ├── 03_prepare.log
    │   │   │   │   ├── 04_dataset.log
    │   │   │   │   ├── 05_index.log
    │   │   │   │   ├── 06_evaluate_all.log
    │   │   │   │   └── 07_report_all.log
    │   │   │   ├── qwen/
    │   │   │   │   ├── 01_generate.log
    │   │   │   │   ├── 02_evaluate.log
    │   │   │   │   ├── 03_report.log
    │   │   │   │   └── 04_check.log
    │   │   │   ├── phi/                # Same numbered stages for Phi
    │   │   │   └── llama/              # Same numbered stages for Llama
    │   │   └── attempt_0002/           # Created only on explicit resume; earlier logs retained
    │   ├── results/
    │   │   ├── manifests/
    │   │   ├── baseline/
    │   │   │   ├── qwen/<cohort>.jsonl
    │   │   │   ├── phi/<cohort>.jsonl
    │   │   │   └── llama/<cohort>.jsonl
    │   │   └── summaries/              # Per-model and aggregate CSV/JSON metrics/review exports
    │   ├── plots/
    │   └── cache/
    └── run_0002/                       # Next independent launch
```

The example job ID is illustrative. Log files combine stdout and stderr for each
stage so tracebacks stay with the command that produced them. Shared setup logs
are separate from each model's logs. Some later-stage files will be absent when
an earlier prerequisite fails; `run.json` and `status.log` show where execution
stopped. A single-model run creates log subfolders only for its requested model.
All model outputs, reports, figures and caches are rooted in the selected run,
not mixed with a previous launch.

Prepared data is also isolated per run to prevent another run's preprocessing
from replacing its inputs. The raw-download directory is referenced by a symlink;
no raw files or model checkpoints are moved, modified or duplicated. With
`--skip-prepare`, an already eligible shared preparation is snapshotted using hard
links (copies only when the filesystems differ). Use that option only for a stable,
validated preparation. The initial zero-eligible report cannot be used this way.
By default, each run freshly prepares its own data from the existing raw download.

### Explicit resume, with separate attempt numbers

```bash
bash train.sh --resume run_0001
```

Resume reopens that exact run, restores its saved model/limit/seed/GPU settings,
reuses completed results and retries failed records. It creates a fresh numbered
attempt log folder, preserving every previous attempt. The previous predictions
remain; derived reports are refreshed for the resumed state. Once a run has a
saved dataset version, resume reuses its prepared data automatically.

An exclusive filesystem lock refuses a second writer to an active run. Code,
package, checkpoint or configuration changes are rejected on resume so a different
condition does not silently enter the same folder. Prepared dataset versions must
also agree. Use a **new run number** for changed settings. Resume accepts
`--output ROOT`, `--skip-prepare` and `--retry-errors`, but experiment overrides
such as `--limit`, `--model` or `--seed` require a new launch. An uncached timing
run always recomputes responses and is intentionally not resumable.

`run.json` records `running`, `completed`, `failed` or `interrupted` status, job IDs,
UTC timestamps, attempt IDs and model completion counts. Normal exit and handled
termination update it automatically. A hard kill/node failure may leave a running
status; after the filesystem lock is free, explicit resume marks the unclosed
attempt interrupted. A completed status describes pipeline execution, not high
answer accuracy. Requested model failures or zero completed answers make the job
fail after preserving available reports. Other requested models are still tried
when a model stage fails; shared setup failures stop the job.

### More launches

```bash
bash train.sh --model qwen --limit 10
bash train.sh --model phi --limit 10
bash train.sh --model llama --limit 10
bash train.sh --limit 100
bash train.sh --limit all --output artifacts/full-baseline-runs
bash train.sh --limit 100 --no-cache --output artifacts/timing-runs
bash train.sh --output artifacts/timing-runs --help
```

Here `--output` is the **parent of numbered runs**. For example,
`--output artifacts/timing-runs` creates `artifacts/timing-runs/run_0001`.
Resuming from a custom parent needs both flags:

```bash
bash train.sh --output artifacts/full-baseline-runs --resume run_0001
```

The same `--limit` selects the same seeded subset across all three models within
one launch. Each model gets separate reports such as `summary-qwen.json`,
`summary-phi.json` and `summary-llama.json`; the all-model run adds `summary-all.json`.
The eight Python modules and their direct CLI retain their existing explicit
`--output` behavior; automatic numbering is the Bash launcher's responsibility.

### Slurm submission and environments

For batch submission, choose your valid account/partition and create the scheduler
bootstrap log directory before submitting:

```bash
cd ~/595finalProject
mkdir -p artifacts/logs
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION train.sh --limit 10
```

Slurm opens bootstrap log files before the script executes. Their job-ID names
are independent of experiment run IDs; the job/run mapping is recorded in
`run.json`. When the default scheduler paths are available, each attempt contains
convenient links to them. Submit from the project directory, or set
`FINANCIAL_PROJECT` to the exact checkout and set Slurm's working directory there.
No account/partition is guessed and there is no scheduler polling loop.

The current batch requests one GPU, eight CPUs, 32 GB RAM and one hour, as initial
pilot values rather than measured full-study requirements. Override these at
submission for your actual workload. Running with `bash` requires an already
allocated GPU terminal and does not allocate resources. Resume retains the saved
thread count and requires at least that many allocated CPUs.

The active Python environment is used by default. `CONDA_ENV` optionally activates
an existing environment; `CUDA_MODULE` selects a site module (the existing build
defaults to `cuda/12.8.2`; explicitly set it empty to skip loading); `BASELINE_PYTHON`
selects the interpreter; `MODEL_ROOT` selects existing external checkpoints.
Nothing is installed or downloaded automatically. Auto mode now reuses the
existing native CUDA executable and does not require llama-cpp-python. The
launcher checks its device list before inference. Each model gets an owned
127.0.0.1 backend process on a dynamically chosen port; it is terminated before
moving to the next model. Native stdout/stderr and a session JSON with the
executable checksum, command and load status are saved as `backend-*.log` and
`backend-*.json` in that model's current attempt log directory. The client checks
the loaded model path and context budget before sending generation requests.
Model checkpoints stay at their original paths. Frozen run settings set GPU layers to `-1` by default
and threads to the allocation, leaving the original `config.yaml` unchanged.
`--gpu-layers`, `--max-new-tokens` and `--seed` configure a new run's snapshot.

### Notebook selection

Open `baseline_summary.ipynb`, set `RUN_ID = "run_0001"`, then choose
`MODEL = "qwen"`, `"phi"` or `"llama"`. The notebook lists all saved run numbers,
status, limits and latest attempts before reading results. It reads that run's
saved config and prepared data, so an old shared preparation is not confused
with the selected run. Multiple runs are never automatically combined. Change
`RUNS_ROOT` for a custom numbered parent; `ARTIFACT_OVERRIDE` supports older direct
CLI artifacts such as `artifacts/study`.

Numbering, resume metadata and concurrency regression tests are written in
`tests/test_pipeline.py` and pass as part of the test suite. Bash syntax checks
also pass.

## 23. Live tqdm progress for an active benchmark

The experiment launcher prints a line per saved question. A separate optional
monitor provides live tqdm bars without editing or restarting an active job:

```bash
cd ~/595finalProject
python scripts/monitor_progress.py --run run_0002
```

Use a second foreground terminal with your existing environment activated. It
needs no GPU allocation of its own: it reads only the specific run's files and
does not contact Slurm, the model backend or an inference service. It updates
every five seconds, stops when metadata reports the run has ended, and can be
closed with Ctrl-C without affecting the benchmark. Nothing is launched in the
background. If the display dependency is missing, explicitly install only tqdm:

```bash
python -m pip install tqdm
```

There is one bar for each requested model. Counts include processed records,
answered records, exclusions and errors, with an approximate ETA based on newly
observed completions. It does not show token-by-token generation. Preparation
and indexing appear in the current-stage indicator; their internal per-record
completion is not observable retroactively. Before a first answer is saved, a
model bar can remain at zero during index/model loading or its first generation.
Already-saved rows are initial progress, not newly timed work. Throughput estimates
can vary with exclusions, cached responses and question difficulty. A saved
"completed" status describes pipeline execution, not benchmark accuracy.

The monitor incrementally reads appended JSONL data, waits for complete final
lines, counts each example's latest retry once, and handles atomic trace-file
replacement. It refuses to merge multiple model cohorts. For a one-time snapshot
or a custom run parent:

```bash
python scripts/monitor_progress.py --run run_0002 --once
python scripts/monitor_progress.py --root artifacts/timing-runs --run run_0001
```

This helper lives under `scripts/` so adding it does not change the root experiment
modules that an already-running study has fingerprinted. It imports no project
pipeline code and writes no run artifacts. Core preparation, inference and
evaluation code were deliberately left unchanged during the active run. Monitor
regression tests pass in the consolidated test suite. They use synthetic files
and do not inspect or alter an active benchmark.


## 24. Qwen thinking and the class Slurm launchers

The local Qwen3.5 configuration now sets:

```yaml
models:
  chat_template_kwargs:
    qwen:
      enable_thinking: true
```

This is a model chat-template setting, separate from `reasoning_format: none`,
which only controls response formatting. The native backend starts Qwen with
`--reasoning on` and sends the same template options to `/apply-template` and
`/v1/chat/completions`, keeping token-budget checks consistent with inference.
The options are included in saved generation settings and cache identity. Other
families keep their native templates. HF generation forwards these options to
`apply_chat_template`; GGUF Python bindings reject configured template overrides
rather than silently ignoring them. Use the native backend for this experiment.
See the [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-4B#instruct-or-non-thinking-mode)
and [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

Both `baseline.slurm` (C1) and `multiagent.slurm` (C3) request QOS `class`,
one A40 on `spgpu`, eight CPUs and 32 GB RAM. The baseline requests eight
hours on `eecs542f26s001_class`. C3 requests four hours on
`cse595f26_class`. They use the existing
`~/.conda/envs/finalProject/bin/python` and load `cuda/12.8.2` through
`train.sh`. Override `BASELINE_PYTHON` or Slurm resource flags at submission if
needed. Submit from the checkout root so relative log paths resolve there.
Each launcher processes Qwen, Phi, and Llama sequentially over the full
dataset with lexical retrieval and a 32,768-token context. Each generation can
use the space left after tokenizing its prompt. Both launchers generate
per-model and aggregate reports.

### Run baseline and multi-agent

The existing CUDA llama-server was used for the V100 benchmark. Its build
includes Volta kernels and PTX, which NVIDIA documents as forward-compatible
with Ampere. A40 inference with this build still needs runtime validation.
[Great Lakes partitions](https://documentation.its.umich.edu/arc-hpc/greatlakes/policies)
and [NVIDIA Ampere compatibility guide](https://docs.nvidia.com/cuda/ampere-compatibility-guide/index.html).

```bash
cd ~/595finalProject
mkdir -p artifacts/logs
sbatch baseline.slurm
```

After the baseline run finishes, submit C3:

```bash
sbatch multiagent.slurm
```

For a V100 allocation, add `--partition=gpu --gres=gpu:v100:1` before the script
name. Install Math-Verify in the launcher Python environment to score symbolic
arithmetic.

To run one model per Slurm task, submit the same launchers as arrays:

```bash
sbatch --array=0-2%1 baseline.slurm
# After baseline completes:
sbatch --array=0-2%1 multiagent.slurm
```

Task IDs 0, 1 and 2 run Qwen, Phi and Llama respectively. The `%1` allows one
active task per array. On `spgpu`, the array uses the existing 592 A40
`llama-server` if present. Each task saves its run under
`artifacts/runs/<system>-array-<job-id>/<model>/`. Generation checks its
deadline before each question and model call. If the task reaches the
checkpoint deadline after making progress, Slurm requeues that task and the
launcher resumes its saved run. Tasks that finish their questions go on to
evaluate and report in their own run directory.

For a C3 token-budget pilot, use the smallest native context window among the
installed checkpoints. Qwen3.5-4B supports 262,144 tokens, and Phi-4-mini-reasoning
and Llama 3.2 3B Instruct each support 131,072. The shared context includes the
prompt and generated tokens for each call. This pilot holds the aggregator at
8,192 output tokens while varying the output allowance for each of the three
independent specialists.

```bash
sbatch --array=0-2%1 multiagent.slurm --limit 10 --context-size 131072 \
  --max-new-tokens 8192 --specialist-max-new-tokens 8192
# After the first array finishes, run the same seeded selection at 4K per specialist.
sbatch --array=0-2%1 multiagent.slurm --limit 10 --context-size 131072 \
  --max-new-tokens 8192 --specialist-max-new-tokens 4096
```

The selected records can include exclusions. Compare assertion accuracy on the
same question IDs, tokens generated, finish reasons, and latency by model. When
omitted, `--specialist-max-new-tokens` inherits `--max-new-tokens`.

For a short Qwen validation first:

```bash
sbatch baseline.slurm --model qwen --limit 10
sbatch multiagent.slurm --model qwen --limit 10
```

Scheduler logs appear under `artifacts/logs/` with the job name and ID. Each job
reserves its own `artifacts/runs/run_NNNN`, with metrics in `results/summaries/`.
Use the same launcher to resume a run under the current source and settings,
for example `sbatch multiagent.slurm --resume run_NNNN` after a time limit.

Inspect output token counts, finish reasons, and `parsed_answer.parse_status`
after the short run. Qwen keeps thinking enabled, and Phi uses its own chat
template.


The local config sets `models.device: cuda`, `models.require_gpu: true`,
`models.gguf.backend: server`, and `models.gguf.n_gpu_layers: -1`. GPU-required
mode checks for a CUDA runtime before loading GGUF weights, verifies native
logs report every model layer offloaded, and rejects HF CPU fallback.
`detectors.device: cuda` configures optional HHEM; `retrieval.device: cuda` applies
to dense embedding inference when a local embedding checkpoint is available.

This is a GPU inference policy, not an entirely GPU-resident pipeline. Existing
TF-IDF retrieval, FAISS CPU index operations, JSON/YAML handling, tokenization,
filtering, report statistics, and disk I/O still use CPU resources. Dense retrieval
is not required by this config and does not download an embedding checkpoint.
The current baseline retains its lexical retrieval condition when no embedding
is installed. GPU retrieval would be a separate implementation and experiment
condition. No job has been submitted to validate these runtime settings.

# baseline+guard (Config 2) on Great Lakes

Runs `run_guard.py` on the A40 (`spgpu`), one Slurm array task per model, so the retries come
from the same kind of GPU, llama.cpp build and GGUF files as the baseline run.

The baseline is the final full run **`calcrules-full-SjCv7juX`** (see `RUN_HISTORY.md` and
`notebooks/final_results.py` on `main`). Its settings are in `configs/calcrules-full.yaml`:
131,072-token context, up to 8,192 new tokens, temperature 0, Qwen thinking off, Phi from a separate
non-thinking model folder (`MODEL_ROOT=../models-phi-instruct`), BM25 retrieval with the task
classifier, calculation rules in the system prompt. `scripts/analysis/export_records.py` (on `main`)
packs the run into `<run>-records.zip`; its `records/<model>/C1.jsonl` are the raw baseline records,
which is all `run_guard.py` reads. The run folder itself
(`<run>/all-array-<job>/<model>/run_0001/results/baseline/<model>/<cohort>.jsonl`) works too.
A 131K context does not fit an 8 GB laptop GPU, so these retries run on the cluster.

| File | What it does |
|---|---|
| `inspect_baseline.py` | prints, per model, the GGUF path, llama-server (path + SHA256), settings and system prompt stored in the baseline records, and what `run_guard.py` will skip |
| `setup_env.sh` | one-time venv (`~/venvs/guard595`): CUDA PyTorch, LettuceDetect, root requirements; caches the detector model; runs the offline test |
| `build_llama_server.sh` | builds llama-server at the baseline's version (b9148) for the A40 |
| `fetch_gguf.sh` | downloads one GGUF from Hugging Face and checks its SHA256 |
| `cluster_config.py` | copies the baseline config, changing only paths (models, checkpoints, llama-server, logs) |
| `guard.slurm` | `MODE=dry-run` / `align` / `full` (array 0-2 = qwen, phi, llama), `grade-check` / `grade` |
| `prepare_xverify.sh` | xVerify-3B-Ib converted to Q8_0 GGUF with the baseline's llama.cpp, the grader the baseline used |

Everything that affects generation (context size, template options, temperature, token budget,
prompts) comes from the baseline itself: its config and the prompt, system prompt and settings
stored in every record. Only paths are machine-specific.

## Still needed from the baseline run

- The export zip `calcrules-full-SjCv7juX-records.zip` (`scripts/analysis/export_records.py`), or the
  run folder's `all-array-*/<model>/run_0001/results/baseline/` for the three models.
- Each GGUF (Phi: the non-thinking one): Hugging Face repo, file name and `sha256sum`.
- How llama-server was built (CUDA architectures, extra cmake flags). The records show which
  executable was used (`inspect_baseline.py`, `server`): `build/` or `build-a40/`.

## Steps

All commands run from the `ollama_pipeline` folder of this branch on a Great Lakes login node.

```bash
git clone -b ollama-pipeline <repo-url> ~/595finalProject && cd ~/595finalProject/ollama_pipeline

# 1. Environment (once). The venv needs its Python module loaded in every new shell:
bash cluster/setup_env.sh
module load $(cat ~/venvs/guard595/python_module)      # e.g. python/3.13.x; the scripts do this themselves

# 2. The baseline results: unpack, then read how they were generated
unzip calcrules-full-SjCv7juX-records.zip -d ~/baseline/export     # -> records/<model>/C1.jsonl, ...
B=~/baseline/export
~/venvs/guard595/bin/python cluster/inspect_baseline.py $B

# 3. llama-server (once). Set CUDA_ARCHS / EXTRA_CMAKE_FLAGS to match the baseline build.
bash cluster/build_llama_server.sh

# 4. Models: one call per family, with the baseline's repo, file and SHA256
bash cluster/fetch_gguf.sh <repo> <file> <sha256> ~/gguf/qwen
bash cluster/fetch_gguf.sh <repo> <file> <sha256> ~/gguf/phi
bash cluster/fetch_gguf.sh <repo> <file> <sha256> ~/gguf/llama

# 5. This machine's copy of the baseline config
~/venvs/guard595/bin/python cluster/cluster_config.py ../configs/calcrules-full.yaml \
    --out cluster/run_config.cluster.yaml --models-root ~/gguf \
    --server ~/.local/src/llama.cpp-b9148/build-a40/bin/llama-server \
    --checkpoint qwen=qwen/<file> --checkpoint phi=phi/<file> --checkpoint llama=llama/<file>
#    Check the printed n_ctx (131072), chat_template_kwargs and generation against step 2.

# 6. Jobs
mkdir -p cluster/logs
C=cluster/run_config.cluster.yaml
sbatch --export=ALL,MODE=dry-run,BASELINE_ROOT=$B cluster/guard.slurm                     # how many retries?
sbatch --export=ALL,MODE=align,BASELINE_ROOT=$B,CLUSTER_CONFIG=$C --time=01:00:00 cluster/guard.slurm
sbatch --export=ALL,MODE=full,BASELINE_ROOT=$B,CLUSTER_CONFIG=$C cluster/guard.slurm
```

- **Order matters.** Look at the alignment results (`outputs/external/alignment/`) before the full
  run: most regenerated baseline answers should be identical. If many differ, the build, GGUF or
  config does not match the baseline, and retries would not be comparable.
- **One model:** add `--array=1` (0 qwen, 1 phi, 2 llama). **Small test:** add `LIMIT=20` to `--export`.
- **The run folder instead of the zip:** `RUN_ROOT=<run>` finds `all-array-*/<model>/run_0001/results`
  per task; `BASELINE_ROOT=<folder holding baseline/<family>/...>` also works (`{family}` is replaced
  by each task's model).
- **Resume:** if a job hits its time limit, submit the same command again; finished questions are
  skipped. A different `run_guard.py` setting is refused rather than mixed into the same file.
- **Logs:** `cluster/logs/595-guard-<job>_<task>.out`; llama-server logs under
  `outputs/external/artifacts/logs/backend/`.
- **Results:** `outputs/external/guard/<family>/<cohort>.jsonl`, the same layout as the root
  results, ready to sit next to `results/baseline/` for `grading.py` (which must also read `guard`).
- The account `cse595f26_class` and `--qos=class` are set in `guard.slurm`; change them with
  `sbatch --account=... --qos=...` if needed.

## Grading (accuracy, as the baseline was graded)

`grade_guard.py` copies the export's three C1 verdicts (`qwen_judge`, `xverify`, `consensus`) for every
guard answer that is the C1 answer, and grades only the answers the guard changed, with root
`grading.py` and the same graders (Qwen3.5-4B judge with thinking off; xVerify-3B-Ib Q8_0).
`--time` is 4 hours on `cse595f26_class`.

```bash
bash cluster/prepare_xverify.sh                       # once, login node
# Do our graders grade like the baseline's? Regrades 30 C1 answers per model and grader.
sbatch --array=0 --export=ALL,MODE=grade-check,BASELINE_ROOT=$B,CLUSTER_CONFIG=$C --time=01:00:00 cluster/guard.slurm
# After the full runs: grade the changed answers, write outputs/external/grading/
sbatch --array=0 --export=ALL,MODE=grade,BASELINE_ROOT=$B,CLUSTER_CONFIG=$C cluster/guard.slurm
```

`outputs/external/grading/summary.csv` has, per model and grader, C1 and guard accuracy (matches over
the 4,439 eligible questions; `high` counts needs_review as right) and how many answers the guard
fixed and broke.

## C2 v2 (answer field only + calculation check)

The same jobs with `DETECT_SCOPE=answer CALC_CHECK=1` run C2 v2: LettuceDetect checks the answer
field only (an abstention passes unchecked: LettuceDetect flags "Insufficient evidence" itself), and
flagged spans whose numbers the answer accounts for are cleared (`calc_check.py`).
Give it its own `OUT_DIR`: a folder that already holds C2 v1 records is refused (other settings).

```bash
V2=ALL,DETECT_SCOPE=answer,CALC_CHECK=1,OUT_DIR=outputs/external/v2,BASELINE_ROOT=$B
sbatch --export=$V2,MODE=dry-run cluster/guard.slurm                                     # retries per model
sbatch --export=$V2,MODE=full,CLUSTER_CONFIG=$C cluster/guard.slurm
sbatch --array=0 --export=$V2,MODE=grade,CLUSTER_CONFIG=$C cluster/guard.slurm             # after the full runs
python analysis/c2_metrics.py --export $B --guard-root outputs/external/v2 \
    --grading outputs/external/v2/grading --out-dir outputs/external/v2/analysis
```

## C2 v3 (v2 + format check)

`FORMAT_CHECK=1` adds `--format-check`: an answer in which the graders' extractor (root `grading.py`)
finds no final answer, such as `"answer": insufficient evidence` without quotes or an object or formula
in `"answer"`, is retried with a format prompt instead of being checked, and a retry the graders cannot
read does not pass. Use another `OUT_DIR`:

```bash
V3=ALL,DETECT_SCOPE=answer,CALC_CHECK=1,FORMAT_CHECK=1,OUT_DIR=outputs/external/v3,BASELINE_ROOT=$B
sbatch --export=$V3,MODE=dry-run cluster/guard.slurm
sbatch --export=$V3,MODE=full,CLUSTER_CONFIG=$C cluster/guard.slurm
sbatch --array=0 --export=$V3,MODE=grade,CLUSTER_CONFIG=$C cluster/guard.slurm
```

## Abstention challenge (pilot, not adopted)

`CHALLENGE=1` adds `--challenge-abstentions` to v3: an attempt-1 abstention gets one retry, accepted
only if it passes every check. The pilot ran on the first 1,500 records per model and was not adopted
([RESULTS.md](../RESULTS.md#abstention-challenge-pilot-not-adopted)):

```bash
V4=ALL,DETECT_SCOPE=answer,CALC_CHECK=1,FORMAT_CHECK=1,CHALLENGE=1,LIMIT=1500,OUT_DIR=outputs/external/v4-pilot,BASELINE_ROOT=$B
sbatch --export=$V4,MODE=full,CLUSTER_CONFIG=$C cluster/guard.slurm
sbatch --array=0 --export=$V4,MODE=grade,CLUSTER_CONFIG=$C cluster/guard.slurm
```

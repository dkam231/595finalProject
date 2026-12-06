# baseline+guard (Config 2) on Great Lakes

Runs `run_guard.py` on the A40 (`spgpu`), one Slurm array task per model, so the retries come
from the same kind of GPU, llama.cpp build and GGUF files as the baseline run.

The baseline is the final full run **`calcrules-full-SjCv7juX`** (see `RUN_HISTORY.md` and
`notebooks/final_results.py` on `main`). Its settings are in `configs/calcrules-full.yaml`:
131,072-token context, up to 8,192 new tokens, temperature 0, Qwen thinking off, Phi from a separate
non-thinking model folder (`MODEL_ROOT=../models-phi-instruct`), BM25 retrieval with the task
classifier, calculation rules in the system prompt. Each model's results sit in
`<run>/all-array-<job>/<model>/run_0001/results/baseline/<model>/<cohort>.jsonl`.
A 131K context does not fit an 8 GB laptop GPU, so these retries run on the cluster.

| File | What it does |
|---|---|
| `inspect_baseline.py` | prints, per model, the GGUF path, llama-server (path + SHA256), settings and system prompt stored in the baseline records, and what `run_guard.py` will skip |
| `setup_env.sh` | one-time venv (`~/venvs/guard595`): CUDA PyTorch, LettuceDetect, root requirements; caches the detector model; runs the offline test |
| `build_llama_server.sh` | builds llama-server at the baseline's version (b9148) for the A40 |
| `fetch_gguf.sh` | downloads one GGUF from Hugging Face and checks its SHA256 |
| `cluster_config.py` | copies the baseline config, changing only paths (models, checkpoints, llama-server, logs) |
| `guard.slurm` | `MODE=dry-run` / `align` / `full`, array 0-2 = qwen, phi, llama |

Everything that affects generation (context size, template options, temperature, token budget,
prompts) comes from the baseline itself: its config and the prompt, system prompt and settings
stored in every record. Only paths are machine-specific.

## Still needed from the baseline run

- The baseline results: `<run>/all-array-*/<model>/run_0001/results/baseline/` for the three models
  (zip with the folder structure kept). The records are all `run_guard.py` reads.
- Each GGUF (Phi: the non-thinking one): Hugging Face repo, file name and `sha256sum`.
- How llama-server was built (CUDA architectures, extra cmake flags). The records show which
  executable was used (`inspect_baseline.py`, `server`): `build/` or `build-a40/`.

## Steps

All commands run from the `ollama_pipeline` folder of this branch on a Great Lakes login node.

```bash
git clone -b ollama-pipeline <repo-url> ~/595finalProject && cd ~/595finalProject/ollama_pipeline

# 1. Environment (once)
bash cluster/setup_env.sh

# 2. The baseline results: unpack, then read how they were generated
unzip calcrules-full.zip -d ~/baseline            # -> ~/baseline/calcrules-full-SjCv7juX/all-array-*/...
RUN=~/baseline/calcrules-full-SjCv7juX
~/venvs/guard595/bin/python cluster/inspect_baseline.py $RUN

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
sbatch --export=ALL,MODE=dry-run,RUN_ROOT=$RUN cluster/guard.slurm                       # how many retries?
sbatch --export=ALL,MODE=align,RUN_ROOT=$RUN,CLUSTER_CONFIG=$C --time=01:00:00 cluster/guard.slurm
sbatch --export=ALL,MODE=full,RUN_ROOT=$RUN,CLUSTER_CONFIG=$C cluster/guard.slurm
```

- **Order matters.** Look at the alignment results (`outputs/external/alignment/`) before the full
  run: most regenerated baseline answers should be identical. If many differ, the build, GGUF or
  config does not match the baseline, and retries would not be comparable.
- **One model:** add `--array=1` (0 qwen, 1 phi, 2 llama). **Small test:** add `LIMIT=20` to `--export`.
- **Another layout:** `BASELINE_ROOT=<folder holding baseline/<family>/...>` instead of `RUN_ROOT`;
  `{family}` in it is replaced by each task's model.
- **Resume:** if a job hits its time limit, submit the same command again; finished questions are
  skipped. A different `run_guard.py` setting is refused rather than mixed into the same file.
- **Logs:** `cluster/logs/595-guard-<job>_<task>.out`; llama-server logs under
  `outputs/external/artifacts/logs/backend/`.
- **Results:** `outputs/external/guard/<family>/<cohort>.jsonl`, the same layout as the root
  results, ready to sit next to `results/baseline/` for `grading.py` (which must also read `guard`).
- The account `cse595f26_class` and `--qos=class` are set in `guard.slurm`; change them with
  `sbatch --account=... --qos=...` if needed.

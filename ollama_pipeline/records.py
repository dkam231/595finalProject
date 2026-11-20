"""
One output record format for every configuration (Config 1 baseline, Config 2 guard,
Config 3 multi-agent).

Field names follow the teammate's evaluation code (systems.ResearchSystems.run and
evaluation.evaluate), so one evaluation script reads all three configurations.

Layout (same as the teammate's artifacts/results/<system>/<model>/<cohort>.jsonl):

    outputs/results/<system>/<model folder>/<cohort_id>.jsonl

- system      "baseline" | "guard" | "multiagent"
- model dir   model name with ":" and "/" replaced (Windows forbids ":" in names)
- cohort_id   "<subset name>-<hash of the run settings and the model's Ollama digest>".
              Every configuration run on the same subset with the same settings and the
              same model weights gets the same cohort_id, so evaluation can pair them
              question by question. Re-pulling a model that changed gives a new cohort.

One record per question (see build_record). A failed question is written with
status "error" and retried by the next run; when reading, the latest record of each
example_id wins (as in the teammate's load_results).

Usage in a run script:

    cohort = cohort_id(subset_path, model)
    path = results_path(root, "baseline", model, cohort)
    done = load_done(path, PROMPT_VERSION)
    ...
    gen = generation_record(model_output, prompt, source_ids, role="single")
    append(path, build_record(system="baseline", model=model, item=item, cohort=cohort,
                              final=gen, generations=[gen], evidence=evidence_from(fitted),
                              observed_latency_s=..., extra={"ctx_info": ctx_info}))
"""
import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path

from answer_format import normalize_evidence_ids, parse_answer
from data import QA_PATH, gold_answers
from models import OPTIONS

SYSTEMS = ("baseline", "guard", "multiagent")
RESULTS_ROOT = Path("outputs/results")
EVIDENCE_MODE = "oracle"            # gold source records, no retrieval
BACKEND = "ollama"
MAX_CHARS_PER_TOKEN = 6             # measured ~3.3 on FinTMMBench; much more = Ollama truncated


# ---------------------------------------------------------------- identifiers and paths

def model_dir(model: str) -> str:
    """Folder name for a model: "qwen3.5:4b" -> "qwen3.5-4b"."""
    return re.sub(r"[:/\\]", "-", model)


@lru_cache(maxsize=None)
def dataset_version() -> str:
    """Hash of QA.json (questions and gold answers), so results from a changed
    dataset are never mixed with old ones."""
    return "qa-" + hashlib.sha256(Path(QA_PATH).read_bytes()).hexdigest()[:12]


@lru_cache(maxsize=None)
def model_digest(model: str) -> str:
    """Ollama's ID of the model weights (the 12 characters `ollama list` shows).

    A tag such as "qwen3.5:4b" can point to new weights after `ollama pull`; the
    digest tells them apart, like the checkpoint identity in the root code.
    """
    import ollama
    try:
        models = ollama.list().models
    except Exception as e:
        raise SystemExit(f"Cannot reach Ollama to read the digest of {model} ({e}). Is Ollama running?")
    names = {model, model + ":latest"}
    for m in models:
        if m.model in names and m.digest:
            return m.digest.removeprefix("sha256:")[:12]
    raise SystemExit(f"{model} is not in `ollama list`. Pull it first: ollama pull {model}")


def cohort_id(subset_path: Path | str, model: str) -> str:
    """Same subset + same settings + same model weights -> same cohort_id, for every
    configuration (one cohort per model, as in the root code).

    Prompt versions are NOT part of it: Config 3 has its own prompts. Each record
    stores prompt_version, and load_done() refuses to mix versions in one file.
    """
    from prompts import OUTPUT_RESERVE_TOKENS, SAFE_CHARS_PER_TOKEN
    identity = {"subset": Path(subset_path).stem, "model": model, "model_digest": model_digest(model),
                "dataset_version": dataset_version(),
                "options": OPTIONS, "evidence": EVIDENCE_MODE, "backend": BACKEND,
                "fit": [SAFE_CHARS_PER_TOKEN, OUTPUT_RESERVE_TOKENS]}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:8]
    return f"{Path(subset_path).stem}-{digest}"


def results_path(root: Path | str, system: str, model: str, cohort: str) -> Path:
    if system not in SYSTEMS:
        raise ValueError(f"system must be one of {SYSTEMS}, got {system!r}")
    return Path(root) / system / model_dir(model) / f"{cohort}.jsonl"


# ---------------------------------------------------------------- building records

def evidence_from(contexts: list[dict], header_parens: bool = True) -> list[dict]:
    """The evidence the model actually saw (after fit_contexts), one dict per passage.
    This is what HHEM must use as the premise, never the gold answer."""
    def text(c):
        return re.sub(r"^\[([^\]]*)\]", r"(\1)", c["text"], count=1) if header_parens else c["text"]
    return [{"id": c["source_id"], "source_type": c["type"], "text": text(c)} for c in contexts]


def generation_record(output: dict, prompt: str, source_ids: list[str], role: str = "single") -> dict:
    """One LLM call. output: the dict returned by models.generate.

    role: "single" (Config 1), "attempt_1", "attempt_2", ... (Config 2),
          "sentiment" / "technical" / "financial" / "aggregator" (Config 3).
    source_ids: the evidence IDs this call was shown (cited IDs are matched against them).
    """
    parsed = parse_answer(output["answer"])
    parsed["cited_evidence_ids"] = parsed["evidence_ids"]               # as the model wrote them
    parsed["evidence_ids"], parsed["invalid_evidence_ids"] = normalize_evidence_ids(
        parsed["evidence_ids"], source_ids)
    tokens = output.get("prompt_tokens") or 0
    return {
        "role": role,
        "status": "ok",
        "raw_output": output["answer"],
        "parsed_answer": parsed,
        "input_tokens": output.get("prompt_tokens"),
        "output_tokens": output.get("output_tokens"),
        "latency_s": output.get("latency_s"),
        "prompt_chars": len(prompt),
        # Ollama silently truncates prompts that don't fit and reports the truncated
        # token count, so detect truncation via chars per token.
        "truncated": len(prompt) / max(tokens, 1) > MAX_CHARS_PER_TOKEN,
    }


def _common(system: str, model: str, item: dict, cohort: str, prompt_version: str) -> dict:
    return {
        "cohort_id": cohort,
        "system": system,
        "model": model,
        "model_digest": model_digest(model),
        "example_id": item["uuid"],
        "task": item["type"],
        "subtask": item.get("subtask"),
        "question": item["question"],
        "dataset_version": dataset_version(),
        "prompt_version": prompt_version,
        "evidence_mode": EVIDENCE_MODE,
        "backend": BACKEND,
        "gold": gold_answers(item),
        "options": OPTIONS,
    }


def build_record(*, system: str, model: str, item: dict, cohort: str, prompt_version: str,
                 final: dict, generations: list[dict], evidence: list[dict],
                 observed_latency_s: float, extra: dict | None = None) -> dict:
    """One finished question.

    final        the generation whose parsed_answer is the system's answer
    generations  every LLM call made for this question (final included)
    evidence     evidence_from(...) of everything the system was shown
    extra        configuration-specific fields (ctx_info, guard detections, specialists, ...)
    """
    ids = final["parsed_answer"].get("evidence_ids", [])
    return {
        **_common(system, model, item, cohort, prompt_version),
        "status": "ok" if all(g["status"] == "ok" for g in generations) else "error",
        "final": final,
        "generations": generations,
        "evidence": evidence,
        "llm_calls": len(generations),
        "input_tokens": sum(g.get("input_tokens") or 0 for g in generations),
        "output_tokens": sum(g.get("output_tokens") or 0 for g in generations),
        "generation_latency_s": round(sum(g.get("latency_s") or 0 for g in generations), 3),
        "observed_latency_s": round(observed_latency_s, 3),
        "invalid_citations": final["parsed_answer"].get("invalid_evidence_ids", []),
        "malformed_citations": not isinstance(ids, list),
        "truncated": any(g.get("truncated") for g in generations),
        # Fields of the teammate's llama.cpp runner that do not apply here.
        "physical_llm_calls": len(generations),
        "inference_latency_s": None,
        "cache_hits": 0,
        "retrieval_calls": 0,
        **(extra or {}),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def error_record(*, system: str, model: str, item: dict, cohort: str, prompt_version: str,
                 error: Exception, observed_latency_s: float) -> dict:
    """A question that failed (e.g. Ollama crashed). Retried by the next run."""
    return {**_common(system, model, item, cohort, prompt_version),
            "status": "error", "error": f"{type(error).__name__}: {error}",
            "observed_latency_s": round(observed_latency_s, 3),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}


# ---------------------------------------------------------------- reading and writing

def read_records(path: Path) -> list[dict]:
    """All records of a file; the latest record per example_id wins.

    A broken last line (e.g. power loss while writing) is removed; the file is
    first copied to <name>.bak.
    """
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    rows, broken = [], 0
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            broken += 1
    if broken:
        backup = path.with_name(path.name + ".bak")
        backup.write_text("".join(lines), encoding="utf-8")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"Removed {broken} incomplete line(s) from {path} (copy: {backup.name})")
    return list({r["example_id"]: r for r in rows}.values())


def load_done(path: Path, prompt_version: str) -> set[str]:
    """example_ids already answered successfully. Errors are not done (retried).
    Refuses to mix prompt versions or Ollama options in one file."""
    rows = read_records(path)
    versions = {r.get("prompt_version") for r in rows}
    if versions - {prompt_version}:
        raise SystemExit(f"{path} has answers from prompt {sorted(map(str, versions))}, but this run "
                         f"uses {prompt_version}. Use another --out-dir so prompt versions don't mix.")
    settings = {json.dumps(r.get("options"), sort_keys=True) for r in rows}
    if rows and settings != {json.dumps(OPTIONS, sort_keys=True)}:
        raise SystemExit(f"{path} has answers made with different OPTIONS than models.py now has.")
    return {r["example_id"] for r in rows if r["status"] == "ok"}


def append(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()                                   # safe to stop at any time

"""Configuration, JSONL persistence and reproducibility; no work at import time."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import tempfile
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def reserve_numbered_run(root: Path, resume: str | None = None) -> Path:
    """Allocate run_NNNN atomically, or locate one explicitly named existing run.

    Only lists immediate entries in the specific output directory. Concurrent
    launches retry mkdir collisions and cannot claim the same new run directory.
    The launcher separately holds a flock for the duration of an active run.
    """
    root = Path(root).expanduser().resolve()
    shared_roots = {Path(p) for p in ("/", "/home", "/nfs", "/nfs/turbo", "/nfs/locker", "/dept", "/scratch", "/gpfs")}
    if root in shared_roots or (root.parent == Path("/") and root.name.startswith("sw")):
        raise ValueError("Use a specific project output directory, not a shared filesystem root")
    if resume is not None:
        if not re.fullmatch(r"run_\d{4,}", resume):
            raise ValueError("--resume must be a run ID such as run_0001, under the selected --output root")
        path = root / resume
        if path.is_symlink() or not (path / "run.json").is_file():
            raise ValueError(f"No saved numbered run metadata: {path}")
        return path
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(match[1]) for entry in root.iterdir()
               if (match := re.fullmatch(r"run_(\d{4,})", entry.name))]
    number = max(numbers, default=0) + 1
    while True:
        path = root / f"run_{number:04d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def begin_run_attempt(run_dir: Path, request: dict | None, job_id: str, *, system: str = "baseline") -> Path:
    """Start a new attempt while the caller holds the run's exclusive lock.

    Resume restores the saved request. Prior outputs/configs are never removed.
    A previously unclosed attempt is marked interrupted when its lock is free.
    """
    if system not in {"baseline", "multiagent", "all"}:
        raise ValueError(f"Unsupported experiment system: {system}")
    path = run_dir / "run.json"
    now = datetime.now(timezone.utc).isoformat()
    if request is None:
        metadata = json.loads(path.read_text())
        saved_system = metadata.get("system", "baseline")
        if saved_system != system:
            raise ValueError(f"Run {run_dir.name} uses {saved_system}; resume it with the matching launcher")
        if metadata["request"].get("no_cache"):
            raise ValueError("Uncached timing runs recompute answers; start a new numbered run instead of resuming")
        for previous in metadata.get("attempts", []):
            if previous["status"] == "running":
                previous.update(status="interrupted", finished_utc=now,
                                note="Previous attempt ended without closing metadata; exclusive run lock is now free")
    else:
        if path.exists():
            raise ValueError("Refusing to replace existing run metadata")
        metadata = {"schema_version": 1, "run_id": run_dir.name, "system": system,
                    "created_utc": now, "request": request, "attempts": [], "models": {}}
    selection = metadata["request"].get("model", "all")
    if selection not in {"all", "qwen", "phi", "llama"}:
        raise ValueError("Saved run has an unsupported model selection")
    families = ["qwen", "phi", "llama"] if selection == "all" else [selection]
    for family in families:
        metadata["models"].setdefault(family, {"status": "pending"})
    logs = run_dir / "logs"
    logs.mkdir(exist_ok=True)
    numbers = [int(match[1]) for entry in logs.iterdir()
               if (match := re.fullmatch(r"attempt_(\d{4,})", entry.name))]
    attempt = logs / f"attempt_{max(numbers, default=0) + 1:04d}"
    attempt.mkdir()
    for scope in ("shared", *families):
        (attempt / scope).mkdir()
    metadata["attempts"].append({"attempt_id": attempt.name, "status": "running",
                                 "slurm_job_id": job_id, "started_utc": now,
                                 "logs": str(attempt.relative_to(run_dir))})
    metadata.update(status="running", latest_attempt=attempt.name, updated_utc=now)
    write_json(path, metadata)
    return attempt


def finish_run_attempt(run_dir: Path, attempt_id: str, exit_code: int) -> None:
    path = run_dir / "run.json"
    metadata = json.loads(path.read_text())
    state = "completed" if exit_code == 0 else "interrupted" if exit_code in {75, 130, 143} else "failed"
    now = datetime.now(timezone.utc).isoformat()
    attempt = next(a for a in metadata["attempts"] if a["attempt_id"] == attempt_id)
    attempt.update(status=state, exit_code=exit_code, finished_utc=now)
    for record in metadata.get("models", {}).values():
        if record.get("status") == "running":
            record.update(status="interrupted" if state == "interrupted" else "failed")
    metadata.update(status=state, updated_utc=now)
    write_json(path, metadata)


def update_run_model(run_dir: Path, family: str, **fields: Any) -> None:
    """The locked launcher is the sole writer; per-model status stays easy to inspect."""
    path = run_dir / "run.json"
    metadata = json.loads(path.read_text())
    metadata.setdefault("models", {}).setdefault(family, {}).update(fields)
    metadata["updated_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, metadata)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path: str | Path = "config.yaml", seed: int | None = None,
                output: str | None = None) -> dict:
    import yaml
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text())
    for key in ("models", "data", "artifacts"):
        value = os.environ.get("MODEL_ROOT", cfg["paths"][key]) if key == "models" else cfg["paths"][key]
        p = Path(value).expanduser()
        cfg["paths"][key] = str(p if p.is_absolute() else (ROOT / p).resolve())
    if seed is not None:
        cfg["project"]["seed"] = seed
    if output:
        p = Path(output).expanduser()
        cfg["paths"]["artifacts"] = str(p if p.is_absolute() else ROOT / p)
    templates = cfg["models"].get("chat_template_kwargs", {})
    if not isinstance(templates, dict) or any(
            family not in {"qwen", "phi", "llama"} or not isinstance(values, dict)
            for family, values in templates.items()):
        raise ValueError("models.chat_template_kwargs must map model families to dictionaries")
    for values in templates.values():
        if "enable_thinking" in values and not isinstance(values["enable_thinking"], bool):
            raise ValueError("enable_thinking must be a YAML boolean (true or false)")
    if cfg["models"].get("require_gpu", False):
        if not str(cfg["models"]["device"]).startswith("cuda"):
            raise ValueError("models.require_gpu requires models.device: cuda")
        if cfg["models"]["gguf"]["n_gpu_layers"] != -1:
            raise ValueError("models.require_gpu requires models.gguf.n_gpu_layers: -1 (all layers)")
        if not str(cfg["detectors"]["device"]).startswith("cuda"):
            raise ValueError("models.require_gpu requires detectors.device: cuda")
    if cfg["retrieval"]["top_k"] < 1:
        raise ValueError("top_k must be positive")
    max_new_tokens = cfg["generation"]["max_new_tokens"]
    if max_new_tokens != "auto" and (type(max_new_tokens) is not int or max_new_tokens < 1):
        raise ValueError("max_new_tokens must be a positive integer or auto")
    specialist_tokens = cfg.get("experiments", {}).get("specialist_max_new_tokens")
    if specialist_tokens not in (None, "auto") and (type(specialist_tokens) is not int or specialist_tokens < 1):
        raise ValueError("specialist_max_new_tokens must be a positive integer or auto")
    if not 0 <= cfg["detectors"]["hhem_threshold"] <= 1:
        raise ValueError("hhem_threshold must be between 0 and 1")
    if cfg["evaluation"]["bootstrap_samples"] < 1:
        raise ValueError("bootstrap_samples must be positive")
    # All loading is offline except the explicit prepare --download command.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    hf_cache = Path(cfg["paths"]["artifacts"]) / "cache/huggingface"
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache / "hub")
    os.environ["HF_MODULES_CACHE"] = str(hf_cache / "modules")
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(hf_cache / "sentence-transformers")
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    # Do not import torch just to run data preparation or lexical retrieval.


def write_json(path: Path, value: Any) -> None:
    """Replace atomically on the same filesystem, including interrupted writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, default=str, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_jsonl(path: Path, tolerate_partial: bool = False) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if tolerate_partial and i == len(lines) - 1:
                break
            raise ValueError(f"Invalid JSONL: {path}, line {i + 1}") from None
    return rows


def append_jsonl(path: Path, value: dict) -> None:
    """One writer per result file; preserve a torn final line with a newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as stream:
            stream.seek(-1, 2)
            torn = stream.read(1) != b"\n"
        if torn:
            # Drop only an incomplete final record before resuming.
            rows = read_jsonl(path, tolerate_partial=True)
            write_jsonl(path, rows)
    with path.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, default=str, allow_nan=False) + "\n")
        stream.flush()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def parse_answer(text: str) -> dict:
    """Prefer a final JSON object; never score a reasoning-only response as JSON."""
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    decoder = json.JSONDecoder()
    objects = []
    for match in re.finditer(r"\{", clean):
        try:
            obj, _ = decoder.raw_decode(clean[match.start():])
            if isinstance(obj, dict) and "answer" in obj:
                objects.append(obj)
        except json.JSONDecodeError:
            pass
    if objects:
        obj = objects[-1]
        return {"answer": str(obj["answer"]), "explanation": str(obj.get("explanation", "")),
                "evidence_ids": obj.get("evidence_ids", []), "parse_status": "json"}
    # Unclosed reasoning commonly means the generation budget was exhausted.
    if "<think>" in clean and "</think>" not in clean:
        return {"answer": "", "explanation": "", "evidence_ids": [], "parse_status": "unfinished_reasoning"}
    return {"answer": clean, "explanation": "", "evidence_ids": [], "parse_status": "plain_text"}


def financial_number(value: Any) -> tuple[float, str] | None:
    """Parse ONE scalar only, retaining unit dimension; reject prose and ranges.

    Percentages become fractions (5% -> .05); bare .05 stays dimensionless.
    Currency symbols/codes preserve currencies; millions/billions use base units.
    """
    if isinstance(value, bool):
        return None
    text = str(value).strip().lower().replace("−", "-")
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    match = re.fullmatch(r"(?:(usd|eur|gbp|\$|€|£)\s*)?"
                         r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)"
                         r"\s*(thousand|million|billion|trillion|k|m|bn|b)?"
                         r"\s*(%|percent|percentage points|usd|eur|gbp|dollars|shares|times|x)?", text)
    if not match:
        return None
    currency, number, scale, suffix = match.groups()
    result = float(number.replace(",", ""))
    result *= {None: 1, "k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6,
               "b": 1e9, "bn": 1e9, "billion": 1e9, "trillion": 1e12}[scale]
    if negative:
        result = -abs(result)
    unit = {"$": "usd", "€": "eur", "£": "gbp"}.get(currency, currency)
    if suffix in {"%", "percent", "percentage points"}:
        if currency:
            return None
        result /= 100
        unit = "percentage_points" if suffix == "percentage points" else "percent"
    elif suffix:
        suffix = {"dollars": "usd", "times": "ratio", "x": "ratio"}.get(suffix, suffix)
        if unit and unit != suffix:
            return None
        unit = suffix
    return result, unit or "number"


def manifest(cfg: dict, extra: dict) -> dict:
    from importlib.metadata import PackageNotFoundError, version
    packages = {}
    for name in ("numpy", "torch", "transformers", "llama-cpp-python",
                 "sentence-transformers", "scikit-learn", "faiss-cpu"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    # Hash only project source/config, not external multi-GB checkpoint files.
    code = {p.name: file_hash(p) for p in ROOT.glob("*.py")}
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
            "python_version": platform.python_version(), "python_executable": sys.executable,
            "packages": packages, "code_hash": stable_hash(code), "sources": code, **extra}

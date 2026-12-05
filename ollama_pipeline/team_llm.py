"""
Generation through the root code's LocalLLM (llama-server), for run_guard.py retries.

Retries of the root pipeline's Config 1 answers must come from the same generation code,
model file, chat template and settings as Config 1 itself. This module loads the root
models.py and utils.py (the repository root, one folder up) and calls LocalLLM exactly as
systems.ResearchSystems.generate does.

The root models.py is loaded under the alias `team_models`, so it never clashes with this
folder's own models.py (the Ollama backend). Its own `from utils import ...` resolves to the
root utils.py, because this folder has no utils.py.

On Windows, LocalGGUFServer.close is replaced (see _close_on_windows); nothing else in the
root code is changed.

    gen = TeamGenerator("path/to/run_config.yaml", "qwen")
    out = gen.generate(prompt, system_prompt, settings)   # the root code's generation dict
    gen.close()
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _root_module(name: str):
    """Load <repository root>/<name>.py once, as team_<name>."""
    alias = f"team_{name}"
    if alias in sys.modules:
        return sys.modules[alias]
    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))      # appended: this folder's modules keep priority
    spec = importlib.util.spec_from_file_location(alias, REPO_ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    if name == "models" and os.name == "nt":
        module.LocalGGUFServer.close = _close_on_windows
    return module


def _close_on_windows(self) -> None:
    """Windows replacement for LocalGGUFServer.close: the root version stops llama-server with
    os.killpg, which exists only on POSIX, so on Windows the server would keep running."""
    process, self.process = self.process, None
    try:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    finally:
        if self.log_stream is not None:
            self.log_stream.close()


class TeamGenerator:
    """The root code's LocalLLM for one model family, without its generation cache."""

    def __init__(self, config_path: str | Path, family: str):
        models = _root_module("models")
        utils = sys.modules["utils"]                # the root utils.py, imported by models.py
        self.cfg = utils.load_config(Path(config_path).resolve())
        self.family = family
        self.checkpoint = models.resolve_checkpoint(self.cfg, family)
        self.llm = models.LocalLLM(self.checkpoint, self.cfg, cache=False)

    @property
    def template_kwargs(self) -> dict:
        return dict(self.llm.template_kwargs)

    def identity(self) -> dict:
        return {"kind": "root LocalLLM", "family": self.family,
                "checkpoint": Path(self.checkpoint["path"]).name,
                "backend": self.llm.backend_info.get("kind")}

    def generate(self, prompt: str, system_prompt: str | None, settings: dict) -> dict:
        """settings: the `settings` dict stored with the Config 1 generation."""
        return self.llm.generate(prompt, system_prompt=system_prompt,
                                 max_new_tokens=settings["max_new_tokens"],
                                 temperature=settings["temperature"], seed=settings["seed"])

    def close(self) -> None:
        self.llm.close()

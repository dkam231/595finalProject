"""LettuceDetect correction and separate HHEM evaluation; local checkpoints only."""
from __future__ import annotations

import time
from pathlib import Path


def detector_path(cfg: dict, name: str) -> str | None:
    from models import discover_checkpoints
    configured = cfg["detectors"].get(name + "_path")
    if configured:
        path = Path(configured).expanduser()
        path = path if path.is_absolute() else Path(cfg["paths"]["models"]) / path
        if not path.is_dir():
            raise FileNotFoundError(f"Configured {name} checkpoint missing: {path}")
        return str(path)
    if not Path(cfg["paths"]["models"]).is_dir():
        return None
    candidates = [m for m in discover_checkpoints(cfg["paths"]["models"],
                                                  cfg["models"]["discovery_depth"])
                  if m["role"] == name and m["backend"] == "hf"]
    if len(candidates) > 1:
        raise ValueError(f"Multiple {name} checkpoints found; set detectors.{name}_path")
    return candidates[0]["path"] if candidates else None


class LettuceDetector:
    """Use upstream token-classifier formatting and span decoding, not a causal LLM."""
    def __init__(self, cfg: dict):
        self.cfg, self.model = cfg, None
        self.path = detector_path(cfg, "lettuce")

    def detect(self, question: str, answer: str, documents: list[dict]) -> dict:
        started = time.perf_counter()
        output = {"detector": "lettuce", "checkpoint": self.path, "spans": [],
                  "trigger": None, "threshold": self.cfg["guard"]["span_threshold"]}
        try:
            if not self.path:
                return {**output, "status": "unavailable", "error": "No local LettuceDetect checkpoint",
                        "latency_s": time.perf_counter() - started}
            if not documents or not answer.strip():
                return {**output, "status": "unscorable", "error": "Missing evidence or answer",
                        "latency_s": time.perf_counter() - started}
            if self.model is None:
                from lettucedetect.detectors.transformer import TransformerDetector
                self.model = TransformerDetector(model_path=self.path,
                    max_length=self.cfg["detectors"]["max_length"],
                    device=self.cfg["detectors"]["device"], local_files_only=True,
                    trust_remote_code=self.cfg["detectors"]["trust_local_code"])
            spans = self.model.predict(context=[d["text"] for d in documents], question=question,
                                       answer=answer, output_format="spans")
            spans = [s for s in spans if s["confidence"] >= output["threshold"]]
            output.update(status="ok", spans=spans, trigger=bool(spans),
                          max_span_score=max((s["confidence"] for s in spans), default=None))
        except Exception as exc:
            output.update(status="error", error=f"{type(exc).__name__}: {exc}")
        output["latency_s"] = time.perf_counter() - started
        return output

    def close(self) -> None:
        self.model = None


class HHEMDetector:
    """Official model.predict([(premise, hypothesis)]) yields consistency scores.

    Applied only after experiment generation. Missing models/errors are null
    measurements, never inferred hallucinations or successful evaluations.
    """
    def __init__(self, cfg: dict):
        self.cfg, self.model = cfg, None
        self.path = detector_path(cfg, "hhem")

    def score(self, premise: str, hypothesis: str) -> dict:
        started = time.perf_counter()
        output = {"detector": "hhem-2.1-open", "checkpoint": self.path,
                  "consistency_score": None, "unsupported": None,
                  "threshold": self.cfg["detectors"]["hhem_threshold"]}
        try:
            if not self.path:
                return {**output, "status": "unavailable", "latency_s": 0.0}
            if not premise.strip() or not hypothesis.strip():
                return {**output, "status": "unscorable", "latency_s": 0.0}
            if not self.cfg["detectors"]["trust_local_code"]:
                raise ValueError("HHEM custom local code disabled. Review checkpoint Python, then set "
                                 "detectors.trust_local_code: true; no network code will be fetched.")
            if self.model is None:
                from transformers import AutoConfig, AutoModelForSequenceClassification
                config = AutoConfig.from_pretrained(self.path, local_files_only=True, trust_remote_code=True)
                foundation = self.cfg["detectors"].get("hhem_foundation_path")
                if foundation:
                    foundation = Path(foundation).expanduser()
                    if not foundation.is_absolute():
                        foundation = Path(self.cfg["paths"]["models"]) / foundation
                    if not (foundation / "config.json").exists():
                        raise FileNotFoundError(f"Missing HHEM foundation config/tokenizer: {foundation}")
                    # Override in memory only: upstream constructor reads config.foundation.
                    config.foundation = str(foundation.resolve())
                elif not Path(str(getattr(config, "foundation", ""))).is_absolute():
                    raise ValueError("Set detectors.hhem_foundation_path to a local Flan-T5 config/tokenizer "
                                     "directory (see README); HHEM's upstream code otherwise references a Hub ID.")
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.path, config=config, local_files_only=True, trust_remote_code=True).to(
                        self.cfg["detectors"]["device"]).eval()
            import torch
            with torch.inference_mode():
                score = float(self.model.predict([(premise, hypothesis)])[0])
            if not 0 <= score <= 1:
                raise ValueError("HHEM returned a nonfinite or out-of-range consistency score")
            output.update(status="ok", consistency_score=score, unsupported=score < output["threshold"])
        except Exception as exc:
            output.update(status="error", error=f"{type(exc).__name__}: {exc}")
        output["latency_s"] = time.perf_counter() - started
        return output

    def close(self) -> None:
        self.model = None

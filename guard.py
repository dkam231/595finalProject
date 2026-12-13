"""C2: C1's answer checked by LettuceDetect, with re-prompting (port of the teammate's C2 v3).

Ported from the ollama-pipeline branch (ollama_pipeline/run_guard.py, guard.py, normalize.py, calc_check.py and
prompts.py), with their settings for the final version, v3 (`--detect-scope answer --calc-check --format-check`):

  attempt 1   C1's final answer, unchanged (in a run it replays from the generation cache).
  skipped     no check when C1 offers no completed model answer (status not ok, or cut off at the token limit)
              or when retrieval packed no evidence.
  format      an answer in which the graders' extractor (grading.extract_final_assertion) finds no final answer
              is retried with a format prompt (f1) instead of being checked.
  abstention  an answer the graders read as an abstention (grading._ABSTAIN) makes no claim and passes unchecked.
  detect      LettuceDetect (lettucedect-base-modernbert-en-v1, min confidence 0.5) checks the answer field
              against the evidence exactly as the prompt showed it, after numbers and dates are written in one
              canonical form on both sides (n2).
  calc check  a flagged span is cleared when every number in it is in the evidence or question, or computed by
              the answer from such numbers (k1).
  retry       a flagged answer is re-prompted with the prompt that produced it, the previous answer, the
              unsupported spans and one instruction (e1), at most twice.
  final       the first retry that passes. A retry cut off at the token limit, one that broke the JSON format
              attempt 1 kept, one with no answer the graders can read, or one too long for the detector does
              not pass. If no retry passes, attempt 1 stays.

Only the detector's copies of the texts are normalized; prompts and saved answers are never changed.
"""
from __future__ import annotations

import bisect
import json
import math
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

from grading import _ABSTAIN, extract_final_assertion
from retrieval import format_evidence

GUARD_VERSION = "v3"
NORMALIZE_VERSION = "n2"
CALC_CHECK_VERSION = "k1"
EXTERNAL_REPROMPT_VERSION = "e1"
FORMAT_REPROMPT_VERSION = "f1"
DETECTOR_MODEL = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
MAX_LENGTH = 4096            # ModernBERT detector input limit (tokens)
DEFAULTS = {"min_confidence": 0.5, "max_retries": 2}
TOO_LONG = "Sequence to truncate too short"     # LettuceDetect's tokenizer: the answer alone is too long


# ------------------------------------------------------------------------ normalization (n2)
# Numbers and dates in one canonical form before detection, so "$683 million" matches "683000000" and
# "June 30, 2022" matches "2022-06-30". Applied to the evidence, the question and the answer alike.

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MONTH_RE = r"(January|February|March|April|May|June|July|August|September|October|November|December|" \
            r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?"
_SCALE_WORDS = {"thousand": 10**3, "million": 10**6, "mln": 10**6, "mn": 10**6,
                "billion": 10**9, "bln": 10**9, "bn": 10**9, "trillion": 10**12, "tn": 10**12}
_DATE_MDY = re.compile(rf"\b{_MONTH_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
_DATE_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH_RE},?\s+(\d{{4}})\b", re.I)
_THOUSANDS = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+)(?=\.\d|\b|[KMB]\b)")
_CURRENCY = re.compile(r"(?:US\$|\$|€|£)\s?(?=\d)")
_SCALED = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s?(" + "|".join(sorted(_SCALE_WORDS, key=len, reverse=True))
                     + r")\b", re.I)
_SUFFIXES = {"K": 10**3, "M": 10**6, "B": 10**9}
_SUFFIXED = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)([KMB])\b")
_ZERO_DECIMALS = re.compile(r"(?<![\d.])(\d+)\.0+(?![\d.])")


def _iso(year: str, month: str, day: str) -> str:
    m = _MONTHS[month.lower().rstrip(".")]
    d = int(day)
    return f"{int(year):04d}-{m:02d}-{d:02d}" if 1 <= d <= 31 else f"{month} {day} {year}"


def _scaled(match: re.Match) -> str:
    unit = match.group(2)
    try:
        value = Decimal(match.group(1)) * (_SUFFIXES[unit] if unit in _SUFFIXES else _SCALE_WORDS[unit.lower()])
    except InvalidOperation:
        return match.group(0)
    value = value.normalize()
    return f"{value:f}".rstrip("0").rstrip(".") if "." in f"{value:f}" else f"{value:f}"


def normalize(text: str) -> str:
    """Canonical numbers and dates: no thousands separators or currency symbols, scale words and K/M/B
    multiplied out, trailing zero decimals removed, full dates as ISO."""
    if not text:
        return text
    text = _DATE_MDY.sub(lambda m: _iso(m.group(3), m.group(1), m.group(2)), text)
    text = _DATE_DMY.sub(lambda m: _iso(m.group(3), m.group(2), m.group(1)), text)
    text = _THOUSANDS.sub(lambda m: m.group(1).replace(",", ""), text)
    text = _CURRENCY.sub("", text)
    text = _SCALED.sub(_scaled, text)
    text = _SUFFIXED.sub(_scaled, text)
    return _ZERO_DECIMALS.sub(r"\1", text)


# ------------------------------------------------------------------------ calculation check (k1)
# A flagged span is cleared if every number it overlaps is verified: in the evidence or the question (as written,
# rounded, truncated, or in thousands / millions / billions), computed from verified numbers the answer writes just
# before it (+, -, *, /, (a-b)/b, sums and means of 2-6 consecutive numbers, each also as a percentage), or a
# repeat of a verified value. Spans without numbers stay flagged.

_DATE = re.compile(r"(?<![\w-])\d{4}-\d{2}-\d{2}(?![\w-])")
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
_SENTENCE = re.compile(r"(?<!\d)\.(?!\d)|[;\n]|\.(?=\s)")
_PERCENT = re.compile(r"\s?(?:%|percent\b)")
SCALES = (1e3, 1e6, 1e9)
CONSTANTS = {float(c) for c in (*range(1, 13), 100, 1000)}
MAX_WINDOW = 6


def numbers(text: str) -> list[dict]:
    """Every number and ISO date in text: {start, end, raw, value (None for a date), decimals, percent}."""
    out, taken = [], []
    for m in _DATE.finditer(text):
        out.append({"start": m.start(), "end": m.end(), "raw": m.group(), "value": None, "decimals": 0,
                    "percent": False})
        taken.append((m.start(), m.end()))
    for m in _NUM.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        raw = m.group()
        out.append({"start": m.start(), "end": m.end(), "raw": raw, "value": float(raw),
                    "decimals": len(raw.split(".")[1]) if "." in raw else 0,
                    "percent": bool(_PERCENT.match(text, m.end()))})
    return sorted(out, key=lambda t: t["start"])


def sentence_ids(text: str, tokens: list[dict]) -> list[int]:
    cuts = [m.start() for m in _SENTENCE.finditer(text)]
    return [bisect.bisect_right(cuts, t["start"]) for t in tokens]


def interval(x: float, decimals: int) -> tuple[float, float]:
    """Values that x stands for: rounded to its decimals, or (with decimals) truncated."""
    half = 0.5 * 10 ** -decimals
    lo, hi = x - half, x + half
    if decimals:
        step = 10 ** -decimals
        lo, hi = (min(lo, x), max(hi, x + step)) if x >= 0 else (min(lo, x - step), max(hi, x))
    eps = 1e-9 * max(1.0, abs(x))
    return lo - eps, hi + eps


def stands_for(tok: dict, v: float) -> bool:
    lo, hi = interval(tok["value"], tok["decimals"])
    return lo <= v <= hi or (tok["percent"] and lo <= v * 100 <= hi)


class Grounding:
    """The numbers and dates of the evidence and the question."""

    def __init__(self, texts: list[str]):
        values, self.dates = [], set()
        for text in texts:
            for t in numbers(text):
                if t["value"] is None:
                    self.dates.add(t["raw"])
                    values.append(float(t["raw"][:4]))         # a year on its own is grounded too
                else:
                    values.append(t["value"])
        self.values = sorted(set(values))

    def _any_in(self, lo: float, hi: float) -> bool:
        i = bisect.bisect_left(self.values, lo)
        return i < len(self.values) and self.values[i] <= hi

    def contains(self, tok: dict) -> bool:
        if tok["value"] is None:
            return tok["raw"] in self.dates
        lo, hi = interval(tok["value"], tok["decimals"])
        if self._any_in(lo, hi):
            return True
        if abs(tok["value"]) >= 1:
            for s in SCALES:                                       # "28,829" (million) for 28829000000
                if self._any_in(lo * s, hi * s):
                    return True
        return False


def _results(a: float, b: float) -> list[float]:
    out = [a + b, a - b, b - a, a * b]
    if b:
        out += [a / b, (a - b) / b]
    if a:
        out += [b / a, (b - a) / a]
    return out


def computed(tok: dict, operands: list[float]) -> bool:
    """tok is the result of arithmetic on the operands (written before it, in order)."""
    if tok["value"] is None:
        return False
    n = len(operands)
    for i in range(n):
        for j in range(i + 1, n):
            if any(stands_for(tok, v) for v in _results(operands[i], operands[j]) if math.isfinite(v)):
                return True
    for end in (n, n - 1):                                     # n - 1: skip a divisor written last
        for k in range(2, min(MAX_WINDOW, end) + 1):
            window = operands[end - k:end]
            if stands_for(tok, sum(window)) or stands_for(tok, sum(window) / k):
                return True
    return False


def verify(answer: str, grounding: Grounding) -> list[dict]:
    """The answer's numbers, each with verified (bool) and how ('grounded', 'computed', 'repeated')."""
    tokens = numbers(answer)
    sents = sentence_ids(answer, tokens)
    for t in tokens:
        t["how"] = "grounded" if grounding.contains(t) else None
    for _ in range(3):                                            # results can feed later results
        changed = False
        verified_values = {t["value"] for t in tokens if t["how"] and t["value"] is not None}
        for i, t in enumerate(tokens):
            if t["how"]:
                continue
            ops = [u["value"] for u, s in zip(tokens[:i], sents[:i])
                   if sents[i] - 1 <= s <= sents[i] and u["value"] is not None
                   and (u["how"] or u["value"] in CONSTANTS)]
            if computed(t, ops):
                t["how"], changed = "computed", True
            elif t["value"] is not None and t["value"] in verified_values:
                t["how"], changed = "repeated", True
        if not changed:
            break
    for t in tokens:
        t["verified"] = t["how"] is not None
    return tokens


def clear_spans(answer: str, spans: list[dict], grounding: Grounding) -> tuple[list[dict], list[dict]]:
    """(spans that remain flagged, spans cleared). Spans are LettuceDetect's, with start/end in answer."""
    tokens = verify(answer, grounding)
    keep, cleared = [], []
    for s in spans:
        start, end = s.get("start"), s.get("end")
        if start is None or end is None:
            i = answer.find(s.get("text") or "\0")
            start, end = (i, i + len(s.get("text") or "")) if i >= 0 else (0, 0)
        inside = [t for t in tokens if t["start"] < end and t["end"] > start]
        if inside and all(t["verified"] for t in inside):
            cleared.append({**s, "numbers": [t["raw"] for t in inside], "how": [t["how"] for t in inside]})
        else:
            keep.append({**s, "unverified": [t["raw"] for t in inside if not t["verified"]]})
    return keep, cleared


# ------------------------------------------------------------------------ retry prompts (e1, f1)

EXTERNAL_RETRY_INSTRUCTION = (
    "Answer again using only the evidence above. Fix or remove the unsupported parts of your "
    "previous answer; do not repeat an unsupported claim in other words. If the evidence is "
    "insufficient, say insufficient evidence.\nReturn the final JSON answer.")
FORMAT_PROBLEM = (
    'Your previous answer could not be read. Return one JSON object with the keys "answer", '
    '"explanation" and "evidence_ids". "answer" must be one quoted string or one plain number, for '
    'example "answer": "Nvidia", "answer": 1406200000 or "answer": "Insufficient evidence". Do not '
    'put an object, a list or a formula in "answer": compute the value, and write several values '
    'in one string. "explanation" must be a quoted string.')
FORMAT_RETRY_INSTRUCTION = "Answer again using only the evidence above.\nReturn the final JSON answer."


def guard_feedback(previous: dict, detection: dict) -> str:
    """The previous answer and the parts of it the detector found unsupported."""
    parsed = previous.get("parsed_answer") or {}
    if parsed.get("parse_status") == "json":
        prev = json.dumps({"explanation": parsed.get("explanation", ""), "answer": parsed.get("answer", "")},
                          ensure_ascii=False)
    else:
        prev = (previous.get("text") or "").strip()[:2000] or "(empty)"
    spans = [s["text"].strip() for s in detection.get("spans", []) if s.get("text", "").strip()]
    if spans:
        listed = "\n".join(f'- "{t}"' for t in dict.fromkeys(spans))       # unique, in order
        problem = f"These parts of your previous answer are not supported by the evidence:\n{listed}"
    else:
        problem = "Your previous answer was empty or not in the required JSON format."
    return f"Your previous answer:\n{prev}\n\n{problem}"


def reprompt(prompt: str, previous: dict, detection: dict) -> str:
    """The retry prompt: the prompt that produced attempt 1, then the feedback (e1) or the format request (f1)."""
    if detection.get("format_error"):
        prev = (previous.get("text") or "").strip()[:2000] or "(empty)"
        return f"{prompt}\n\nYour previous answer:\n{prev}\n\n{FORMAT_PROBLEM}\n\n{FORMAT_RETRY_INSTRUCTION}"
    return f"{prompt}\n\n{guard_feedback(previous, detection)}\n\n{EXTERNAL_RETRY_INSTRUCTION}"


# ------------------------------------------------------------------------ detector

class LettuceDetector:
    """LettuceDetect's transformer detector from a local checkpoint, loaded on first use.

    device defaults to "cpu": on the cluster's GPUs (exclusive-process mode) the llama-server backend already holds
    the GPU, so a CUDA context in this process fails ("CUDA-capable device(s) is/are busy or unavailable"; the first
    sweep, sweep-full-7wTn44rF, lost every checked C2 answer to it). On CPU it uses the threads this job may run on.
    """

    def __init__(self, path: str, device: str = "cpu"):
        self.path, self.device = path, device
        self._detector = None

    def _load(self):
        if self._detector is None:
            from lettucedetect.models.inference import HallucinationDetector
            if self.device == "cpu":
                import os
                import torch
                torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
            self._detector = HallucinationDetector(method="transformer", model_path=self.path, max_length=MAX_LENGTH,
                                                   device=self.device)
            # The first prediction initialises the device; keep it out of the timed calls.
            self._detector.predict(context=["Warm-up."], question="Warm-up?", answer="Warm-up.", output_format="spans")
        return self._detector

    def __call__(self, passages: list[str], question: str, answer: str, min_confidence: float) -> dict:
        """Spans of the answer the evidence does not support, on normalized copies of every text."""
        passages = [normalize(p) for p in passages]
        question, answer = normalize(question), normalize(answer)
        if not answer.strip():
            return {"spans": [], "latency_s": 0.0, "checked_answer": answer}
        detector = self._load()
        started = time.perf_counter()
        spans = detector.predict(context=passages, question=question, answer=answer, output_format="spans",
                                 min_confidence=min_confidence)
        return {"spans": spans, "latency_s": round(time.perf_counter() - started, 3), "checked_answer": answer}


# ------------------------------------------------------------------------ guard

def evidence_passages(documents: list[dict]) -> list[str]:
    """One passage per document, exactly as the prompt shows it."""
    return [format_evidence([d]) for d in documents]


def skip_reason(final: dict, documents: list[dict]) -> str | None:
    """Why C1 offers nothing to check, or None."""
    if final.get("status") != "ok":
        return f"attempt_1_status_{final.get('status')}"
    parsed = final.get("parsed_answer") or {}
    if final.get("finish_reason") == "length" or parsed.get("parse_status") == "unfinished_reasoning":
        return "truncated_attempt_1"
    if not documents:
        return "no_evidence"
    return None


def detect(detector: Callable, passages: list[str], question: str, gen: dict, min_confidence: float) -> dict:
    """v3: a format error when the graders read no answer; an abstention passes unchecked; otherwise LettuceDetect on
    the answer field, with the calculation check clearing spans whose numbers the answer accounts for."""
    parsed = gen.get("parsed_answer") or {}
    assertion = extract_final_assertion(gen.get("text"))[0]
    if assertion is None:
        return {"format_error": True, "flagged": False, "spans": [], "latency_s": 0.0, "needs_retry": True}
    target = assertion if parsed.get("parse_status") != "json" else str(parsed.get("answer", "")).strip()
    if target and _ABSTAIN.match(assertion):
        return {"abstention": True, "flagged": False, "spans": [], "latency_s": 0.0, "needs_retry": False}
    d = detector(passages, question, target, min_confidence)
    d["detector_flagged"] = bool(d["spans"])
    if d["spans"]:
        claim = normalize(f"{parsed.get('answer', '')} {parsed.get('explanation', '')}".strip())
        checked = d.get("checked_answer", normalize(target))
        text = claim if claim.startswith(checked) else checked     # operands may come from the explanation
        grounding = Grounding([normalize(p) for p in passages] + [normalize(question)])
        d["spans"], d["cleared_spans"] = clear_spans(text, d["spans"], grounding)
    d["flagged"] = bool(d["spans"])
    d["empty_answer"] = not target.strip()
    d["needs_retry"] = d["flagged"] or d["empty_answer"]
    return d


def invalid_retry(gen: dict, first: dict) -> str | None:
    """Why a retry cannot replace attempt 1 even when the detector finds nothing."""
    if gen.get("status") != "ok":
        return f"status_{gen.get('status')}"
    if gen.get("finish_reason") == "length":
        return "truncated"
    status = lambda g: (g.get("parsed_answer") or {}).get("parse_status")  # noqa: E731
    if status(gen) != "json" and status(first) == "json":
        return "not_json"
    if extract_final_assertion(gen.get("text"))[0] is None:
        return "no_final_answer"
    return None


def guard_answer(first: dict, documents: list[dict], question: str, generate: Callable[[str], dict],
                 detector: Callable, settings: dict | None = None) -> tuple[dict, list[dict], dict]:
    """(final generation, retry generations, guard record) for C1's final generation `first`.

    generate(prompt) makes one call with attempt 1's system prompt and settings (ResearchSystems.generate_final).
    """
    settings = {**DEFAULTS, **(settings or {})}
    min_confidence, max_retries = float(settings["min_confidence"]), int(settings["max_retries"])
    record = {"version": GUARD_VERSION, "detector": DETECTOR_MODEL, "min_confidence": min_confidence,
              "max_retries": max_retries, "normalize": NORMALIZE_VERSION, "calc_check": CALC_CHECK_VERSION,
              "reprompt": EXTERNAL_REPROMPT_VERSION, "format_reprompt": FORMAT_REPROMPT_VERSION,
              "final_policy": "passing_retry_else_first"}
    reason = skip_reason(first, documents)
    if reason:
        return first, [], {**record, "skipped": reason, "attempts": 1, "final_attempt": 1, "retried": False,
                           "answer_changed": False, "detections": [], "stop_reason": "skipped"}
    passages = evidence_passages(documents)
    detections = [detect(detector, passages, question, first, min_confidence)]
    attempts, invalid, failed = [first], [None], False
    while (detections[-1]["needs_retry"] or invalid[-1]) and len(attempts) <= max_retries:
        prompt = reprompt(first.get("prompt", ""), attempts[-1], detections[-1])
        gen = generate(prompt)
        bad = invalid_retry(gen, first)
        if gen.get("status") != "ok":               # e.g. the prompt no longer fits the context: stop retrying
            attempts.append(gen)
            detections.append({"flagged": None, "spans": [], "latency_s": 0.0, "needs_retry": True})
            invalid.append(bad)
            failed = True
            break
        try:
            d = detect(detector, passages, question, gen, min_confidence)
        except Exception as exc:                    # a retry stuck in a loop is longer than the detector's input
            if TOO_LONG not in str(exc):
                raise
            d = {"flagged": None, "spans": [], "latency_s": 0.0, "needs_retry": True, "too_long": True}
            bad = bad or "too_long_to_check"
        attempts.append(gen)
        detections.append(d)
        invalid.append(bad)
    passed = len(attempts) > 1 and not detections[-1]["needs_retry"] and not invalid[-1]
    final_index = len(attempts) - 1 if passed else 0
    summary = [{k: d.get(k) for k in ("flagged", "detector_flagged", "format_error", "abstention", "empty_answer",
                                      "too_long", "needs_retry", "latency_s")} |
               {"spans": [s.get("text") for s in d.get("spans", [])],
                "cleared_spans": [s.get("text") for s in d.get("cleared_spans", [])],
                "invalid_retry": bad} for d, bad in zip(detections, invalid)]
    return attempts[final_index], attempts[1:], {
        **record, "skipped": None, "attempts": len(attempts), "final_attempt": final_index + 1,
        "retried": len(attempts) > 1, "answer_changed": final_index > 0,
        "flagged_first": detections[0]["needs_retry"], "format_error_first": bool(detections[0].get("format_error")),
        "abstention_first": bool(detections[0].get("abstention")),
        "flagged_final": detections[final_index]["needs_retry"],
        "invalid_retries": sum(bool(b) for b in invalid[1:]),
        "stop_reason": ("passed" if passed else "retry_failed" if failed else
                        "max_retries" if len(attempts) > 1 else "not_flagged"),
        "detection_latency_s": round(sum(d.get("latency_s") or 0 for d in detections), 3),
        "original_answer": (first.get("parsed_answer") or {}).get("answer"),
        "detections": summary}

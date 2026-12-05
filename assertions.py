"""Extract and verify final assertions against benchmark references."""
from __future__ import annotations

import json
import math
import re

from utils import financial_number


def boxed_answers(text: str) -> list[str]:
    answers = []
    for start in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        for token in re.finditer(r"\\[{}]|[{}]", text[start.end():]):
            depth += {"{": 1, "}": -1}.get(token[0], 0)
            if depth == 0:
                answers.append(text[start.end():start.end() + token.start()])
                break
    return answers


def unwrap_answer(text: str) -> str:
    text = text.strip()
    opening = re.match(r"\\boxed\s*\{", text)
    if opening:
        boxes = boxed_answers(text)
        if boxes and opening.end() + len(boxes[0]) + 1 == len(text):
            text = boxes[0].strip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if text.startswith(left) and text.endswith(right) and len(text) > len(left + right):
            return text[len(left):-len(right)].strip()
    return text


def json_answers(text: str, *, require_closed: bool = False) -> tuple[list, bool]:
    decoder = json.JSONDecoder()
    answers, end = [], 0
    for opening in re.finditer(r"\{", text):
        if opening.start() < end:
            continue
        try:
            obj, end = decoder.raw_decode(text, opening.start())
        except json.JSONDecodeError:
            if require_closed and re.match(r'\s*"', text[opening.end():]):
                return [], False
            continue
        if "answer" in obj:
            answers.append(obj["answer"])
    return answers, True


def extract_assertion(final: dict, *, require_closed: bool = False) -> tuple[str | None, str]:
    text = final.get("text")
    if text is None:
        parsed = final.get("parsed_answer", {})
        if not require_closed and parsed.get("parse_status") == "json":
            answer = unwrap_answer(parsed.get("answer") or "")
            return answer or None, "json"
        return None, "missing_final_answer"

    text = text.rsplit("</think>", 1)[-1]
    if "<think>" in text:
        return None, "unfinished_reasoning"
    answers, closed = json_answers(text, require_closed=require_closed)
    if not closed:
        return None, "incomplete_json"
    if answers:
        value = answers[-1]
        if value is None:
            return None, "json"
        answer = (json.dumps(value, sort_keys=True, ensure_ascii=False) if isinstance(value, (list, dict))
                  else unwrap_answer(str(value)))
        return answer or None, "json"
    # JSON is the native format. Try these markers in order for free-form responses.
    candidates = (
        ("explicit", re.findall(r"(?im)^[ \t]*FINAL_ANSWER:[ \t]*([^\r\n]+)(?=([\r\n]|$))", text)),
        ("boxed", [(answer, True) for answer in boxed_answers(text)]),
        ("numeric_marker", re.findall(r"####[ \t]*([^\r\n]+)(?=([\r\n]|$))", text)),
    )
    for mode, matches in candidates:
        if matches:
            value, closed = matches[-1]
            answer = unwrap_answer(value)
            if require_closed and not closed and answer == value.strip():
                return None, "incomplete_answer_marker"
            return answer or None, mode
    return None, "missing_final_answer"


def is_math_expression(text: str) -> bool:
    """Keep symbolic verification on full expressions, with no extraction from prose."""
    operators_removed = re.sub(r"\\(?:dfrac|tfrac|frac|sqrt|times|cdot|div|left|right)(?![A-Za-z])", "", text)
    return bool(re.fullmatch(r"[\d\s.+*/^{}()\[\]×÷−-]+", operators_removed)
                and re.search(r"\d", operators_removed))


def verify_math(prediction: str, reference: str) -> tuple[bool | None, str | None]:
    try:
        from math_verify import LatexExtractionConfig, parse, verify
        from math_verify.errors import TimeoutException
    except Exception as error:
        return None, f"math_verify_unavailable: {type(error).__name__}: {error}"

    try:
        options = {"extraction_config": [LatexExtractionConfig()], "fallback_mode": "no_fallback",
                   "parsing_timeout": 3, "raise_on_error": True}
        gold = parse(f"${reference}$", **options)
        answer = parse(f"${prediction}$", **options)
        if not gold or not answer:
            return None, "unsupported_expression"
        return bool(verify(gold, answer, timeout_seconds=3, raise_on_error=True)), None
    except TimeoutException:
        return None, "math_verify_timeout"
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def scalar_equivalent(prediction: str, reference: str) -> bool | None:
    pred, target = financial_number(prediction), financial_number(reference)
    if pred and target:
        return pred[1] == target[1] and math.isclose(pred[0], target[0], rel_tol=1e-12, abs_tol=0)
    return None

"""Calculator step (experiments.calculator): the model writes formulas with its numbers, Python computes them.

The failure analysis of aggdirect-full-Db7xrzM5 found a wrong step in about 60% of the Phi and Llama answers
that show their arithmetic (25% for Qwen), and those answers were right about half as often. With the
calculator, a first call either answers directly (no arithmetic needed) or returns only the expressions it needs;
this module evaluates them exactly, and a second call answers with the results in front of it.

Expressions are parsed with ast and evaluated by walking an allowlist of nodes (numbers, + - * / ** and unary
minus, parentheses, lists, and the functions in FUNCTIONS); nothing is passed to eval().
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
import statistics

MAX_EXPRESSIONS = 12
MAX_EXPRESSION_CHARS = 400

FUNCTIONS = {
    "abs": abs, "min": lambda *a: min(_flat(a)), "max": lambda *a: max(_flat(a)), "round": round, "sqrt": math.sqrt,
    "sum": lambda *a: sum(_flat(a)), "avg": lambda *a: statistics.fmean(_flat(a)),
    "mean": lambda *a: statistics.fmean(_flat(a)), "average": lambda *a: statistics.fmean(_flat(a)),
    "stdev": lambda *a: statistics.stdev(_flat(a)), "pstdev": lambda *a: statistics.pstdev(_flat(a)),
}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: lambda v: float(not v)}
# Comparisons give 1.0 / 0.0 (shown to the model as true / false). 16 of Qwen's 35 failed expressions in
# calc-pilot-xCB0n8St were comparisons such as "6481400000 > 5937580000" or "1 if a > b else 0".
_COMPARE = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le,
            ast.Eq: operator.eq, ast.NotEq: operator.ne}
_SCALE = {"thousand": "1e3", "million": "1e6", "billion": "1e9", "trillion": "1e12"}


def _flat(args):
    values = []
    for arg in args:
        values.extend(arg if isinstance(arg, (list, tuple)) else [arg])
    return values


def normalize(expression: str) -> str:
    """Accept the notations small models write: $, thousands commas, x/×/÷/^, percents and scale words."""
    text = str(expression).strip().replace("−", "-").replace("×", "*").replace("÷", "/").replace("^", "**")
    text = re.sub(r"[$€£]", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", "*", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(thousand|million|billion|trillion)\b",
                  lambda m: f"({m.group(1)}*{_SCALE[m.group(2).lower()]})", text, flags=re.I)
    text = re.sub(r"\b(?:USD|EUR|GBP|CNY|JPY|shares?|dollars?)\b", "", text, flags=re.I)
    return " ".join(text.split())


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("exponent too large")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        left, holds = _evaluate(node.left), True
        for op, comparator in zip(node.ops, node.comparators):
            right = _evaluate(comparator)
            holds = holds and _COMPARE[type(op)](left, right)
            left = right
        return 1.0 if holds else 0.0
    if isinstance(node, ast.BoolOp):
        values = [_evaluate(value) for value in node.values]
        return float(all(values) if isinstance(node.op, ast.And) else any(values))
    if isinstance(node, ast.IfExp):
        return _evaluate(node.body) if _evaluate(node.test) else _evaluate(node.orelse)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_evaluate(item) for item in node.elts]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.lower() in FUNCTIONS
            and not node.keywords):
        args = [_evaluate(arg) for arg in node.args]
        if node.func.id.lower() == "round":
            return float(round(args[0], int(args[1]) if len(args) > 1 else 0))
        return float(FUNCTIONS[node.func.id.lower()](*args))
    raise ValueError(f"unsupported syntax: {ast.dump(node)[:60]}")


def evaluate(expression: str) -> float:
    text = normalize(expression)
    if not text or len(text) > MAX_EXPRESSION_CHARS:
        raise ValueError("empty or too long")
    value = _evaluate(ast.parse(text, mode="eval"))
    if isinstance(value, list) or not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


def format_number(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


def requested_calculations(text: str) -> tuple[list[dict], str]:
    """Calculations requested by a first-call response: ([{label, expression}], how they were found).

    A JSON object with a non-empty "calculations" list wins; otherwise "expression" fields are read from
    malformed JSON (common for Llama). An empty list means the response is a direct answer.
    """
    clean = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", clean):
        try:
            obj, _ = decoder.raw_decode(clean[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("calculations"), list) and obj["calculations"]:
            items = []
            for item in obj["calculations"][:MAX_EXPRESSIONS]:
                if isinstance(item, dict) and str(item.get("expression", "")).strip():
                    items.append({"label": str(item.get("label", "")).strip()[:120],
                                  "expression": str(item["expression"]).strip()})
                elif isinstance(item, str) and item.strip():
                    items.append({"label": "", "expression": item.strip()})
            if items:
                return items, "json"
    if '"calculations"' in clean:
        pairs = re.findall(r'"label"\s*:\s*"([^"]*)"\s*,\s*"expression"\s*:\s*"([^"]+)"', clean)
        items = [{"label": label.strip()[:120], "expression": expr.strip()} for label, expr in pairs]
        if not items:
            items = [{"label": "", "expression": e.strip()} for e in re.findall(r'"expression"\s*:\s*"([^"]+)"', clean)]
        if items:
            return items[:MAX_EXPRESSIONS], "lenient"
    return [], "none"


def _is_test(expression: str) -> bool:
    try:
        body = ast.parse(normalize(expression), mode="eval").body
    except SyntaxError:
        return False
    return isinstance(body, (ast.Compare, ast.BoolOp)) or (isinstance(body, ast.UnaryOp) and isinstance(body.op, ast.Not))


def _with_labels(expression: str, known: dict[str, str]) -> str:
    """Put earlier results in place of their labels, longest label first ("Copart P/S - Lululemon P/S")."""
    for label in sorted(known, key=len, reverse=True):
        if re.search(r"[A-Za-z]", label):
            expression = re.sub(rf"(?<!\w){re.escape(label)}(?!\w)", f"({known[label]})", expression, flags=re.I)
    return expression


def run_calculations(items: list[dict]) -> list[dict]:
    results, known = [], {}
    for item in items:
        expression = _with_labels(item["expression"], known)
        row = {**item, "normalized": normalize(expression)}
        try:
            value = evaluate(expression)
            row["result"] = ("true" if value else "false") if _is_test(expression) else format_number(value)
            if item.get("label") and not _is_test(expression):
                known[item["label"]] = row["result"]
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError, OverflowError, statistics.StatisticsError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:160]
        results.append(row)
    return results


def results_block(results: list[dict]) -> str:
    lines = []
    for i, row in enumerate(results, 1):
        name = f"{row['label']}: " if row["label"] else ""
        outcome = row["result"] if "result" in row else f"ERROR ({row['error']})"
        lines.append(f"{i}. {name}{row['expression']} = {outcome}")
    return "\n".join(lines)


# ------------------------------------------------------------------------- arithmetic repair (experiments.arithmetic_repair)
# calc-pilot-xCB0n8St: Phi and Llama almost never asked for the calculator (0 and 6 of 300 answers), and the extra
# prompt text cost them 9-11 points. Their slips are in steps they already write out ("5000 / 2000 = 25"), so the
# repair leaves the prompt alone: it recomputes every written "expression = result" step after the answer is
# generated, carries a corrected result into later steps that reuse it, and replaces a number in the final answer
# only when it is the result of a wrong step and of no correct step. Answers naming a company or Yes/No are not
# changed, and neither is a step whose correction would flip its sign (the answer's direction words would be wrong).
_SCALE_FACTORS = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_DIGITS = r"\d+(?:,\d{3})*(?:\.\d+)?(?!\d)"
_OPERAND = rf"\(*\s*-?\$?{_DIGITS}%?(?:\s*(?:thousand|million|billion|trillion))?\s*\)*"
_STEP = re.compile(
    rf"(?<![\w.,)$-])({_OPERAND}(?:\s*[-+*/×÷]\s*{_OPERAND})+)\s*(?:=|≈)\s*"
    rf"(-?)\$?(-?)({_DIGITS})(\s*(?:%|thousand\b|million\b|billion\b|trillion\b))?", re.I)
_RHS_GOES_ON = re.compile(r"\s*[-+*/×÷]\s*[\d$(]")  # "A + B = 0.08 + 0.04 = 0.12": the right side is an expression
_TOKEN = re.compile(rf"(?<![\w.])(-?)\$?(-?)({_DIGITS})(?!\.\d)(\s*(?:%|thousand\b|million\b|billion\b|trillion\b))?",
                    re.I)
_YEAR = re.compile(r"(?<![\d.,])20[12]\d(?![\d.,])")  # 2010-2029 written as a bare integer: a date, not a value
# A result matching the computed value at any of these scales counts as correct (the model may drop "million"),
# but a correction only uses the step's own unit: plain or a ratio written as a percent (1e-2), or the named scale.
_FACTORS = (1.0, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9, 1e-2)
_CORRECTION_FACTORS = (1.0, 1e-2)


def _decimals(digits: str) -> int:
    return len(digits.split(".")[1]) if "." in digits else 0


def _shown(sign1: str, sign2: str, digits: str) -> float:
    value = float(digits.replace(",", ""))
    return -value if (sign1 or sign2) else value


def _rounds_to(value: float, shown: float, decimals: int) -> bool:
    """value, rounded to the shown decimals (or within 0.5%, for operands the model rounded), is the shown number."""
    return abs(value - shown) <= max(0.005 * abs(value), 0.5 * 10 ** -decimals) + 1e-12


def _format_like(value: float, decimals: int, commas: bool) -> str:
    places = decimals
    while places < 6 and value and abs(round(value, places) - value) > 0.001 * abs(value):
        places += 1
    return f"{value:,.{places}f}" if commas else f"{value:.{places}f}"


def _substitute(expression: str, earlier: list[tuple[float, int, float]]) -> str:
    """The expression with each operand that repeats an earlier step's shown result replaced by its exact value."""
    def swap(match: re.Match) -> str:
        shown = _shown(match[1], match[2], match[3])
        for value, decimals, exact in reversed(earlier):
            if abs(shown - value) <= 0.5 * 10 ** -min(decimals, _decimals(match[3])) + 1e-12:
                return f"{exact:.12f}" + (match[4] or "")  # bare digits, so "N%" still normalizes
        return match[0]
    return _TOKEN.sub(swap, expression)


def _scale(value: float, shown: float, factors: tuple[float, ...]) -> float:
    """The factor the step was written in: the one bringing the computed value closest to the shown one."""
    def distance(factor: float) -> float:
        a, b = abs(value / factor), abs(shown)
        return abs(math.log(a / b)) if a and b else math.inf
    return min(factors, key=lambda f: round(distance(f), 6))  # ties go to the earlier (plainer) factor


def check_steps(text: str) -> list[dict]:
    """Every written 'expression = result' step: shown result, and the corrected result if it is wrong.

    An operand that repeats an earlier result is evaluated two ways: with the earlier step's exact value (a correct
    step the model rounded), and with its correction (a wrong step, whose error then carries into this one).
    """
    steps, fixed, exact = [], [], []
    for match in _STEP.finditer(str(text)):
        expression, sign1, sign2, digits, unit = match[1], match[2], match[3], match[4], (match[5] or "").strip().lower()
        if _YEAR.search(expression) or _RHS_GOES_ON.match(str(text), match.end()):
            continue  # "2022 - 2021 = 1", date ranges; a right side that is itself an expression
        try:
            carried = evaluate(_substitute(expression, fixed))
            rounded = evaluate(_substitute(expression, exact + fixed))
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError, OverflowError, statistics.StatisticsError):
            continue
        shown, decimals = _shown(sign1, sign2, digits), _decimals(digits)
        factors = (_SCALE_FACTORS[unit],) if unit in _SCALE_FACTORS else (1.0, 1e-2) if unit == "%" else _FACTORS
        step = {"expression": " ".join(expression.split()), "shown": match[0].split("=")[-1].split("≈")[-1].strip(),
                "shown_value": shown, "decimals": decimals, "unit": unit}
        matched = next(((v, f) for v in (carried, rounded) for f in factors if _rounds_to(v / f, shown, decimals)), None)
        if matched:
            step["ok"] = True
            exact.append((shown, decimals, matched[0] / matched[1]))
        else:
            factor = _scale(carried, shown, factors if unit in _SCALE_FACTORS else _CORRECTION_FACTORS)
            step.update(ok=False, corrected=carried / factor, propagated=bool(fixed) and carried != evaluate(expression))
            fixed.append((shown, decimals, step["corrected"]))
        steps.append(step)
    return steps


def _reported(context: str) -> set[str]:
    """Numbers with four or more significant digits in the prompt (question and evidence), without commas."""
    found = set()
    for digits in re.findall(_DIGITS, context):
        plain = digits.replace(",", "")
        if len(plain.replace(".", "").strip("0")) >= 4:
            found.add(plain.rstrip("0").rstrip(".") if "." in plain else plain)
    return found


def repair_answer(answer: object, explanation: object, context: str = "") -> dict | None:
    """Check the arithmetic written in an answer and explanation; None when no step is written.

    context is the prompt the answer was given. A wrong step whose shown result is a number of four or more
    significant digits from the prompt is a reported figure (Llama: "current liabilities = a + b + c = <the
    reported total>"), so the answer keeps it. In aggdirect-full-Db7xrzM5 all six repaired answers that went from
    right to a rule mismatch were of this kind.
    Returns {"steps", "wrong", "replacements": [(old digits, new digits)], "answer": repaired answer or None}.
    """
    answer = str(answer)
    steps = check_steps(f"{answer}\n{explanation}")
    if not steps:
        return None
    reported = _reported(context)
    for step in steps:
        plain = step["shown"].lstrip("-$").split()[0].rstrip("%").replace(",", "")
        plain = plain.rstrip("0").rstrip(".") if "." in plain else plain
        if not step["ok"] and plain in reported:
            step.update(ok=True, reported=True)
    wrong = [s for s in steps if not s["ok"]]
    record = {"steps": len(steps), "wrong": [{k: s[k] for k in ("expression", "shown", "corrected", "propagated")}
                                             for s in wrong], "replacements": [], "answer": None}
    if not wrong:
        return record
    replacements = {}
    for token in _TOKEN.finditer(answer):
        signed, digits, decimals = bool(token[1] or token[2]), token[3], _decimals(token[3])
        value, unit = float(digits.replace(",", "")), (token[4] or "").strip().lower()

        def same(step: dict) -> bool:
            if step["unit"] != unit:
                return False  # "3.64 billion" in the answer is not the "= 3.64" of a step written in units
            places = min(decimals, step["decimals"])
            target = step["shown_value"] if signed else abs(step["shown_value"])
            return abs((-value if signed else value) - target) <= 0.5 * 10 ** -places + 1e-12

        if any(same(s) for s in steps if s["ok"]):
            continue  # also the result of a correct step: ambiguous
        fixes = {round(s["corrected"], 9) for s in wrong if same(s)}
        if len(fixes) != 1:
            continue
        corrected = fixes.pop()
        shown = next(s["shown_value"] for s in wrong if same(s))
        if (corrected < 0) != (shown < 0) or corrected == 0:
            continue  # a sign change would contradict the answer's direction words
        new = _format_like(abs(corrected), decimals, "," in digits)
        if new != digits:
            replacements[digits] = new
    if replacements:
        record["replacements"] = sorted(replacements.items())
        record["answer"] = replace_numbers(answer, record["replacements"])
    return record


def wrong_steps_block(wrong: list[dict]) -> str:
    """The wrong steps of check_steps / repair_answer, one per line, for experiments.arithmetic_check's second call."""
    lines = []
    for i, step in enumerate(wrong, 1):
        value = step["corrected"]
        shown = f"{value:,.6f}".rstrip("0").rstrip(".") if abs(value) >= 1e-4 else f"{value:.6g}"
        unit = "%" if step["shown"].rstrip().endswith("%") else ""
        lines.append(f"{i}. {step['expression']} = {step['shown']} is wrong; the correct result is {shown}{unit}")
    return "\n".join(lines)


def replace_numbers(text: str, replacements: list[tuple[str, str]]) -> str:
    for old, new in replacements:
        text = re.sub(rf"(?<![\d.,]){re.escape(old)}(?!\d|\.\d|,\d)", new, text)
    return text


def repair_answer_text(text: str, answer: object, replacements: list[tuple[str, str]]) -> str | None:
    """The raw generation with the numbers replaced inside its "answer" field only; None if that field is not found.

    Grading re-reads the answer from the raw text, so the repair has to be made there.
    """
    start = text.rfind("</think>")
    start = start + len("</think>") if start >= 0 else 0
    pattern = re.compile(r'"answer"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+(?:,\d{3})*(?:\.\d+)?)')
    for match in pattern.finditer(text, start):
        raw = match[1]
        try:
            value = json.loads(raw) if raw.startswith('"') else raw
        except json.JSONDecodeError:
            continue
        if str(value).strip() != str(answer).strip():
            continue
        return text[:match.start(1)] + replace_numbers(raw, replacements) + text[match.end(1):]
    return None

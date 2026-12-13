"""Shared helpers for the failure analysis of a graded full run (see failure_table.py, failure_report.py).

Answer shapes: the gold answer is Yes/No, a company name, a comparison sentence ("X's price is lower than
Y's"), a number (with units or scale words), or free text. Numbers are parsed after dates are removed, with
"thousand/million/billion/trillion", K/M/B suffixes and percents applied.
"""
from pathlib import Path
import re

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
REFUSAL = re.compile(r"insufficient|cannot be (?:determined|calculated|computed)|not (?:enough|available)|"
                     r"unable to|no (?:eligible )?evidence", re.I)
MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|" \
         r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE = re.compile(
    rf"\b{MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b|\b\d{{1,2}}\s+{MONTHS}\.?,?\s+\d{{4}}\b|"
    rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b|\b{MONTHS}\.?\s+\d{{4}}\b|"
    rf"\bQ[1-4]\s*(?:of\s+)?(?:FY\s*)?\d{{4}}\b|\b(?:FY|fiscal(?:\s+year)?)\s*\d{{4}}\b|\b(?:19|20)\d{{2}}\b", re.I)
SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6, "mm": 1e6, "billion": 1e9, "bn": 1e9,
         "b": 1e9, "trillion": 1e12, "t": 1e12}
NUMBER = re.compile(r"(?<![\w.])([-−]?\$?\s?\(?[-−]?\d[\d,]*(?:\.\d+)?|[-−]?\$?\.\d+)\)?\s*"
                    r"(%|percent|thousand|million|billion|trillion|mn|bn|mm|[kmbt](?![a-z]))?", re.I)
COMPARE = re.compile(r"\b(higher|lower|greater|less|more|fewer|larger|smaller|exceed|increase|decrease|rose|fell|"
                     r"same|equal|above|below)\w*", re.I)
UP = {"higher", "greater", "more", "larger", "exceed", "increase", "rose", "above"}
DOWN = {"lower", "less", "fewer", "smaller", "decrease", "fell", "below"}


def strip_dates(text):
    return DATE.sub(" ", str(text))


def numbers(text):
    """Numbers in text (dates removed), with scale words and percents applied: [(value, is_percent)]."""
    found = []
    for m in NUMBER.finditer(strip_dates(text)):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        negative = raw.strip().startswith(("-", "−", "(")) or "(" in raw and ")" in m.group(0)
        digits = re.sub(r"[^\d.]", "", raw)
        if not digits or digits == ".":
            continue
        try:
            value = float(digits)
        except ValueError:
            continue
        value *= SCALE.get(unit, 1.0)
        found.append((-value if negative else value, unit in ("%", "percent")))
    return found


def close(a, b, tol=0.01):
    if b == 0:
        return a == 0
    return abs(a - b) <= tol * abs(b)


def num_relation(answer_nums, gold_nums, tol=0.01):
    """How the answer's numbers relate to the gold's main number (the last number in the gold)."""
    if not gold_nums or not answer_nums:
        return "no number"
    g = gold_nums[-1][0]
    values = [a for a, _ in answer_nums]
    if any(close(a, g, tol) for a in values):
        return "matches"
    if any(close(abs(a), abs(g), tol) for a in values):
        return "sign flipped"
    for factor, name in ((100, "x100 (percent vs fraction)"), (1e3, "x1,000"), (1e6, "x1e6"), (1e9, "x1e9")):
        if any(close(a, g * factor, tol) or close(a * factor, g, tol) for a in values):
            return name
    if any(close(a, g, 0.05) for a in values):
        return "within 5%"
    if any(close(a, g, 0.25) for a in values):
        return "within 25%"
    return "different"


def yes_no(text):
    t = str(text).strip().lower()
    m = re.match(r"^\W*(yes|no)\b", t)
    return m.group(1) if m else None


def direction(text):
    words = {w.lower() for w in COMPARE.findall(str(text))}
    up, down = bool(words & UP), bool(words & DOWN)
    if words & {"same", "equal"} and not (up or down):
        return "same"
    return "up" if up and not down else "down" if down and not up else None


def norm(text):
    return re.sub(r"[^a-z0-9 ]", " ", str(text).lower())


STOP = {"inc", "the", "class", "corporation", "corp", "plc", "co", "company", "group", "holdings", "a", "c", "of",
        "and", "us", "international", "technologies", "technology", "ltd", "nv", "sa", "se"}


def company_key(name):
    tokens = [t for t in norm(name).split() if t not in STOP]
    return tokens[0] if tokens else norm(name).strip()


def mentioned(text, companies):
    """Which of the question's companies a text names (first distinctive token match)."""
    t = " " + norm(text) + " "
    return {c for c in companies if f" {company_key(c)} " in t}


def gold_shape(row):
    gold = str(row.gold).strip()
    if yes_no(gold) and len(gold) <= 4:
        return "yes/no"
    if row.companies and len(gold) < 60 and mentioned(gold, row.companies) and not numbers(gold):
        return "company" if not COMPARE.search(gold) else "comparison"
    if COMPARE.search(gold) and not numbers(gold):
        return "comparison"
    if numbers(gold):
        return "number"
    return "text"


def parents(ids):
    return {re.sub(r"-\d+$", "", i) for i in ids}


def load(run="aggdirect-full-Db7xrzM5"):
    base = PROJECT / "artifacts/analysis" / f"failures-{run}"
    answers = pd.read_pickle(base / "answers.pkl")
    questions = pd.read_pickle(base / "questions.pkl")
    questions["gshape"] = questions.apply(gold_shape, axis=1)
    questions["gold_nums"] = questions.gold.map(numbers)
    packed = answers[(answers.model == "phi") & (answers.system == "baseline")].set_index("id").evidence_ids
    questions["packed_parents"] = questions.id.map(lambda i: parents(packed.get(i, ())))
    questions["refs_packed"] = questions.apply(lambda r: sum(p in r.packed_parents for p in set(r.refs)), axis=1)
    questions["coverage"] = questions.apply(
        lambda r: "no refs" if not r.refs else "all" if r.refs_packed == len(set(r.refs))
        else "none" if r.refs_packed == 0 else "partial", axis=1)
    questions["empty_evidence"] = questions.evidence_text.str.len() == 0
    questions["gold_in_evidence"] = questions.apply(
        lambda r: r.gshape == "number" and bool(r.gold_nums) and any(
            close(v, r.gold_nums[-1][0], 0.005) for v, _ in numbers(r.evidence_text)), axis=1)
    questions["kind"] = questions.subtasks.map(
        lambda s: "lookup" if tuple(s) == ("Extraction",) else "calc" if "Calculation" in s else
        "event" if "Event" in s else "sentiment" if "Sentiment" in s else "+".join(s))
    df = answers.merge(questions.drop(columns=["task"]), on="id", how="left", validate="many_to_one")
    df["sys"] = df.system.map({"baseline": "C1", "guard": "C2", "multiagent": "C3", "retry": "C4"})
    return df, questions


# ---- Failure classification (used by failure_report.py) ----

REFUSAL_REASONS = [
    ("placeholder in question", r"\{[a-z_ ]+\}|placeholder|not defined in the question"),
    ("gap report", r"retrieval gap|gaps? (?:indicate|confirm|show|report|explicitly)|no matching candidate|no_matching"),
    ("needs more days than given", r"single (?:data point|day|observation|date)|only one (?:day|date|data point|trading)|"
     r"other trading days|multiple (?:days|data points|trading)|historical (?:price )?data|subsequent|next (?:trading )?"
     r"(?:day|date)|future|previous (?:trading )?day|prior (?:trading )?day|over a period|time series|range of dates"),
    ("stock price missing", r"(?:no|missing|lack|absent|without)\W+(?:\w+\W+){0,3}(?:stock|share|closing|market) price|"
     r"(?:stock|share|closing) price[^.]{0,40}(?:is|are) (?:missing|not (?:provided|available|included|present))|"
     r"does not (?:contain|include|provide) (?:any )?(?:the )?(?:stock|share|closing) price"),
    ("date/period mismatch", r"not (?:for |from )?the (?:same|specific|requested|target|exact) (?:date|period)|outside the|"
     r"does not (?:correspond|match|align)|(?:reported|available) (?:only )?(?:for|as of) (?:the )?(?:quarter|period|20\d\d)|"
     r"not the period|mismatch|specific date|target date|assumes? no change|period ending|different (?:date|period)"),
    ("dividend data missing", r"dividend"),
    ("share count missing", r"outstanding shares|share count|shares outstanding|number of shares"),
    ("no matching news", r"no (?:news|article|mention)|does not mention|no evidence (?:of|regarding|about)|not mention|"
     r"no (?:positive|negative)|no (?:reports?|information) (?:of|about|regarding)"),
    ("metric missing", r"does not (?:contain|include|provide)|not (?:provided|available|included|present|found)|missing|"
     r"no data|lacks?|absent|cannot be (?:calculated|determined|computed)"),
]


def refusal_reason(text):
    for name, pattern in REFUSAL_REASONS:
        if re.search(pattern, str(text), re.I):
            return name
    return "other"


def relation(r):
    """How a graded answer relates to the gold, by gold shape (see gold_shape)."""
    s = r.gshape
    if s == "number":
        rel = num_relation(numbers(r.answer), r.gold_nums)
        if rel != "matches" and r.gold_nums and any(close(v, r.gold_nums[-1][0]) for v, _ in numbers(r.explanation)):
            rel = "gold number only in explanation"
        return rel
    if s == "yes/no":
        a, g = yes_no(r.answer), yes_no(r.gold)
        return "no yes/no" if a is None else "same" if a == g else f"said {a}, gold {g}"
    if s == "company":
        named, gold = mentioned(r.answer, r.companies), mentioned(r.gold, r.companies)
        if not named:
            return "names no listed company"
        return "same company" if named == gold else "names several incl. gold" if gold & named else "other company"
    if s == "comparison":
        da, dg = direction(r.answer), direction(r.gold)
        return "no direction" if da is None else "same direction" if da == dg else "opposite/other direction"
    return "text"


def explanation_concludes_gold(r):
    """Company questions: the explanation's last sentence naming exactly one listed company names the gold."""
    gold = mentioned(r.gold, r.companies)
    for sentence in reversed([s for s in re.split(r"(?<=[.!?])\s+", str(r.explanation)) if s.strip()]):
        named = mentioned(sentence, r.companies)
        if len(named) == 1:
            return named == gold
    return False


_N = r"\(*\s*-?\$?-?\d[\d,]*(?:\.\d+)?\s*(?:billion|million|thousand)?\s*\)*"
_EXPR = re.compile(rf"(?<![\w.,)])({_N}(?:\s*[-+*/×÷]\s*{_N})+)\s*(?:=|≈)\s*(-?\$?-?\d[\d,]*(?:\.\d+)?)\s*"
                   r"(%|billion|million|thousand)?")
_MULT = {"billion": 1e9, "million": 1e6, "thousand": 1e3}


def _evaluate(expr):
    e = expr.replace("$", "").replace(",", "").replace("×", "*").replace("÷", "/")
    e = re.sub(r"\s*(billion|million|thousand)", lambda m: f"*{_MULT[m.group(1)]:g}", e)
    if e.count("(") != e.count(")") or not re.fullmatch(r"[\d.+\-*/()e\s]+", e):
        return None
    try:
        return eval(e, {"__builtins__": {}}, {})  # digits, operators and parentheses only (checked above)
    except (SyntaxError, ZeroDivisionError, TypeError):
        return None


def arithmetic_steps(text):
    """Written 'expression = result' steps in a text: (correct, wrong). Rounding to the shown decimals is allowed."""
    ok = bad = 0
    for expr, shown, unit in _EXPR.findall(str(text)):
        value = _evaluate(expr)
        if value is None:
            continue
        scale = _MULT.get(unit or "", 1)
        result = float(shown.replace("$", "").replace(",", "")) * scale
        decimals = len(shown.split(".")[1]) if "." in shown else 0
        tol = max(abs(value) * 0.005, 0.5 * 10 ** -decimals * scale)
        if abs(value - result) <= tol or (unit == "%" and abs(value * 100 - result) <= max(abs(value * 100) * 0.005, 0.5 * 10 ** -decimals)):
            ok += 1
        else:
            bad += 1
    return ok, bad


BENCH_GOLD = re.compile(r"unable to determine|cannot be determined|insufficient (?:data|evidence)|no (?:subsequent|further|"
                        r"other|earlier|previous) (?:price|data)|no trend|only one|single data point|"
                        r"calculated based on available", re.I)
UNNAMED_PRICE = re.compile(r"^(?:what (?:was|is|were|are) the )?(?:stock|market|share) prices? of|moving average|"
                           r"average (?:stock )?price|volatility|standard deviation", re.I)
STATED_SHARES = re.compile(r"\d{6,}\s*(?:outstanding )?shares|shares (?:are|of)", re.I)


def benchmark_flag(r):
    """Questions whose gold cannot be reached from the question and evidence by a correct method."""
    if "{" in r.question or BENCH_GOLD.search(str(r.gold)):
        return "gold is no-answer / one-point / placeholder"
    if (r.task in ("StockPrice", "MultiPriceTable") and r.gshape == "number" and UNNAMED_PRICE.search(r.question)
            and not re.search(r"open|clos|high|low", r.question, re.I)):
        return "unnamed price field (gold = one cited OHLC row)"
    if (r.task == "FinancialTable" and re.search(r"\beps\b|earnings per share", r.question, re.I)
            and STATED_SHARES.search(r.question)):
        return "EPS gold = gross profit / shares"
    return None


def malformed(answer):
    return bool(re.match(r"^\s*[\{\[]", str(answer))) or '"answer"' in str(answer)


def cause(r):
    """One primary cause per answer that is not right, checked in a fixed order."""
    if r["where"] == "right":
        return "right"
    if isinstance(r.bench_flag, str):
        return "B benchmark: " + r.bench_flag
    if r.coverage != "all":
        return "R cited evidence not all packed"
    if r["where"] == "cut off" or malformed(r.answer):
        return "F broken JSON / cut off"
    if r["where"] == "refused":
        if r.slots_unpacked > 0:
            return "R gap block shown -> refused"
        return {"needs more days than given": "M refused: wants more days than the benchmark gives",
                "date/period mismatch": "M refused: date/period too strict",
                "no matching news": "M news judgment (refused / said No)"}.get(r.refusal_reason, "M refused with all cited evidence")
    if r.relation == "gold number only in explanation" or (r.relation == "other company" and r.expl_gold):
        return "M answer contradicts own explanation"
    if r.task == "NewsSentiment" and r.relation == "said no, gold yes":
        return "M news judgment (refused / said No)"
    if r["where"] == "graders disagree":
        return "G graders disagree"
    return "M wrong answer (reasoning / arithmetic / convention)"


def classify(df):
    """Add relation, refusal_reason, expl_gold, arithmetic, bench_flag and cause columns."""
    df = df.copy()
    df["relation"] = df.apply(relation, axis=1)
    df["refusal_reason"] = [refusal_reason(e) if w == "refused" else None for e, w in zip(df.explanation, df["where"])]
    df["expl_gold"] = [explanation_concludes_gold(r) if r.gshape == "company" else False for r in df.itertuples()]
    steps = df.explanation.map(arithmetic_steps)
    df["steps_ok"], df["steps_bad"] = steps.map(lambda s: s[0]), steps.map(lambda s: s[1])
    df["bench_flag"] = df.apply(benchmark_flag, axis=1)
    df["malformed"] = df.answer.map(malformed)
    df["cause"] = df.apply(cause, axis=1)
    return df

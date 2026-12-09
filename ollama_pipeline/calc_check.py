"""
Calculation check for C2 (method 2): clears LettuceDetect flags on numbers the answer can account for.

LettuceDetect flags a number that does not appear in the evidence, so a correct ratio, difference or
rounded figure is flagged as often as a wrong one. This check looks at every number in the checked
answer (answer + explanation, normalized with normalize.py as the detector saw it) and calls it
*verified* if

  grounded   it is in the evidence or the question (after normalization), as written or rounded
             or truncated to the decimals written, or written in thousands / millions / billions
             ("28,829" for 28829000000); a date must appear as such
  computed   it is the result of arithmetic on verified numbers written before it in the same or
             the previous sentence: a+b, a-b, a*b, a/b, (a-b)/b (and the same in the other order),
             the mean or sum of 2-6 consecutive such numbers ending at the last or the one before
             it, each also x100 when the number is a percentage;
             small integer constants (1-12, 100, 1000) count as verified operands
  repeated   the same value is verified at another place in the answer (an answer field "1406200000"
             is verified by "... = 1,406,200,000" in the explanation)

Operands are limited to the numbers the answer itself writes just before the result, so the check verifies the answer's own arithmetic and does not search all combinations of
evidence numbers (which would match almost any small number by chance).

A flagged span is cleared if it overlaps at least one number and every number it overlaps is
verified; a span without numbers (a company name, "increasing") stays flagged. clear_spans() returns
the spans that remain.

    python calc_check.py        # self-test
"""
from __future__ import annotations

import bisect
import math
import re

CALC_CHECK_VERSION = "k1"

_DATE = re.compile(r"(?<![\w-])\d{4}-\d{2}-\d{2}(?![\w-])")
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
_SENTENCE = re.compile(r"(?<!\d)\.(?!\d)|[;\n]|\.(?=\s)")
_PERCENT = re.compile(r"\s?(?:%|percent\b)")
SCALES = (1e3, 1e6, 1e9)
CONSTANTS = {float(c) for c in (*range(1, 13), 100, 1000)}
MAX_WINDOW = 6


# ---------------------------------------------------------------- tokens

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


# ---------------------------------------------------------------- matching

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


# ---------------------------------------------------------------- arithmetic

def results(a: float, b: float) -> list[float]:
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
            if any(stands_for(tok, v) for v in results(operands[i], operands[j]) if math.isfinite(v)):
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


# ---------------------------------------------------------------- self-test

if __name__ == "__main__":
    def check_answer(answer, evidence, question=""):
        g = Grounding([evidence, question])
        return {t["raw"]: t["how"] for t in verify(answer, g)}

    cases = []
    ev = '{"indicator_name": "totalCurrentAssets", "indicator_value": "6870800000", "record_date": "2022-03-31"} ' \
         '{"indicator_name": "totalCurrentLiabilities", "indicator_value": "5464600000", "record_date": "2022-03-31"}'
    got = check_answer("1406200000 Working Capital = 6870800000 - 5464600000 = 1406200000.", ev)
    cases.append(("difference, and the answer field repeats it", all(got.values())))
    got = check_answer("1406300000 Working Capital = 6870800000 - 5464600000 = 1406300000.", ev)
    cases.append(("wrong difference stays unverified", got["1406300000"] is None))
    ev2 = "totalShareholderEquity 1589000000 ; totalShareholderEquity 19914700000"
    q2 = "MercadoLibre has 100000000 shares priced at 400.00 USD and Regeneron has 100000000 shares priced at 500.00 USD"
    got = check_answer("MercadoLibre Book Value per Share = 1589000000 / 100000000 = 15.89. "
                       "P/B = 400 / 15.89 ≈ 25.17. For Regeneron: 19914700000 / 100000000 = 199.147. "
                       "P/B = 500 / 199.147 ≈ 2.51.", ev2, q2)
    cases.append(("chained ratios", all(got.values())))
    got = check_answer("P/B = 400 / 15.89 ≈ 25.17.", ev2, q2)
    cases.append(("operand not grounded -> result not verified", got["15.89"] is None and got["25.17"] is None))
    ev3 = "totalCurrentAssets 4634189000 totalCurrentLiabilities 2326212000 totalCurrentAssets 4937992000 " \
          "totalCurrentLiabilities 2442655000"
    got = check_answer("Q2 2022 ratio = 4634189000 / 2326212000 ≈ 1.99; Q4 2022 ratio = 4937992000 / 2442655000 ≈ 2.02. "
                       "Improvement = 2.02 - 1.99 = 0.03.", ev3, "from Q2 2022 to Q4 2022")
    cases.append(("ratios then their difference", all(got.values())))
    got = check_answer("The value decreased from 28829 to 23223000000 USD.", "28829000000 23223000000")
    cases.append(("value written in millions", all(got.values())))
    got = check_answer("Growth = (691500000 - 624400000) / 624400000 = 10.75%.", "624400000 691500000")
    cases.append(("percentage change", got["10.75"] == "computed"))
    got = check_answer("Growth = (691500000 - 624400000) / 624400000 = 12.75%.", "624400000 691500000")
    cases.append(("wrong percentage stays unverified", got["12.75"] is None))
    got = check_answer("Average = (54.08 + 55.1 + 56.2) / 3 = 55.13.", "54.08 55.1 56.2")
    cases.append(("mean of the last numbers", got["55.13"] == "computed"))
    got = check_answer("Close price was 132.29 on 2022-08-01.", '"closePrice": 132.29, "record_date": "2022-08-01"')
    cases.append(("grounded number and date", all(got.values())))
    got = check_answer("Close price was 132.29 on 2022-08-02.", '"closePrice": 132.29, "record_date": "2022-08-01"')
    cases.append(("date not in evidence", got["2022-08-02"] is None))
    got = check_answer("Revenue was 5.2.", "5180000000")
    cases.append(("5.2 (billion) for 5180000000 by rounding", got["5.2"] == "grounded"))
    got = check_answer("Price 9.7.", "9.65 10.2")
    cases.append(("rounding 9.65 -> 9.7", got["9.7"] == "grounded"))
    got = check_answer("Price 9.8.", "9.65 10.2")
    cases.append(("9.8 is not 9.65 or 10.2", got["9.8"] is None))
    g = Grounding(["624400000 691500000"])
    keep, cleared = clear_spans("Growth = (691500000 - 624400000) / 624400000 = 10.75%. DexCom grew.",
                                [{"start": 47, "end": 53, "text": "10.75%", "confidence": 0.9},
                                 {"start": 55, "end": 61, "text": "DexCom", "confidence": 0.8}], g)
    cases.append(("span on a computed number cleared, span on a name kept",
                  [s["text"] for s in cleared] == ["10.75%"] and [s["text"] for s in keep] == ["DexCom"]))
    keep, cleared = clear_spans("Q2 2022 value 1.5", [{"text": "Q2 2022 value 1.5", "confidence": 0.9}], g)
    cases.append(("span with an unverified number kept", len(keep) == 1 and "1.5" in keep[0]["unverified"]))

    bad = 0
    for name, ok in cases:
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {name}")
    print(f"\n{len(cases) - bad}/{len(cases)} passed")

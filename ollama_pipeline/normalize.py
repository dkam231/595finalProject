"""
Number and date normalization before hallucination detection (Config 2).

LettuceDetect matches numbers and dates almost literally: "5,018,000,000 USD" or
"$683 million" in an answer is flagged when the evidence says "5018000000 USD" or
"683000000 USD", and "June 30, 2022" when it says "2022-06-30". normalize() writes
numbers and dates in one canonical form. It is applied to the evidence, the question
AND the answer (only the copies given to the detector), so text copied from a news
article ("$5.2 billion") still matches after normalization.

The model's prompt and the saved answers are never changed; evaluation (accuracy,
HHEM) uses the original text.

    NORMALIZE_VERSION n2 (n1 plus the K/M/B suffixes):
    - thousands separators removed:        5,018,000,000      -> 5018000000
    - currency symbol before a number:     $683 / -$1,745     -> 683 / -1745
    - scale words multiplied out:          683 million, 5.2bn -> 683000000, 5200000000
    - K/M/B suffixes multiplied out (n2):  $407.3M, 4.199B    -> 407300000, 4199000000
      (capital letters only, right after the number; applied to the evidence too, so a
      name like "3M" changes the same way on both sides)
    - trailing zero decimals removed:      940.00             -> 940
    - full dates written as ISO:           June 30, 2022 / Jun. 30, 2022 / 30 June 2022 -> 2022-06-30

Computed values (differences, ratios) are still absent from the evidence; no
normalization can fix that.
"""
import re
from decimal import Decimal, InvalidOperation

NORMALIZE_VERSION = "n2"

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MONTH_RE = r"(January|February|March|April|May|June|July|August|September|October|November|December|" \
            r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?"

_SCALES = {"thousand": 10**3, "million": 10**6, "mln": 10**6, "mn": 10**6,
           "billion": 10**9, "bln": 10**9, "bn": 10**9, "trillion": 10**12, "tn": 10**12}

_DATE_MDY = re.compile(rf"\b{_MONTH_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
_DATE_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH_RE},?\s+(\d{{4}})\b", re.I)
_THOUSANDS = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+)(?=\.\d|\b|[KMB]\b)")
_CURRENCY = re.compile(r"(?:US\$|\$|€|£)\s?(?=\d)")
_SCALED = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s?(" + "|".join(sorted(_SCALES, key=len, reverse=True))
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
        value = Decimal(match.group(1)) * (_SUFFIXES[unit] if unit in _SUFFIXES else _SCALES[unit.lower()])
    except InvalidOperation:
        return match.group(0)
    value = value.normalize()
    return f"{value:f}".rstrip("0").rstrip(".") if "." in f"{value:f}" else f"{value:f}"


def normalize(text: str) -> str:
    """Canonical numbers and dates (see the module docstring)."""
    if not text:
        return text
    text = _DATE_MDY.sub(lambda m: _iso(m.group(3), m.group(1), m.group(2)), text)
    text = _DATE_DMY.sub(lambda m: _iso(m.group(3), m.group(2), m.group(1)), text)
    text = _THOUSANDS.sub(lambda m: m.group(1).replace(",", ""), text)
    text = _CURRENCY.sub("", text)
    text = _SCALED.sub(_scaled, text)
    text = _SUFFIXED.sub(_scaled, text)
    text = _ZERO_DECIMALS.sub(r"\1", text)
    return text


if __name__ == "__main__":
    cases = [
        ("5,018,000,000 USD", "5018000000 USD"),
        ("-$1,745,200,000 USD", "-1745200000 USD"),
        ("$683 million", "683000000"),
        ("$5.2 billion", "5200000000"),
        ("revenue of 1.5bn euros", "revenue of 1500000000 euros"),
        ("$51 million", "51000000"),
        ("$672,879,000", "672879000"),
        ("$67.2879", "67.2879"),
        ("940.00 EUR", "940 EUR"),
        ("June 30, 2022", "2022-06-30"),
        ("Jun. 30, 2022", "2022-06-30"),
        ("30 June 2022", "2022-06-30"),
        ("December 31 2022", "2022-12-31"),
        ("Q2 2022 and Q3 2022", "Q2 2022 and Q3 2022"),
        ("12.5% growth", "12.5% growth"),
        ("2022-06-30: totalCurrentLiabilities = 5018000000 USD", "2022-06-30: totalCurrentLiabilities = 5018000000 USD"),
        ("May 2022", "May 2022"),
        ("1,234.56", "1234.56"),
        ("version 3.10", "version 3.10"),
        # n2: K/M/B suffixes
        ("$407.3M", "407300000"),
        ("70 / (935.6M / 100M) = 7.48", "70 / (935600000 / 100000000) = 7.48"),
        ("/ (4.199B / 300M)", "/ (4199000000 / 300000000)"),
        ("Q2 (1,310M > 1287.9M)", "Q2 (1310000000 > 1287900000)"),
        ("-$58.3M", "-58300000"),
        ("$12K", "12000"),
        ("3M reported", "3000000 reported"),
        ("Q1 2022, FY2022, B2B, 10-K, H1", "Q1 2022, FY2022, B2B, 10-K, H1"),
        ("5m run, 2b note", "5m run, 2b note"),
        ("1.5 million", "1500000"),
    ]
    bad = 0
    for src, want in cases:
        got = normalize(src)
        ok = got == want
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {src!r:58} -> {got!r}" + ("" if ok else f"   (expected {want!r})"))
    print(f"\n{len(cases) - bad}/{len(cases)} passed")

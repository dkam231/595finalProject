"""Build retrieval constraints from public financial questions and corpus metadata."""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta

from data import date_end, following_year_cutoff, key_name


_TASK_SOURCES = {
    "newssentiment": "sentiment", "newsevent": "sentiment",
    "stockprice": "technical", "financialtable": "financial",
}
_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_MONTHS["sept"] = 9
_MONTH = "(?:" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_YEAR = r"(?:19|20)\d{2}"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DATE = re.compile(
    rf"\b(?:{_YEAR}[-/]\d{{1,2}}[-/]\d{{1,2}}|{_MONTH}\s+{_DAY},?\s+{_YEAR}|"
    rf"{_DAY}\s+{_MONTH},?\s+{_YEAR}|{_YEAR}\s*[- ]?Q[1-4]|Q[1-4]\s*[- ,]?\s*{_YEAR}|"
    rf"{_MONTH}\s+{_YEAR}|{_YEAR}[-/]\d{{1,2}}|{_YEAR})\b", re.I,
)
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "last": 4}
_PERIOD_PHRASE = re.compile(
    rf"\b(?P<ordinal>{'|'.join(_ORDINAL)})\s+(?:fiscal\s+)?(?P<part>quarter|half)"
    rf"(?:\s+(?:of\s+)?(?P<year>{_YEAR}))?\b", re.I,
)
_DATE_WITH_PHRASES = re.compile(rf"{_PERIOD_PHRASE.pattern}|{_DATE.pattern}", re.I)
_MULTIPLE_QUARTERS = re.compile(r"\b(?:(?:which|how many|each|every|all|per) (?:fiscal )?quarters?|"
                                r"quarter[- ]by[- ]quarter)\b", re.I)
ROUTING_FLAGS = ("derived_metrics", "expanded_metric_matching", "quarter_coverage", "period_phrases",
                 "extend_following_cutoff")
_PRICE_LOOKUP = re.compile(
    rf"what (?:was|were|is|are) the (?:(?:opening|closing|high|low|highest|lowest) )"
    rf"(?:stock |share )?prices? (?:of|for) (?P<companies>[^?;]+?) (?:recorded )?on {_DATE.pattern}[?.]?", re.I,
)
_TABLE_CHANGE = re.compile(
    rf"how did [^?;]+? change from {_DATE.pattern} to (?:the end of )?{_DATE.pattern}[?.]?", re.I,
)
_METRIC_ALIASES = {
    "openprice": ("open price", "opening price", "opening stock price", "stock opening price", "open"),
    "highprice": ("high price", "high stock price", "highest stock price", "maximum stock price", "intraday high", "high"),
    "lowprice": ("low price", "low stock price", "lowest stock price", "minimum stock price", "intraday low", "low"),
    "closeprice": ("close price", "closing price", "closing stock price", "stock closing price", "close"),
    "volumeprice": ("trading volume", "stock volume", "volume"),
    "totalrevenue": ("revenue", "sales", "net sales"),
    "netincome": ("net earnings", "net profit"),
    "currentnetreceivables": ("net receivables", "accounts receivable"),
    "totalcurrentassets": ("current assets",),
    "totalcurrentliabilities": ("current liabilities",),
    "totalshareholderequity": ("shareholders equity", "shareholder equity", "stockholders equity", "book value"),
    "commonstocksharesoutstanding": ("outstanding shares", "shares outstanding"),
    "operatingcashflow": ("cash flow from operations", "operating cash flow"),
    "capitalexpenditures": ("capital expenditures", "capex"),
    "dividendpayout": ("dividend payout", "dividends paid", "dividend"),
}
_EXPANDED_METRIC_ALIASES = {
    "paymentsforrepurchaseofcommonstock": ("share buyback", "stock buyback", "buyback",
                                            "share repurchase", "stock repurchase", "repurchase of common stock",
                                            "repurchase payment", "payment for repurchase"),
    "shortlongtermdebttotal": ("total debt",),
}
_RELATED_METRICS = {
    "dividendpayout": "dividendpayoutcommonstock",
    "netincome": "netincomefromcontinuingoperations",
}
_STOCK_FIELDS = {name: f"{name}price" for name in ("open", "high", "low", "close", "volume")}
_RATIO_INPUTS = (
    (r"(?:p\s*/\s*e|price[- ]to[- ]earnings)", ("netincome", "commonstocksharesoutstanding")),
    (r"(?:p\s*/\s*s|price[- ]to[- ]sales)", ("totalrevenue", "commonstocksharesoutstanding")),
    (r"(?:p\s*/\s*b|price[- ]to[- ]book)", ("totalshareholderequity", "commonstocksharesoutstanding")),
    (r"dividend yield", ("dividendpayout", "commonstocksharesoutstanding")),
)
_FINANCIAL_INPUTS = (
    (r"(?:\beps\b|earnings per share)", ("netincome", "commonstocksharesoutstanding")),
    (r"\bcurrent ratio\b", ("totalcurrentassets", "totalcurrentliabilities")),
    (r"\bquick ratio\b", ("totalcurrentassets", "totalcurrentliabilities", "inventory")),
    (r"\bnet (?:profit )?margin\b", ("netincome", "totalrevenue")),
    (r"\bgross (?:profit )?margin\b", ("grossprofit", "totalrevenue")),
    (r"\boperating (?:profit )?margin\b", ("operatingincome", "totalrevenue")),
    (r"\bdebt[- ]to[- ]equity\b", ("shortlongtermdebttotal", "shorttermdebt", "longtermdebt", "totalshareholderequity")),
)
_DERIVED_FINANCIAL_INPUTS = (
    (r"\bworking capital\b", ("totalcurrentassets", "totalcurrentliabilities")),
    (r"\b(?:roe|return on (?:shareholders?[’']? )?equity)\b", ("netincome", "totalshareholderequity")),
    (r"\b(?:roa|return on (?:total )?assets)\b", ("netincome", "totalassets")),
    (r"\b(?:undervalued|book value per share|bvps)\b", ("totalshareholderequity", "commonstocksharesoutstanding")),
    (r"\b(?:leverage|(?:rely|relies|reliance|reliant) on debt)\b",
     ("shortlongtermdebttotal", "shorttermdebt", "longtermdebt", "totalshareholderequity")),
)
# retrieval.metric_bundles: lines read together with the requested ones. A ratio or margin needs its
# neighbours on the same statement, and a question naming one debt line usually needs the others. Each entry
# is (lines that trigger it, lines it adds). The added lines are optional: packed after the required evidence
# when the passage and character budgets allow, and never reported to the model as missing.
_INCOME_LINES = frozenset({"totalrevenue", "costofrevenue", "grossprofit", "operatingincome", "netincome"})
_LIQUIDITY_LINES = frozenset({"totalcurrentassets", "totalcurrentliabilities",
                              "cashandcashequivalentsatcarryingvalue", "inventory"})
_DEBT_LINES = frozenset({"shortlongtermdebttotal", "shorttermdebt", "longtermdebt", "longtermdebtnoncurrent"})
_DIVIDEND_LINES = frozenset({"dividendpayout", "dividendpayoutcommonstock"})
_STATEMENT_BUNDLES = (
    (_INCOME_LINES - {"totalrevenue"}, _INCOME_LINES),
    (_LIQUIDITY_LINES, _LIQUIDITY_LINES),
    (_DEBT_LINES, _DEBT_LINES | {"totalshareholderequity"}),
    (_DIVIDEND_LINES, _DIVIDEND_LINES),
)
# Concepts a question can name without naming a line: (pattern, family, lines). A concept is used only when
# no line of its family was requested, so "gross profit" does not also pull in net income as a concept.
_CONCEPT_INPUTS = (
    (r"\bliquidity\b|\bshort[- ]term (?:liabilities|obligations)\b|\b(?:quick|cash)(?: cash)? ratios?\b|\brepay",
     _LIQUIDITY_LINES, _LIQUIDITY_LINES),
    (r"\b(?:debts?|borrowings?|leverage[ds]?|solvency|solvent)\b",
     _DEBT_LINES | {"currentdebt", "currentlongtermdebt"}, _DEBT_LINES),
    (r"\b(?:total |shareholders?[’']? |stockholders?[’']? )?equity\b", frozenset({"totalshareholderequity"}),
     frozenset({"totalshareholderequity"})),
    (r"\bprofit(?:s|ability)?\b|\bearnings\b", _INCOME_LINES, frozenset({"netincome"})),
)
_SHARE_COUNT = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:\s+(?:thousand|million|billion))?"
                          r"\s+(?:outstanding\s+shares|shares(?:\s+outstanding)?)\b", re.I)
_CONTINUED_SHARE_COUNT = re.compile(r"\band\s+[\w.'’& -]+?\s+(?:has|have|with)\s+\d[\d,]*(?:\.\d+)?"
                                    r"(?:\s+(?:thousand|million|billion))?(?=\s*(?:[?;.]|$))", re.I)


@dataclass(frozen=True)
class Period:
    start: str
    end: str
    interval: str | None = None

    def includes(self, value: str | None) -> bool:
        return bool(value and self.start <= value <= self.end)


@dataclass
class EvidenceRoute:
    sources: tuple[str, ...]
    periods: tuple[Period, ...]
    span: Period | None
    as_of: bool
    interval: str | None
    metrics: dict[str, set[str]]
    prior_close: Period | None = None
    related_financial: frozenset[str] = frozenset()
    expanded_quarters: bool = False
    following_cutoff: str | None = None
    # retrieval.metric_bundles: financial lines named by a concept (first tier) and the lines read with the
    # requested ones (second tier). Both are in metrics["financial"] so their rows are candidates, but neither
    # makes a required slot.
    bundles: bool = False
    concept_financial: frozenset[str] = frozenset()
    bundle_financial: frozenset[str] = frozenset()

    @property
    def optional_financial(self) -> frozenset[str]:
        return self.related_financial | self.concept_financial | self.bundle_financial

    def financial_snapshot(self, period: Period) -> bool:
        return self.as_of or period.start == period.end

    def period_for_slot(self, index: int) -> Period:
        if index == -1 and self.prior_close:
            return self.prior_close
        return self.periods[index]

    def _slots(self, companies: set[str], metrics: dict[str, set[str]]) -> set[tuple]:
        return {("metric_slot", source, company, i, metric)
                for source in self.sources for metric in metrics.get(source, ())
                for company in companies for i, period in enumerate(self.periods)
                if source == "financial" or (period.start == period.end and not self.as_of and not self.span)}

    def primary_metrics(self) -> dict[str, set[str]]:
        """The requested lines, without the related, concept and bundle ones."""
        return {source: set(names) - self.optional_financial for source, names in self.metrics.items()}

    def required_slots(self, companies: set[str]) -> set[tuple]:
        """Use explicit periods only where the entity-to-period pairing is clear."""
        if not companies:
            return set()
        if self.sources == ("sentiment",):
            return {("news_slot", company) for company in companies}
        if not self.periods or (not self.expanded_quarters and
                                (len(self.periods) > 2 or (len(companies) > 1 and len(self.periods) > 1))):
            return set()
        slots = self._slots(companies, self.primary_metrics())
        if self.prior_close:
            slots.update(("metric_slot", "technical", company, -1, "closeprice") for company in companies)
        return slots

    def optional_slots(self, companies: set[str]) -> tuple[set[tuple], set[tuple]]:
        """retrieval.metric_bundles: slots to fill after the required ones, in two tiers.

        The first tier holds lines named by a concept, and every company-period pairing of the requested
        lines when there are too many companies or periods to require them. The second tier holds the lines
        read together with the requested ones. Optional slots are never reported to the model as missing.
        """
        if not self.bundles or not companies or not self.periods or self.sources == ("sentiment",):
            return set(), set()
        required = self.required_slots(companies)
        first = set() if required else self._slots(companies, self.primary_metrics())
        first |= self._slots(companies, {"financial": self.concept_financial})
        second = self._slots(companies, {"financial": self.bundle_financial})
        return first - required, second - required - first


def verified_operation(question: str, task: str) -> tuple[str, tuple[str, ...]] | None:
    """Recognize fully specified question forms safe to answer from exact rows."""
    if key_name(task) == "stockprice" and (match := _PRICE_LOOKUP.fullmatch(question)):
        companies = match["companies"]
        if not re.search(r"\b(?:compared (?:with|to)|versus|vs)\b", companies, re.I):
            return "lookup", tuple(key_name(name) for name in re.split(r"\s+and\s+", companies, flags=re.I))
    if key_name(task) == "financialtable" and _TABLE_CHANGE.fullmatch(question):
        return "change", ()
    return None


def _period(text: str) -> Period | None:
    years = re.findall(_YEAR, text)
    year = int(years[0])
    if quarter := re.search(r"Q([1-4])", text, re.I):
        end = date_end(text)
        return Period(date(year, 3 * int(quarter[1]) - 2, 1).isoformat(), end, "quarter")
    if re.fullmatch(_YEAR, text):
        return Period(f"{year}-01-01", f"{year}-12-31", "year")
    month = re.search(_MONTH, text, re.I)
    if month:
        month_number = _MONTHS[month[0].rstrip(".").lower()]
        day = re.search(rf"\b({_DAY})\b", re.sub(_YEAR, "", text))
        if day:
            value = date(year, month_number, int(re.match(r"\d+", day[1])[0])).isoformat()
            return Period(value, value)
        start = date(year, month_number, 1).isoformat()
        return Period(start, date_end(f"{year}-{month_number:02d}"))
    end = date_end(text)
    if not end:
        return None
    if re.fullmatch(rf"{_YEAR}[-/]\d{{1,2}}", text):
        return Period(end[:8] + "01", end)
    return Period(end, end)


def _quarter(year: int, quarter: int) -> Period:
    first, last = 3 * quarter - 2, 3 * quarter
    return Period(date(year, first, 1).isoformat(),
                  date(year, last, calendar.monthrange(year, last)[1]).isoformat(), "quarter")


def _quarters_within(span: Period) -> tuple[Period, ...]:
    first, last = date.fromisoformat(span.start), date.fromisoformat(span.end)
    return tuple(Period(max(q.start, span.start), min(q.end, span.end), "quarter")
                 for year in range(first.year, last.year + 1) for n in range(1, 5)
                 if (q := _quarter(year, n)).end >= span.start and q.start <= span.end)


def _query_periods(query: str, *, period_phrases: bool = False) -> tuple[tuple[Period, ...], Period | None]:
    matches = []
    dates = _DATE_WITH_PHRASES if period_phrases else _DATE
    years = set(re.findall(_YEAR, query)) if period_phrases else set()
    for match in dates.finditer(query):
        try:
            if period_phrases and match["ordinal"]:
                year = match["year"] or (next(iter(years)) if len(years) == 1 else None)
                ordinal = _ORDINAL[match["ordinal"].casefold()]
                if not year:
                    continue
                if match["part"].casefold() == "quarter":
                    value = _quarter(int(year), ordinal)
                elif ordinal in (1, 2):
                    value = Period(f"{year}-01-01" if ordinal == 1 else f"{year}-07-01",
                                   f"{year}-06-30" if ordinal == 1 else f"{year}-12-31")
                else:
                    continue
            else:
                value = _period(match[0])
        except ValueError:
            continue
        if value:
            matches.append((match, value))
    spans = []
    for (left, start), (right, end) in zip(matches, matches[1:]):
        between = query[left.end():right.start()].strip().casefold()
        preceding = query[:left.start()].rstrip().casefold()
        if (re.fullmatch(r"(?:to|through|until)(?: the(?: (?:end|start) of)?)?|[-–—]", between)
                or between == "and" and re.search(r"\bbetween$", preceding)):
            spans.append(Period(min(start.start, end.start), max(start.end, end.end)))
    periods = tuple(dict.fromkeys(period for _, period in matches))
    return periods, spans[0] if len(spans) == 1 else None


def _plural_word(word: str) -> str:
    lower = word.casefold()
    if len(word) < 4:
        return re.escape(word)
    if lower.endswith("ies"):
        return re.escape(word[:-3]) + r"(?:y|ies)"
    if lower.endswith("y") and lower[-2] not in "aeiou":
        return re.escape(word[:-1]) + r"(?:y|ies)"
    if lower.endswith("s") and not lower.endswith(("ss", "us", "is")):
        return re.escape(word[:-1]) + "s?"
    return re.escape(word) + "s?"


def metric_pattern(value: str, *, expanded: bool = False) -> re.Pattern:
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    names = {words, value, *_METRIC_ALIASES.get(key_name(value), ())}
    if expanded:
        names.update(_EXPANDED_METRIC_ALIASES.get(key_name(value), ()))
        terms = [r"[,\s-]+".join(_plural_word(word) for word in re.split(r"[,\s-]+", name))
                 for name in sorted(names, key=lambda name: (-len(name), name))]
        return re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.I)
    terms = sorted((re.escape(name).replace(r"\ ", r"[,\s-]+") for name in names), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(terms) + r")s?\b", re.I)


def _query_metrics(query: str, patterns: dict[str, dict[str, re.Pattern]], company_count: int,
                   *, derived: bool = False) -> dict[str, set[str]]:
    metrics = {}
    for source, by_metric in patterns.items():
        matches = [(match.start(), match.end(), metric) for metric, pattern in by_metric.items()
                   for match in pattern.finditer(query)]
        # Specific names such as "long-term investments" carry more information than "investments".
        metrics[source] = {metric for start, end, metric in matches
                           if not any(a <= start and end <= b and (a, b) != (start, end) for a, b, _ in matches)}
    technical = metrics.setdefault("technical", set())
    financial = metrics.setdefault("financial", set())
    uses_ratio = False
    for pattern, inputs in _RATIO_INPUTS:
        if re.search(pattern, query, re.I):
            uses_ratio = True
            technical.add("closeprice")
            financial.update(inputs)
    financial_inputs = (*_FINANCIAL_INPUTS, *_DERIVED_FINANCIAL_INPUTS) if derived else _FINANCIAL_INPUTS
    for pattern, inputs in financial_inputs:
        if re.search(pattern, query, re.I):
            financial.update(inputs)
    if uses_ratio:
        counts = list(_SHARE_COUNT.finditer(query))
        if counts:
            supplied = len(counts) + len(_CONTINUED_SHARE_COUNT.findall(query[counts[-1].end():]))
            if supplied >= max(1, company_count):
                financial.discard("commonstocksharesoutstanding")
    if not technical and re.search(r"\b(?:avg|average|change|trend|movement|return)\b.*\bstock prices?\b"
                                   r"|\bstock prices?\b.*\b(?:change|trend|movement|return)\b", query, re.I):
        technical.add("closeprice")
    return metrics


def route_evidence(query: str, example: dict, patterns: dict[str, dict[str, re.Pattern]],
                   source_type: str | None = None, *, company_count: int = 1,
                   focused: bool = False, options: dict | None = None) -> EvidenceRoute:
    options = options or {}
    task = key_name(example.get("task"))
    metrics = _query_metrics(query, patterns, company_count, derived=options.get("derived_metrics", False))
    related = ({alternate for metric, alternate in _RELATED_METRICS.items() if metric in metrics["financial"]}
               - metrics["financial"] if options.get("expanded_metric_matching") else set())
    metrics["financial"].update(related)
    technical = bool(metrics["technical"] or re.search(r"\b(?:stock|share) prices?\b", query, re.I))
    financial = bool(metrics["financial"])
    news = bool(re.search(r"\b(?:news|articles?|sentiment|press release)\b", query, re.I))
    if source_type:
        sources = (source_type,)
    elif example.get("sources"):
        # Predicted by the source classifier (data.source_retrieval_input); multi searches prices and financials.
        sources = tuple(example["sources"])
    elif focused and task == "stockprice" and financial:
        sources = ("technical", "financial") if technical else ("financial",)
    elif task in _TASK_SOURCES:
        sources = (_TASK_SOURCES[task],)
    elif task == "multipricetable":
        sources = (("technical", "financial") if technical == financial
                   else ("technical",) if technical else ("financial",))
    else:
        sources = tuple(name for name, present in (("sentiment", news), ("technical", technical),
                                                   ("financial", financial)) if present)
    phrases = options.get("period_phrases", False)
    periods, span = _query_periods(query, period_phrases=phrases)
    if not periods and isinstance(example.get("period"), str):
        periods, span = _query_periods(example["period"], period_phrases=phrases)
    expanded_quarters = False
    later = following_year_cutoff(query) if options.get("extend_following_cutoff") else None
    if later and "financial" in sources and periods and max(p.end for p in periods) < later:
        end = max(p.end for p in periods)
        tail = Period((date.fromisoformat(end) + timedelta(days=1)).isoformat(), later)
        expanded = _quarters_within(tail)
        periods = (*periods, *expanded)
        span = Period(min(p.start for p in periods), later)
        expanded_quarters = bool(expanded)
    if options.get("quarter_coverage") and "financial" in sources and _MULTIPLE_QUARTERS.search(query):
        window = span or (periods[0] if len(periods) == 1 and periods[0].interval == "year" else None)
        if window:
            periods, span = _quarters_within(window), window
            expanded_quarters = True
    quarter_word = r"quarter(?:s|ly)?" if options.get("quarter_coverage") else r"quarter(?:ly)?"
    interval = ("year" if re.search(r"\b(?:annual|annually|yearly|full[- ]year|fiscal year|year[- ]end)\b", query, re.I)
                else "quarter" if re.search(rf"\b{quarter_word}\b", query, re.I) else None)
    prior_close = None
    if (focused and "technical" in sources and len(periods) == 1 and periods[0].start == periods[0].end
            and re.search(r"\b(?:trend|movement|direction)\b", query, re.I)
            and metrics["technical"] <= {"closeprice"}):
        day = date.fromisoformat(periods[0].start)
        prior_close = Period((day - timedelta(days=7)).isoformat(), (day - timedelta(days=1)).isoformat())
        metrics["technical"].update(("openprice", "highprice", "lowprice", "closeprice"))
    if focused and sources == ("financial",) and re.search(r"\b(?:eps|earnings per share)\b.*\bgross profit\b", query, re.I):
        metrics["financial"].add("grossprofit")
    # A generic "stock price" (including ratio inputs) names no OHLC field, so close-only routing dropped the
    # open/high/low rows the question may need. Admit all four unless the question says close/closing.
    if (focused and "technical" in sources and metrics["technical"] == {"closeprice"}
            and not re.search(r"\bclos(?:e|ing)\b", query, re.I)):
        metrics["technical"].update(("openprice", "highprice", "lowprice"))
    bundles = bool(options.get("metric_bundles")) and "financial" in sources
    concept, bundle = _metric_bundles(query, metrics["financial"], set(patterns.get("financial", ()))) if bundles else (
        set(), set())
    metrics["financial"].update(concept | bundle)
    return EvidenceRoute(sources, periods, span, len(periods) == 1 and bool(re.search(r"\bas (?:of|at)\b", query, re.I)),
                         interval, metrics, prior_close, frozenset(related), expanded_quarters, later,
                         bundles=bundles, concept_financial=frozenset(concept), bundle_financial=frozenset(bundle))


def _metric_bundles(query: str, requested: set[str], known: set[str]) -> tuple[set[str], set[str]]:
    """Lines named by a concept, then lines read with the requested ones; only lines the corpus has."""
    concept = set()
    for pattern, family, lines in _CONCEPT_INPUTS:
        if not requested & family and re.search(pattern, query, re.I):
            concept.update(lines)
    concept = (concept & known) - requested
    asked = requested | concept
    bundle = set()
    for trigger, lines in _STATEMENT_BUNDLES:
        if asked & trigger:
            bundle.update(lines)
    return concept, (bundle & known) - asked


def ranking_query(query: str, route: EvidenceRoute) -> str:
    if route.sources == ("sentiment",) and route.periods and not route.as_of:
        return _DATE.sub(" ", query).strip() or query
    return query


def document_metrics(source: str, row: dict) -> dict[str, str]:
    indicator = next((value for key, value in row.items() if key_name(key) == "indicatorname"), None)
    if isinstance(indicator, str) and indicator:
        return {key_name(indicator): indicator}
    if source == "technical":
        return {_STOCK_FIELDS[key_name(key)]: key for key in row if key_name(key) in _STOCK_FIELDS}
    if source == "financial":
        return {key_name(key): key for key in row if key_name(key) in _METRIC_ALIASES}
    return {}

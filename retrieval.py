"""Route and rank dated financial evidence through a shared retrieval index."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date
from math import log1p
from pathlib import Path

from data import date_end, field, key_name
from evidence_routing import ROUTING_FLAGS, EvidenceRoute, document_metrics, metric_pattern, ranking_query, route_evidence
from utils import financial_number, read_jsonl, stable_hash, write_json


ROUTING_VERSION = "source-date-metric-v1"
BM25_ROUTING_VERSION = "bm25-question-fields-v7"
_COMPANY_SUFFIX = re.compile(r"[,\s]+(?:incorporated|inc|corporation|corp|limited|ltd|plc)\.?$", re.I)
_ARTICLE_BODY = re.compile(r'"(?:text|content|article|body|html)"\s*:\s*"', re.I)
_WORD = re.compile(r"\b\w+\b")
_NEWS_EXCERPT_CHARS = 640
_NEWS_QUERY_TERMS = {"strategy": "plans expansion investment partnership roadmap",
                     "financial": "earnings revenue profit sales results outlook buyback"}


def company_keys(doc: dict) -> set[str]:
    keys = {key_name(c) for c in (doc.get("companies") or [doc.get("company", "")]) if c}
    keys.update(key_name(s) for s in doc.get("symbols", []))
    return keys


def eligible_document(doc: dict, example: dict, strict: bool = True) -> bool:
    requested = company_keys(example)
    if requested and not requested.intersection(company_keys(doc)):
        return False
    cutoff, timestamp = example.get("cutoff"), doc.get("timestamp")
    if strict and (not cutoff or not timestamp):
        return False
    return not cutoff or bool(timestamp and timestamp <= cutoff)


def format_evidence(documents: list[dict]) -> str:
    return "\n\n".join(f"[{d['id']}] company={', '.join(d.get('companies') or [d['company']])} date={d['timestamp']} "
                        f"type={d['source_type']} timestamp_basis={d.get('timestamp_basis')}\n{d['text']}"
                        for d in documents) or "No eligible evidence. State insufficient evidence."


def article_body(text: str) -> str:
    header = _ARTICLE_BODY.search(text)
    return text[header.end():] if header else text


def news_excerpt(text: str, query: str, names: list[str]) -> str:
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        record = None  # Prepared passages may be slices of a serialized article.
    body = (field(record, ["text", "content", "article", "body", "html"])
            if isinstance(record, dict) else None)
    if not isinstance(body, str):
        body = re.split(r'",\s*"(?:type|uuid|url)"\s*:', article_body(text), maxsplit=1)[0]
        body = body.replace(r"\n", " ").replace(r'\"', '"')
    body = " ".join(body.split())
    if len(body) <= _NEWS_EXCERPT_CHARS:
        return body
    name_pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)", re.I) if names else None
    terms = {word for word in _WORD.findall(query.casefold()) if len(word) >= 4}
    starts = {0, *(match.end() for match in re.finditer(r"[.!?]\s+|\*\s*", body))}
    if name_pattern:
        starts.update(max(0, body.rfind(" ", 0, max(0, match.start() - 100)) + 1)
                      for match in name_pattern.finditer(body))
    windows = []
    for start in sorted(starts):
        end = min(len(body), start + _NEWS_EXCERPT_CHARS)
        if end < len(body):
            end = max(start, body.rfind(" ", start, end))
        window = body[start:end].strip()
        if window:
            priority = (bool(name_pattern and name_pattern.search(window)),
                        len(terms.intersection(_WORD.findall(window.casefold()))))
            windows.append((priority, window, start, end))
    if not windows:
        return body[:_NEWS_EXCERPT_CHARS] + " …"
    _, window, start, end = max(windows, key=lambda item: item[0])
    return ("… " if start else "") + window + (" …" if end < len(body) else "")


def focused_document(doc: dict, plan: EvidenceRoute, query: str, names: list[str]) -> dict:
    if doc["source_type"] == "sentiment":
        return {**doc, "text": news_excerpt(doc["text"], query, names)}
    row = doc.get("structured") or {}
    metrics = document_metrics(doc["source_type"], row)
    # Legacy records can store multiple values in one row. Keep fields selected by the question.
    requested = plan.metrics.get(doc["source_type"]) or metrics.keys()
    selected = {metrics[metric]: row[metrics[metric]] for metric in requested if metrics.get(metric) in row}
    indicator = field(row, ["indicator_name"])
    value = field(row, ["indicator_value"])
    if isinstance(indicator, str) and value is not None:
        selected = {"indicator_name": indicator, "indicator_value": value}
    if not selected:
        return doc
    details = {name: val for name, val in {
        "period": doc.get("period"), "record_date": field(row, ["date", "fiscal_date"]),
        "interval": field(row, ["interval", "reporting_interval"]),
        "unit": field(row, ["unit", "currency"]), "scale": field(row, ["scale"]),
    }.items() if val is not None}
    return {**doc, "text": json.dumps({**details, **selected}, ensure_ascii=False, sort_keys=True),
            "structured": {**details, **selected}}


def bm25_scores(query: str, texts: list[str]) -> list[float]:
    """Score the routed corpus with Okapi BM25 and nonnegative Robertson IDF."""
    terms = set(_WORD.findall(query.casefold()))
    counts, lengths, document_frequency = [], [], Counter()
    for body in texts:
        words = _WORD.findall(body.casefold())
        matches = Counter(word for word in words if word in terms)
        counts.append(matches)
        lengths.append(len(words))
        document_frequency.update(matches.keys())
    if not texts:
        return []
    mean_length = sum(lengths) / len(texts) or 1
    idf = {term: log1p((len(texts) - frequency + .5) / (frequency + .5))
           for term, frequency in document_frequency.items()}
    scores = []
    for matches, length in zip(counts, lengths):
        normalizer = 1.5 * (.25 + .75 * length / mean_length)
        scores.append(sum(idf[term] * frequency * 2.5 / (frequency + normalizer)
                          for term, frequency in matches.items()))
    return scores


@dataclass(frozen=True)
class DocumentFields:
    companies: frozenset[str]
    source: str
    timestamp: str | None
    evidence_date: str | None
    interval: str
    metrics: frozenset[str]
    report_date: str | None = None


@dataclass(frozen=True)
class Candidate:
    index: int
    score: float
    metric_fit: bool
    coverage: frozenset[tuple]
    rank: tuple


class Retriever:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.index_dir = Path(cfg["paths"]["artifacts"]) / "cache/retrieval"
        self.documents = read_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl")
        if not self.documents:
            raise ValueError("No prepared documents. Run prepare first.")
        self.identity = stable_hash({"documents": self.documents, "settings": cfg["retrieval"],
                                     "strict": cfg["data"]["strict_temporal"]})
        self.mode = "lexical"
        self.vectorizer = self.matrix = self.embedder = self.index = None
        self._fields: list[DocumentFields] = []
        self._by_company: dict[str, set[int]] = defaultdict(set)
        self._aliases: dict[str, str] = {}
        self._company_pattern: re.Pattern | None = None
        self._metric_patterns: dict[str, dict] = defaultdict(dict)

    @property
    def financial_as_of(self) -> bool:
        return self.mode == "bm25" and self.cfg["retrieval"].get("financial_as_of", True)

    @property
    def keep_partial_sources(self) -> bool:
        return self.mode == "bm25" and self.cfg["retrieval"].get("keep_partial_sources", True)

    def _prepare_routing(self) -> None:
        aliases = defaultdict(set)
        display_names, short_names = {}, {}
        self._expanded_metric_patterns: dict[str, dict] = defaultdict(dict)
        for i, doc in enumerate(self.documents):
            keys = company_keys(doc)
            names = {key_name(c): str(c).strip() for c in (doc.get("companies") or [doc.get("company", "")]) if c}
            display_names.update(names)
            if len(names) == 1:
                name, = names
                for symbol in doc.get("symbols", []):
                    aliases[key_name(symbol)].add(name)
            for key in keys:
                self._by_company[key].add(i)
            source, timestamp = doc["source_type"], doc.get("timestamp")
            structured = doc.get("structured") or {}
            metrics = document_metrics(source, structured)
            for metric, original in metrics.items():
                if metric not in self._metric_patterns[source]:
                    self._metric_patterns[source][metric] = metric_pattern(original)
                    self._expanded_metric_patterns[source][metric] = metric_pattern(original, expanded=True)
            interval = next((key_name(value) for key, value in structured.items()
                             if key_name(key) in {"interval", "reportinginterval"}), "")
            interval = {"annual": "year", "yearly": "year", "quarterly": "quarter"}.get(interval, interval)
            reporting_date = date_end(doc.get("period")) if source == "financial" else None
            report_date = (reporting_date or date_end(field(structured, ["fiscal_date", "reporting_date",
                                                                        "period_end", "date"])) or timestamp
                           if source == "financial" else None)
            self._fields.append(DocumentFields(frozenset(keys), source, timestamp, reporting_date or timestamp,
                                               interval, frozenset(metrics), report_date))
        for name, display in display_names.items():
            short_display = _COMPANY_SUFFIX.sub("", display)
            short = key_name(short_display)
            if short != name and len(short) >= 4 and short not in display_names:
                short_names[short] = short_display
                aliases[short].add(name)
        self._aliases = {alias: next(iter(names)) for alias, names in aliases.items() if len(names) == 1}
        for alias, name in self._aliases.items():
            self._by_company[name].update(self._by_company.get(alias, ()))
        names = {*display_names.values(), *(name for key, name in short_names.items() if key in self._aliases)}
        if names:
            alternatives = "|".join(map(re.escape, sorted(names, key=lambda name: (-len(name), name))))
            self._company_pattern = re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)", re.I)

    def _candidate_indices(self, plan: EvidenceRoute, companies: set[str], cutoff: str | None) -> list[int]:
        indices = set().union(*(self._by_company.get(name, ()) for name in companies)) if companies else range(
            len(self.documents))
        strict = self.cfg["data"]["strict_temporal"]
        snapshot_end = (max(period.end for period in plan.periods)
                        if self.financial_as_of and any(plan.financial_snapshot(p) for p in plan.periods) else None)
        out = []
        for index in sorted(indices):
            fields = self._fields[index]
            if plan.sources and fields.source not in plan.sources:
                continue
            if ((strict and (not fields.timestamp or not cutoff))
                    or (cutoff and (not fields.timestamp or fields.timestamp > cutoff))):
                continue
            financial_snapshot = snapshot_end and fields.source == "financial"
            if financial_snapshot and (not fields.report_date or not fields.timestamp
                                       or max(fields.report_date, fields.timestamp) > snapshot_end):
                continue
            if plan.span and not financial_snapshot and not plan.span.includes(fields.evidence_date):
                continue
            prior_close = (plan.prior_close and fields.source == "technical" and "closeprice" in fields.metrics
                           and plan.prior_close.includes(fields.evidence_date))
            if (plan.periods and not plan.span and not plan.as_of and fields.source != "financial"
                    and not prior_close and not any(period.includes(fields.evidence_date) for period in plan.periods)):
                continue
            metric_filter = fields.source == "technical" or (self.mode == "bm25" and fields.source == "financial")
            if (metric_filter and fields.metrics and plan.metrics.get(fields.source)
                    and fields.metrics.isdisjoint(plan.metrics[fields.source])):
                continue
            out.append(index)
        return out

    def _candidate(self, plan: EvidenceRoute, companies: set[str], index: int, score: float) -> Candidate | None:
        fields = self._fields[index]
        matched_companies = companies & {self._aliases.get(key, key) for key in fields.companies}
        matched_metrics = fields.metrics & plan.metrics.get(fields.source, set())
        periods_for_ranking = () if fields.source == "sentiment" and plan.span else plan.periods
        matching_dates = []
        for i, period in enumerate(periods_for_ranking):
            if self.financial_as_of and fields.source == "financial" and plan.financial_snapshot(period):
                if fields.report_date and fields.timestamp and max(fields.report_date, fields.timestamp) <= period.end:
                    matching_dates.append(i)
            elif period.includes(fields.evidence_date):
                matching_dates.append(i)
        periods = []
        for i in matching_dates:
            required_interval = plan.periods[i].interval or (plan.interval if self.mode == "bm25" else None)
            if (fields.source != "financial" or not required_interval or fields.interval == required_interval
                    or (self.mode != "bm25" and not fields.interval)):
                periods.append(i)
        if self.mode in {"lexical", "bm25"} and score <= 0 and not matched_metrics and not periods:
            return None
        coverage = {("company", company) for company in matched_companies}
        coverage.update(("period", i) for i in periods)
        coverage.update(("metric", fields.source, metric) for metric in matched_metrics)
        if plan.sources:
            coverage.add(("source", fields.source))
        coverage.update(("slot", fields.source if plan.sources else None, company, period)
                        for company in matched_companies or {None} for period in periods or [None])
        if self.mode == "bm25":
            row = self.documents[index].get("structured") or {}
            value_fields = document_metrics(fields.source, row)
            indicator = field(row, ["indicator_value"])
            usable_metrics = {metric for metric in matched_metrics
                              if financial_number(indicator if indicator is not None else row.get(value_fields[metric]))}
            if self.keep_partial_sources and matched_metrics and not usable_metrics:
                return None
            prior_close = (plan.prior_close and fields.source == "technical" and "closeprice" in matched_metrics
                           and plan.prior_close.includes(fields.evidence_date))
            coverage.update(("metric_slot", fields.source, company, period, metric)
                            for company in matched_companies for period in (
                                [-1] if prior_close else periods or [None]) for metric in usable_metrics)
        interval = fields.source == "financial" and bool(plan.interval) and fields.interval == plan.interval
        metric_fit = bool(matched_metrics) or not plan.metrics.get(fields.source)
        article_mentions = 0
        if fields.source == "sentiment" and matched_companies and self._company_pattern:
            doc = self.documents[index]
            body = article_body(doc["text"])
            mentioned = {self._aliases.get(key_name(match[0]), key_name(match[0]))
                         for match in self._company_pattern.finditer(body)}
            if self.mode == "bm25":
                for symbol in doc.get("symbols", []):
                    company = self._aliases.get(key_name(symbol))
                    if company in matched_companies and re.search(
                        rf"(?:\${re.escape(symbol)}\b|\b{re.escape(symbol)}\.[A-Z]+\b)", body, re.I
                    ):
                        mentioned.add(company)
                if not (matched_companies & mentioned):
                    return None
            article_mentions = len(matched_companies & mentioned)
            coverage.update(("news_slot", company) for company in matched_companies & mentioned)
        # Financial reports can arrive before or after a fiscal endpoint. Availability uses the
        # original cutoff, while reporting date and interval determine relevance.
        distance = 0
        if (periods_for_ranking and fields.evidence_date
                and (not matching_dates or (self.financial_as_of and fields.source == "financial"
                                            and any(plan.financial_snapshot(p) for p in periods_for_ranking)))):
            day = date.fromisoformat(fields.evidence_date).toordinal()
            distance = min(abs(day - date.fromisoformat(endpoint).toordinal())
                           for period in periods_for_ranking for endpoint in (period.start, period.end))
        rank = (bool(periods), interval, article_mentions, -distance, score, -index)
        return Candidate(index, score, metric_fit, frozenset(coverage), rank)

    def _latest_financial_slots(self, candidates: list[Candidate], plan: EvidenceRoute) -> list[Candidate]:
        latest = {}
        slots_by_index = {}
        for item in candidates:
            fields = self._fields[item.index]
            if fields.source != "financial" or not fields.report_date or not fields.timestamp:
                continue
            slots = {slot for slot in item.coverage if slot[0] == "metric_slot" and slot[3] is not None
                     and plan.financial_snapshot(plan.period_for_slot(slot[3]))}
            if slots:
                slots_by_index[item.index] = slots
            for slot in slots:
                report = (fields.report_date, fields.timestamp)
                latest[slot] = max(latest.get(slot, report), report)
        retained = []
        for item in candidates:
            fields = self._fields[item.index]
            older = {slot for slot in slots_by_index.get(item.index, ())
                     if (fields.report_date, fields.timestamp) != latest[slot]}
            retained.append(replace(item, coverage=item.coverage - older) if older else item)
        return retained

    def _shortlist(self, candidates: list[Candidate], limit: int) -> list[Candidate]:
        ranked = sorted(candidates, key=lambda item: (item.metric_fit, *item.rank), reverse=True)
        slots, parents = {}, {}
        for item in ranked:
            doc = self.documents[item.index]
            parent = doc.get("parent_id", doc["id"])
            if parent in parents:
                continue
            parents[parent] = item
            for slot in sorted((key for key in item.coverage if key[0] == "metric_slot"), key=str):
                slots.setdefault(slot, item)
        return list(dict.fromkeys((*slots.values(), *parents.values())))[:limit]

    def _embedding_path(self) -> Path | None:
        configured = self.cfg["retrieval"].get("embedding_path")
        if configured:
            p = Path(configured)
            p = p if p.is_absolute() else Path(self.cfg["paths"]["models"]) / p
            if not p.is_dir():
                raise FileNotFoundError(f"Configured embedding checkpoint missing: {p}")
            return p
        from models import discover_checkpoints
        if not Path(self.cfg["paths"]["models"]).is_dir():
            return None
        candidates = [m for m in discover_checkpoints(self.cfg["paths"]["models"],
                                                      self.cfg["models"]["discovery_depth"])
                      if m["role"] == "embedding" and m["backend"] == "hf"]
        if len(candidates) > 1:
            raise ValueError("Multiple embeddings found. Set retrieval.embedding_path.")
        return Path(candidates[0]["path"]) if candidates else None

    def build(self) -> dict:
        import numpy as np
        mode = self.cfg["retrieval"]["mode"]
        if mode not in {"auto", "lexical", "bm25", "dense"}:
            raise ValueError("retrieval.mode must be auto, lexical, bm25 or dense")
        embedding = self._embedding_path() if mode in {"auto", "dense"} else None
        if mode == "dense" and embedding is None:
            raise ValueError("Dense retrieval requested but no local embedding checkpoint found")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        texts = [d["text"] for d in self.documents]
        if mode == "bm25":
            self.mode = "bm25"
        elif embedding:
            # A present but incompatible checkpoint/dependency is an error, not a silent fallback.
            import faiss
            from sentence_transformers import SentenceTransformer
            from models import describe
            device = self.cfg["retrieval"].get("device", "cpu")
            if self.cfg["models"].get("require_gpu", False):
                import torch
                if not str(device).startswith("cuda") or not torch.cuda.is_available():
                    raise RuntimeError("GPU-only embedding inference requires retrieval.device: cuda "
                                       "and a visible CUDA device")
            self.embedder = SentenceTransformer(str(embedding), local_files_only=True, device=device)
            self.identity = stable_hash([self.identity, describe(embedding, "hf")["identity"]])
            vectors_path = self.index_dir / (self.identity + ".npy")
            vectors = (np.load(vectors_path, allow_pickle=False) if vectors_path.exists() else
                       self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False))
            vectors = np.asarray(vectors, dtype="float32")
            if not vectors_path.exists():
                np.save(vectors_path, vectors, allow_pickle=False)
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            self.mode = "dense"
        else:
            from scipy.sparse import load_npz, save_npz
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                              token_pattern=r"(?u)\b\w+\b")
            # Fit deterministically. Persist sparse matrices without unsafe pickle loading.
            matrix = self.vectorizer.fit_transform(texts)
            path = self.index_dir / (self.identity + ".npz")
            self.matrix = load_npz(path) if path.exists() else matrix
            if not path.exists():
                save_npz(path, matrix)
        report = {"identity": self.identity, "mode": self.mode, "documents": len(texts),
                  "embedding_path": str(embedding) if embedding else None,
                  "routing": BM25_ROUTING_VERSION if self.mode == "bm25" else ROUTING_VERSION}
        write_json(self.index_dir / "index_manifest.json", report)
        return report

    def search(self, query: str, example: dict, top_k: int | None = None,
               source_type: str | None = None, *, trace: dict | None = None) -> list[dict]:
        import numpy as np
        if self.mode != "bm25" and self.matrix is None and self.index is None:
            self.build()
        settings = self.cfg["retrieval"]
        top_k = top_k or settings["top_k"]
        focused = self.mode == "bm25"
        candidate_k = settings.get("candidate_k", 30)
        max_chars = settings.get("max_evidence_chars", 12000)
        if focused and (not 1 <= top_k <= candidate_k or max_chars < 1):
            raise ValueError("BM25 requires 1 <= top_k <= candidate_k and a positive max_evidence_chars")
        public = {name: example.get(name) for name in ("company", "companies", "task", "period", "cutoff")}
        if example.get("sources"):
            # A predicted source set (experiments.retrieval_source_predictions). Only present when set, so
            # earlier retrieval cache keys are unchanged.
            public["sources"] = list(example["sources"])
        version = BM25_ROUTING_VERSION if focused else ROUTING_VERSION
        options = {key: settings.get(key, True) for key in ROUTING_FLAGS} if focused else {}
        if focused and settings.get("metric_bundles", False):
            # Off by default and absent from the cache key when off, so earlier retrieval caches still apply.
            options["metric_bundles"] = True
        key = stable_hash([self.identity, version, query, public, top_k, source_type,
                           self.financial_as_of, self.keep_partial_sources, options] if focused else
                          [self.identity, version, query, public, top_k, source_type])
        cache = self.index_dir / (key + ".json")
        if cache.exists():
            saved = json.loads(cache.read_text())
            if not focused:
                return saved
            if trace is not None:
                trace.update(saved["trace"], cache_hit=True)
            return saved["evidence"]
        if not self._fields:
            self._prepare_routing()
        keys = company_keys(public)
        if self._company_pattern:
            keys.update(key_name(match[0]) for match in self._company_pattern.finditer(query))
        companies = {self._aliases.get(name, name) for name in keys}
        patterns = self._expanded_metric_patterns if options.get("expanded_metric_matching") else self._metric_patterns
        plan = route_evidence(query, public, patterns, source_type, company_count=len(companies),
                              focused=focused, options=options)
        cutoff = public["cutoff"]
        if plan.following_cutoff and (not cutoff or cutoff < plan.following_cutoff):
            cutoff = plan.following_cutoff
        if plan.as_of and cutoff:
            cutoff = min(cutoff, plan.periods[0].end)
        indices = self._candidate_indices(plan, companies, cutoff)
        if not indices and not focused:
            return []
        ranked_query = ranking_query(query, plan)
        if focused:
            if "sentiment" in plan.sources:
                expanded = [terms for topic, terms in _NEWS_QUERY_TERMS.items()
                            if re.search(rf"\b{topic}\b", query, re.I)]
                ranked_query = " ".join((ranked_query, *expanded))
            scores = bm25_scores(ranked_query, [article_body(self.documents[i]["text"])
                                                 if self._fields[i].source == "sentiment"
                                                 else self.documents[i]["text"] for i in indices])
        elif self.mode == "dense":
            q = np.asarray(self.embedder.encode([ranked_query], normalize_embeddings=True), dtype="float32")
            vectors = np.stack([self.index.reconstruct(i) for i in indices])
            scores = vectors @ q[0]
        else:
            scores = (self.matrix[indices] @ self.vectorizer.transform([ranked_query]).T).toarray().ravel()
        candidates = [candidate for index, score in zip(indices, scores)
                      if (candidate := self._candidate(plan, companies, index, float(score))) is not None]
        if self.financial_as_of:
            candidates = self._latest_financial_slots(candidates, plan)
        results, covered, selected_sources = [], set(), set()
        used_chars = 0
        required = plan.required_slots(companies) if focused else set()
        # retrieval.metric_bundles: optional slots, filled after the required ones and never reported as gaps.
        first_tier, second_tier = plan.optional_slots(companies) if focused else (set(), set())
        wanted = required | first_tier | second_tier
        primary = plan.primary_metrics() if plan.bundles else {}

        def in_range_primary(item) -> bool:
            """A requested line inside the question's date range: packed before second-tier lines, which would
            otherwise displace the in-between periods of a range question."""
            fields = self._fields[item.index]
            return bool(plan.span and fields.metrics & primary.get(fields.source, set())
                        and plan.span.includes(fields.evidence_date))
        required_sources = {slot[1] for slot in required if slot[0] == "metric_slot"}
        selected_ids = {}
        if focused:
            names = [name for name in (public["companies"] or [public["company"]]) if name]
            if self._company_pattern:
                names.extend(match[0] for match in self._company_pattern.finditer(query))
            names = list(dict.fromkeys(names))
            company_names = {self._aliases.get(key_name(name), key_name(name)): name for name in names}
            # Probe every eligible row for each required field before the general shortlist is truncated.
            # Reserve one candidate per field, with the same cutoff and company filters as the main search.
            best_by_slot = {}
            parents_by_slot = defaultdict(set)
            for item in candidates:
                for slot in item.coverage & wanted:
                    doc = self.documents[item.index]
                    parents_by_slot[slot].add(doc.get("parent_id", doc["id"]))
                    previous = best_by_slot.get(slot)
                    if previous is None or item.rank > previous.rank:
                        best_by_slot[slot] = item
            if self.keep_partial_sources:
                required_sources -= {slot[1] for slot in required - best_by_slot.keys() if slot[0] == "metric_slot"}
            candidates = self._shortlist(candidates, candidate_k)
            # Required slots first, so optional ones can never push a required row out of the shortlist. With
            # metric_bundles, requested lines inside the question's range come before the second tier.
            in_range = sorted((item for item in candidates if in_range_primary(item)), key=lambda item: item.rank,
                              reverse=True)
            reserved = [*(best_by_slot[slot] for tier in (required, first_tier)
                          for slot in sorted(tier & best_by_slot.keys())),
                        *in_range, *(best_by_slot[slot] for slot in sorted(second_tier & best_by_slot.keys()))]
            candidates = list(dict.fromkeys([*reserved, *candidates]))[:candidate_k]
            excerpts = {item.index: focused_document(self.documents[item.index], plan, ranked_query, names)
                        for item in candidates}
            sizes = {index: len(format_evidence([doc])) for index, doc in excerpts.items()}
        for _ in range(min(top_k, len(candidates))):
            remaining = [candidate for candidate in candidates
                         if self.documents[candidate.index].get("parent_id", self.documents[candidate.index]["id"])
                         not in selected_sources and (not focused or used_chars + sizes[candidate.index]
                                                      + (2 if results else 0) <= max_chars)
                         and (self._fields[candidate.index].source not in required_sources or
                              bool(candidate.coverage & (wanted - covered)))]
            if not remaining:
                break
            best = max(remaining, key=lambda item: (
                len(item.coverage & (required - covered)),
                len(item.coverage & (first_tier - covered)), in_range_primary(item),
                len(item.coverage & (second_tier - covered)),
                # Keep one slot for each requested source before filling in other evidence.
                len(plan.sources) > 1 and ("source", self._fields[item.index].source) not in covered,
                item.metric_fit, focused and sum(key[0] == "metric_slot" for key in item.coverage - covered),
                len(item.coverage - covered), *item.rank,
            ))
            doc = excerpts[best.index] if focused else self.documents[best.index]
            selected_sources.add(doc.get("parent_id", doc["id"]))
            covered.update(best.coverage)
            if focused:
                for slot in best.coverage & wanted:
                    selected_ids.setdefault(slot, doc["id"])
                used_chars += sizes[best.index] + (2 if results else 0)
            results.append({**doc, "score": best.score})
        saved = results
        if focused:
            def describe(slot):
                if slot[0] == "news_slot":
                    item = {"source": "sentiment", "company": company_names.get(slot[1], slot[1]),
                            "metric": "company news passage",
                            "start": plan.span.start if plan.span else None, "end": cutoff}
                else:
                    _, source, company, period_index, metric = slot
                    period = plan.period_for_slot(period_index)
                    item = {"source": source, "company": company_names.get(company, company),
                            "metric": metric, "start": period.start,
                            "end": period.end, "interval": period.interval or plan.interval}
                    if self.financial_as_of and source == "financial" and plan.financial_snapshot(period):
                        item["match_policy"] = "latest_on_or_before"
                item["status"] = ("packed" if slot in selected_ids else
                                  "packing" if slot in best_by_slot else "no_matching_candidate")
                item["evidence_id"] = selected_ids.get(slot)
                item["matching_parents"] = len(parents_by_slot[slot])
                return item

            diagnostics = {"eligible_chunks": len(indices), "evidence_chars": used_chars,
                           "required_inputs": [describe(slot) for slot in sorted(required)],
                           "candidates": [{"id": self.documents[item.index]["id"],
                                           "parent_id": self.documents[item.index].get("parent_id", self.documents[item.index]["id"]),
                                           "score": item.score} for item in candidates]}
            if plan.bundles:
                diagnostics["optional_inputs"] = [{**describe(slot), "tier": tier}
                                                  for tier, slots in ((1, first_tier), (2, second_tier))
                                                  for slot in sorted(slots)]
            if plan.following_cutoff and cutoff != public["cutoff"]:
                diagnostics["extended_cutoff"] = cutoff
            if trace is not None:
                trace.update(diagnostics, cache_hit=False)
            saved = {"trace": diagnostics, "evidence": results}
        write_json(cache, saved)
        return results

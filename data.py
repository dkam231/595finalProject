"""Official-source download (explicit only), schema audit and gold-free evidence."""
from __future__ import annotations

import calendar
import json
import re
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from utils import file_hash, stable_hash, write_json, write_jsonl

SOURCE_FILES = {"QA.json": "qa", "data/FinancialTable.json": "financial",
                "data/News.json": "sentiment", "data/StockPrice.json": "technical"}
FORBIDDEN = {"answer", "answers", "groundtruth", "goldanswer", "reasoning", "cot",
             "chainofthought", "referenceanswer", "solution", "explanation", "response"}
_FOLLOWING_PERIODS = re.compile(
    r"\b(?:(?:following|subsequent|remaining|rest of the) (?:fiscal )?quarters|"
    r"(?:rest|remainder) of (?:the|that|this) (?:fiscal )?year)\b", re.I,
)


def key_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def field(row: dict, names: list[str], default: Any = None) -> Any:
    keys = {key_name(k): k for k in row}
    for name in names:
        if key_name(name) in keys:
            return row[keys[key_name(name)]]
    return default


def remove_labels(value: Any) -> Any:
    """Defense in depth for corpus documents; QA dictionaries are never indexed."""
    if isinstance(value, dict):
        return {k: remove_labels(v) for k, v in value.items() if key_name(k) not in FORBIDDEN}
    if isinstance(value, list):
        return [remove_labels(v) for v in value]
    return value


def date_end(value: Any) -> str | None:
    """Normalize an explicit date or period to its end, never infer publication."""
    if isinstance(value, (dict, list, bool)):
        return None  # A column/range object is not one document's availability date.
    text = str(value or "").strip()
    match = re.search(r"\b(20\d{2}|19\d{2})[-/](\d{1,2})[-/](\d{1,2})(?=\b|T)", text)
    try:
        if match:
            y, m, d = map(int, match.groups())
            return date(y, m, d).isoformat()
        match = re.search(r"\b(20\d{2}|19\d{2})\s*[- ]?Q([1-4])\b", text, re.I)
        if not match:
            reverse = re.search(r"\bQ([1-4])\s*[- ,]?\s*(20\d{2}|19\d{2})\b", text, re.I)
            if reverse:
                match_values = (int(reverse[2]), int(reverse[1]))
            else:
                match_values = None
        else:
            match_values = tuple(map(int, match.groups()))
        if match_values:
            y, q = match_values
            m = 3 * q
            return date(y, m, calendar.monthrange(y, m)[1]).isoformat()
        match = re.fullmatch(r"(20\d{2}|19\d{2})[-/](\d{1,2})", text)
        if match:
            y, m = map(int, match.groups())
            return date(y, m, calendar.monthrange(y, m)[1]).isoformat()
        if re.fullmatch(r"(20\d{2}|19\d{2})", text):
            return text + "-12-31"
    except ValueError:
        return None
    return None


def following_year_cutoff(question: str) -> str | None:
    if _FOLLOWING_PERIODS.search(question):
        anchor = question_cutoff(question)
        return anchor[:4] + "-12-31" if anchor else None
    return None


def question_cutoff(question: str, *, extend_following: bool = False) -> str | None:
    """Latest unambiguous explicit date/quarter/year; no gold or reasoning access."""
    if extend_following and (later := following_year_cutoff(question)):
        return later
    tokens = re.findall(r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b|"
                        r"\b(?:19|20)\d{2}\s*[- ]?Q[1-4]\b|\bQ[1-4]\s*[- ,]?\s*(?:19|20)\d{2}\b", question, re.I)
    dates = [d for t in tokens if (d := date_end(t))]
    months = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
    months.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
    for month, day, year in re.findall(r"\b([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?[,]?\s+((?:19|20)\d{2})\b", question, re.I):
        if month.lower() in months:
            try:
                dates.append(date(int(year), months[month.lower()], int(day)).isoformat())
            except ValueError:
                pass
    for day, month, year in re.findall(r"\b(\d{1,2})\s+([A-Za-z]+)\.?[,]?\s+((?:19|20)\d{2})\b", question, re.I):
        if month.lower() in months:
            try:
                dates.append(date(int(year), months[month.lower()], int(day)).isoformat())
            except ValueError:
                pass
    if dates:
        return max(dates)
    # A month name with a year is more specific than the whole year.
    for m, y in re.findall(r"\b([A-Za-z]+)\s+(20\d{2}|19\d{2})\b", question):
        if m.lower() in months:
            dates.append(date_end(f"{y}-{months[m.lower()]:02d}"))
    if dates:
        return max(dates)
    years = re.findall(r"\b(?:19|20)\d{2}\b", question)
    return max(years) + "-12-31" if years else None


def records(value: Any, qa: bool, aliases: dict, pointer: str = "",
            inherited: dict | None = None) -> Iterator[tuple[str, dict, dict]]:
    """Support row arrays and company/period keyed objects; retain JSON pointers.

    Unknown layouts fail preparation rather than being declared validated. The
    schema audit describes key layouts so aliases can be updated on the server.
    """
    inherited = dict(inherited or {})
    if isinstance(value, list):
        for i, item in enumerate(value):
            yield from records(item, qa, aliases, f"{pointer}/{i}", inherited)
    elif isinstance(value, dict):
        if qa and field(value, aliases["question"]) is not None:
            yield pointer, value, inherited
            return
        scalars = {k: v for k, v in value.items() if not isinstance(v, (dict, list))}
        nested = {k: v for k, v in value.items() if isinstance(v, (dict, list))}
        # A source with publication/date or a text/table payload is a document.
        dated = field(value, ["date", "timestamp", "published_at", "published", "period", "time", "year"])
        payload = field(value, ["content", "text", "article", "body", "table", "html", "close", "open"])
        if not qa and (dated is not None or payload is not None or not nested):
            yield pointer, value, inherited
            return
        for k, item in nested.items():
            meta = {**inherited, **scalars}
            if date_end(k):
                meta.setdefault("period", k)
            elif key_name(k) not in {"data", "records", "items", "questions", "qa", "examples",
                                     "financialtable", "news", "stockprice", "train", "test", "validation"}:
                # Company keys in corpus; category keys in QA.
                meta.setdefault("task" if qa else "company", k)
            escaped = k.replace("~", "~0").replace("/", "~1")
            yield from records(item, qa, aliases, f"{pointer}/{escaped}", meta)


def download_dataset(cfg: dict) -> dict:
    """Download exactly four JSON files from a resolved official GitHub commit.

    No archive extraction, model downloads, charts, or hidden network fallback.
    Existing files with a different revision are never overwritten implicitly.
    """
    raw = Path(cfg["paths"]["data"]) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    revision = cfg["data"]["revision"]
    if not re.fullmatch(r"[A-Za-z0-9._-]+", revision):
        raise ValueError("Dataset revision must be a branch, tag or commit without slashes")
    base = "https://api.github.com/repos/lijunfeng99/FinTMMBench"
    def fetch(url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": "595finalProject/1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    commit = json.loads(fetch(base + "/commits/" + revision))["sha"]
    lock_path = raw / "download_manifest.json"
    old = json.loads(lock_path.read_text()) if lock_path.exists() else None
    if old and old["commit"] != commit:
        raise ValueError("Existing data uses a different commit. Set data.revision to " + old["commit"] +
                         " or use a new paths.data directory.")
    if not old:
        if any((raw / name).exists() for name in SOURCE_FILES):
            raise ValueError("Existing raw files have no download manifest. Prepare without --download, "
                             "or select an empty paths.data directory.")
        old = {"repository": cfg["data"]["source"], "commit": commit, "sha256": {}}
        write_json(lock_path, old)
    hashes = {}
    for name in SOURCE_FILES:
        path = raw / name
        if not path.exists():
            payload = fetch(f"https://raw.githubusercontent.com/lijunfeng99/FinTMMBench/{commit}/{name}")
            json.loads(payload)  # Reject error responses and Git LFS pointers.
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            temporary.write_bytes(payload)
            temporary.replace(path)
        digest = file_hash(path)
        if old and name in old["sha256"] and old["sha256"][name] != digest:
            raise ValueError(f"Existing downloaded file changed: {path}")
        hashes[name] = digest
        old["sha256"][name] = digest
        write_json(lock_path, old)
    manifest = {"repository": cfg["data"]["source"], "commit": commit, "sha256": hashes,
                "condition": "text and structured data; chart files not downloaded"}
    write_json(lock_path, manifest)
    return manifest


def normalize_example(row: dict, aliases: dict, pointer: str, inherited: dict | None = None) -> dict:
    metadata = {**(inherited or {}), **row}
    question = field(row, aliases["question"])
    gold = field(row, aliases["answer"])
    annotations = field(row, ["answers"], [])
    if isinstance(annotations, list) and annotations and all(isinstance(a, dict) and "answer" in a for a in annotations):
        gold_answers = [a["answer"] for a in annotations]
        if gold is None:
            gold = gold_answers[0]
    else:
        gold_answers = [gold] if gold is not None else []
    if not isinstance(question, str) or not question.strip() or gold is None:
        raise ValueError("Question must be nonempty text and answer must exist")
    question = " ".join(question.split())
    period = field(metadata, aliases["period"])
    cutoff = date_end(field(metadata, aliases["cutoff"])) or date_end(period) or question_cutoff(question)
    refs = field(metadata, aliases["refs"], [])
    refs = refs if isinstance(refs, list) else [refs]
    if not refs and isinstance(annotations, list):
        for annotation in annotations:
            if isinstance(annotation, dict):
                sources = annotation.get("source", [])
                refs.extend(sources if isinstance(sources, list) else [sources])
    modality = str(field(row, ["modality", "source_type", "data_type", "type"], ""))
    company = field(metadata, aliases["company"], "")
    if isinstance(company, dict):
        raise ValueError("Dictionary company metadata requires an explicit schema adapter")
    companies = [str(c) for c in company if c] if isinstance(company, list) else [str(company)] if company else []
    # Conservative exclusion of any known chart-dependent question.
    chart = bool(re.search(r"chart|\.png\b|\.jpg\b|image", json.dumps(refs) + " " + modality + " " + question, re.I))
    return {"id": str(field(row, aliases["id"], "qa-" + stable_hash(pointer)[:16])),
            "question": question, "gold_answer": gold, "gold_answers": gold_answers,
            "task": str(field(metadata, aliases["task"], "unknown")),
            "subtasks": field(metadata, ["subtask", "subtasks"], []),
            "company": companies[0] if companies else "", "companies": companies,
            "period": period, "cutoff": cutoff, "evidence_refs": refs,
            "source": {"file": "QA.json", "pointer": pointer}, "requires_chart": chart}


def source_document(row: dict, inherited: dict, source_type: str, pointer: str, filename: str) -> dict:
    clean = remove_labels({**inherited, **row})
    company = field(clean, ["company", "ticker", "symbol", "stock", "stock_code", "company_name"], "")
    companies = [str(c) for c in company if c] if isinstance(company, list) else [str(company)] if company else []
    symbols = field(clean, ["Symbol", "ticker", "stock_code"], [])
    symbols = [str(s) for s in symbols if s] if isinstance(symbols, list) else [str(symbols)] if symbols else []
    published = field(clean, ["published_at", "publication_date", "published", "timestamp", "date", "datetime"])
    period = field(clean, ["period", "reporting_period", "time", "year", "fiscal_date"])
    stamp = date_end(published) or date_end(period)
    explicit_publication = field(clean, ["published_at", "publication_date", "published"])
    timestamp_basis = "source_date" if date_end(published) else "period_end_proxy" if stamp else "unknown"
    if source_type == "financial" and stamp and not date_end(explicit_publication):
        # Reporting dates alone do not establish filing/publication availability.
        timestamp_basis = "period_end_proxy"
    original_id = field(clean, ["uuid", "id"])
    structured = {k: v for k, v in clean.items() if key_name(k) not in {"text", "content", "article", "body", "html"}}
    return {"id": str(original_id) if original_id else source_type + "-" + stable_hash([filename, pointer])[:18],
            "source_type": source_type, "company": companies[0] if companies else "", "companies": companies,
            "symbols": symbols,
            "timestamp": stamp, "period": period,
            "timestamp_basis": timestamp_basis,
            "text": json.dumps(clean, ensure_ascii=False, sort_keys=True), "structured": structured,
            "provenance": {"file": filename, "pointer": pointer}}


def prepare_dataset(cfg: dict, download: bool = False) -> dict:
    if download:
        download_dataset(cfg)
    base = Path(cfg["paths"]["data"])
    raw, processed = base / "raw", base / "processed"
    aliases = cfg["data"]["fields"]
    loaded, audit, docs, rejects = {}, {}, [], []
    for filename, kind in SOURCE_FILES.items():
        path = raw / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. On your server: python main.py prepare --download")
        payload = json.loads(path.read_text())
        found = list(records(payload, kind == "qa", aliases))
        if not found:
            raise ValueError(f"No recognized {kind} rows in {path}; top-level type={type(payload).__name__}. "
                             "Inspect the raw schema and edit data.fields; nothing was inferred from gold.")
        audit[filename] = {"sha256": file_hash(path), "recognized_records": len(found),
                           "top_level_type": type(payload).__name__,
                           "sample_keys": [list(row) for _, row, _ in found[:3]]}
        if kind == "qa":
            loaded["qa"] = found
        else:
            for pointer, row, inherited in found:
                doc = source_document(row, inherited, kind, pointer, filename)
                # Split large documents by character windows; never silently truncate.
                length = cfg["data"]["max_passage_chars"]
                overlap = cfg["data"]["passage_overlap_chars"]
                if not 0 <= overlap < length:
                    raise ValueError("Passage overlap must be >=0 and less than passage length")
                for n, start in enumerate(range(0, max(1, len(doc["text"])), length - overlap)):
                    docs.append({**doc, "parent_id": doc["id"], "id": doc["id"] + f"-{n}",
                                 "text": doc["text"][start:start + length]})
    companies = sorted({c for d in docs for c in d.get("companies", [d["company"]]) if c}, key=len, reverse=True)
    symbols = sorted({s for d in docs for s in d.get("symbols", []) if len(s) >= 2})
    examples, seen = [], set()
    for pointer, row, inherited in loaded["qa"]:
        try:
            ex = normalize_example(row, aliases, pointer, inherited)
            if ex["id"] in seen:
                raise ValueError(f"Duplicate example ID: {ex['id']}")
            seen.add(ex["id"])
            if not ex["company"]:
                matches = [c for c in companies if re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)",
                                                            ex["question"], re.I)]
                # Multiple explicitly named companies are valid comparison questions.
                # Tickers are matched case-sensitively to avoid words such as "on".
                matches.extend(s for s in symbols if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", ex["question"]))
                if matches:
                    ex["company"] = matches[0]
                    ex["companies"] = sorted(set(matches))
            reasons = []
            if ex["requires_chart"]:
                reasons.append("chart_dependent_text_condition")
            if not ex["company"]:
                reasons.append("missing_company")
            if not ex["cutoff"] and cfg["data"]["strict_temporal"]:
                reasons.append("missing_cutoff")
            ex["eligibility"] = "excluded" if reasons else "eligible"
            ex["exclusion_reasons"] = reasons
            examples.append(ex)
        except (ValueError, TypeError) as exc:
            rejects.append({"id": "invalid-" + stable_hash(pointer)[:16], "source_pointer": pointer,
                            "eligibility": "invalid", "error": str(exc)})
    dataset_version = stable_hash({"files": audit, "normalizer": file_hash(Path(__file__)), "settings": cfg["data"]})
    for ex in examples:
        ex["dataset_version"] = dataset_version
    report = {"dataset_version": dataset_version, "files": audit, "examples": len(examples),
              "invalid_examples": len(rejects), "eligible": sum(e["eligibility"] == "eligible" for e in examples),
              "excluded": sum(e["eligibility"] == "excluded" for e in examples),
              "tasks": dict(Counter(e["task"] for e in examples)), "passages": len(docs),
              "subtasks": dict(Counter(s for e in examples for s in
                                       (e["subtasks"] if isinstance(e["subtasks"], list) else [e["subtasks"]]))),
              "exclusion_reasons": dict(Counter(reason for e in examples for reason in e["exclusion_reasons"])),
              "undated_passages": sum(d["timestamp"] is None for d in docs),
              "period_proxy_passages": sum(d["timestamp_basis"] == "period_end_proxy" for d in docs),
              "scope": "retrospective text/structured-data condition, not full multimodal benchmark"}
    write_jsonl(processed / "examples.jsonl", examples)  # Private evaluation-only labels.
    write_jsonl(processed / "documents.jsonl", docs)
    write_jsonl(processed / "invalid_examples.jsonl", rejects)
    write_json(processed / "dataset_report.json", report)
    if not report["eligible"]:
        raise ValueError(f"No eligible examples; inspect {processed / 'dataset_report.json'} and schema aliases")
    return report


def inference_input(example: dict, *, expose_task: bool = True) -> dict:
    """Allowlist: gold/reference reasoning never enters generation or retrieval.

    With expose_task=False the benchmark's task label is withheld too, so retrieval routes by the
    question's wording and the prompt never names the task type.
    """
    keys = ("id", "question", "task", "company", "companies", "period", "cutoff", "dataset_version")
    return {key: example.get(key) for key in keys if expose_task or key != "task"}


TASK_TYPES = ("FinancialTable", "StockPrice", "NewsSentiment", "NewsEvent", "MultiPriceTable")


def load_task_predictions(path: str | Path) -> dict[str, dict]:
    """Held-out question-type predictions from scripts/task_classifier, keyed by example id."""
    predictions = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("task") not in TASK_TYPES or not 0.0 <= float(row.get("confidence", -1)) <= 1.0:
            raise ValueError(f"Malformed task prediction in {path}: {line[:200]}")
        predictions[row["id"]] = row
    if not predictions:
        raise ValueError(f"No task predictions in {path}")
    return predictions


def retrieval_input(public: dict, prediction: dict, min_confidence: float) -> tuple[dict, dict]:
    """Route retrieval by a predicted question type without exposing any type to the prompt.

    Returns the input to search with and a record of the decision. A prediction below
    min_confidence is ignored, so retrieval falls back to routing by the question's wording.
    The prompt input (public) is never modified.
    """
    if "task" in public:
        raise ValueError("Predicted-type routing requires an inference input without the task label")
    if prediction.get("dataset_version") != public.get("dataset_version"):
        raise ValueError(f"Task prediction for {public.get('id')} is for another dataset version")
    used = float(prediction["confidence"]) >= min_confidence
    record = {"predicted": prediction["task"], "confidence": float(prediction["confidence"]),
              "min_confidence": min_confidence, "used": used}
    return ({**public, "task": prediction["task"]} if used else public), record


# experiments.retrieval_source_predictions: a classifier (scripts/task_classifier/train_source_classifier.py)
# predicts which sources a question needs: one of the three source types, or multi (prices + financial
# statements, the only mix the benchmark cites). A single-source class routes exactly as the matching task type
# does; multi searches both sources whatever the wording says.
SOURCE_CLASSES = {"technical": ("technical",), "financial": ("financial",), "sentiment": ("sentiment",),
                  "multi": ("technical", "financial")}
SOURCE_CLASS_TASK = {"technical": "StockPrice", "financial": "FinancialTable", "sentiment": "NewsSentiment"}
SOURCE_POLICIES = ("replace", "union")


def load_source_predictions(path: str | Path) -> dict[str, dict]:
    """Held-out source-class predictions from scripts/task_classifier, keyed by example id."""
    predictions = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (row.get("source_class") not in SOURCE_CLASSES
                or not 0.0 <= float(row.get("confidence", -1)) <= 1.0):
            raise ValueError(f"Malformed source prediction in {path}: {line[:200]}")
        predictions[row["id"]] = row
    if not predictions:
        raise ValueError(f"No source predictions in {path}")
    return predictions


def source_retrieval_input(public: dict, search: dict, prediction: dict, min_confidence: float,
                           policy: str) -> tuple[dict, dict]:
    """Route retrieval by a predicted source class; the prompt input (public) is never modified.

    replace: the source class alone routes retrieval (a single class as its task type, multi as both sources);
    any task prediction in search is dropped. union: search (routed by the task classifier, if any) is kept
    and a multi prediction adds both sources. A prediction below min_confidence leaves search unchanged.
    """
    if policy not in SOURCE_POLICIES:
        raise ValueError(f"retrieval_source_policy must be one of {SOURCE_POLICIES}, not {policy!r}")
    if "task" in public:
        raise ValueError("Predicted-source routing requires an inference input without the task label")
    if prediction.get("dataset_version") != public.get("dataset_version"):
        raise ValueError(f"Source prediction for {public.get('id')} is for another dataset version")
    source_class = prediction["source_class"]
    used = float(prediction["confidence"]) >= min_confidence
    record = {"predicted": source_class, "confidence": float(prediction["confidence"]),
              "min_confidence": min_confidence, "policy": policy, "used": used}
    if not used:
        return search, record
    if source_class == "multi":
        base = {k: v for k, v in search.items() if k != "task"} if policy == "replace" else search
        return {**base, "sources": list(SOURCE_CLASSES["multi"])}, record
    if policy == "union":
        return search, record
    return {**{k: v for k, v in search.items() if k != "task"}, "task": SOURCE_CLASS_TASK[source_class]}, record

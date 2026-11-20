"""
Shared data access for FinTMMBench.

Temporary version written for the baselines; Member 2 (Data and Pipeline Lead)
owns this module and may replace the internals. Please keep the public functions
and the context dict format stable, since every configuration imports them:

    from data import load_qa, load_subset, get_item, build_contexts, join_contexts, group_by_type

Context format (one dict per source record):
    {"type": "News" | "FinancialTable" | "StockPrice",
     "source_id": "News-4a7d...",
     "text": "[News, 2022-08-01] CDW Corp expected to ..."}
"""
import json
import re
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"                      # FinTMMBench repo
SUBSET_PATH = PROJECT_ROOT / "subsets" / "baseline_subset.json"   # made by make_subset.py
QA_PATH = DATA_ROOT / "QA.json"
RAW_DIR = DATA_ROOT / "data"
CHART_DIR = RAW_DIR / "Chart"

TEXT_SOURCE_TYPES = ("News", "FinancialTable", "StockPrice")


# ---------------------------------------------------------------- loading

@lru_cache(maxsize=1)
def load_qa() -> list[dict]:
    """All 5,676 QA items, in file order."""
    with open(QA_PATH, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _qa_by_uuid() -> dict[str, dict]:
    return {item["uuid"]: item for item in load_qa()}


def get_item(uuid: str) -> dict:
    """Look up one QA item by its uuid."""
    return _qa_by_uuid()[uuid]


def load_subset(path: Path | str = SUBSET_PATH) -> list[dict]:
    """The fixed experiment subset (made once by make_subset.py), in saved order."""
    with open(path, encoding="utf-8") as f:
        uuids = json.load(f)["uuids"]
    return [get_item(u) for u in uuids]


@lru_cache(maxsize=1)
def load_corpus() -> dict[str, dict]:
    """uuid -> raw record for News, FinancialTable and StockPrice (~90 MB, loaded once)."""
    corpus = {}
    for name in TEXT_SOURCE_TYPES:
        with open(RAW_DIR / f"{name}.json", encoding="utf-8") as f:
            for rec in json.load(f):
                corpus[rec["uuid"]] = rec
    return corpus


# ---------------------------------------------------------------- formatting

def to_text(rec: dict) -> str:
    """Turn one raw record into the text the models see."""
    if rec["type"] == "News":
        return f"[News, {rec['Date']}] {rec['Text']}"
    # FinancialTable / StockPrice records hold a single value: make it a sentence.
    return (f"[{rec['type']}] {rec['Company']} ({rec['Symbol']}), "
            f"{rec['Interval']} {rec['Date']}: {rec['indicator_name']} = "
            f"{rec['indicator_value']} {rec['unit']}")


# ---------------------------------------------------------------- per question

def source_ids(item: dict) -> list[str]:
    """All source IDs of a question, de-duplicated, in original order.
    (One question has two answers, so sources are collected across all answers.)"""
    seen = {}
    for ans in item["answers"]:
        for sid in ans["source"]:
            seen.setdefault(sid, None)
    return list(seen)


def chart_paths(item: dict) -> list[Path]:
    """Image files for Chart sources, e.g. 'Chart_AMD_2022-W16_Kline' -> Chart/AMD_2022-W16_Kline.png.
    These are not included in the text contexts."""
    return [CHART_DIR / f"{sid.removeprefix('Chart_')}.png"
            for sid in source_ids(item) if sid.startswith("Chart_")]


def build_contexts(item: dict) -> list[dict]:
    """Text contexts for one question (Chart sources are skipped, see chart_paths)."""
    corpus = load_corpus()
    contexts = []
    for sid in source_ids(item):
        rec = corpus.get(sid)
        if rec is not None:
            contexts.append({"type": rec["type"], "source_id": sid, "text": to_text(rec)})
    return contexts


def join_contexts(contexts: list[dict], sep: str = "\n\n", with_ids: bool = False,
                  header_parens: bool = False) -> str:
    """Single-agent view (Config 1 and 2): all contexts as one block of text.
    with_ids=True prefixes each context with its source ID in square brackets,
    so the model can cite it in evidence_ids.
    header_parens=True writes the type/date header as "(News, 2022-08-01)" instead of
    "[News, 2022-08-01]", so the ID is the only square-bracketed text (prompt v5+)."""
    def text(c):
        return re.sub(r"^\[([^\]]*)\]", r"(\1)", c["text"], count=1) if header_parens else c["text"]
    if with_ids:
        return sep.join(f"[{c['source_id']}] {text(c)}" for c in contexts)
    return sep.join(text(c) for c in contexts)


TRUNCATION_MARK = " [truncated]"


def fit_contexts(contexts: list[dict], max_chars: int) -> tuple[list[dict], dict]:
    """Shorten passages so their total text fits in max_chars, keeping every passage.

    Short passages are kept whole; long ones are all cut to the same length, keeping
    their beginning (news headline, date and lead paragraph come first). Cut passages
    end with TRUNCATION_MARK. Returns (fitted contexts, info for the output record).
    """
    lengths = [len(c["text"]) for c in contexts]
    total = sum(lengths)
    info = {"context_chars_original": total, "context_chars_kept": total,
            "context_cut": False, "passages_cut": 0}
    if total <= max_chars or not contexts:
        return contexts, info

    # Largest per-passage cap such that sum(min(len, cap)) fits ("water filling").
    budget = max(max_chars - len(TRUNCATION_MARK) * len(contexts), 0)
    cap, remaining = 0, budget
    for i, n in enumerate(sorted(lengths)):
        share = remaining // (len(lengths) - i)
        if n <= share:
            remaining -= n
        else:
            cap = share
            break
    else:
        cap = max(lengths)

    fitted, cut = [], 0
    for c in contexts:
        if len(c["text"]) > cap:
            text = c["text"][:cap]
            if " " in text[-200:]:                           # end at a word boundary
                text = text[:text.rfind(" ")]
            fitted.append({**c, "text": text + TRUNCATION_MARK})
            cut += 1
        else:
            fitted.append(c)
    info.update(context_chars_kept=sum(len(c["text"]) for c in fitted),
                context_cut=True, passages_cut=cut)
    return fitted, info


def group_by_type(contexts: list[dict]) -> dict[str, list[dict]]:
    """Multi-agent view (Config 3): News -> sentiment agent,
    StockPrice -> technical agent, FinancialTable -> financial agent.
    Every type is present as a key, with an empty list if the question has none."""
    groups = {t: [] for t in TEXT_SOURCE_TYPES}
    for c in contexts:
        groups[c["type"]].append(c)
    return groups


def gold_answers(item: dict) -> list[dict]:
    """Gold answers with explanations (usually one; one question has two)."""
    return [{"answer": a["answer"], "explanation": a["explanation"]} for a in item["answers"]]


# ---------------------------------------------------------------- self-test

if __name__ == "__main__":
    qa = load_qa()
    print(f"{len(qa)} questions, {len(load_corpus())} text source records")

    item = qa[0]
    ctxs = build_contexts(item)
    print("\nTYPE:", item["type"], item["subtask"])
    print("QUESTION:", item["question"])
    print("GOLD:", gold_answers(item))
    print(f"{len(ctxs)} context(s):")
    for c in ctxs:
        print(f"  [{c['type']}] {c['source_id']}: {c['text'][:120]}...")
    print("Grouped:", {t: len(v) for t, v in group_by_type(ctxs).items()})

    # Sanity check: every non-chart source resolves, every chart file exists.
    missing = [sid for it in qa for sid in source_ids(it)
               if not sid.startswith("Chart_") and sid not in load_corpus()]
    no_png = [p for it in qa for p in chart_paths(it) if not p.exists()]
    print(f"\nUnresolved text sources: {len(missing)}, missing chart files: {len(no_png)}")

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

ROUTER_FORMAT = "prompt-router-v1"
SOURCE_LABELS = ("News", "FinancialTable", "StockPrice", "Chart")
PIPELINE_SOURCES = {"News": "sentiment", "FinancialTable": "financial", "StockPrice": "technical"}

_TOKEN = re.compile(r"(?u)\b\w+\b")
_SPACE = re.compile(r"\s+")


def normalize_question(text: str) -> str:
    """Lowercase and map digits to 0 so dates/amounts generalize across companies."""
    return _SPACE.sub(" ", re.sub(r"\d", "0", str(text).lower())).strip()


def word_ngrams(text: str) -> list[str]:
    tokens = _TOKEN.findall(normalize_question(text))
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def char_ngrams(text: str, low: int = 3, high: int = 5) -> list[str]:
    grams = []
    for word in normalize_question(text).split():
        padded = f" {word} "
        for n in range(low, high + 1):
            grams.extend(padded[i:i + n] for i in range(max(1, len(padded) - n + 1)))
    return grams


_NUM = r"\$?\s?0[0,.0]*(?:\s?(?:usd|dollars|thousand|million|billion))?"
_FIN_METRIC = (r"revenue|sales|net income|earnings|profit|operating income|assets|liabilities|equity|"
               r"cash flow|capex|capital expenditures?|dividends?|debt|receivables|inventory|margin|"
               r"working capital|buyback|repurchase|book value|\broe\b|\broa\b|return on")
_CUES = {
    "ratio": re.compile(r"\bp\s?/\s?[esb]\b|price[- ]to[- ](?:earnings|sales|book)|dividend yield|"
                        r"\beps\b|earnings per share|\bratio\b"),
    "finmetric": re.compile(_FIN_METRIC),
    "price": re.compile(r"\b(?:stock|share|closing|opening|close|open|high|low)(?:ing)? prices?\b|"
                        r"trading volume|\bvolume\b"),
    "price_given": re.compile(rf"(?:stock|share) price (?:of|was|is|at|being)\s?{_NUM}|"
                              rf"(?:stock|share) prices? (?:are|were|of) {_NUM}|priced at {_NUM}"),
    "fin_given": re.compile(rf"(?:{_FIN_METRIC})(?: payout)? (?:of|was|is|were|are|at|being)\s?{_NUM}"),
    "shares_given": re.compile(rf"{_NUM}\s(?:outstanding )?shares"),
    "news": re.compile(r"\bnews|articles?|sentiment|press release|\bevents?\b"),
    "chart": re.compile(r"\bchart|graph|plot|figure|visual"),
}


_PRICE_RATIO = re.compile(r"\bp\s?/\s?[esb]\b|\bp/?e ratio|price[- ]to[- ](?:earnings|sales|book)|"
                          r"dividend yield|market cap|enterprise value|\bev\s?/")

_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_TEXT_DATE = re.compile(r"\b([A-Za-z]{3})[a-z]*\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})\b")
_QUARTER_ENDS = {(3, 31), (6, 30), (9, 30), (12, 31)}


def question_dates(text: str) -> list[tuple[int, int]]:
    """(month, day) of every date written as 2022-03-31 or March 31, 2022."""
    text = str(text)
    found = [(int(m), int(d)) for _, m, d in _ISO_DATE.findall(text)]
    found += [(_MONTHS[mon.lower()], int(d)) for mon, d, _ in _TEXT_DATE.findall(text) if mon.lower() in _MONTHS]
    return found


def cue_tokens(text: str) -> list[str]:
    """Domain cue flags plus pairwise conjunctions (which quantity is asked vs. already given).

    Quarter-end dates mark questions that combine prices with quarterly statements: 65% of
    MultiPriceTable questions carry one, against 0.9% of StockPrice questions."""
    norm = normalize_question(text)
    flags = {name for name, pattern in _CUES.items() if pattern.search(norm)}
    if _PRICE_RATIO.search(norm):
        flags.add("price_ratio")
    dates = question_dates(text)
    if any(d in _QUARTER_ENDS for d in dates):
        flags.add("qe_date")
    if any(d not in _QUARTER_ENDS for d in dates):
        flags.add("other_date")
    flags = sorted(flags)
    pairs = [f"{a}&{b}" for i, a in enumerate(flags) for b in flags[i + 1:]]
    return [f"__{t}__" for t in flags + pairs] or ["__none__"]


ANALYZERS = {"word": word_ngrams, "char": char_ngrams, "cue": cue_tokens}


def source_labels(record: dict) -> set[str]:
    """Gold evidence source families from FinTMMBench `answers[].source` IDs."""
    found = set()
    for answer in record.get("answers", []):
        for ref in answer.get("source", []):
            family = str(ref).split("-", 1)[0].split("_", 1)[0]
            if family in SOURCE_LABELS:
                found.add(family)
    return found


def subtask_labels(record: dict) -> set[str]:
    value = record.get("subtask") or []
    return {value} if isinstance(value, str) else set(value)


class PromptRouter:
    """Load exported weights and route questions. Optionally serve out-of-fold
    predictions by example id so benchmark questions are never routed by a model
    that was trained on them."""

    def __init__(self, weights: dict, oof: dict[str, dict] | None = None):
        if weights.get("format") != ROUTER_FORMAT:
            raise ValueError(f"Unsupported router format: {weights.get('format')!r}")
        self.weights = weights
        self.blocks = []
        for block in weights["features"]:
            vocab = {term: i for i, term in enumerate(block["vocabulary"])}
            self.blocks.append((ANALYZERS[block["analyzer"]], vocab, block["idf"]))
        self.width = sum(len(b["vocabulary"]) for b in weights["features"])
        self.heads = weights["heads"]
        self.oof = oof or {}

    @classmethod
    def load(cls, path: str | Path, oof_path: str | Path | None = None) -> "PromptRouter":
        weights = json.loads(Path(path).read_text())
        oof = {}
        if oof_path:
            for line in Path(oof_path).read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    oof[row["id"]] = row
        return cls(weights, oof)

    def _features(self, question: str) -> dict[int, float]:
        """Sparse TF-IDF: sublinear tf, smooth idf, L2 norm per block (sklearn FeatureUnion)."""
        vector, offset = {}, 0
        for analyzer, vocab, idf in self.blocks:
            counts = Counter(vocab[g] for g in analyzer(question) if g in vocab)
            values = {i: (1.0 + math.log(c)) * idf[i] for i, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in values.values())) or 1.0
            vector.update({offset + i: v / norm for i, v in values.items()})
            offset += len(vocab)
        return vector

    @staticmethod
    def _scores(features: dict[int, float], head: dict) -> list[float]:
        return [sum(row[i] * v for i, v in features.items()) + b
                for row, b in zip(head["coef"], head["intercept"])]

    def probabilities(self, question: str) -> dict[str, dict[str, float]]:
        features = self._features(question)
        out = {}
        for name, head in self.heads.items():
            scores = self._scores(features, head)
            if head["kind"] == "multiclass":
                top = max(scores)
                exps = [math.exp(s - top) for s in scores]
                total = sum(exps)
                probs = [e / total for e in exps]
            else:
                probs = [1.0 / (1.0 + math.exp(-s)) for s in scores]
            out[name] = dict(zip(head["labels"], probs))
        return out

    def decide(self, probs: dict[str, dict[str, float]]) -> dict:
        task_probs = probs["type"]
        task = max(task_probs, key=task_probs.get)
        heads = self.heads
        sources = [l for l in heads["sources"]["labels"]
                   if probs["sources"][l] >= heads["sources"]["thresholds"][l]]
        fallback = not sources or task_probs[task] < heads["type"]["min_confidence"]
        if fallback:
            sources = list(heads["sources"]["labels"])
        subtasks = [l for l in heads["subtasks"]["labels"]
                    if probs["subtasks"][l] >= heads["subtasks"]["thresholds"][l]]
        return {"type": task, "type_confidence": task_probs[task], "sources": sources,
                "subtasks": subtasks, "fallback": fallback, "probabilities": probs}

    def predict(self, question: str, example_id: str | None = None) -> dict:
        if example_id is not None and example_id in self.oof:
            row = self.oof[example_id]
            return {**self.decide(row["probabilities"]), "out_of_fold": True}
        return {**self.decide(self.probabilities(question)), "out_of_fold": False}

    def pipeline_sources(self, question: str, example_id: str | None = None) -> tuple[str, ...] | None:
        """Corpus source names for evidence_routing, or None to keep the existing rules."""
        decision = self.predict(question, example_id)
        if decision["fallback"]:
            return None
        names = tuple(PIPELINE_SOURCES[s] for s in decision["sources"] if s in PIPELINE_SOURCES)
        return names or None


def main(argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Route questions with exported router weights.")
    parser.add_argument("--weights", default="artifacts/router/router.json")
    parser.add_argument("question", nargs="+")
    args = parser.parse_args(argv)
    router = PromptRouter.load(args.weights)
    for question in args.question:
        decision = router.predict(question)
        decision.pop("probabilities")
        print(json.dumps({"question": question, **decision}, ensure_ascii=False))


if __name__ == "__main__":
    main()

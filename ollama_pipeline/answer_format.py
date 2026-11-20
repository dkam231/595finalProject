"""
Structured answer format shared by all configurations (aligned with the multi-agent
implementation, systems.py / utils.parse_answer in the teammate repo).

The model returns one JSON object (explanation first since prompt v4):
    {"explanation": "...", "answer": "...", "evidence_ids": ["..."]}

- answer        concise final value or statement (what evaluation scores)
- explanation   brief evidence-backed rationale (what hallucination checks read)
- evidence_ids  IDs of the evidence used (shown in square brackets in the context)

ANSWER_SCHEMA is passed to Ollama as `format`, which constrains generation so the
output is always valid JSON with these keys. parse_answer() still validates it and
falls back to plain text, recording parse_status.
"""
import json
import re

INSUFFICIENT = "insufficient evidence"     # abstention answer, same wording as the multi-agent code

# Key order matters: constrained generation writes the keys in this order, so the
# model states its evidence-backed reasoning before committing to the answer.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "answer": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["explanation", "answer", "evidence_ids"],
}


def parse_answer(text: str) -> dict:
    """Prefer the last JSON object containing "answer"; otherwise keep plain text.

    Adapted from utils.parse_answer in the teammate repo, so both repos parse alike.
    parse_status: "json" | "plain_text" | "unfinished_reasoning" | "empty"
    """
    clean = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if not clean:
        return {"answer": "", "explanation": "", "evidence_ids": [], "parse_status": "empty"}
    decoder = json.JSONDecoder()
    objects = []
    for match in re.finditer(r"\{", clean):
        try:
            obj, _ = decoder.raw_decode(clean[match.start():])
            if isinstance(obj, dict) and "answer" in obj:
                objects.append(obj)
        except json.JSONDecodeError:
            pass
    if objects:
        obj = objects[-1]
        ids = obj.get("evidence_ids", [])
        return {"answer": str(obj["answer"]).strip(),
                "explanation": str(obj.get("explanation", "")).strip(),
                "evidence_ids": [str(i) for i in ids] if isinstance(ids, list) else [str(ids)],
                "parse_status": "json"}
    if "<think>" in clean and "</think>" not in clean:
        return {"answer": "", "explanation": "", "evidence_ids": [], "parse_status": "unfinished_reasoning"}
    return {"answer": clean, "explanation": "", "evidence_ids": [], "parse_status": "plain_text"}


def claim_text(parsed: dict) -> str:
    """Text checked for hallucinations: the answer plus its explanation."""
    return f"{parsed.get('answer', '')} {parsed.get('explanation', '')}".strip()


def is_refusal(parsed_or_text) -> bool:
    """Abstention, for either the JSON format or the older free-text answers."""
    if isinstance(parsed_or_text, dict):
        answer = parsed_or_text.get("answer", "")
    else:
        answer = parsed_or_text or ""
    a = answer.lower()
    return INSUFFICIENT in a or "does not provide" in a


def normalize_evidence_ids(cited: list[str], source_ids: list[str]) -> tuple[list[str], list[str]]:
    """Map the IDs a model cited onto the real source IDs.

    Small models cite IDs loosely: with the square brackets ("[News-21b7...]"),
    without the type prefix ("f1ff2f2b..."), or with a few characters dropped.
    Returns (matched source IDs, cited strings that match no source).
    """
    matched, invalid = [], []
    for raw in cited:
        c = raw.strip().strip("[]").strip()
        hit = c if c in source_ids else None
        if hit is None:
            bare = c.split("-", 1)[-1]                       # drop a type prefix if present
            cands = [s for s in source_ids
                     if s.split("-", 1)[-1] == bare
                     or (len(bare) >= 12 and (s.split("-", 1)[-1].startswith(bare[:12])))]
            hit = cands[0] if len(cands) == 1 else None
        if hit is None:
            invalid.append(raw)
        elif hit not in matched:
            matched.append(hit)
    return matched, invalid


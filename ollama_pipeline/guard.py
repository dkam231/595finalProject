"""
Hallucination detection with LettuceDetect, shared by Config 2 (single agent + guard).

    from guard import detect
    r = detect(contexts, question, answer)
    r["flagged"], r["spans"], r["n_chunks"], r["over_limit"], r["latency_s"]

`contexts` can be the dicts from data.build_contexts() or plain strings.
detect(..., normalize=True) first writes numbers and dates in one canonical form in
the evidence, question and answer (normalize.py), so "5,018,000,000" or "$683 million"
is not flagged only because the evidence writes "5018000000" / "683000000".
Config 2 uses it; the default (False) keeps earlier analyses unchanged.

Long inputs: we rely on LettuceDetect's built-in auto-chunking
---------------------------------------------------------------
The ModernBERT detector reads at most 4,096 tokens (context + question + answer),
but our prompts are up to ~15K tokens. LettuceDetect 0.2.x handles longer inputs
itself (detectors/transformer.py in the package). Things to watch for when
analysing the results:

1. It chunks per passage and never splits a passage. A single passage longer
   than the limit (e.g. one long news article) is truncated, so the detector
   never sees its end. Anything the answer takes from the cut part may be
   flagged even though it is supported.
2. It merges chunks with max(): an answer token counts as supported only if
   EVERY chunk supports it. A fact found in only one chunk may be flagged.

`over_limit` and `n_chunks` are recorded for every detection so these cases
can be analysed separately (see the team discussion list, item 10).
"""
import time
from functools import lru_cache

from lettucedetect.detectors.prompt_utils import PromptUtils
from lettucedetect.models.inference import HallucinationDetector

from normalize import NORMALIZE_VERSION, normalize as normalize_text

DETECTOR_MODEL = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
MAX_LENGTH = 4096          # ModernBERT detector input limit (tokens)
MIN_CONFIDENCE = 0.5       # spans below this are ignored (LettuceDetect emits >= 0.5 anyway)
LANG = "en"


@lru_cache(maxsize=1)
def get_detector() -> HallucinationDetector:
    """Load the detector once per process (on the GPU if available).

    Includes a warm-up call: the first GPU prediction takes ~15 s of one-time
    initialization, which must not be counted in latency_s.
    """
    detector = HallucinationDetector(method="transformer", model_path=DETECTOR_MODEL,
                                     max_length=MAX_LENGTH)
    detector.predict(context=["Warm-up."], question="Warm-up?", answer="Warm-up.",
                     output_format="spans")
    return detector


def input_tokens(passages: list[str], question: str, answer: str) -> int:
    """Detector input length in tokens (prompt + answer + 3 special tokens)."""
    tok = get_detector().detector.tokenizer
    prompt = PromptUtils.format_context(passages, question, LANG)
    return (len(tok(prompt, add_special_tokens=False)["input_ids"])
            + len(tok(answer, add_special_tokens=False)["input_ids"]) + 3)


def detect(contexts: list, question: str, answer: str,
           min_confidence: float = MIN_CONFIDENCE, normalize: bool = False) -> dict:
    """Run LettuceDetect on an answer.

    Returns:
        flagged       True if any span is at or above min_confidence
        spans         [{"start", "end", "text", "confidence"}], character offsets in `answer`
        n_chunks      how many chunks LettuceDetect split the passages into
        input_tokens  detector input length before chunking
        over_limit    True if input_tokens > MAX_LENGTH (chunked and/or truncated)
        latency_s     detection time only (for the cost comparison)
    """
    passages = [c["text"] if isinstance(c, dict) else c for c in contexts]
    extra = {}
    if normalize:
        # Only the detector's copies change; spans then refer to checked_answer.
        passages = [normalize_text(p) for p in passages]
        question, answer = normalize_text(question), normalize_text(answer)
        extra = {"normalized": NORMALIZE_VERSION, "checked_answer": answer}
    if not answer.strip():
        return {"flagged": False, "spans": [], "n_chunks": 0, "input_tokens": 0,
                "over_limit": False, "latency_s": 0.0, **extra}

    detector = get_detector()
    # Bookkeeping for analysis (not counted in latency_s).
    n_tok = input_tokens(passages, question, answer)
    n_chunks = len(detector.detector._group_passages_into_chunks(passages, question, answer))

    start = time.perf_counter()
    spans = detector.predict(context=passages, question=question, answer=answer,
                             output_format="spans", min_confidence=min_confidence)
    latency = time.perf_counter() - start

    return {
        "flagged": bool(spans),
        "spans": spans,
        "n_chunks": n_chunks,
        "input_tokens": n_tok,
        "over_limit": n_tok > MAX_LENGTH,
        "latency_s": round(latency, 3),
        **extra,
    }


# ---------------------------------------------------------------- self-test

if __name__ == "__main__":
    import re

    import torch
    print("CUDA:", torch.cuda.is_available())

    # 1. Short example: one wrong number must be flagged.
    ctx = ["France is a country in Europe. The capital of France is Paris. "
           "The population of France is 67 million."]
    q = "What is the capital of France? What is the population of France?"
    print("\n[wrong number]  ", detect(ctx, q, "The capital of France is Paris. "
                                                "The population of France is 69 million."))
    print("[correct answer]", detect(ctx, q, "The capital of France is Paris. "
                                             "The population of France is 67 million."))
    print("[refusal]       ", detect(ctx, q, "The context does not provide this information."))

    # 2. Long example: sentences with numbers copied verbatim from the longest passage.
    #    All of them are supported by the context, so none should be flagged.
    #    - "start": first 15% of the article, inside the 4K tokens the detector sees (control)
    #    - "end":   last 20% of the article, cut off by LettuceDetect's truncation
    #    Start not flagged + end flagged  -> the false alarms come from truncation.
    #    Start flagged too               -> the detector is strict on sentences taken out of context.
    from data import build_contexts, load_subset
    item = max(load_subset(), key=lambda it: max(len(c["text"]) for c in build_contexts(it)))
    ctxs = build_contexts(item)
    longest = max(ctxs, key=lambda c: len(c["text"]))["text"]

    def pick(text: str, n: int = 3) -> list[str]:
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text)
                 if re.search(r"\d{2,}", x) and 40 <= len(x.strip()) <= 300]
        return sents[-n:]

    n = len(longest)
    groups = {"start": pick(longest[int(n * 0.02):int(n * 0.15)]),   # skip the [News, date] header
              "end": pick(longest[int(n * 0.8):])}
    print(f"\nLongest passage: {n} chars, {len(ctxs)} passage(s) in the question.")
    summary = {}
    for where, answers in groups.items():
        print(f"\n--- sentences from the {where.upper()} of the article ---")
        flagged = 0
        for answer in answers:
            r = detect(ctxs, item["question"], answer)
            flagged += r["flagged"]
            print(f"  {answer!r}\n    flagged={r['flagged']} input_tokens={r['input_tokens']} "
                  f"chunks={r['n_chunks']} spans={[sp['text'] for sp in r['spans']]}")
        summary[where] = f"{flagged}/{len(answers)} flagged"
    print(f"\nSummary: {summary}  (all sentences are supported, so every flag is a false alarm)")

"""
Prompt templates shared by all models.

Every model in a given step gets exactly the same prompt text. If a prompt is
changed, bump PROMPT_VERSION, re-run the affected experiments, and keep the old
results in a separate folder (e.g. outputs/baseline_prompt_v1/).

Version history
---------------
v1  Strict "ONLY the context" prompt, one or two sentences.
    Results: outputs/baseline_prompt_v1/. Models refused 46-64% of the questions,
    mostly StockPrice / MultiPriceTable questions that need a calculation, even when
    all needed numbers were in the context or the question.
v2  Allows calculations and standard financial formulas, asks the model to write
    numbers and dates exactly as in the context, up to three sentences. Piloted only
    (outputs/pilot_prompt_v2*): fewer refusals for Llama, but over-cautious Qwen on
    news, and the "copy numbers exactly" line was mostly ignored.
v3  Same content rules as v2 (calculations allowed, numbers in the question
    may be used), but the output is the JSON format of the multi-agent code:
    {"answer", "explanation", "evidence_ids"}, enforced with answer_format.ANSWER_SCHEMA.
    Abstention is answer = "insufficient evidence" (same wording as the multi-agent
    code). Each context line starts with its source ID in square brackets.
    Pilot (outputs/pilot_prompt_v3): 60/60 valid JSON, short answers, fewer and
    mostly justified refusals; some answers in Spanish for a Spanish article; one
    answer contradicted its own explanation.
v4  v3 plus:
    - instructions AFTER the evidence and question: Ollama cuts too-long prompts from
      the start (tests/check_truncation.py), which removed top-of-prompt instructions;
    - our own context truncation (data.fit_contexts) so the prompt fits num_ctx and
      Ollama never truncates; cut passages keep their beginning and end in "[truncated]";
    - "explanation" before "answer" in the JSON (reason first, then answer);
    - answer and explanation in English.
    Pilot (outputs/pilot_prompt_v4): answer/explanation contradiction gone, Llama no
    longer invents numbers for unanswerable questions, but date-range sentiment
    questions were refused ("no articles covering the whole period"), and Llama cited
    the "[News, date]" header instead of the ID.
v5  (current) v4 plus:
    - date-range questions: evidence dated within the range counts; it does not need
      to cover the whole period;
    - the type/date header is written as "(News, 2022-08-01)", so the ID is the only
      square-bracketed text at the start of each evidence item.
"""

PROMPT_VERSION = "v5"

SINGLE_AGENT_V1 = """Answer the question using ONLY the information in the context.
If the context does not contain the answer, say "The context does not provide this information."
Do not add any outside knowledge. Answer in one or two plain sentences, no Markdown.

Context:
{context}

Question: {question}"""

SINGLE_AGENT_V2 = """Answer the question using ONLY the information in the context and the question.
If the answer can be calculated from numbers in the context or the question, calculate it:
state the numbers you used and the result. You may use standard financial formulas.
When you mention a number or date from the context, write it exactly as it appears in the context.
If the information needed is not in the context, say "The context does not provide this information."
Do not add any outside knowledge. Answer in at most three plain sentences, no Markdown.

Context:
{context}

Question: {question}"""

SINGLE_AGENT_V3 = """You answer financial questions using only the supplied evidence and the numbers given in the question.
Respect company, reporting period, currency and scale.
If the answer can be calculated from the evidence or the question, calculate it; standard financial formulas are allowed.
If the information needed is missing, set answer to "insufficient evidence".
Do not invent facts or causal explanations, and do not add outside knowledge.

Return a JSON object with these keys:
- "answer": the concise final value or statement only (for example "940000000 EUR", "Yes", or "Q2 2022 and Q3 2022")
- "explanation": a brief evidence-backed rationale, at most two sentences
- "evidence_ids": the IDs (shown in square brackets) of the evidence you used

Evidence:
{context}

Question: {question}"""

SINGLE_AGENT_V4 = """Answer the financial question below. The evidence comes first; the instructions follow the question.

Evidence:
{context}

Question: {question}

Instructions:
- Answer using only the evidence above and the numbers given in the question. Respect company, reporting period, currency and scale.
- If the answer can be calculated from the evidence or the question, calculate it; standard financial formulas are allowed.
- If the information needed is missing, set "answer" to "insufficient evidence".
- Do not invent facts or causal explanations, and do not add outside knowledge.
- Write in English, even if the evidence is in another language.
- Very long evidence may have been shortened; shortened passages end with "[truncated]".

Return a JSON object with these keys, in this order:
- "explanation": a brief evidence-backed rationale, at most two sentences
- "answer": the concise final value or statement only (for example "940000000 EUR", "Yes", or "Q2 2022 and Q3 2022")
- "evidence_ids": the IDs (shown in square brackets) of the evidence you used"""

SINGLE_AGENT_V5 = """Answer the financial question below. The evidence comes first; the instructions follow the question.

Evidence:
{context}

Question: {question}

Instructions:
- Answer using only the evidence above and the numbers given in the question. Respect company, reporting period, currency and scale.
- If the answer can be calculated from the evidence or the question, calculate it; standard financial formulas are allowed.
- For a question about a date range (for example "from 2022-03-01 to 2022-05-31"), evidence dated within that range counts; the evidence does not need to cover the whole period.
- If the information needed is missing, set "answer" to "insufficient evidence".
- Do not invent facts or causal explanations, and do not add outside knowledge.
- Write in English, even if the evidence is in another language.
- Very long evidence may have been shortened; shortened passages end with "[truncated]".

Return a JSON object with these keys, in this order:
- "explanation": a brief evidence-backed rationale, at most two sentences
- "answer": the concise final value or statement only (for example "940000000 EUR", "Yes", or "Q2 2022 and Q3 2022")
- "evidence_ids": the IDs of the evidence you used, exactly as shown in square brackets at the start of each evidence item"""

SINGLE_AGENT = {"v1": SINGLE_AGENT_V1, "v2": SINGLE_AGENT_V2, "v3": SINGLE_AGENT_V3,
                "v4": SINGLE_AGENT_V4, "v5": SINGLE_AGENT_V5}[PROMPT_VERSION]

# v3+ answers are JSON (answer_format.py) and cite evidence IDs shown in the context.
JSON_OUTPUT = PROMPT_VERSION not in ("v1", "v2")
CONTEXT_WITH_IDS = JSON_OUTPUT
# v4+: we shorten the context ourselves so Ollama never truncates the prompt.
FIT_CONTEXT = PROMPT_VERSION not in ("v1", "v2", "v3")
# v5+: "(News, date)" headers, so the evidence ID is the only [...] at the line start.
HEADER_PARENS = PROMPT_VERSION not in ("v1", "v2", "v3", "v4")

# Conservative size estimate for fitting the prompt into num_ctx. Measured on our
# prompts: ~2.5 chars/token at worst (short, number-heavy tables), >= 3.3 for long news.
SAFE_CHARS_PER_TOKEN = 3.0
OUTPUT_RESERVE_TOKENS = 1024        # room for the answer (longest pilot answer: 314 tokens)


def single_agent_prompt(question: str, context: str) -> str:
    """Config 1 and 2: one model sees all contexts joined together."""
    return SINGLE_AGENT.format(context=context, question=question)


def _fit_and_build(build, contexts: list[dict], num_ctx: int) -> tuple[str, dict]:
    """Shorten contexts so build(joined_context) fits in num_ctx tokens, then build it.

    build: function from the joined context text to the full prompt. Everything in the
    prompt besides the evidence (template, question, Config 2 feedback) counts against
    the budget, so Ollama never truncates.
    """
    from data import fit_contexts, join_contexts
    info = {"context_chars_original": sum(len(c["text"]) for c in contexts),
            "context_cut": False, "passages_cut": 0}
    if FIT_CONTEXT:
        overhead = len(build(join_contexts([{**c, "text": ""} for c in contexts],
                                           with_ids=CONTEXT_WITH_IDS, header_parens=HEADER_PARENS)))
        budget = int((num_ctx - OUTPUT_RESERVE_TOKENS) * SAFE_CHARS_PER_TOKEN) - overhead
        contexts, info = fit_contexts(contexts, budget)
    else:
        info["context_chars_kept"] = info["context_chars_original"]
    prompt = build(join_contexts(contexts, with_ids=CONTEXT_WITH_IDS, header_parens=HEADER_PARENS))
    info["contexts"] = contexts
    return prompt, info


def single_agent_input(question: str, contexts: list[dict], num_ctx: int) -> tuple[str, dict]:
    """Build the full Config 1/2 prompt from context dicts.

    For v4+, shortens the contexts first so the whole prompt fits in num_ctx tokens
    (see data.fit_contexts). Returns (prompt, info) where info records how much of
    the context was kept, and info["contexts"] holds the contexts exactly as shown to
    the model (after shortening), for records.evidence_from.
    """
    return _fit_and_build(lambda ctx: single_agent_prompt(question, ctx), contexts, num_ctx)


# ---------------------------------------------------------------- Config 2 re-prompt
#
# Version history
# r1  The v5 prompt (same evidence, question and instructions) plus, between the
#     question and the instructions, the previous answer and the parts LettuceDetect
#     marked as unsupported, and one extra instruction to fix or remove them.
#     Used for every retry (attempt 2, 3, ...), always built from the latest attempt.

REPROMPT_VERSION = "r1"

_V5_SPLIT = "Question: {question}\n\nInstructions:\n"
GUARD_REPROMPT_R1 = SINGLE_AGENT_V5.replace(
    _V5_SPLIT,
    "Question: {question}\n\n{feedback}\n\nInstructions:\n"
    "- Answer again. Fix or remove the unsupported parts of your previous answer; keep only what "
    "the evidence supports. Do not repeat an unsupported claim in other words.\n")
assert GUARD_REPROMPT_R1 != SINGLE_AGENT_V5, "v5 template changed: update GUARD_REPROMPT_R1"


def guard_feedback(previous: dict, detection: dict) -> str:
    """Feedback block for a retry. previous: a generation record (records.generation_record)."""
    import json
    parsed = previous["parsed_answer"]
    if parsed.get("parse_status") == "json":
        prev = json.dumps({"explanation": parsed.get("explanation", ""),
                           "answer": parsed.get("answer", "")}, ensure_ascii=False)
    else:
        prev = (previous.get("raw_output") or "").strip()[:2000] or "(empty)"
    spans = [s["text"].strip() for s in detection.get("spans", []) if s.get("text", "").strip()]
    if spans:
        listed = "\n".join(f'- "{t}"' for t in dict.fromkeys(spans))       # unique, in order
        problem = f"These parts of your previous answer are not supported by the evidence:\n{listed}"
    else:
        problem = "Your previous answer was empty or not in the required JSON format."
    return f"Your previous answer:\n{prev}\n\n{problem}"


def guard_reprompt_input(question: str, contexts: list[dict], feedback: str,
                         num_ctx: int) -> tuple[str, dict]:
    """Config 2 retry prompt. contexts: the question's FULL contexts (build_contexts);
    they are shortened again with the feedback counted in the budget."""
    if PROMPT_VERSION != "v5":
        raise ValueError("GUARD_REPROMPT_R1 extends prompt v5; add a re-prompt for "
                         f"{PROMPT_VERSION} before running Config 2")
    return _fit_and_build(lambda ctx: GUARD_REPROMPT_R1.format(
        context=ctx, question=question, feedback=feedback), contexts, num_ctx)


# ---------------------------------------------------------------- Config 2 on the root pipeline
#
# run_guard.py retries answers of the root code's Config 1 (retrieved evidence, llama-server).
# The retry keeps the root prompt exactly as the model saw it (evidence included), with the
# same system prompt and generation settings, and appends the feedback.
#
# Version history
# e1  root prompt + guard_feedback (previous answer, unsupported spans) + one instruction to
#     answer again, ending with the root prompt's own closing line.

EXTERNAL_REPROMPT_VERSION = "e1"

# f1  (run_guard.py --format-check) the graders' extractor found no final answer in the previous
#     answer: root prompt + the previous raw output + what the JSON must look like + an
#     instruction to answer again, ending with the root prompt's own closing line.
FORMAT_REPROMPT_VERSION = "f1"
FORMAT_PROBLEM = (
    'Your previous answer could not be read. Return one JSON object with the keys "answer", '
    '"explanation" and "evidence_ids". "answer" must be one quoted string or one plain number, for '
    'example "answer": "Nvidia", "answer": 1406200000 or "answer": "Insufficient evidence". Do not '
    'put an object, a list or a formula in "answer": compute the value, and write several values '
    'in one string. "explanation" must be a quoted string.')
FORMAT_RETRY_INSTRUCTION = "Answer again using only the evidence above.\nReturn the final JSON answer."

# a1  (run_guard.py --challenge-abstentions) attempt 1 abstained although evidence was retrieved:
#     root prompt + the previous answer + a reminder of where the values may be + an instruction
#     to answer again (abstaining again is allowed), ending with the root prompt's closing line.
CHALLENGE_REPROMPT_VERSION = "a1"
CHALLENGE_PROBLEM = (
    "You answered that the evidence is insufficient. Check the evidence above once more: the values "
    "you need may be listed under another name or date, or may follow from their components (market "
    "capitalization = stock price * outstanding shares, a ratio from its two parts, a change between "
    "two periods). Values stated in the question are given facts. If the evidence and the question "
    'really do not contain what is needed, answer "Insufficient evidence" again.')
CHALLENGE_INSTRUCTION = ("Answer again using only the evidence above and the values given in the question.\n"
                         "Return the final JSON answer.")


def challenge_reprompt(prompt: str, previous: dict) -> str:
    """Retry prompt for an abstention (a1). previous: the root code's generation dict."""
    import json
    parsed = previous.get("parsed_answer") or {}
    if parsed.get("parse_status") == "json":
        prev = json.dumps({"explanation": parsed.get("explanation", ""), "answer": parsed.get("answer", "")},
                          ensure_ascii=False)
    else:
        prev = (previous.get("text") or "").strip()[:2000] or "(empty)"
    return f"{prompt}\n\nYour previous answer:\n{prev}\n\n{CHALLENGE_PROBLEM}\n\n{CHALLENGE_INSTRUCTION}"
EXTERNAL_RETRY_INSTRUCTION = (
    "Answer again using only the evidence above. Fix or remove the unsupported parts of your "
    "previous answer; do not repeat an unsupported claim in other words. If the evidence is "
    "insufficient, say insufficient evidence.\nReturn the final JSON answer.")


def external_reprompt(prompt: str, previous: dict, detection: dict) -> str:
    """Retry prompt for the root pipeline. previous: the root code's generation dict
    (`text`, `parsed_answer`); detection: the guard's detection of that generation."""
    if detection.get("format_error"):                  # f1: no readable final answer
        prev = (previous.get("text") or "").strip()[:2000] or "(empty)"
        return f"{prompt}\n\nYour previous answer:\n{prev}\n\n{FORMAT_PROBLEM}\n\n{FORMAT_RETRY_INSTRUCTION}"
    feedback = guard_feedback({"parsed_answer": previous.get("parsed_answer") or {},
                               "raw_output": previous.get("text", "")}, detection)
    return f"{prompt}\n\n{feedback}\n\n{EXTERNAL_RETRY_INSTRUCTION}"

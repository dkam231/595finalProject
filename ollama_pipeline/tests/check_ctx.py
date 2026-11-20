"""
check that num_ctx is large enough for the experiment subset.

Sends the longest prompts of the subset to every model, generating only one
token, and compares the prompt token count with num_ctx.

    python tests/check_ctx.py            # 5 longest prompts
    python tests/check_ctx.py --top 20
    python tests/check_ctx.py --subset subsets/all_text.json   # longest prompts of all questions
"""
import argparse
import subprocess
import time

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root: data, models, guard, ...

from data import build_contexts, join_contexts, load_subset
from models import MODELS, OPTIONS, generate
from prompts import single_agent_input

parser = argparse.ArgumentParser()
parser.add_argument("--top", type=int, default=5, help="how many of the longest prompts to test")
parser.add_argument("--models", nargs="*", default=MODELS)
parser.add_argument("--subset", default=None, help="subset file (default: the 100-question subset)")
args = parser.parse_args()

num_ctx = OPTIONS["num_ctx"]
MAX_CHARS_PER_TOKEN = 6   # above this, the prompt was almost certainly truncated
prompts = []
for item in (load_subset(args.subset) if args.subset else load_subset()):
    p, _ = single_agent_input(item["question"], build_contexts(item), num_ctx)
    prompts.append((len(p), item["uuid"], item["type"], p))
prompts.sort(reverse=True)
longest = prompts[:args.top]

print(f"num_ctx = {num_ctx}")
print(f"Longest prompts by characters: {[n for n, *_ in longest]}\n")

for model in args.models:
    worst = 0
    truncated = 0
    for chars, uuid, qtype, p in longest:
        print(f"{model:16s} {qtype:16s} {chars:6d} chars ... ", end="", flush=True)
        t0 = time.perf_counter()
        r = generate(model, p, options={"num_predict": 1})   # only measure the input
        print(f"{time.perf_counter() - t0:.1f}s, ", end="")
        worst = max(worst, r["prompt_tokens"] or 0)
        tok = r["prompt_tokens"] or 1
        cut = chars / tok > MAX_CHARS_PER_TOKEN
        if cut:
            truncated += 1
        print(f"{tok} tokens ({chars / tok:.1f} chars/token)"
              + (f"  TRUNCATED, real length ~{int(chars / 3.3)} tokens" if cut else ""))
    # Ollama silently cuts prompts that don't fit in num_ctx (here it cut to about
    # num_ctx / 2), so the reported token count is NOT the real length. FinTMMBench text measured ~3.3 chars/token;
    # far more chars per token means the prompt was cut.
    if truncated:
        status = f"{truncated} prompt(s) TRUNCATED: raise num_ctx or drop/shorten these questions"
    elif worst >= 0.9 * num_ctx:
        status = "close to num_ctx (little room left for the answer): consider raising num_ctx"
    else:
        status = "OK"
    print(f"{model}: longest prompt = {worst} tokens ({worst / num_ctx:.0%} of num_ctx) -> {status}")

    # Is the model fully on the GPU at this num_ctx?
    try:
        print(subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout)
        # Unload before the next model, so models don't compete for GPU memory.
        subprocess.run(["ollama", "stop", model], capture_output=True)
    except FileNotFoundError:
        print("(run `ollama ps` yourself and check the PROCESSOR column)\n")

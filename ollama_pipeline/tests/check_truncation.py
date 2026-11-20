"""
Which part of a too-long prompt does Ollama keep?

Builds a prompt shaped like ours (instruction at the top, long context, question at
the end) and plants markers at the start, middle and end. Then asks the model to
list the markers it can see and to obey an instruction that is only at the top.

    python tests/check_truncation.py
    python tests/check_truncation.py --models qwen3.5:4b

Each model is tested twice:
    "fits"      num_ctx large enough for the whole prompt (control: should see all)
    "truncated" num_ctx far too small (prompt is ~3x longer than num_ctx)
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root: data, models, guard, ...

from models import MODELS, generate

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="*", default=MODELS)
parser.add_argument("--lines", type=int, default=900, help="filler lines (~12 tokens each)")
args = parser.parse_args()

N = args.lines
lines = [f"Line {i:04d}: The committee reviewed routine paperwork and filed it." for i in range(1, N + 1)]
lines[5] = "Line 0006: SECRET WORD 1 is APPLE."          # near the start
lines[N // 2] = f"Line {N // 2 + 1:04d}: SECRET WORD 2 is BANANA."   # middle
lines[N - 5] = f"Line {N - 4:04d}: SECRET WORD 3 is CHERRY."         # near the end

prompt = ("INSTRUCTION (top of the prompt): end your answer with the word DONE.\n\n"
          "Context:\n" + "\n".join(lines) +
          "\n\nQuestion: List every SECRET WORD you can find in the context, then give the "
          "SMALLEST line number you can see. Answer in one line, for example: "
          "'APPLE, BANANA; smallest line 0001'.")

SETTINGS = {"fits": 32768, "truncated": 4096}

print(f"Prompt: {len(prompt)} characters, {N} context lines.\n")
for model in args.models:
    for name, num_ctx in SETTINGS.items():
        r = generate(model, prompt, options={"num_ctx": num_ctx, "temperature": 0, "num_predict": 80})
        a = r["answer"].strip().replace("\n", " ")
        seen = [w for w in ("APPLE", "BANANA", "CHERRY") if w in a.upper()]
        top_kept = a.upper().rstrip(". ").endswith("DONE")
        print(f"{model:16s} {name:9s} num_ctx={num_ctx:5d} prompt_tokens={r['prompt_tokens']:6d} "
              f"| sees {seen or 'none'} | top instruction followed: {top_kept}")
        print(f"    answer: {a[:200]}")
    subprocess.run(["ollama", "stop", model], capture_output=True)
    print()

print("""How to read it:
  "fits" should see APPLE, BANANA, CHERRY (and usually follow the DONE instruction).
  "truncated":
    sees CHERRY (and maybe BANANA) but not APPLE, DONE missing -> Ollama keeps the END:
        the question survives but the instruction at the top is cut.
    sees APPLE but not CHERRY                                   -> Ollama keeps the START:
        the instruction survives but the question at the end is cut.
  The smallest line number shows roughly where the cut happened.""")

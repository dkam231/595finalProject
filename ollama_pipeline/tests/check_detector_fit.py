"""
How many questions fit in LettuceDetect's 4K-token input (discussion item 10, Option A)?

Counts the exact detector input for every non-Chart question with the detector's own
tokenizer and prompt template, reserving room for the answer:

    detector input = LettuceDetect QA prompt (question + all passages) + answer + 3 special tokens

    python tests/check_detector_fit.py                      # reserve 200 tokens for the answer
    python tests/check_detector_fit.py --answer-reserve 300

Writes subsets/detector_tokens.json (uuid -> prompt tokens without the answer), so a
subset can later be filtered on exact counts.
"""
import argparse
import json
from collections import Counter

from lettucedetect.detectors.prompt_utils import PromptUtils
from transformers import AutoTokenizer

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root: data, models, guard, ...

from data import PROJECT_ROOT, build_contexts, load_qa, load_subset
from guard import DETECTOR_MODEL, LANG, MAX_LENGTH

parser = argparse.ArgumentParser()
parser.add_argument("--answer-reserve", type=int, default=200,
                    help="tokens reserved for the answer (baseline answers are ~10-120 tokens)")
args = parser.parse_args()

tok = AutoTokenizer.from_pretrained(DETECTOR_MODEL)        # tokenizer only, no GPU needed
tok.model_max_length = 10**9                               # silence the length warning (counting only)

items = [it for it in load_qa() if it["type"] != "Chart"]
prompt_tokens = {}
for i, it in enumerate(items, 1):
    passages = [c["text"] for c in build_contexts(it)]
    prompt = PromptUtils.format_context(passages, it["question"], LANG)
    prompt_tokens[it["uuid"]] = len(tok(prompt, add_special_tokens=False)["input_ids"])
    if i % 1000 == 0:
        print(f"  {i}/{len(items)} counted")

limit = MAX_LENGTH - args.answer_reserve - 3
fits = {u: n <= limit for u, n in prompt_tokens.items()}


def report(name, group):
    total, kept = Counter(), Counter()
    for it in group:
        total[it["type"]] += 1
        kept[it["type"]] += fits[it["uuid"]]
    print(f"\n{name}: {sum(kept.values())}/{len(group)} fit "
          f"(prompt <= {limit} tokens, answer reserve {args.answer_reserve})")
    for t in sorted(total):
        print(f"  {t:16s} {kept[t]:5d}/{total[t]:5d} ({kept[t] / total[t]:.0%})")


report("Full dataset (non-Chart)", items)
report("Current subset", load_subset())

news = sorted((n, u) for u, n in prompt_tokens.items() if n > limit)
print(f"\nDropped questions: {len(news)}; their prompt lengths range "
      f"{news[0][0] if news else '-'} to {news[-1][0] if news else '-'} tokens")

out = PROJECT_ROOT / "subsets" / "detector_tokens.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump({"detector_model": DETECTOR_MODEL, "max_length": MAX_LENGTH,
               "prompt_tokens": prompt_tokens}, f)
print(f"\nSaved exact counts to {out}")

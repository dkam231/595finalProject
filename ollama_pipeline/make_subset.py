"""
Create the fixed experiment subset shared by all configurations and models.

Run once; commit the output file. Everyone then uses data.load_subset().

    python make_subset.py (default: 20 per type in QA.json, seed 42)
    python make_subset.py --per-type 40 --force
    python make_subset.py --all          # every non-Chart question, no length limit
                                         # -> subsets/all_text.json
    python make_subset.py --long 5       # 5 NewsSentiment + 5 NewsEvent questions whose
                                         # context is shortened at run time
                                         # -> subsets/long_context.json

Sampling is stratified by question type. Excluded before sampling:
- Chart questions: their sources are images, which phi4-mini and llama3.2:3b cannot read.
- Questions whose single-agent prompt is longer than --max-prompt-chars
  (default 60,000 chars, about 18K tokens at the measured ~3.3 chars/token).
  Longer prompts don't fit in num_ctx = 20480, and a larger num_ctx pushes
  phi4-mini partly onto the CPU on an 8 GB GPU.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from data import SUBSET_PATH, build_contexts, join_contexts, load_qa, source_ids
from prompts import CONTEXT_WITH_IDS, single_agent_prompt

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--per-type", type=int, default=20, help="questions per type (default 20)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--exclude-types", nargs="*", default=["Chart"])
parser.add_argument("--max-prompt-chars", type=int, default=60000,
                    help="drop questions whose single-agent prompt is longer (default 60000)")
parser.add_argument("--out", default=str(SUBSET_PATH))
parser.add_argument("--force", action="store_true", help="overwrite an existing subset file")
parser.add_argument("--long", type=int, default=None, metavar="N",
                    help="N questions per news type whose context gets shortened (prompt v4+); "
                         "a separate long-context slice, reported apart from the main subset")
parser.add_argument("--all", action="store_true",
                    help="every question except --exclude-types, in file order, no sampling and no "
                         "length limit (long contexts are shortened at run time, prompts v4+)")
args = parser.parse_args()
if args.all and args.out == str(SUBSET_PATH):
    args.out = str(SUBSET_PATH.parent / "all_text.json")

if args.long:
    # Long-context slice: chosen only by length (never by model answers).
    from models import OPTIONS
    from prompts import FIT_CONTEXT, PROMPT_VERSION, single_agent_input
    if not FIT_CONTEXT:
        raise SystemExit("--long needs a prompt version that shortens contexts (v4+).")
    out = SUBSET_PATH.parent / "long_context.json" if args.out == str(SUBSET_PATH) else Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists; use --force to replace it.")
    pools = {"NewsSentiment": [], "NewsEvent": []}
    for item in load_qa():
        if item["type"] in pools:
            _, info = single_agent_input(item["question"], build_contexts(item), OPTIONS["num_ctx"])
            if info["context_cut"]:
                pools[item["type"]].append((item["uuid"], info["context_chars_original"]))
    rng = random.Random(args.seed)
    picked = []
    for t in sorted(pools):
        picked += [(t, *x) for x in rng.sample(pools[t], min(args.long, len(pools[t])))]
    result = {
        "description": "Long-context slice: news questions whose context is shortened to fit "
                       "num_ctx. Report separately from the main subset.",
        "created": date.today().isoformat(), "seed": args.seed, "per_type": args.long,
        "criterion": f"context_cut under prompt {PROMPT_VERSION}, num_ctx {OPTIONS['num_ctx']}",
        "pool_sizes": {t: len(v) for t, v in pools.items()},
        "context_chars_original": {u: n for _, u, n in picked},
        "counts": dict(Counter(t for t, _, _ in picked)),
        "uuids": [u for _, u, _ in picked],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(picked)} questions to {out}")
    for t, u, n in picked:
        print(f"  {t:14s} {u}  {n:7d} chars of context")
    raise SystemExit(0)

out = SUBSET_PATH.__class__(args.out)
if out.exists() and not args.force:
    raise SystemExit(f"{out} already exists. It is shared by the whole team; "
                     f"use --force only if everyone agrees to change it.")

# Group eligible questions by type (file order, so the result is deterministic).
by_type = defaultdict(list)
too_long = Counter()
for item in load_qa():
    if item["type"] in args.exclude_types:
        continue
    if any(sid.startswith("Chart_") for sid in source_ids(item)):
        continue
    if args.all:
        by_type[item["type"]].append(item["uuid"])
        continue
    prompt = single_agent_prompt(item["question"], join_contexts(build_contexts(item), with_ids=CONTEXT_WITH_IDS))
    if len(prompt) > args.max_prompt_chars:
        too_long[item["type"]] += 1
        continue
    by_type[item["type"]].append(item["uuid"])

rng = random.Random(args.seed)
uuids = []
if args.all:                                 # keep the dataset order; nothing is sampled
    keep = {u for pool in by_type.values() for u in pool}
    uuids = [it["uuid"] for it in load_qa() if it["uuid"] in keep]
for qtype in ([] if args.all else sorted(by_type)):
    pool = by_type[qtype]
    k = min(args.per_type, len(pool))
    uuids.extend(rng.sample(pool, k))

counts = Counter(item["type"] for item in load_qa() if item["uuid"] in set(uuids))
subset = {
    "description": ("All non-Chart FinTMMBench questions (no sampling, no length limit)." if args.all
                    else "Fixed FinTMMBench subset for all configurations and models."),
    "all": args.all,
    "created": date.today().isoformat(),
    "seed": args.seed,
    "per_type": None if args.all else args.per_type,
    "excluded_types": args.exclude_types,
    "max_prompt_chars": None if args.all else args.max_prompt_chars,
    "excluded_too_long": dict(sorted(too_long.items())),
    "counts": dict(sorted(counts.items())),
    "uuids": uuids,
}
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    json.dump(subset, f, indent=2, ensure_ascii=False)

print(f"Excluded as too long (> {args.max_prompt_chars} chars): {dict(too_long)}")
print(f"Wrote {len(uuids)} questions to {out}")
for t, n in subset["counts"].items():
    print(f"  {t}: {n} (of {len(by_type[t])})")

"""
Does this machine generate like the Config 1 run? Regenerates Config 1 answers from the
prompt, system prompt and settings stored in the root code's records, with the root LocalLLM
(team_llm.py), and compares them with the saved answers.

With temperature 0, a matching setup (same GGUF file, llama-server, chat template, settings)
should reproduce most answers exactly; small differences can still come from the GPU and
software versions. Run this before run_guard.py: retries are only comparable if this machine
generates like the Config 1 run.

    python tests/check_alignment.py --baseline-root PATH/results --config PATH/run_config.yaml --n 10

Writes <out-dir>/alignment/<family>/<cohort>.jsonl and prints, per model:
identical text, identical final answer, same finish reason.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_guard import (DEFAULT_OUT_DIR, baseline_files, check_template, file_identity,   # noqa: E402
                       read_latest, skip_reason)


def first_difference(a: str, b: str) -> int | None:
    """Index of the first differing character, or None if the texts are identical."""
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def compare(records: list[dict], generator, n: int, sample: str = "first",
            seed: int = 0) -> tuple[list[dict], Counter]:
    """Regenerate n guardable records (the first n, or a seeded random sample) and compare
    with the saved Config 1 answers."""
    rows, stats = [], Counter()
    pool = [r for r in records if skip_reason(r) is None]
    picked = pool[:n] if sample == "first" else random.Random(seed).sample(pool, min(n, len(pool)))
    for r in picked:
        saved = r["final"]
        new = generator.generate(saved["prompt"], saved.get("system_prompt"), saved["settings"])
        old_answer = (saved.get("parsed_answer") or {}).get("answer", "")
        new_answer = (new.get("parsed_answer") or {}).get("answer", "")
        row = {"example_id": r["example_id"], "task": r.get("task"), "status": new.get("status"),
               "error": new.get("error"),
               "same_text": new.get("text") == saved.get("text"),
               "same_answer": new_answer.strip() == old_answer.strip(),
               "same_finish": new.get("finish_reason") == saved.get("finish_reason"),
               "saved_answer": old_answer, "new_answer": new_answer,
               "saved_tokens": saved.get("output_tokens"), "new_tokens": new.get("output_tokens"),
               # cache_hit: the baseline replayed this answer from an earlier run's cache
               "saved_cache_hit": bool(saved.get("cache_hit")),
               "first_difference": first_difference(saved.get("text") or "", new.get("text") or ""),
               "saved_text": saved.get("text"), "new_text": new.get("text")}
        rows.append(row)
        stats["n"] += 1
        for key in ("same_text", "same_answer", "same_finish"):
            stats[key] += row[key]
    return rows, stats


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--config", required=True, help="the Config 1 run's config.yaml")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--sample", choices=["first", "random"], default="first",
                        help="the first n guardable questions, or a seeded random sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    from team_llm import TeamGenerator
    files = baseline_files(args.baseline_root, args.models)
    if not files:
        raise SystemExit(f"No Config 1 files under {args.baseline_root}")
    for path in files:
        family, cohort = file_identity(path)
        records = read_latest(path)
        generator = TeamGenerator(args.config, family)
        try:
            check_template(records, generator)
            rows, stats = compare(records, generator, args.n, args.sample, args.seed)
        finally:
            generator.close()
        out = Path(args.out_dir) / "alignment" / family / f"{cohort}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        for r in rows:
            if r["status"] != "ok":
                print(f"  {r['example_id'][:12]} {str(r['task']):16s} GENERATION {r['status']}: {r['error']}")
                continue
            mark = "same" if r["same_text"] else ("same answer" if r["same_answer"] else "DIFFERENT")
            if not r["same_text"]:
                mark += f" @{r['first_difference']}/{len(r['saved_text'] or '')}"
            mark += " [cached]" if r["saved_cache_hit"] else ""
            print(f"  {r['example_id'][:12]} {str(r['task']):16s} {mark:26s} saved={r['saved_answer'][:40]!r} new={r['new_answer'][:40]!r}")
        for cached in (True, False):
            part = [r for r in rows if r["status"] == "ok" and r["saved_cache_hit"] == cached]
            if part:
                print(f"  {'cached' if cached else 'fresh':6s} baseline answers: identical text "
                      f"{sum(r['same_text'] for r in part)}/{len(part)}, identical answer "
                      f"{sum(r['same_answer'] for r in part)}/{len(part)}")
        n = max(stats["n"], 1)
        print(f"{family}/{cohort}: identical text {stats['same_text']}/{stats['n']}, "
              f"identical answer {stats['same_answer']}/{stats['n']}, same finish {stats['same_finish']}/{stats['n']} "
              f"({100 * stats['same_answer'] / n:.0f}% same answer) -> {out}")


if __name__ == "__main__":
    main()

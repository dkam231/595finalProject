"""
What the baseline records say about how they were generated (run before building or downloading).

Each root generation record stores the GGUF path (`checkpoint_path`), the llama-server it used
(`inference_backend`: path and SHA256 of the executable), the settings and the system prompt.
This prints them per model, so the cluster setup can be matched to them:

    python cluster/inspect_baseline.py ~/baseline/export     # unpacked export zip (records/<model>/C1.jsonl)
    python cluster/inspect_baseline.py artifacts/runs/calcrules-full-SjCv7juX
    python cluster/inspect_baseline.py path/to/run_0001/results          # one results folder

It also counts what run_guard.py will skip (not ok, verified_table, truncated).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_guard import baseline_files as guard_files, read_latest, skip_reason  # noqa: E402


def baseline_files(root: Path) -> list[Path]:
    return (guard_files(root) or sorted(root.glob("all-array-*/*/run_0001/results/baseline/*/*.jsonl"))
            or sorted(root.glob("**/baseline/*/*.jsonl")))


def short(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def summarize(path: Path) -> dict:
    records = read_latest(path)
    seen = {k: Counter() for k in ("checkpoint", "server", "settings", "system_prompt", "status",
                                   "finish", "skip", "cache_hit")}
    for r in records:
        seen["status"][r.get("status")] += 1
        seen["skip"][skip_reason(r) or "-"] += 1
        gens = r.get("generations") or []
        for g in gens[:1]:
            seen["checkpoint"][g.get("checkpoint_path")] += 1
            backend = g.get("inference_backend") or {}
            seen["server"][f'{backend.get("path")}  sha256={backend.get("sha256")}'] += 1
            seen["settings"][short(g.get("settings"))] += 1
            sp = g.get("system_prompt") or ""
            seen["system_prompt"][f'{hashlib.sha256(sp.encode()).hexdigest()[:12]} '
                                  f'({len(sp)} chars, calculation rules: {"market capitalization" in sp})'] += 1
            seen["finish"][g.get("finish_reason")] += 1
            seen["cache_hit"][bool(g.get("cache_hit"))] += 1
    return {"file": str(path), "records": len(records), **seen}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="the final run folder, or a results folder")
    args = parser.parse_args(argv)
    files = baseline_files(Path(args.root).expanduser())
    if not files:
        raise SystemExit(f"No baseline/<family>/*.jsonl or records/<family>/C1.jsonl under {args.root}")
    for path in files:
        s = summarize(path)
        print(f"\n== {s.pop('file')}  ({s.pop('records')} questions)")
        for key, counts in s.items():
            print(f"  {key}:")
            for value, n in counts.most_common():
                print(f"    {n:6d}  {value}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read-only tqdm monitor for an existing numbered run. No experiment imports.

python scripts/monitor_progress.py --run run_0002
Reads metadata and appended trace records only; never queries Slurm or a GPU,
writes artifacts, invokes inference, or launches a background process.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


class TraceTail:
    """Consume complete appended lines once; count the latest retry per ID."""
    def __init__(self, path: Path):
        self.path, self.offset, self.identity = path, 0, None
        self.rows: dict[str, str] = {}

    def update(self) -> None:
        if not self.path.is_file():
            return
        with self.path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if identity != self.identity or stat.st_size < self.offset:
                self.rows.clear()
                self.offset, self.identity = 0, identity
            stream.seek(self.offset)
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line or not line.endswith(b"\n"):
                    self.offset = start  # Wait for a partially written final record.
                    return
                if line.strip():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Malformed trace in {self.path} at byte {start}") from exc
                    self.rows[row["example_id"]] = row["status"]
                self.offset = stream.tell()

    def counts(self) -> dict:
        counts = Counter(self.rows.values())
        return {"processed": len(self.rows), "answered": counts.get("ok", 0),
                "excluded": counts.get("excluded", 0) + counts.get("invalid", 0),
                "errors": sum(n for state, n in counts.items() if state not in {"ok", "excluded", "invalid"})}


def selected_total(run: Path, metadata: dict, family: str) -> int | None:
    manifests = sorted((run / "results/manifests").glob(f"{family}-*.json"))
    if len(manifests) == 1:
        return len(read_json(manifests[0]).get("example_ids", []))
    report = read_json(run / "dataset_report.json")
    total = report.get("examples", 0) + report.get("invalid_examples", 0)
    limit = metadata["request"]["limit"]
    if total:
        return total if str(limit) == "all" else min(total, int(limit))
    return int(limit) if str(limit) != "all" else None


def current_stage(run: Path, metadata: dict) -> str:
    path = run / "logs" / metadata.get("latest_attempt", "") / "status.log"
    if not path.is_file():
        return "environment setup"
    with path.open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
        text = stream.read().decode(errors="replace")
    matches = list(re.finditer(r"(?m)^\[([^\]]+)\] (Log|Exit status): ([^\n]+)", text))
    if not matches:
        return "environment setup"
    match = matches[-1]
    return match[1] + (f" (exit {match[3]})" if match[2] == "Exit status" else "")


def run_monitor(run: Path, interval: float, once: bool = False) -> int:
    try:
        from tqdm import tqdm
    except ImportError:
        print("Install the display dependency: python -m pip install tqdm", file=sys.stderr)
        return 2
    metadata = read_json(run / "run.json")
    if not metadata:
        raise ValueError(f"No run metadata: {run / 'run.json'}")
    model = metadata["request"]["model"]
    families = ["qwen", "phi", "llama"] if model == "all" else [model]
    tails: dict[str, TraceTail] = {}
    interactive = sys.stderr.isatty()
    print(f"Monitoring {run} (read-only; Ctrl-C stops this monitor only)", flush=True)
    print("Processed counts include exclusions/errors. ETA is approximate and starts when monitoring attaches.", flush=True)
    stage = tqdm(total=None, desc="Pipeline", position=0, disable=not interactive,
                 bar_format="{desc} | elapsed {elapsed}")
    bars = {family: tqdm(total=selected_total(run, metadata, family), desc=f"{family} baseline",
                         unit="question", position=i, dynamic_ncols=True, mininterval=interval,
                         disable=not interactive) for i, family in enumerate(families, 1)}
    previous = None
    initialized = set()
    try:
        while True:
            metadata = read_json(run / "run.json")
            summary = {"run": run.name, "status": metadata.get("status"), "stage": current_stage(run, metadata)}
            for family in families:
                files = sorted((run / "results/baseline" / family).glob("*.jsonl"))
                if len(files) > 1:
                    raise ValueError(f"Multiple {family} cohorts; refusing to combine their progress")
                counts = {"processed": 0, "answered": 0, "excluded": 0, "errors": 0}
                if files:
                    tail = tails.setdefault(family, TraceTail(files[0]))
                    tail.update()
                    counts = tail.counts()
                bar = bars[family]
                bar.total = selected_total(run, metadata, family)
                if family not in initialized or counts["processed"] < bar.n:
                    bar.reset(total=bar.total)
                    # Already-saved records are initial coverage, not newly timed work.
                    bar.n = bar.initial = bar.last_print_n = counts["processed"]
                    initialized.add(family)
                else:
                    bar.update(counts["processed"] - bar.n)
                state = metadata.get("models", {}).get(family, {}).get("status", "pending")
                bar.set_postfix(state=state, answered=counts["answered"], excluded=counts["excluded"],
                                errors=counts["errors"], refresh=False)
                bar.refresh()
                summary[family] = {**counts, "total": bar.total, "state": state}
            stage.set_description_str(f"{run.name}: {summary['status']} | {summary['stage']}", refresh=True)
            if not interactive and summary != previous:
                print(json.dumps(summary), flush=True)
            previous = summary
            if once or metadata.get("status") in {"completed", "failed", "interrupted"}:
                print(f"\nSaved status: {metadata.get('status')}. Latest stage: {summary['stage']}", flush=True)
                return 0
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nMonitor stopped; the benchmark is unaffected.", flush=True)
        return 0
    finally:
        for bar in bars.values():
            bar.close()
        stage.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run ID, for example run_0002")
    parser.add_argument("--root", default="artifacts/runs", help="Run parent relative to project, or absolute")
    parser.add_argument("--interval", type=float, default=5, help="Local-file update interval in seconds, minimum 2")
    parser.add_argument("--once", action="store_true", help="Show one snapshot and exit")
    args = parser.parse_args()
    if not re.fullmatch(r"run_\d{4,}", args.run):
        parser.error("--run must be an ID such as run_0002")
    if args.interval < 2:
        parser.error("--interval must be at least 2 seconds")
    root = Path(args.root).expanduser()
    root = root if root.is_absolute() else PROJECT / root
    try:
        return run_monitor(root / args.run, args.interval, args.once)
    except (ValueError, OSError, KeyError) as exc:
        print(f"Progress monitor: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""
Grade the baseline+guard answers exactly the way the baseline's C1 answers were graded.

The baseline export (scripts/analysis/export_records.py) holds three verdicts per C1 answer, all made by
the root grading.py:
  qwen_judge  rules, then the Qwen3.5-4B judge (thinking off, 1,024 tokens) for what the rules leave open
  xverify     rules, then xVerify-3B-Ib on every answered question
  consensus   the judge's verdict only where xVerify agrees (otherwise needs_review)

A guard answer that is the C1 answer (not flagged, skipped, or no retry passed) has the same
response_hash as the C1 answer, so its three verdicts are copied from the export. Only the answers the
guard changed are graded here, with root grading.py's own functions and the same two graders.

    python grade_guard.py --guard-root outputs/external --export ~/baseline/export \\
        --config cluster/run_config.cluster.yaml --verifier-path ~/models/verifiers/xVerify-3B-Ib/gguf/xVerify-3B-Ib-Q8_0.gguf
    python grade_guard.py ... --check 30      # first: regrade 30 C1 answers per grader, compare with the export

Writes <out-dir>/grading/<family>/{qwen_judge,xverify,consensus}.jsonl (one verdict per guard record,
keyed by its response_id) and <family>/responses.jsonl (the guard's frozen answers);
<out-dir>/grading/summary.csv (C1 vs guard accuracy per model and grader, fixed and broken answers);
<out-dir>/grading/report-<grader>.csv: the baseline's own report (grading.summarize) for C1 and guard
side by side, per model and task: accuracy, outcomes (answered / abstained / truncated ...), parse
repairs and the score without the benchmark items flagged in annotations/item_flags.json. Its
strict-score columns (the old exact-match grades) are left out: the export does not hold them.
--check writes <out-dir>/grading_check/<family>.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from run_guard import DEFAULT_OUT_DIR, read_latest
from team_llm import _root_module

GRADERS = ("qwen_judge", "xverify", "consensus")
# xVerify-3B-Ib (Qwen2.5-3B) was trained with a 32,768-token context. Given the generators' 131,072,
# llama-server caps the slot at 32,768 and the root client then refuses the smaller context, so no
# verifier call is ever made. Its prompts are under 1,000 tokens and it writes at most 16.
VERIFIER_CTX = 32768


# ---------------------------------------------------------------- the baseline export

def load_export(export: Path) -> dict:
    """Questions, aliases, frozen C1 responses and the three verdict sets of the baseline export."""
    export = Path(export).expanduser()
    examples = {}
    for line in open(export / "questions/examples.jsonl", encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            examples[e["id"]] = e
    aliases = json.loads((export / "grading/aliases.json").read_text(encoding="utf-8"))
    c1 = {}                                   # (model, example_id) -> frozen C1 response
    for line in open(export / "grading/responses-final-assertion-v2.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["system"] == "baseline":
                c1[(r["model"], r["example_id"])] = r
    ids = {r["response_id"] for r in c1.values()}
    verdicts = {}
    for name in GRADERS:
        by_id = {}
        for line in open(export / f"grading/verdicts/{name}.jsonl", encoding="utf-8"):
            if line.strip():
                v = json.loads(line)
                if v["response_id"] in ids:
                    by_id[v["response_id"]] = v
        verdicts[name] = by_id
    return {"examples": examples, "aliases": aliases, "c1": c1, "verdicts": verdicts}


def c1_verdict(data: dict, grader: str, model: str, example_id: str) -> dict | None:
    r = data["c1"].get((model, example_id))
    return data["verdicts"][grader].get(r["response_id"]) if r else None


# ---------------------------------------------------------------- the graders

def _config(path: Path) -> tuple:
    models = _root_module("models")
    utils = sys.modules["utils"]
    return models, utils.load_config(Path(path).resolve())


def load_judge(config: Path):
    """The baseline's judge: the run config's Qwen checkpoint and template (thinking off), 1,024 tokens."""
    G = _root_module("grading")
    models, cfg = _config(config)
    checkpoint = models.resolve_checkpoint(cfg, "qwen")
    llm = models.LocalLLM(checkpoint, cfg, cache=False)
    return G.LocalModelJudge(llm, checkpoint, 1024, cfg["project"]["seed"])


def load_verifier(config: Path, verifier_path: Path, n_ctx: int = VERIFIER_CTX):
    G = _root_module("grading")
    models, cfg = _config(config)
    cfg["models"]["gguf"]["n_ctx"] = min(cfg["models"]["gguf"]["n_ctx"], n_ctx)
    cfg["models"].setdefault("checkpoints", {})["xverify"] = str(Path(verifier_path).expanduser().resolve())
    checkpoint = models.resolve_checkpoint(cfg, "xverify")
    return G.LocalVerifier(models.LocalLLM(checkpoint, cfg, cache=False), checkpoint, seed=cfg["project"]["seed"])


def contract(G, grader, kind: str, allow_failed: bool) -> dict:
    """grading.py's own contract cases: the baseline refused to grade with a grader that fails them."""
    result = G.validate_judge(grader) if kind == "judge" else G.validate_verifier(grader)
    failed = [c for c in result["cases"] if not c["passed"]]
    print(f"{kind} contract: {len(result['cases']) - len(failed)}/{len(result['cases'])} passed")
    if failed and not allow_failed:
        raise SystemExit(f"The {kind} fails grading.py's contract cases: {failed}")
    return result


# ---------------------------------------------------------------- grading one model's guard file

def split(records: list[dict], data: dict, model: str) -> tuple[dict, list[dict]]:
    """Guard records whose final answer is the C1 answer get C1's verdicts; the rest need grading."""
    reused, changed = {name: {} for name in GRADERS}, []
    for r in records:
        base = data["c1"].get((model, r["example_id"]))
        olds = {name: c1_verdict(data, name, model, r["example_id"]) for name in GRADERS}
        if base and base["response_hash"] == r["response_hash"] and all(olds.values()):
            for name, old in olds.items():
                reused[name][r["response_id"]] = {**old, "response_id": r["response_id"],
                                                 "reused_from": old["response_id"]}
        else:
            changed.append(r)
    return reused, changed


def grade_changed(G, changed: list[dict], data: dict, judge=None, verifier=None) -> dict:
    """The three verdicts for the changed answers, made as the baseline made them."""
    examples, aliases = data["examples"], data["aliases"]
    first = G.grade_all(changed, examples, aliases, judge) if changed else []
    out = {"qwen_judge": first}
    if verifier is not None and changed:
        jid = G.judge_id(judge)
        out["consensus"] = G.second_opinion(first, examples, verifier, G.combined_id(jid, verifier))
        out["xverify"] = G.verify_all(changed, examples, aliases, verifier, G.verifier_only_id(verifier))
    else:
        out["consensus"] = out["xverify"] = []
    return out


def accuracy(verdicts) -> dict:
    eligible = [v for v in verdicts if v.get("eligible")]
    n = len(eligible)
    c = Counter(v["verdict"] for v in eligible)
    open_ = c["needs_review"] + c["pending_judge"]
    return {"n": n, "match": c["match"], "low": c["match"] / n if n else None,
            "high": (c["match"] + open_) / n if n else None}


def summary_rows(model: str, records: list[dict], final: dict, data: dict, n_changed: int) -> list[dict]:
    rows = []
    for name in GRADERS:
        guard = [final[name][r["response_id"]] for r in records if r["response_id"] in final[name]]
        base = [c1_verdict(data, name, model, r["example_id"]) for r in records]
        base = [v for v in base if v]
        a, b = accuracy(base), accuracy(guard)
        pairs = [(c1_verdict(data, name, model, r["example_id"]), final[name].get(r["response_id"]))
                 for r in records]
        fixed = sum(o and g and o["verdict"] != "match" and g["verdict"] == "match" for o, g in pairs)
        broken = sum(o and g and o["verdict"] == "match" and g["verdict"] != "match" for o, g in pairs)
        rows.append({"model": model, "grader": name, "eligible_n": b["n"], "changed_n": n_changed,
                     "c1_match": a["match"], "guard_match": b["match"],
                     "c1_low": round(a["low"], 4), "guard_low": round(b["low"], 4),
                     "c1_high": round(a["high"], 4), "guard_high": round(b["high"], 4),
                     "fixed": fixed, "broken": broken})
    return rows


STRICT_COLUMNS = ("strict_correct_n", "strict_score")      # the old exact-match grades: not in the export


def report_rows(G, model: str, records: list[dict], final: dict, data: dict, flags: dict) -> dict:
    """The baseline's own report (grading.summarize), for C1 and guard side by side, per grader:
    accuracy (low/high), outcomes, by task, and the score without the flagged benchmark items."""
    c1_records = [r for (m, _), r in data["c1"].items() if m == model]
    out = {}
    for name in GRADERS:
        rows = (G.summarize(c1_records, list(data["verdicts"][name].values()), {}, flags)
                + G.summarize(records, list(final[name].values()), {}, flags))
        out[name] = [{k: v for k, v in row.items() if k not in STRICT_COLUMNS} for row in rows]
    return out


def load_flags() -> dict:
    """annotations/item_flags.json: benchmark items flagged as defective (the report's unflagged score)."""
    path = Path(__file__).resolve().parent.parent / "annotations" / "item_flags.json"
    return json.loads(path.read_text(encoding="utf-8")).get("items", {}) if path.exists() else {}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- --check: do our graders match?

def check(G, data: dict, model: str, n: int, judge, verifier, seed: int = 0) -> list[dict]:
    """Regrade n C1 answers the judge decided and n that xVerify decided; compare with the export."""
    rng, rows = random.Random(seed), []
    c1 = [r for (m, _), r in data["c1"].items() if m == model]
    if judge is not None:
        judged = [r for r in c1 if (data["verdicts"]["qwen_judge"].get(r["response_id"]) or {}).get("tier") == "judge"]
        for r in rng.sample(judged, min(n, len(judged))):
            old = data["verdicts"]["qwen_judge"][r["response_id"]]
            new = G.grade_record(r, data["examples"][r["example_id"]], data["aliases"], judge)
            rows.append({"grader": "qwen_judge", "example_id": r["example_id"], "same_verdict": new["verdict"] == old["verdict"],
                         "same_raw": new.get("judge_raw") == old.get("judge_raw"),
                         "old": old["verdict"], "new": new["verdict"]})
    if verifier is not None:
        verified = [r for r in c1 if (data["verdicts"]["xverify"].get(r["response_id"]) or {}).get("tier") == "verifier"]
        for r in rng.sample(verified, min(n, len(verified))):
            old = data["verdicts"]["xverify"][r["response_id"]]
            ex = data["examples"][r["example_id"]]
            new, raws = verifier.verify(ex["question"], G.references_of(ex), r["assertion"])
            rows.append({"grader": "xverify", "example_id": r["example_id"], "same_verdict": (new or "needs_review") == old["verdict"],
                         "same_raw": raws == (old.get("verifier") or {}).get("raw"),
                         "old": old["verdict"], "new": new or "needs_review"})
    return rows


# ---------------------------------------------------------------- main

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--guard-root", default=DEFAULT_OUT_DIR, help="folder holding guard/<family>/<cohort>.jsonl")
    parser.add_argument("--export", required=True, help="the unpacked baseline export (questions/, grading/)")
    parser.add_argument("--config", help="cluster config (the judge is its Qwen checkpoint)")
    parser.add_argument("--verifier-path", help="xVerify-3B-Ib Q8_0 GGUF")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--check", type=int, default=0, help="only compare our graders with the export on N answers")
    parser.add_argument("--allow-failed-contract", action="store_true")
    args = parser.parse_args(argv)

    G = _root_module("grading")
    data = load_export(Path(args.export))
    files = sorted(Path(args.guard_root, "guard").glob("*/*.jsonl"))
    families = [f.parent.name for f in files] if not args.check else (args.models or ["qwen", "phi", "llama"])
    families = [f for f in families if not args.models or f in args.models]
    if not families:
        raise SystemExit(f"No guard results under {args.guard_root}/guard/")

    if args.check:
        rows = []
        if args.config:
            judge = load_judge(args.config)
            try:
                contract(G, judge, "judge", True)
                for fam in families:
                    rows += [{"model": fam, **r} for r in check(G, data, fam, args.check, judge, None)]
            finally:
                judge.close()
        if args.verifier_path:
            verifier = load_verifier(args.config, args.verifier_path)
            try:
                contract(G, verifier, "verifier", True)
                for fam in families:
                    rows += [{"model": fam, **r} for r in check(G, data, fam, args.check, None, verifier)]
            finally:
                verifier.close()
        write_jsonl(Path(args.out_dir) / "grading_check" / "check.jsonl", rows)
        for (fam, grader), group in sorted(Counter((r["model"], r["grader"]) for r in rows).items()):
            part = [r for r in rows if r["model"] == fam and r["grader"] == grader]
            print(f"{fam}/{grader}: same verdict {sum(r['same_verdict'] for r in part)}/{len(part)}, "
                  f"same raw output {sum(r['same_raw'] for r in part)}/{len(part)}")
        return

    # 1. Freeze every guard file; split into answers that are C1's and answers the guard changed.
    plan = {}
    for path in files:
        fam = path.parent.name
        if fam not in families:
            continue
        records = [G.freeze_record(r) for r in read_latest(path)]
        reused, changed = split(records, data, fam)
        plan[fam] = (path, records, reused, changed)
        print(f"{fam}: {len(records)} records, {len(changed)} changed answers to grade")
    todo = [r for _, _, _, changed in plan.values() for r in changed]
    if todo and not (args.config and args.verifier_path):
        raise SystemExit("Changed answers need --config (judge) and --verifier-path (xVerify).")

    # 2. Judge pass over every changed answer (one llama-server), then the xVerify passes (another).
    first = {}
    if todo:
        judge = load_judge(args.config)
        try:
            contract(G, judge, "judge", args.allow_failed_contract)
            for fam, (_, _, _, changed) in plan.items():
                first[fam] = G.grade_all(changed, data["examples"], data["aliases"], judge) if changed else []
            jid = G.judge_id(judge)
        finally:
            judge.close()
        verifier = load_verifier(args.config, args.verifier_path)
        try:
            contract(G, verifier, "verifier", args.allow_failed_contract)
            second, every = {}, {}
            for fam, (_, _, _, changed) in plan.items():
                second[fam] = G.second_opinion(first[fam], data["examples"], verifier, G.combined_id(jid, verifier))
                every[fam] = G.verify_all(changed, data["examples"], data["aliases"], verifier, G.verifier_only_id(verifier))
        finally:
            verifier.close()

    # 3. Write one verdict per guard record, the guard's frozen responses, the summary and the reports.
    rows, reports, flags = [], {name: [] for name in GRADERS}, load_flags()
    grading_dir = Path(args.out_dir) / "grading"
    for fam, (path, records, reused, changed) in plan.items():
        new = {"qwen_judge": first.get(fam, []), "consensus": second.get(fam, []) if todo else [],
               "xverify": every.get(fam, []) if todo else []}
        final = {name: {**reused[name], **{v["response_id"]: v for v in new[name]}} for name in GRADERS}
        for name in GRADERS:
            write_jsonl(grading_dir / fam / f"{name}.jsonl",
                        (final[name][r["response_id"]] for r in records if r["response_id"] in final[name]))
        write_jsonl(grading_dir / fam / "responses.jsonl", records)
        rows += summary_rows(fam, records, final, data, len(changed))
        for name, part in report_rows(G, fam, records, final, data, flags).items():
            reports[name] += part
    out = grading_dir / "summary.csv"
    write_csv(out, rows)
    for name, part in reports.items():
        write_csv(grading_dir / f"report-{name}.csv", part)
    for r in rows:
        print(f"{r['model']:5s} {r['grader']:10s} n={r['eligible_n']} C1 {r['c1_low']:.3f} -> guard {r['guard_low']:.3f}"
              f"  (fixed {r['fixed']}, broken {r['broken']}, changed {r['changed_n']})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

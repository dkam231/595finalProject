"""Replay retrieval variants on CPU (no model, no GPU; ~2 min, ~1.7 GB for 200 questions x 6 variants).

Usage: run_replay.py OUT.jsonl pilot|confirm [PER_TASK] [SEED] [VARIANT,VARIANT,...]
  pilot                 the 8 eligible pilot questions (debugging)
  confirm 40            dev sample, seed 595, 40/task, disjoint from the pilot
  confirm 40 596        fresh sample, also disjoint from the seed-595 dev sample
Set REPLAY_RUN to replay against another prepared run directory. Caches go next to OUT, never into the run.
"""
import copy
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ablate import AblationRetriever  # noqa: E402
from utils import read_jsonl, load_config  # noqa: E402  (project utils)

import os
REPO = Path(__file__).resolve().parents[2]
RUN = Path(os.environ.get("REPLAY_RUN", REPO / "artifacts/runs/bm25-pilot-sTvvFR/run_0001"))
PILOT = ["b118a9c1ef31e1e9a558d685922a4c6a", "abbc2d59cf39d643e27fd551740aa458", "ac2c304ee08b61fc0f32d19b0cd91540",
         "4fea1e5f870ebe3a625e266bf25169a3", "eb3233439bb38b1cb0d4094d0e0709e5", "cc704be1fc936552e330df4209b864c0",
         "96569d78de5c1799c0811e498f2b6f7d", "5efe609b781971148ff139135f180201"]
SELECT = dict(top_k=12, candidate_k=30, max_chars=12000)
OLD = dict(top_k=4, candidate_k=30, max_chars=10 ** 9)
BM = dict(scorer="bm25", routing="focused", mention=True, fin_metric=True, packing="wide")
ONLY = None
VARIANTS = {
    "R2_ohlc_generic": ({**BM, "ohlc_generic": True}, SELECT),
    # reproductions
    "L0_lexical_pilot": (dict(scorer="tfidf", routing="v1", mention=False, fin_metric=False, packing="direct"), OLD),
    "B0_bm25_pilot": (BM, SELECT),
    # the controlled 2x2: scorer x selection, all other factors at the BM25-pilot setting
    "X_tfidf_direct4": ({**BM, "scorer": "tfidf", "packing": "direct"}, OLD),
    "X_tfidf_wide": ({**BM, "scorer": "tfidf"}, SELECT),
    "X_bm25_direct4": ({**BM, "packing": "direct"}, OLD),
    # one-factor ablations off the BM25 pilot
    "A_bm25_no_mention": ({**BM, "mention": False}, SELECT),
    "A_bm25_no_finmetric": ({**BM, "fin_metric": False}, SELECT),
    "A_bm25_v1_routing": ({**BM, "routing": "v1"}, SELECT),
    "A_bm25_direct12": ({**BM, "packing": "direct"}, dict(SELECT, max_chars=10 ** 9)),
    "A_bm25_direct12_cap12k": ({**BM, "packing": "direct"}, SELECT),
    "A_tfidf_direct12_cap12k": ({**BM, "scorer": "tfidf", "packing": "direct"}, SELECT),
    "C_bm25_direct12_cap12k_no_finmetric": ({**BM, "packing": "direct", "fin_metric": False}, SELECT),
}


def confirmation_sample(examples, per_task, seed, *, previous_seeds=None):
    by_task = defaultdict(list)
    for example in examples:
        if example["eligibility"] == "eligible" and example["id"] not in PILOT:
            by_task[example["task"]].append(example)
    ordered = [sorted(by_task[task], key=lambda e: e["id"]) for task in sorted(by_task)]
    if previous_seeds is None:
        previous_seeds = (595,) if seed != 595 else ()
    for previous_seed in previous_seeds:
        rng = random.Random(previous_seed)
        used = {e["id"] for group in ordered for e in rng.sample(group, min(per_task, len(group)))}
        ordered = [[e for e in group if e["id"] not in used] for group in ordered]
    rng = random.Random(seed)
    return [e for group in ordered for e in rng.sample(group, min(per_task, len(group)))]


def main():
    out, which = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "pilot"
    per_task = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    cfg = load_config(RUN / "config.yaml")
    cfg["paths"]["artifacts"] = str(out.parent / "artifacts")
    examples = [e for e in read_jsonl(RUN / "data/processed/examples.jsonl")]
    if which == "pilot":
        chosen = [e for e in examples if e["id"] in PILOT]
    else:  # fixed task-stratified confirmation sample, disjoint from the pilot
        chosen = confirmation_sample(examples, per_task, int(sys.argv[4]) if len(sys.argv) > 4 else 595)
        print("sample by task", Counter(e["task"] for e in chosen), flush=True)
    t = time.time()
    docs = read_jsonl(RUN / "data/processed/documents.jsonl")
    print(f"loaded {len(docs)} docs in {time.time() - t:.0f}s", flush=True)
    base_cfg = copy.deepcopy(cfg)
    base_cfg["retrieval"]["ablation"] = {"scorer": "tfidf"}
    base = AblationRetriever(base_cfg, docs)
    base._prepare_routing()
    t = time.time()
    base.build()
    base._parent_index = {}
    for i, d in enumerate(docs):
        base._parent_index.setdefault(d.get("parent_id", d["id"]), []).append(i)
    print(f"tfidf fit in {time.time() - t:.0f}s", flush=True)
    rows = []
    for name, (flags, sel) in VARIANTS.items():
        if len(sys.argv) > 5 and name not in sys.argv[5].split(","):
            continue
        vcfg = copy.deepcopy(cfg)
        vcfg["retrieval"]["ablation"] = flags
        r = AblationRetriever(vcfg, docs)
        r.share_index(base)
        for e in chosen:
            public = {k: e.get(k) for k in ("id", "question", "task", "company", "companies", "period", "cutoff",
                                            "dataset_version")}
            res = r.replay(public["question"], public, set(e["evidence_refs"]), **sel)
            rows.append({"variant": name, "example_id": e["id"], "task": e["task"], **res})
    out.write_text("\n".join(json.dumps(x, default=str) for x in rows) + "\n")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

"""
analysis/c2_metrics.py offline: the tiny export and C2 file of test_analyze_guard.py, with guard fields
added (detections, retries, costs). Expected values are worked out by hand in the comments.

    python tests/test_c2_metrics.py
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "analysis"))
sys.path.insert(0, str(HERE))

import c2_metrics as cm  # noqa: E402
import grade_guard as gg  # noqa: E402
from test_analyze_guard import build  # noqa: E402

# q0 correct, not flagged | q1 wrong -> fixed by retry | q2 wrong, two retries fail (one not JSON)
# q3 correct -> retry abstains | q4 wrong, not flagged | qx excluded
GUARD = {
    "q0": dict(flag=False, spans=[], attempts=1, final=1, changed=False, stop="passed", invalid=[]),
    "q1": dict(flag=True, spans=[0.9], attempts=2, final=2, changed=True, stop="passed", invalid=[]),
    "q2": dict(flag=True, spans=[0.8], attempts=3, final=1, changed=False, stop="max_retries", invalid=["not_json", None]),
    "q3": dict(flag=True, spans=[0.7], attempts=2, final=2, changed=True, stop="passed", invalid=[]),
    "q4": dict(flag=False, spans=[], attempts=1, final=1, changed=False, stop="passed", invalid=[]),
}


def enrich(out: Path) -> None:
    path = out / "guard/qwen/c0ffee.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for r in rows:
        g = GUARD.get(r["example_id"])
        if g is None:
            r["guard"] = {"skipped": "baseline_status_excluded", "stop_reason": "skipped"}
            continue
        first = {**r["generations"][0], "output_tokens": 10, "input_tokens": 100, "latency_s": 1.0,
                 "detection": {"needs_retry": g["flag"], "spans": [{"confidence": c} for c in g["spans"]]}}
        retries = [{"output_tokens": 20, "latency_s": 2.0, "invalid_retry": k,
                    "detection": {"needs_retry": True, "spans": []}} for k in g["invalid"]] or \
                  [{"output_tokens": 20, "latency_s": 2.0, "detection": {"needs_retry": False, "spans": []}}] * (g["attempts"] - 1)
        r["generations"] = [first] + retries
        r.update(llm_calls=g["attempts"], output_tokens=10 + 20 * (g["attempts"] - 1),
                 input_tokens=100 + 150 * (g["attempts"] - 1),
                 generation_latency_s=1.0 + 2.0 * (g["attempts"] - 1))
        r["guard"] = {"skipped": None, "retried": g["attempts"] > 1, "stop_reason": g["stop"],
                      "final_attempt": g["final"], "answer_changed": g["changed"], "detection_latency_s": 0.5}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_tests():
    tmp = Path(tempfile.mkdtemp())
    exp, out = build(tmp)
    enrich(out)
    cm.main(["--export", str(exp), "--guard-root", str(out), "--grading", str(out / "grading"),
             "--models", "qwen", "--out-dir", str(tmp / "analysis")])
    res = cm.compute(gg.load_export(exp), out / "grading", out, ["qwen"])
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    a = {r["system"]: r for r in res["answers"] if r["grader"] == "consensus"}
    check("C1: coverage 1, acc 0.4, risk 0.6, phi_1 -0.2",
          (a["C1"]["coverage"], a["C1"]["accuracy"], a["C1"]["risk"], a["C1"]["phi_1"]) == (1.0, 0.4, 0.6, -0.2))
    check("C2: coverage 0.8, acc 0.4, selective 0.5, risk 0.5, phi_1 0",
          (a["C2"]["coverage"], a["C2"]["accuracy"], a["C2"]["selective_accuracy"], a["C2"]["risk"], a["C2"]["phi_1"])
          == (0.8, 0.4, 0.5, 0.5, 0.0))
    d = {r["metric"]: r for r in res["deltas"] if r["grader"] == "consensus"}
    check("deltas: accuracy 0, wrong -0.2, phi_1 +0.2, CI around them",
          d["accuracy"]["delta"] == 0 and d["wrong_rate"]["delta"] == -0.2 and d["phi_1"]["delta"] == 0.2
          and d["phi_1"]["ci95_low"] <= 0.2 <= d["phi_1"]["ci95_high"])
    det = next(r for r in res["detector"] if r["grader"] == "consensus")
    check("detector: P 2/3, R 2/3, F1 2/3, AUROC 0.75",
          (det["precision"], det["recall"], det["f1"], det["auroc"]) == (0.6667, 0.6667, 0.6667, 0.75))
    ret = next(r for r in res["retries"] if r["grader"] == "consensus")
    check("retries: 5 checked, 3 flagged, 3 retried, 2 passed, 1 kept, 1 not_json",
          (ret["checked"], ret["flagged"], ret["retried"], ret["passed_after_retry"], ret["kept_attempt_1"],
           ret["invalid_not_json"]) == (5, 3, 3, 2, 1, 1))
    check("retries: fixed 1, broken 1, the new abstention replaced a correct answer",
          (ret["fixed"], ret["broken"], ret["new_abstentions_were_correct"], ret["abstention_precision"]) == (1, 1, 1, 0.0))
    c = res["cost"][0]
    check("cost: calls 1 -> 1.8, tokens 10 -> 26, gen s 1 -> 2.6, detect 0.5",
          (c["c1_calls_per_q"], c["c2_calls_per_q"], c["c1_out_tokens_per_q"], c["c2_out_tokens_per_q"],
           c["c1_gen_s_per_q"], c["c2_gen_s_per_q"], c["c2_detect_s_per_q"]) == (1.0, 1.8, 10.0, 26.0, 1.0, 2.6, 0.5))
    # q0..q4 attempts 1, 2, 3, 2, 1: input tokens (5 * 100 + 4 * 150) / 5 = 220; seconds per question
    # C2 = generation (1 + 2 per retry) + detection 0.5: 1.5, 3.5, 5.5, 3.5, 1.5 -> p50 3.5, p95 5.1
    check("cost: input tokens 100 -> 220, seconds p50 1 -> 3.5, p95 1 -> 5.1",
          (c["c1_in_tokens_per_q"], c["c2_in_tokens_per_q"], c["c1_s_p50"], c["c2_s_p50"], c["c1_s_p95"],
           c["c2_s_p95"]) == (100.0, 220.0, 1.0, 3.5, 1.0, 5.1))
    check("auroc on ties", cm.auroc(cm.np.array([1.0, 1.0]), cm.np.array([True, False])) == 0.5)
    check("csv files written", all((tmp / "analysis" / f"{n}.csv").exists() for n in res))

    width = max(len(n) for n, _ in checks)
    for name, ok in checks:
        print(f"{'OK ' if ok else 'BAD'} {name:{width}}")
    bad = sum(not ok for _, ok in checks)
    print(f"\n{len(checks) - bad}/{len(checks)} passed")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)

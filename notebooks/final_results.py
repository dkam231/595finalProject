# %% [markdown]
# # FinTMMBench: C1 single call vs C3 multi-agent, final results
#
# Does splitting a financial question across specialist agents (C3) answer more
# questions correctly than one model call over the same retrieved evidence (C1),
# and what does it cost in tokens and time?
#
# This notebook reads saved files only. It never runs a model and never regrades
# an answer. Rebuild it with outputs from the project root (on a compute node):
#
# ```bash
# python scripts/build_results_notebook.py --execute
# ```
#
# `FIN_RUN=<folder under artifacts/runs>` selects another run; the default is
# `aggdirect-full-Db7xrzM5`.
#
# **Setup.** Three small open models (Qwen3.5-4B with thinking off, Phi-4-mini-instruct,
# Llama-3.2-3B-Instruct) run as GGUF checkpoints on llama.cpp with greedy decoding and up
# to 8,192 output tokens per call. No model thinks before answering. The benchmark's task
# label (FinancialTable, StockPrice, ...) is withheld: prompts never see it, and retrieval
# sees at most a type predicted from the question text. The first code cell's output
# states which retrieval routing and prompt rules this run used, read from its frozen
# config. Company, period and cutoff metadata are still passed.
#
# **Both C1 and C3 use retrieval-augmented generation (RAG).** They share one retrieval
# step over financial statements, stock prices and news. C1 puts all the retrieved evidence
# into a single model call. C3 gives each specialist the evidence for its source type and then
# gives the aggregator the full retrieved evidence and the specialist reports.
#
# **Accuracy** is correct answers divided by all eligible questions, so abstentions,
# truncated answers and ungraded answers count as wrong. Answers pass deterministic
# rules first; the rest go to a model grader. Three grading results are shown side by side:
#
# | Grader | What decides an answer the rules cannot |
# | --- | --- |
# | **Qwen judge** | Qwen3.5-4B with a written rubric. Lenient: it sometimes accepts the wrong company or direction. |
# | **xVerify** | xVerify-3B-Ib, a model trained only to check answers against references. Strict: it rejects some correct paraphrases. |
# | **Consensus** | Correct only when both model graders agree. The low end counts disagreements as wrong, the high end as right. |
#
# | Section | What it answers |
# | --- | --- |
# | 1. Run status | Which runs are complete and which questions each grader covers. |
# | 2. Headline accuracy | Every model and system under every grader, over all questions and over questions answered. |
# | 3. C1 vs C3 on the same questions | Paired differences with 95% intervals and exact McNemar tests. |
# | 4. Accuracy by task | Which question types C3 helps or hurts. |
# | 5. How runs end | Answered, abstained or cut off at the token limit. |
# | 6. Tokens and latency | Calls, tokens and model time per question, and per correct answer. |
# | 7. Grader reliability | Contract tests and how often the graders agree. |
# | 8. Caveats | What each number can and cannot support. |
#
# Tables and figures are also saved under `artifacts/analysis/final/`.

# %%
import json
import os
import random
import re
from collections import Counter
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from scipy.stats import binomtest

project = Path(os.environ.get("FIN_PROJECT", Path.cwd())).expanduser().resolve()
if project.name == "notebooks":
    project = project.parent
if not (project / "grading.py").is_file():
    raise FileNotFoundError("Set FIN_PROJECT to the 595finalProject checkout.")

AGGREGATOR_RUN = "aggdirect-full-Db7xrzM5"
PREVIOUS_RUN = "bundles-full-g19sLgKl"
RUN = project / "artifacts/runs" / os.environ.get("FIN_RUN", AGGREGATOR_RUN)
GRADING = RUN / "grading"
RUBRIC = "fintmm-judge-rubric-v2"
VERDICTS = GRADING / "verdicts" / RUBRIC
QWEN_JUDGE = "772b356a479f87fc"  # Rules, then the Qwen judge.
CONSENSUS = "ab23a1e6379e2713"   # Rules, then Qwen judge and xVerify must agree.
XVERIFY = "20a8329849541bad"     # xVerify on every answer; the rule verdicts are kept beside it.
MODELS = ("qwen", "phi", "llama")


def run_dir(model):
    """Each model's run sits in an array folder named after its Slurm job: all-array-<job>/<model>/run_0001."""
    found = sorted(RUN.glob(f"all-array-*/{model}/run_0001"))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected exactly one {model} run under {RUN}, found {found}")
    return found[0]


RUN_DIRS = {model: run_dir(model) for model in MODELS}
SYSTEMS = ("baseline", "multiagent")
MODEL_LABELS = {"qwen": "Qwen", "phi": "Phi", "llama": "Llama"}
SYSTEM_LABELS = {"baseline": "C1", "multiagent": "C3"}
TASKS = ("FinancialTable", "StockPrice", "NewsSentiment", "NewsEvent", "MultiPriceTable")
GRADERS = {"qwen_pipeline": "Qwen judge", "xverify_pipeline": "xVerify", "consensus_low": "Consensus"}
EXPORT = project / "artifacts/analysis/final"
(EXPORT / "figures").mkdir(parents=True, exist_ok=True)
SEED = 595

pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 200)


def stream(path):
    """Yield complete JSON lines only: a live job may be part-way through writing the last one."""
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.endswith("\n") and line.strip():
                yield json.loads(line)


def pct(value, digits=1):
    return "—" if value is None or pd.isna(value) else f"{100 * value:.{digits}f}%"


def pts(value):
    return "—" if value is None or pd.isna(value) else f"{100 * value:+.1f}"


def num(value, digits=0):
    return "—" if value is None or pd.isna(value) else f"{value:,.{digits}f}"


def p_value(p):
    return "—" if p is None else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def label(model, system):
    return f"{MODEL_LABELS[model]} {SYSTEM_LABELS[system]}"


def show_table(frame, name, index):
    frame.to_csv(EXPORT / f"{name}.csv", index=False)
    display(frame.set_index(index))


# Chart style: one axis per panel, light grid. C1 is the neutral grey baseline and C3 the
# reference palette's first categorical blue (pair validated for colour-vision deficiency).
BLUE, ORANGE, AQUA, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#7a7a7a", "#191919", "#666666", "#e6e6e6"
SYSTEM_COLORS = {"baseline": GREY, "multiagent": BLUE}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "xtick.color": MUTED, "ytick.color": INK, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
PERCENT = FuncFormatter(lambda value, _: f"{100 * value:.0f}%")


def show_figure(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(EXPORT / "figures" / f"{name}.{suffix}", bbox_inches="tight", dpi=160)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    display(Image(data=buffer.getvalue()))


def describe_run():
    """State the run's routing and prompt switches from its frozen config, so this text follows FIN_RUN."""
    import yaml
    config = yaml.safe_load((RUN / "source/config.yaml").read_text(encoding="utf-8"))
    experiments = config.get("experiments") or {}
    if experiments.get("expose_task_label", True):
        routing = "routed by the benchmark's own task label, which the prompt also shows (an oracle)"
    elif experiments.get("retrieval_task_predictions"):
        classifier = RUN / "source/task_classifier/metrics.json"
        name = json.loads(classifier.read_text())["classifier_id"] if classifier.is_file() else "a question-type classifier"
        routing = (f"routed by a question type predicted from the question text (`{name}`, out-of-fold; used only "
                   f"at confidence ≥ {float(experiments.get('retrieval_task_min_confidence', 0.5)):.2f}, "
                   "below that the retriever's default source selection). Prompts never see the type")
    else:
        routing = "no question type, predicted or given; the retriever's default source selection only"
    rules = ("**on**: every call's system prompt adds formulas (market cap, per-share values, P/E, P/S, P/B, "
             "dividend yield), says to treat values stated in the question as given, and asks for the arithmetic"
             if experiments.get("calculation_rules") else "off")
    order = "explanation before answer" if experiments.get("explanation_first") else "answer before explanation"
    retrieval_mode = config["retrieval"]["mode"]
    aggregator = ("answers directly from the full retrieved evidence and checks specialist findings"
                  if experiments.get("aggregator_answers_directly") else "synthesizes specialist reports using the full evidence")
    display(Markdown(f"**This run: `{RUN.name}`**\n\n- **Shared retrieval:** `{retrieval_mode}`, {routing}.\n"
                     f"- **Calculation rules:** {rules}.\n- **Output order:** {order}.\n"
                     f"- **C3 aggregator:** {aggregator}."))


describe_run()

# %% [markdown]
# ## 1. Run status
#
# Every grader reads the same frozen answers; all three model runs had finished before
# grading began. Every comparison in this notebook uses only the answers all three graders
# scored.

# %%
cohort = {row["response_id"]: (row["model"], row["system"], row["example_id"])
          for row in stream(GRADING / "responses-final-assertion-v2.jsonl")}
examples = {row["id"]: row for row in stream(RUN_DIRS["phi"] / "data/processed/examples.jsonl")}

qwen_v = {v["response_id"]: v for v in stream(VERDICTS / f"{QWEN_JUDGE}.jsonl")}
cons_v, disagreements = {}, []
for v in stream(VERDICTS / f"{CONSENSUS}.jsonl"):
    cons_v[v["response_id"]] = (v["verdict"], v["reason_code"], (v.get("first_judge") or {}).get("verdict"),
                                (v.get("verifier") or {}).get("verdict"))
    if v["reason_code"] == "judges_disagree":
        disagreements.append(v)
xv_v = {v["response_id"]: (v["eligible"], v["tier"], v["verdict"], (v.get("rules") or {}).get("verdict"))
        for v in stream(VERDICTS / f"{XVERIFY}.jsonl")}

common = set(qwen_v) & set(cons_v) & set(xv_v)
rows = []
for rid in common:
    model, system, example_id = cohort[rid]
    q = qwen_v[rid]
    c_verdict, c_reason, c_first, c_verifier = cons_v[rid]
    x_eligible, x_tier, x_verdict, x_rules = xv_v[rid]
    rules = q["verdict"] if q["tier"] == "deterministic" else None
    xverify = x_verdict if x_tier == "verifier" else None
    rows.append({
        "response_id": rid, "model": model, "system": system, "example_id": example_id, "task": q["task"],
        "eligible": bool(q["eligible"]), "eligible_agrees": bool(q["eligible"]) == bool(x_eligible),
        "outcome": q["outcome"], "tier": q["tier"], "rules": rules, "xverify_rules": x_rules,
        "qwen_judge": q["verdict"] if q["tier"] == "judge" else None, "xverify": xverify,
        "first_judge": c_first, "verifier": c_verifier, "consensus": c_verdict, "consensus_reason": c_reason,
        "rules_only": rules == "match",
        "qwen_pipeline": q["verdict"] == "match",
        "qwen_review": q["verdict"] == "needs_review",
        "xverify_alone": xverify == "match",
        # Same layout as the Qwen pipeline: the rules decide first, xVerify decides the rest.
        "xverify_pipeline": (x_rules == "match") if x_rules is not None else xverify == "match",
        "consensus_low": c_verdict == "match",
        "consensus_high": c_verdict in ("match", "needs_review"),
    })
answers = pd.DataFrame(rows)
graded = answers[answers.eligible].copy()
assert answers.eligible_agrees.all(), "Graders disagree on which questions are eligible."
assert (answers.rules.isna() == answers.xverify_rules.isna()).all(), "Rule verdicts differ between grading runs."
assert (answers.rules.dropna() == answers.xverify_rules.dropna()).all(), "Rule verdicts differ between grading runs."

# One pass over the raw run records: status counts here, per-question cost for Section 6.
raw_counts, finished_ids, cost_rows = {}, {}, []
for model, run_dir in RUN_DIRS.items():
    for system in SYSTEMS:
        status, finished = Counter(), set()
        for path in sorted((run_dir / "results" / system / model).glob("*.jsonl")):
            for r in stream(path):
                status[r.get("status")] += 1
                if r.get("status") != "excluded":
                    finished.add(r["example_id"])
                if r.get("status") != "ok":
                    continue
                final, generations = r.get("final") or {}, r.get("generations") or []
                cost_rows.append({
                    "model": model, "system": system, "example_id": r["example_id"],
                    "checkpoint": Path(final.get("checkpoint_path") or "").name,
                    "calls": r["llm_calls"], "cache_hits": r.get("cache_hits", 0),
                    "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                    "final_tokens": (final.get("input_tokens") or 0) + (final.get("output_tokens") or 0),
                    "final_at_limit": final.get("finish_reason") == "length",
                    "any_at_limit": any(g.get("finish_reason") == "length" for g in generations),
                    "consulted": sum(bool(s.get("consulted")) for s in r.get("specialists") or []),
                    "model_s": r["inference_latency_s"], "wall_s": r["observed_latency_s"]})
        raw_counts[(model, system)], finished_ids[(model, system)] = status, finished

total_questions = len(examples)
eligible_questions = sum(e.get("eligibility") == "eligible" for e in examples.values())
status_rows = []
for model in MODELS:
    for system in SYSTEMS:
        part = answers[(answers.model == model) & (answers.system == system)]
        done = len(finished_ids[(model, system)])
        status_rows.append({"Model": MODEL_LABELS[model], "System": SYSTEM_LABELS[system],
                            "Finished in the raw run": f"{done:,} / {eligible_questions:,}",
                            "Graded by all three": f"{part.eligible.sum():,}",
                            "Excluded questions": f"{(~part.eligible).sum():,}",
                            "Complete": "yes" if part.eligible.sum() == eligible_questions else "no, still running"})
display(Markdown(f"FinTMMBench has **{total_questions:,}** questions; **{eligible_questions:,}** are eligible. "
                 "The rest depend on a chart image or lack the company or cutoff date that retrieval needs, "
                 "and are excluded for every system."))
show_table(pd.DataFrame(status_rows), "run_status", ["Model", "System"])

# %%
# Does a partial run cover the task mix of the full set?
mix = (graded.groupby(["model", "system"]).task.value_counts(normalize=True).unstack().reindex(columns=TASKS))
mix.index = [label(m, s) for m, s in mix.index]
mix_table = mix.map(pct).reset_index().rename(columns={"index": "Run"})
display(Markdown("**Task mix of the graded questions.** Questions run in a shuffled order, so a partial run "
                 "should match the full mix."))
show_table(mix_table, "task_mix", "Run")

# %%
# The notebook's own scores must reproduce the grading reports where the question sets match.
checks = []
for grader_id, name, column in ((QWEN_JUDGE, "Qwen judge", "qwen_pipeline"),
                                (CONSENSUS, "Consensus, low end", "consensus_low"),
                                (CONSENSUS, "Consensus, high end", "consensus_high"),
                                (XVERIFY, "xVerify alone", "xverify_alone")):
    report = pd.read_csv(GRADING / f"report-{RUBRIC}-{grader_id}.csv")
    report = report[report.task == "ALL"]
    for row in report.itertuples():
        part = graded[(graded.model == row.model) & (graded.system == row.system)]
        if len(part) != row.eligible_n:
            continue
        saved = (row.match_n + (row.needs_review_n + row.pending_judge_n if name.endswith("high end") else 0)) / row.eligible_n
        checks.append({"Grader": name, "Run": label(row.model, row.system), "Report": saved, "Notebook": part[column].mean()})
checks = pd.DataFrame(checks)
largest = (checks.Report - checks.Notebook).abs().max()
display(Markdown(f"Checked {len(checks)} scores against the saved grading reports; largest difference "
                 f"**{100 * largest:.3f} points**. (Runs whose question set changed between freezes are skipped.)"))
assert largest < 1e-9, "Notebook scores do not match the saved reports."

# %% [markdown]
# ## 2. Headline accuracy
#
# Each bar is correct answers over eligible questions. The deterministic rules decide the
# answers they can; the grader in the panel title decides the rest. In the consensus panel, the
# solid bar counts only answers both model graders accept, and the pale extension adds the
# answers where they disagree.

# %%
headline_rows, numbers = [], {}
for model in MODELS:
    for system in SYSTEMS:
        part = graded[(graded.model == model) & (graded.system == system)]
        values = {column: part[column].mean() for column in
                  ("rules_only", "qwen_pipeline", "xverify_pipeline", "xverify_alone", "consensus_low", "consensus_high")}
        numbers[(model, system)] = values | {"n": len(part)}
        headline_rows.append({"Model": MODEL_LABELS[model], "System": SYSTEM_LABELS[system], "Questions": f"{len(part):,}",
                              "Answers decided by rules": pct(part.tier.eq("deterministic").sum() /
                                                                 part.tier.isin(["deterministic", "judge"]).sum()),
                              "Rules alone (floor)": pct(values["rules_only"]),
                              "Qwen judge": pct(values["qwen_pipeline"]),
                              "xVerify": pct(values["xverify_pipeline"]),
                              "xVerify, no rules": pct(values["xverify_alone"]),
                              "Consensus": f"{pct(values['consensus_low'])} – {pct(values['consensus_high'])}"})
show_table(pd.DataFrame(headline_rows), "headline_accuracy", ["Model", "System"])
ruled = graded[graded.rules.notna() & graded.xverify.notna()]
display(Markdown("*Rules alone* counts only the answers the deterministic rules accept, so it is a floor. "
                 "*xVerify, no rules* lets xVerify grade every answer itself; it agrees with the rules on "
                 f"{pct((ruled.rules == ruled.xverify).mean())} of the {len(ruled):,} answers both decide "
                 "(Section 7), so it lands close to *xVerify*."))

# %%
previous_report = RUN.parent / PREVIOUS_RUN / "grading" / f"report-{RUBRIC}-{CONSENSUS}.csv"
if RUN.name == AGGREGATOR_RUN and previous_report.is_file():
    previous = pd.read_csv(previous_report).query("task == 'ALL'").set_index(["model", "system"])
    comparison_rows = []
    for model in MODELS:
        old = previous.loc[(model, "multiagent")]
        c1, c3 = numbers[(model, "baseline")], numbers[(model, "multiagent")]
        assert old.eligible_n == c1["n"] == c3["n"] == eligible_questions
        comparison_rows.append({"Model": MODEL_LABELS[model], "C1": pct(c1["consensus_low"], 2),
                                "Previous C3": pct(old.score_lower, 2), "New C3": pct(c3["consensus_low"], 2),
                                "C3 change (pp)": f"{100 * (c3['consensus_low'] - old.score_lower):+.2f}",
                                "Net correct answers": f"{round(c3['consensus_low'] * c3['n']) - old.match_n:+d}"})
    display(Markdown(f"**Effect of the C3 aggregator prompt.** Lower-bound consensus accuracy on "
                     f"{eligible_questions:,} eligible questions per model, compared with `{PREVIOUS_RUN}`. "
                     "The new prompt asks the aggregator to answer from all retrieved evidence and check the "
                     "specialists' findings. C1 and the specialist calls replay from the previous run's cache."))
    show_table(pd.DataFrame(comparison_rows), "aggregator_prompt_comparison", "Model")

# %% [markdown]
# **Correct out of questions answered.** The table above divides by every eligible question,
# so a model that abstains often is marked down for it. This one divides total correct
# answers by the questions the model actually answered, leaving out abstentions, answers cut
# off at the token limit and missing final answers. No question outside *Answered* is ever
# scored correct, so the numerator is every correct answer the run produced. Together the two
# tables separate *how often it answers* from *how often its answers are right*.

# %%
assert not (graded.outcome.ne("answered") & graded[["qwen_pipeline", "xverify_pipeline", "consensus_high"]].any(axis=1)).any(), \
    "A question that was not answered is scored correct; the table below would undercount."
answered_rows = []
for model in MODELS:
    for system in SYSTEMS:
        part = graded[(graded.model == model) & (graded.system == system)]
        n = int(part.outcome.eq("answered").sum())

        def of_answered(*columns):
            counts = [int(part[column].sum()) for column in columns]
            shares = " – ".join(pct(count / n) if n else "—" for count in counts)
            return f"{' – '.join(f'{count:,}' for count in counts)} / {n:,} ({shares})"

        answered_rows.append({"Model": MODEL_LABELS[model], "System": SYSTEM_LABELS[system],
                              "Questions": f"{len(part):,}", "Answered": f"{n:,} ({pct(n / len(part))})",
                              "Qwen judge": of_answered("qwen_pipeline"),
                              "xVerify": of_answered("xverify_pipeline"),
                              "Consensus": of_answered("consensus_low", "consensus_high")})
show_table(pd.DataFrame(answered_rows), "correct_of_answered", ["Model", "System"])

# %%
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
height, positions = 0.36, {m: i for i, m in enumerate(MODELS)}
for ax, (column, title) in zip(axes, GRADERS.items()):
    for model in MODELS:
        for offset, system in ((-height / 2 - 0.02, "baseline"), (height / 2 + 0.02, "multiagent")):
            value = numbers[(model, system)][column]
            y = positions[model] + offset
            ax.barh(y, value, height=height, color=SYSTEM_COLORS[system], edgecolor="white", linewidth=1)
            end = value
            if column == "consensus_low":
                high = numbers[(model, system)]["consensus_high"]
                ax.barh(y, high - value, left=value, height=height, color=SYSTEM_COLORS[system], alpha=0.3,
                        edgecolor="white", linewidth=1)
                end = high
            ax.text(end + 0.008, y, pct(value, 0) if column != "consensus_low" else
                    f"{pct(value, 0)}–{pct(numbers[(model, system)]['consensus_high'], 0)}",
                    va="center", fontsize=8.5, color=INK)
    ax.set_title(title)
    ax.set_xlim(0, 0.55)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(PERCENT)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(MODELS)), [MODEL_LABELS[m] for m in MODELS])
axes[0].invert_yaxis()
handles = [plt.Rectangle((0, 0), 1, 1, color=SYSTEM_COLORS[s]) for s in SYSTEMS]
fig.legend(handles, ["C1 single call", "C3 multi-agent"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Accuracy on eligible FinTMMBench questions, by grader", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
show_figure(fig, "headline_accuracy")
incomplete = [f"{label(m, s)} ({numbers[(m, s)]['n']:,})" for m in MODELS for s in SYSTEMS
              if numbers[(m, s)]["n"] < eligible_questions]
if incomplete:
    display(Markdown(f"Not every run is fully graded: {', '.join(incomplete)} of {eligible_questions:,} "
                     "questions. Section 3 compares C1 and C3 on the same questions."))

# %% [markdown]
# ## 3. C1 vs C3 on the same questions
#
# For each model, only the questions both systems answered and all graders scored. The
# interval is a paired bootstrap 95% interval for the C3 − C1 difference (2,000 resamples,
# seed 595); the p-value is an exact McNemar test on the questions where exactly one system
# is right.

# %%
def paired(c1, c3, reps=2000):
    c1, c3 = np.asarray(c1, dtype=float), np.asarray(c3, dtype=float)
    difference = c3 - c1
    rng = np.random.default_rng(SEED)
    boots = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(reps)])
    gains, losses = int(((c3 == 1) & (c1 == 0)).sum()), int(((c1 == 1) & (c3 == 0)).sum())
    p = binomtest(min(gains, losses), gains + losses, 0.5).pvalue if gains + losses else 1.0
    return {"n": len(difference), "c1": c1.mean(), "c3": c3.mean(), "diff": difference.mean(),
            "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5), "gains": gains, "losses": losses, "p": p}


pairs = {}
for model in MODELS:
    part = graded[graded.model == model]
    wide = part.pivot(index="example_id", columns="system")
    wide = wide[wide[("tier", "baseline")].notna() & wide[("tier", "multiagent")].notna()]
    pairs[model] = wide
paired_rows, paired_stats = [], {}
for model in MODELS:
    for column, grader in GRADERS.items():
        wide = pairs[model]
        stats = paired(wide[(column, "baseline")].astype(bool), wide[(column, "multiagent")].astype(bool))
        paired_stats[(model, column)] = stats
        paired_rows.append({"Model": MODEL_LABELS[model], "Grader": grader, "Shared questions": f"{stats['n']:,}",
                            "C1": pct(stats["c1"]), "C3": pct(stats["c3"]), "C3 − C1 (points)": pts(stats["diff"]),
                            "95% interval": f"[{pts(stats['lo'])}, {pts(stats['hi'])}]",
                            "C3 right, C1 wrong": stats["gains"], "C1 right, C3 wrong": stats["losses"],
                            "McNemar p": p_value(stats["p"])})
show_table(pd.DataFrame(paired_rows), "paired_c1_vs_c3", ["Model", "Grader"])

# %%
fig, axes = plt.subplots(1, 3, figsize=(11.5, 2.9), sharey=True, sharex=True)
for ax, (column, grader) in zip(axes, GRADERS.items()):
    ax.axvline(0, color=GREY, linewidth=1.2)
    for i, model in enumerate(MODELS):
        s = paired_stats[(model, column)]
        ax.plot([s["lo"], s["hi"]], [i, i], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.scatter([s["diff"]], [i], s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.text(s["diff"], i - 0.3, f"{pts(s['diff'])}", ha="center", fontsize=8.5, color=INK)
    ax.set_title(grader)
    ax.set_xlim(-0.05, 0.08)
    ax.xaxis.set_major_locator(MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if abs(value) < 1e-9 else f"{100 * value:+.0f}"))
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(MODELS)), [MODEL_LABELS[m] for m in MODELS])
axes[0].set_ylim(len(MODELS) - 0.5, -0.75)
axes[1].set_xlabel("C3 − C1 accuracy, percentage points (dot) with 95% interval (line)")
fig.suptitle("C3 minus C1 on the same questions: positive means the multi-agent system is better",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
show_figure(fig, "paired_c1_vs_c3")

# %% [markdown]
# ## 4. Accuracy by task
#
# Consensus accuracy (the low end: both model graders accept the answer) per task. The
# table also gives the two single-grader pipelines.

# %%
task_rows = []
for model in MODELS:
    for task in TASKS:
        row = {"Model": MODEL_LABELS[model], "Task": task}
        for system in SYSTEMS:
            part = graded[(graded.model == model) & (graded.system == system) & (graded.task == task)]
            row[f"{SYSTEM_LABELS[system]} n"] = f"{len(part):,}"
            for column, grader in GRADERS.items():
                row[f"{SYSTEM_LABELS[system]} {grader}"] = part[column].mean() if len(part) else None
        task_rows.append(row)
task_frame = pd.DataFrame(task_rows)
task_table = task_frame.copy()
for column in task_table.columns:
    if column.startswith(("C1 ", "C3 ")) and not column.endswith(" n"):
        task_table[column] = task_table[column].map(pct)
show_table(task_table, "accuracy_by_task", ["Model", "Task"])

# %%
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True, sharex=True)
for ax, model in zip(axes, MODELS):
    part = task_frame[task_frame.Model == MODEL_LABELS[model]].set_index("Task").reindex(TASKS)
    for offset, system in ((-0.2, "baseline"), (0.2, "multiagent")):
        values = part[f"{SYSTEM_LABELS[system]} Consensus"]
        ax.barh(np.arange(len(TASKS)) + offset, values, height=0.38, color=SYSTEM_COLORS[system],
                edgecolor="white", linewidth=1)
        for y, value in zip(np.arange(len(TASKS)) + offset, values):
            ax.text(value + 0.01, y, pct(value, 0), va="center", fontsize=8, color=INK)
    ax.set_title(MODEL_LABELS[model])
    ax.set_xlim(0, 0.6)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(PERCENT)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(TASKS)), TASKS)
axes[0].invert_yaxis()
handles = [plt.Rectangle((0, 0), 1, 1, color=SYSTEM_COLORS[s]) for s in SYSTEMS]
fig.legend(handles, ["C1 single call", "C3 multi-agent"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Consensus accuracy by task (both model graders accept the answer)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
show_figure(fig, "accuracy_by_task")

# %% [markdown]
# ## 5. How runs end
#
# *Answered* runs gave a final answer. *Abstained* runs said the evidence was insufficient
# (scored wrong even when the reference agrees nothing is there). *Truncated* runs hit the
# 8,192-token output limit before answering. *Other* covers a missing final answer,
# unfinished reasoning and runtime errors.

# %%
OUTCOMES = {"answered": "Answered", "abstained": "Abstained", "truncated": "Truncated", "other": "Other"}
OUTCOME_COLORS = {"answered": BLUE, "abstained": ORANGE, "truncated": AQUA, "other": GREY}
graded["outcome_group"] = graded.outcome.where(graded.outcome.isin(["answered", "abstained", "truncated"]), "other")
outcome_rows, shares = [], {}
for model in MODELS:
    for system in SYSTEMS:
        part = graded[(graded.model == model) & (graded.system == system)]
        share = part.outcome_group.value_counts(normalize=True).reindex(OUTCOMES, fill_value=0)
        shares[(model, system)] = share
        answered = part[part.outcome == "answered"]
        outcome_rows.append({"Model": MODEL_LABELS[model], "System": SYSTEM_LABELS[system],
                             **{name: pct(share[key]) for key, name in OUTCOMES.items()},
                             "Correct when answered (Qwen judge)": pct(answered.qwen_pipeline.mean()),
                             "Correct when answered (xVerify)": pct(answered.xverify_pipeline.mean()),
                             "Correct when answered (Consensus)": pct(answered.consensus_low.mean())})
show_table(pd.DataFrame(outcome_rows), "outcomes", ["Model", "System"])

# %%
fig, ax = plt.subplots(figsize=(10, 3.6))
row_labels = [label(m, s) for m in MODELS for s in SYSTEMS]
for i, key in enumerate((m, s) for m in MODELS for s in SYSTEMS):
    left = 0
    for outcome, color in OUTCOME_COLORS.items():
        value = shares[key][outcome]
        ax.barh(i, value, left=left, height=0.6, color=color, edgecolor="white", linewidth=2)
        if value >= 0.06:
            ax.text(left + value / 2, i, pct(value, 0), ha="center", va="center", fontsize=8.5,
                    color="white" if outcome in ("answered", "other") else INK)
        left += value
ax.set_yticks(range(len(row_labels)), row_labels)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_locator(MultipleLocator(0.2))
ax.xaxis.set_major_formatter(PERCENT)
ax.grid(axis="y", visible=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLORS.values()]
ax.legend(handles, OUTCOMES.values(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.12))
ax.set_title("How each run ended, share of eligible questions", loc="left")
show_figure(fig, "outcomes")

# %% [markdown]
# ## 6. Tokens and latency
#
# Read from the raw run records for the same graded questions. Tokens count every call a
# question made (for C3: each consulted specialist plus the aggregator); no model produces
# thinking tokens in this run. **Model time** is the summed time of those calls on one A40 GPU; it
# leaves out retrieval and server start-up and is kept even when a requeued job replayed a
# call from the cache. **Wall time** is end-to-end time per question, including retrieval;
# replayed questions are left out of it.

# %%
costs = pd.DataFrame(cost_rows).drop_duplicates(["model", "system", "example_id"], keep="last")
costs["total_tokens"] = costs.input_tokens + costs.output_tokens
joined = graded.merge(costs, on=["model", "system", "example_id"], how="left", validate="one_to_one")
missing = joined[joined.calls.isna()]
joined = joined[joined.calls.notna()]
why = ", ".join(f"{n} {o.replace('_', ' ')}" for o, n in missing.outcome.value_counts().items()) or "none"
display(Markdown(f"Matched {len(joined):,} graded answers to their raw records. {len(missing)} have no successful "
                 f"record to read cost from (outcome: {why}) and are left out of this section. "
                 "Checkpoints: " + ", ".join(sorted(costs.checkpoint.unique())) + "."))

# %%
token_rows, latency_rows, cost_numbers = [], [], {}
for model in MODELS:
    for system in SYSTEMS:
        part = joined[(joined.model == model) & (joined.system == system)]
        fresh = part[part.cache_hits == 0]
        cost_numbers[(model, system)] = {"tokens": part.total_tokens.mean(), "model_s": part.model_s.mean()}
        token_rows.append({"Model": MODEL_LABELS[model], "System": SYSTEM_LABELS[system], "Questions": f"{len(part):,}",
                           "LLM calls": num(part.calls.mean(), 2),
                           "Input tokens": num(part.input_tokens.mean()), "Output tokens": num(part.output_tokens.mean()),
                           "Total tokens": num(part.total_tokens.mean()),
                           "Total, median": num(part.total_tokens.median()),
                           "Total, 95th pct": num(part.total_tokens.quantile(0.95)),
                           "Any call hit the limit": pct(part.any_at_limit.mean())})
        latency_rows.append({"Model": MODEL_LABELS[model], "System": SYSTEM_LABELS[system],
                             "Model time, mean (s)": num(part.model_s.mean(), 1),
                             "Model time, median (s)": num(part.model_s.median(), 1),
                             "Model time, 95th pct (s)": num(part.model_s.quantile(0.95), 1),
                             "Wall time, median (s)": num(fresh.wall_s.median(), 1),
                             "Wall time, 95th pct (s)": num(fresh.wall_s.quantile(0.95), 1),
                             "Output tokens per second": num(part.output_tokens.sum() / part.model_s.sum()),
                             "GPU hours, all questions": num(part.model_s.sum() / 3600, 1)})
display(Markdown("**Tokens per question** (mean unless stated)"))
show_table(pd.DataFrame(token_rows), "tokens_per_question", ["Model", "System"])
display(Markdown("**Latency per question**"))
show_table(pd.DataFrame(latency_rows), "latency_per_question", ["Model", "System"])

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for ax, (key, title, formatter) in zip(axes, (("tokens", "Tokens per question (mean)", lambda v: f"{v / 1000:.1f}k"),
                                             ("model_s", "Model time per question (mean, seconds)", lambda v: f"{v:.0f} s"))):
    for i, model in enumerate(MODELS):
        for offset, system in ((-0.2, "baseline"), (0.2, "multiagent")):
            value = cost_numbers[(model, system)][key]
            ax.barh(i + offset, value, height=0.38, color=SYSTEM_COLORS[system], edgecolor="white", linewidth=1)
            ax.text(value * 1.01, i + offset, formatter(value), va="center", fontsize=8.5, color=INK)
    ax.set_title(title, loc="left")
    ax.set_xlim(0, max(cost_numbers[k][key] for k in cost_numbers) * 1.18)
    ax.grid(axis="y", visible=False)
axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
axes[0].set_yticks(range(len(MODELS)), [MODEL_LABELS[m] for m in MODELS])
axes[0].invert_yaxis()
handles = [plt.Rectangle((0, 0), 1, 1, color=SYSTEM_COLORS[s]) for s in SYSTEMS]
fig.legend(handles, ["C1 single call", "C3 multi-agent"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout()
show_figure(fig, "cost_per_question")

# %% [markdown]
# **What C3 costs on the same questions.** Paired over the questions both systems
# answered. *Extra tokens per extra correct answer* is the added token spend divided by
# the added correct answers under the consensus low end; it is blank when C3 is not more
# accurate.

# %%
paired_cost_rows = []
for model in MODELS:
    shared = joined[joined.model == model].pivot(index="example_id", columns="system")
    shared = shared[shared[("calls", "baseline")].notna() & shared[("calls", "multiagent")].notna()]
    tokens = {s: shared[("total_tokens", s)].mean() for s in SYSTEMS}
    seconds = {s: shared[("model_s", s)].mean() for s in SYSTEMS}
    correct = {s: shared[("consensus_low", s)].astype(bool).sum() for s in SYSTEMS}
    extra = correct["multiagent"] - correct["baseline"]
    per_extra = (tokens["multiagent"] - tokens["baseline"]) * len(shared) / extra if extra > 0 else None
    paired_cost_rows.append({"Model": MODEL_LABELS[model], "Shared questions": f"{len(shared):,}",
                             "C1 tokens": num(tokens["baseline"]), "C3 tokens": num(tokens["multiagent"]),
                             "Token ratio C3/C1": f"{tokens['multiagent'] / tokens['baseline']:.2f}×",
                             "C1 model time (s)": num(seconds["baseline"], 1), "C3 model time (s)": num(seconds["multiagent"], 1),
                             "Time ratio C3/C1": f"{seconds['multiagent'] / seconds['baseline']:.2f}×",
                             "Consensus C3 − C1 (points)": pts((correct["multiagent"] - correct["baseline"]) / len(shared)),
                             "Extra tokens per extra correct answer": num(per_extra)})
show_table(pd.DataFrame(paired_cost_rows), "paired_cost", "Model")

# %%
per_correct_rows = []
for model in MODELS:
    for system in SYSTEMS:
        part = joined[(joined.model == model) & (joined.system == system)]
        row = {"Model": MODEL_LABELS[model], "System": SYSTEM_LABELS[system]}
        for column, grader in GRADERS.items():
            right = part[column].sum()
            row[f"Tokens per correct, {grader}"] = num(part.total_tokens.sum() / right) if right else "—"
        right = part.consensus_low.sum()
        row["Model seconds per correct, Consensus"] = num(part.model_s.sum() / right, 1) if right else "—"
        per_correct_rows.append(row)
display(Markdown("**Cost per correct answer** (all tokens and model time spent, divided by correct answers)"))
show_table(pd.DataFrame(per_correct_rows), "cost_per_correct_answer", ["Model", "System"])

# %%
c3 = joined[joined.system == "multiagent"]
breakdown_rows = []
for model in MODELS:
    part = c3[c3.model == model]
    consulted = part.consulted.value_counts(normalize=True).reindex(range(4), fill_value=0)
    breakdown_rows.append({"Model": MODEL_LABELS[model], "Specialists consulted, mean": num(part.consulted.mean(), 2),
                           **{f"{k} consulted": pct(consulted[k]) for k in range(4)},
                           "Tokens in specialist calls": pct(1 - part.final_tokens.sum() / part.total_tokens.sum()),
                           "Aggregator hit the limit": pct(part.final_at_limit.mean())})
display(Markdown("**Where C3 spends its tokens.** A specialist is consulted only when evidence of its type was retrieved."))
show_table(pd.DataFrame(breakdown_rows), "c3_breakdown", "Model")

# %%
task_cost = joined.groupby(["model", "system", "task"]).agg(tokens=("total_tokens", "mean"), seconds=("model_s", "mean"))
task_cost_rows = []
for model in MODELS:
    for task in TASKS:
        row = {"Model": MODEL_LABELS[model], "Task": task}
        for system in SYSTEMS:
            key = (model, system, task)
            row[f"{SYSTEM_LABELS[system]} tokens"] = num(task_cost.tokens.get(key))
            row[f"{SYSTEM_LABELS[system]} model time (s)"] = num(task_cost.seconds.get(key), 1)
        task_cost_rows.append(row)
display(Markdown("**Mean cost per question by task**"))
show_table(pd.DataFrame(task_cost_rows), "cost_by_task", ["Model", "Task"])

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for model in MODELS:
    x = [cost_numbers[(model, s)]["tokens"] for s in SYSTEMS]
    low = [numbers[(model, s)]["consensus_low"] for s in SYSTEMS]
    high = [numbers[(model, s)]["consensus_high"] for s in SYSTEMS]
    ax.annotate("", xy=(x[1], low[1]), xytext=(x[0], low[0]),
                arrowprops={"arrowstyle": "-|>", "color": "#b3b3b3", "linewidth": 1.2, "shrinkA": 6, "shrinkB": 6})
    for system, xs, lo, hi in zip(SYSTEMS, x, low, high):
        ax.plot([xs, xs], [lo, hi], color=SYSTEM_COLORS[system], linewidth=2, alpha=0.45, solid_capstyle="round")
        ax.scatter([xs], [lo], s=70, color=SYSTEM_COLORS[system], edgecolor="white", linewidth=2, zorder=3)
    ax.text(x[1] * 1.06, low[1], MODEL_LABELS[model], va="center", fontsize=9.5, color=INK)
ax.set_xscale("log")
ax.set_xlim(1000, 20000)
ax.xaxis.set_major_locator(FixedLocator([1000, 2000, 5000, 10000, 20000]))
ax.xaxis.set_minor_locator(FixedLocator([]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
ax.yaxis.set_major_formatter(PERCENT)
ax.set_xlabel("Mean tokens per question (log scale)")
ax.set_ylabel("Consensus accuracy")
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=SYSTEM_COLORS[s]) for s in SYSTEMS]
handles.append(plt.Line2D([], [], color="#b3b3b3", linewidth=2))
ax.legend(handles, ["C1 single call", "C3 multi-agent", "Up to: either grader accepts"], loc="upper center",
          ncol=3, bbox_to_anchor=(0.5, -0.16))
ax.set_title("Consensus accuracy against token cost, C1 → C3 per model", loc="left")
show_figure(fig, "accuracy_vs_tokens")

# %% [markdown]
# ## 7. Grader reliability
#
# Before grading, each model grader had to pass a fixed contract of hand-written cases
# (correct paraphrases it must accept, wrong companies and directions it must reject).
# The Qwen judge's first rubric failed it; the second passed.

# %%
contract_rows = []
for path in sorted((GRADING / "judge_contract").glob("*.json")):
    saved = json.loads(path.read_text(encoding="utf-8"))
    cases = saved.get("cases") or []
    name = ("xVerify" if path.name.startswith("verifier-") else "Qwen judge") + \
           (", rubric v1" if "rubric-v1" in path.name else "")
    contract_rows.append({"Grader": name, "File": path.name, "Cases passed": f"{sum(c['passed'] for c in cases)} / {len(cases)}",
                          "Result": "passed" if saved.get("passed") else "failed"})
show_table(pd.DataFrame(contract_rows), "grader_contracts", ["Grader", "File"])

# %%
def kappa(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    observed, expected = (a == b).mean(), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


judged = graded[graded.first_judge.isin(["match", "mismatch"]) & graded.verifier.isin(["match", "mismatch"])]
matrix_rows = []
for name, part, first, second in (("Qwen judge vs xVerify", judged, "first_judge", "verifier"),
                                  ("Rules vs xVerify", ruled, "rules", "xverify")):
    a, b = part[first].eq("match"), part[second].eq("match")
    matrix_rows.append({"Pair": name, "Answers": f"{len(part):,}",
                        "Both say correct": f"{(a & b).sum():,}", "Both say wrong": f"{(~a & ~b).sum():,}",
                        "Only the first says correct": f"{(a & ~b).sum():,}",
                        "Only xVerify says correct": f"{(~a & b).sum():,}",
                        "Agreement": pct((a == b).mean()), "Cohen's kappa": f"{kappa(a, b):.2f}"})
display(Markdown("**How often the graders agree.** *Qwen judge vs xVerify* covers the answers the rules "
                 "could not decide; *Rules vs xVerify* covers the answers the rules did decide."))
show_table(pd.DataFrame(matrix_rows), "grader_agreement", "Pair")

by_task_rows = []
for task in TASKS:
    part = judged[judged.task == task]
    a, b = part.first_judge.eq("match"), part.verifier.eq("match")
    by_task_rows.append({"Task": task, "Answers": f"{len(part):,}", "Qwen judge says correct": pct(a.mean()),
                         "xVerify says correct": pct(b.mean()), "Agreement": pct((a == b).mean()),
                         "Cohen's kappa": f"{kappa(a, b):.2f}"})
display(Markdown("**Qwen judge vs xVerify by task** (answers the rules could not decide)"))
show_table(pd.DataFrame(by_task_rows), "grader_agreement_by_task", "Task")

# %% [markdown]
# **Sample disagreements** (seeded, so the same rows come back on every rebuild). On the
# earlier run that showed the task label (`routing-full-bw4trdi4`), a manual check of 16
# answers the Qwen judge accepted and xVerify rejected found xVerify right in 7 (wrong company,
# opposite direction, unrelated answer), the Qwen judge right in 6 and 3 unclear. xVerify's
# misses were mostly sentiment questions answered "Positive" or "True" where the reference
# says "Yes", and correctly derived differences it did not recognise. That check has not
# been repeated on this run's answers.

# %%
clip = lambda text, n: re.sub(r"\s+", " ", str(text))[:n]
random.seed(SEED)
for first, n in (("match", 5), ("mismatch", 3)):
    pool = [v for v in disagreements if v["first_judge"]["verdict"] == first]
    other = "rejected" if first == "match" else "accepted"
    lines = [f"**Qwen judge {'accepted' if first == 'match' else 'rejected'}, xVerify {other}** ({n} of {len(pool):,})\n"]
    for v in random.sample(pool, min(n, len(pool))):
        example = examples[v["example_id"]]
        refs = example.get("gold_answers") or [example.get("gold_answer")]
        lines.append(f"- *{v['task']}*. **Q:** {clip(example['question'], 220)}  \n"
                     f"  **Reference:** {clip('; '.join(map(str, refs)), 160)}  \n"
                     f"  **Answer:** {clip(v['assertion'], 200)}")
    display(Markdown("\n".join(lines)))

# %% [markdown]
# ## 8. Caveats
#
# - **Run sequence.** `notask-full-y6wzt4qr` removes the task label, `taskclf-full-4jjdhaa8`
#   adds retrieval routing from the question text, `calcrules-full-SjCv7juX` adds calculation
#   rules, `bundles-full-g19sLgKl` adds related financial rows, and `aggdirect-full-Db7xrzM5`
#   changes the C3 aggregator prompt. Section 2 compares the last two runs' headline accuracy.
#   The paired analyses compare C1 and C3 within the selected run.
# - **Not comparable with the first full run.** `routing-full-bw4trdi4` (archived under
#   `artifacts/analysis/final-routing-full-bw4trdi4/`) showed the task label to retrieval and
#   prompts, ran Qwen with thinking on and used Phi-4-mini-reasoning, so differences from it
#   mix those changes together.
# - **No grader is ground truth.** The Qwen judge is lenient: on the earlier run's answers a
#   rough automatic check flagged about 11% of its acceptances as naming a different company,
#   direction or number than the reference, and a manual sample of 14 acceptances found 3
#   wrong. xVerify is
#   strict on sentiment wording. Read the consensus range as the plausible span, and trust
#   a C3 − C1 difference only where all three graders agree on its sign.
# - **Abstentions always score zero,** even when the reference itself says the data is
#   not there.
# - **Model time is GPU time on one A40,** summed over calls; C3 calls run one after
#   another, so it is also the wait a user would see, plus retrieval.
# - **Cost per correct answer depends on the grader** because the number of correct
#   answers does; the token spend itself does not.
# - **The graders are not fully independent of these answers.** The rubric v2 fixes and
#   three of xVerify's contract cases came from errors seen while grading the earlier
#   run's answers to the same questions. Neither grader was tuned to favour C1 or C3.

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evidence_routing import route_evidence
from prompt_router import PromptRouter, cue_tokens, source_labels, subtask_labels

TEMPLATES = {
    "NewsSentiment": ("Is there any positive news articles about {c} from 2022-0{m}-01 to 2022-0{m}-28?",
                      ["News-a"], ["Sentiment"]),
    "StockPrice": ("What was the closing price of {c} on 2022-0{m}-15?", ["StockPrice-a"], ["Extraction"]),
    "FinancialTable": ("How did the total revenue of {c} change from 2021 Q{q} to 2022 Q{q}?",
                       ["FinancialTable-a"], ["Calculation", "Trend"]),
    "MultiPriceTable": ("What was the P/E ratio for {c} on 2022-0{m}-31 if it had 1000 shares and a "
                        "stock price of 3{m}.00 USD?", ["FinancialTable-a", "StockPrice-a"],
                        ["Calculation"]),
}
COMPANIES = ["Apple", "Nvidia", "Moderna", "Intel", "Tesla", "Adobe", "Cisco", "Micron", "Qualcomm", "PayPal"]


def synthetic_qa():
    rows = []
    for t, (template, sources, subtasks) in TEMPLATES.items():
        for i, company in enumerate(COMPANIES):
            for m in range(1, 4):
                n = len(rows)
                rows.append({"uuid": f"u{n}", "type": t, "subtask": subtasks,
                             "question": template.format(c=company, m=m, q=m),
                             "answers": [{"answer": "x", "source": [f"{s}{i}{m}" for s in sources]}]})
    return rows


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    pytest.importorskip("sklearn")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_router
    tmp = tmp_path_factory.mktemp("router")
    qa = tmp / "QA.json"
    qa.write_text(json.dumps(synthetic_qa()))
    train_router.main(["--qa", str(qa), "--out", str(tmp / "out"), "--no-joblib"])
    return tmp / "out"


def test_labels_from_fintmmbench_records():
    record = {"answers": [{"source": ["FinancialTable-1", "StockPrice-2", "Chart_AMD_2022"]}],
              "subtask": "Extraction"}
    assert source_labels(record) == {"FinancialTable", "StockPrice", "Chart"}
    assert subtask_labels(record) == {"Extraction"}


def test_cue_tokens_mark_given_quantities():
    tokens = cue_tokens("What was the P/E ratio if it had 100 shares and a stock price of 346.00 USD?")
    assert {"__ratio__", "__price_given__", "__price_given&ratio__"} <= set(tokens)
    assert cue_tokens("hello") == ["__none__"]


def test_training_exports_portable_weights(artifacts):
    metrics = json.loads((artifacts / "metrics.json").read_text())
    assert metrics["json_sklearn_max_abs_diff"] < 1e-5
    router = PromptRouter.load(artifacts / "router.json")
    decision = router.predict("Is there any negative news articles about Oracle from 2022-05-01 to 2022-05-30?")
    assert decision["type"] == "NewsSentiment" and decision["sources"] == ["News"]
    assert router.pipeline_sources("What was the closing price of Oracle on 2022-07-15?") == ("technical",)


def test_out_of_fold_predictions_cover_every_question(artifacts):
    rows = [json.loads(l) for l in (artifacts / "oof_predictions.jsonl").read_text().splitlines()]
    assert len(rows) == len(synthetic_qa())
    router = PromptRouter.load(artifacts / "router.json", artifacts / "oof_predictions.jsonl")
    assert router.predict("ignored text", example_id=rows[0]["id"])["out_of_fold"] is True
    assert router.predict("ignored text", example_id="unknown")["out_of_fold"] is False


def test_low_confidence_falls_back_to_all_sources(artifacts):
    weights = json.loads((artifacts / "router.json").read_text())
    weights["heads"]["type"]["min_confidence"] = 1.01
    router = PromptRouter(weights)
    decision = router.predict("What was the closing price of Oracle on 2022-07-15?")
    assert decision["fallback"] and decision["sources"] == weights["heads"]["sources"]["labels"]
    assert router.pipeline_sources("What was the closing price of Oracle on 2022-07-15?") is None


def sources(question, task, router=None, mode=None):
    options = {} if router is None else {"router_sources": router, **({"router_mode": mode} if mode else {})}
    return route_evidence(question, {"task": task}, {}, options=options).sources


def test_replace_mode_overrides_task_rules():
    question = "What was the revenue of Apple in 2022?"
    assert sources(question, "StockPrice") == ("technical",)
    assert sources(question, "StockPrice", ("financial",), "replace") == ("financial",)


def test_refine_mode_keeps_task_rules_outside_multipricetable():
    question = "What was the revenue of Apple in 2022?"
    assert sources(question, "StockPrice", ("financial",), "refine") == ("technical",)
    assert sources(question, "StockPrice", ("financial",)) == ("technical",)  # refine is the default


def test_refine_mode_narrows_multipricetable():
    question = "Which of Apple and Intel offers the better return?"
    assert sources(question, "MultiPriceTable") == ("technical", "financial")
    assert sources(question, "MultiPriceTable", ("financial",), "refine") == ("financial",)
    assert sources(question, "MultiPriceTable", ("technical", "financial"), "refine") == ("technical", "financial")


def test_refine_mode_keeps_rule_when_router_disagrees():
    question = "What was the stock price of Apple on 2022-03-01?"
    assert sources(question, "MultiPriceTable") == ("technical",)
    assert sources(question, "MultiPriceTable", ("financial",), "refine") == ("technical",)


def test_refine_mode_uses_router_for_unknown_task():
    question = "How did Apple do?"
    assert sources(question, "unknown") == ()
    assert sources(question, "unknown", ("sentiment",), "refine") == ("sentiment",)


def test_unknown_router_mode_is_rejected():
    with pytest.raises(ValueError):
        sources("How did Apple do?", "unknown", ("sentiment",), "both")


def test_retriever_router_mode_defaults_to_refine_and_validates():
    from retrieval import Retriever

    class FakeRouter:
        def pipeline_sources(self, question, example_id=None):
            return ("financial",)

    retriever = Retriever.__new__(Retriever)
    retriever._router, retriever._router_identity = FakeRouter(), "fake"
    retriever.cfg = {"retrieval": {"learned_router": {"weights": "unused.json"}}}
    assert retriever._router_mode() == "refine"
    assert retriever._router_sources("q", {"id": "x"}) == ("financial",)
    retriever.cfg["retrieval"]["learned_router"]["mode"] = "both"
    with pytest.raises(ValueError):
        retriever._router_sources("q", {"id": "x"})
    retriever.cfg = {"retrieval": {}}
    assert retriever._router_sources("q", {"id": "x"}) is None

"""CPU unit/contract tests with fake inference.

Run on the server: python -m pytest -q. No downloaded weights or network required.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import (SOURCE_FILES, date_end, inference_input, normalize_example,
                  download_dataset, prepare_dataset, remove_labels)
from evaluation import paired_comparison, score_answer
from models import LocalLLM, discover_checkpoints, resolve_checkpoint
from retrieval import Retriever, eligible_document
from systems import ResearchSystems, deterministic_findings, percent_change
from utils import (append_jsonl, financial_number, load_config, parse_answer,
                   read_jsonl, stable_hash, write_json, write_jsonl)


EXAMPLE_CONFIG = Path(__file__).resolve().parents[1] / "config.example.yaml"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_ROOT", raising=False)
    c = load_config(EXAMPLE_CONFIG)
    c["paths"] = {k: str(tmp_path / k) for k in ("models", "data", "artifacts")}
    c["retrieval"]["mode"] = "lexical"
    Path(c["paths"]["models"]).mkdir()
    return c


def sample_doc(doc_id="d1", timestamp="2023-06-30", role="technical", **kwargs):
    return {"id": doc_id, "parent_id": doc_id, "company": "ACME", "timestamp": timestamp,
            "text": "ACME close stock price 110 revenue", "source_type": role,
            "structured": {}, "provenance": {"file": "StockPrice.json"}, **kwargs}


def sample_example():
    return {"id": "q1", "question": "What is ACME's close on 2023-06-30?", "company": "ACME",
            "cutoff": "2023-06-30", "period": "2023-Q2", "task": "extraction", "dataset_version": "v1"}


class FakeLLM:
    def __init__(self, *args, **kwargs):
        self.calls = []
        self.output_budgets = []
    def generate(self, prompt, **kwargs):
        self.calls.append(prompt)
        self.output_budgets.append(kwargs["max_new_tokens"])
        answer = '{"answer":"110","explanation":"Reported close","evidence_ids":[]}'
        return {"text": answer, "parsed_answer": parse_answer(answer), "status": "ok",
                "finish_reason": "stop",
                "input_tokens": 20, "output_tokens": 10, "latency_s": .01,
                "inference_latency_s": .01, "cache_hit": False, "prompt": prompt}
    def close(self):
        pass


def test_external_model_paths(cfg, tmp_path, monkeypatch):
    external = tmp_path / "external"
    external.mkdir()
    monkeypatch.setenv("MODEL_ROOT", str(external))
    loaded = load_config(EXAMPLE_CONFIG)
    assert loaded["paths"]["models"] == str(external)
    assert Path(loaded["paths"]["data"]).is_absolute()


@pytest.mark.parametrize(("budget", "valid"), [
    ("auto", True), (1024, True), (0, False), (True, False), ("1024", False), ("unlimited", False),
])
@pytest.mark.parametrize(("section", "key"), [
    ("generation", "max_new_tokens"), ("experiments", "specialist_max_new_tokens"),
])
def test_load_config_validates_output_budget(cfg, tmp_path, budget, valid, section, key):
    import yaml

    cfg[section][key] = budget
    snapshot = tmp_path / "snapshot.yaml"
    snapshot.write_text(yaml.safe_dump(cfg))
    if valid:
        assert load_config(snapshot)[section][key] == budget
    else:
        with pytest.raises(ValueError, match="positive integer or auto"):
            load_config(snapshot)


def test_official_downloader_pins_commit_resumes_and_checks_hashes(cfg, monkeypatch):
    import io
    calls = []
    commit = "a" * 40
    def mock_urlopen(request, timeout):
        calls.append(request.full_url)
        payload = {"sha": commit} if "/commits/" in request.full_url else [{"source": "synthetic"}]
        return io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)
    downloaded = download_dataset(cfg)
    assert downloaded["commit"] == commit and len(downloaded["sha256"]) == 4
    assert len(calls) == 5 and all(commit in url for url in calls[1:])
    download_dataset(cfg)
    assert len(calls) == 6  # Only commit resolution on resume, no data downloads.
    (Path(cfg["paths"]["data"]) / "raw/QA.json").write_text("[]")
    with pytest.raises(ValueError, match="changed"):
        download_dataset(cfg)


def test_discovery_bounded_and_ambiguous(cfg):
    root = Path(cfg["paths"]["models"])
    folder = root / "llm/qwen"
    folder.mkdir(parents=True)
    (folder / "qwen.gguf").write_bytes(b"GGUF")
    (folder / "mmproj.gguf").write_bytes(b"GGUF")
    assert len(discover_checkpoints(root)) == 1
    assert resolve_checkpoint(cfg, "qwen")["backend"] == "gguf"
    (folder / "qwen-other.gguf").write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="Expected one"):
        resolve_checkpoint(cfg, "qwen")
    with pytest.raises(ValueError, match="specific model directory"):
        discover_checkpoints("/home")


def test_inference_contract_and_cache(cfg, monkeypatch):
    # No llama-cpp dependency: patch only load, exercise the real generation/cache wrapper.
    class Backend:
        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"content": '{"answer":"5%"}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 4}}
    monkeypatch.setattr("models.hardware", lambda: {"cuda_available": False})
    monkeypatch.setattr("models.resolve_gguf_backend", lambda cfg: {"kind": "python"})
    monkeypatch.setattr(LocalLLM, "load", lambda self: setattr(self, "model", Backend()))
    llm = LocalLLM({"path": "/fake/qwen.gguf", "backend": "gguf", "family": "qwen", "identity": "abc"}, cfg)
    result = llm.generate("Question", cache_context={"id": "q1", "dataset_version": "v1"})
    assert result["status"] == "ok" and result["parsed_answer"]["answer"] == "5%"
    assert result["input_tokens"] == 8 and result["output_tokens"] == 4
    cached = llm.generate("Question", cache_context={"id": "q1", "dataset_version": "v1"})
    assert cached["cache_hit"] and cached["cache_key"] == result["cache_key"]
    changed = llm.generate("Question", cache_context={"id": "q1", "dataset_version": "v2"})
    assert changed["cache_key"] != result["cache_key"]
    initial_thinking = cfg["models"]["chat_template_kwargs"]["qwen"]["enable_thinking"]
    assert result["settings"]["chat_template_kwargs"] == {"enable_thinking": initial_thinking}
    cfg["models"]["chat_template_kwargs"]["qwen"]["enable_thinking"] = not initial_thinking
    thinking_llm = LocalLLM(llm.checkpoint, cfg)
    thinking = thinking_llm.generate("Question", cache_context={"id": "q1", "dataset_version": "v1"})
    assert thinking["cache_key"] != result["cache_key"] and not thinking["cache_hit"]
    assert thinking["settings"]["chat_template_kwargs"] == {"enable_thinking": not initial_thinking}


def test_native_backend_selection_without_python_bindings(cfg, tmp_path, monkeypatch):
    from models import resolve_gguf_backend
    executable = tmp_path / "llama-server"
    executable.write_text("synthetic executable; never executed")
    executable.chmod(0o755)
    cfg["models"]["gguf"].update(backend="auto", server_path=str(executable))
    monkeypatch.delenv("LLAMA_SERVER", raising=False)
    def binding_lookup_should_not_happen(*args):
        raise AssertionError("Native backend must not require/import llama-cpp-python")
    monkeypatch.setattr("importlib.util.find_spec", binding_lookup_should_not_happen)
    backend = resolve_gguf_backend(cfg)
    assert backend["kind"] == "server" and backend["path"] == str(executable)
    assert len(backend["sha256"]) == 64
    cfg["models"]["gguf"]["backend"] = "server"
    cfg["models"]["gguf"]["server_path"] = str(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="missing"):
        resolve_gguf_backend(cfg)


def test_hardware_queries_cuda_in_a_child_process(tmp_path, monkeypatch):
    from os import getpid
    from models import hardware

    (tmp_path / "torch.py").write_text(
        "import os\n"
        "from types import SimpleNamespace\n"
        "cuda = SimpleNamespace(\n"
        "    is_available=lambda: True, device_count=lambda: 1,\n"
        "    get_device_name=lambda i: 'GPU queried by ' + str(os.getpid()),\n"
        "    mem_get_info=lambda i: (120, 160),\n"
        "    get_device_properties=lambda i: SimpleNamespace(total_memory=160),\n"
        ")\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    detected = hardware()
    assert detected["cuda_available"] is True
    gpu, = detected["gpus"]
    assert gpu["name"].startswith("GPU queried by ")
    assert gpu["name"] != f"GPU queried by {getpid()}"
    assert (gpu["free_bytes"], gpu["total_bytes"]) == (120, 160)


@pytest.mark.parametrize("thinking", [False, True])
def test_native_chat_context_budget_and_request_contract(cfg, monkeypatch, thinking):
    from models import LocalGGUFServer
    cfg["models"]["chat_template_kwargs"]["qwen"]["enable_thinking"] = thinking
    server = LocalGGUFServer({"path": "/fake/qwen.gguf", "family": "qwen"}, cfg, {"path": "/fake/server"})
    server.process = SimpleNamespace(poll=lambda: None)
    calls = []
    def fake_request(path, payload=None, timeout=None):
        calls.append((path, payload))
        if path == "/apply-template":
            return {"prompt": "templated question"}
        if path == "/tokenize":
            return {"tokens": [1, 2, 3]}
        return {"choices": [{"message": {"content": "110"}}]}
    monkeypatch.setattr(server, "request", fake_request)
    response = server.create_chat_completion([{"role": "user", "content": "Question"}], 10, 0.0, 542)
    assert response["choices"][0]["message"]["content"] == "110"
    assert calls[-1][0] == "/v1/chat/completions"
    assert calls[-1][1]["cache_prompt"] is False and calls[-1][1]["seed"] == 542
    assert calls[0][1]["chat_template_kwargs"] == {"enable_thinking": thinking}
    assert calls[-1][1]["chat_template_kwargs"] == calls[0][1]["chat_template_kwargs"]
    # Other families keep their own templates; Qwen's switch must not leak to Phi.
    phi = LocalGGUFServer({"path": "/fake/phi.gguf", "family": "phi"}, cfg, {"path": "/fake/server"})
    phi.process = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(phi, "request", fake_request)
    phi.create_chat_completion([], 10, 0.0, 542)
    assert "chat_template_kwargs" not in calls[-1][1]
    cfg["models"]["gguf"]["n_ctx"] = 8
    auto = server.create_chat_completion([], "auto", 0.0, 542)
    assert auto["output_token_budget"] == calls[-1][1]["max_tokens"] == 5
    with pytest.raises(ValueError, match="exceeds context"):
        server.create_chat_completion([], 10, 0.0, 542)
    server.context_size = 3
    with pytest.raises(ValueError, match="fills the context"):
        server.create_chat_completion([], "auto", 0.0, 542)


def test_native_process_cleanup_without_starting_a_process(cfg, monkeypatch):
    from models import LocalGGUFServer
    import signal
    server = LocalGGUFServer({"path": "/fake/model.gguf"}, cfg, {"path": "/fake/server"})
    killed, waited = [], []
    server.process = SimpleNamespace(pid=999999, poll=lambda: None, wait=lambda timeout: waited.append(timeout))
    monkeypatch.setattr("models.os.killpg", lambda pid, sig: killed.append((pid, sig)))
    server.close()
    server.close()
    assert killed == [(999999, signal.SIGTERM)] and waited == [10]
    assert server.process is None


def test_required_gpu_refuses_cpu_before_loading(cfg, monkeypatch):
    monkeypatch.setattr("models.hardware", lambda: {"cuda_available": False})
    monkeypatch.setattr("models.resolve_gguf_backend", lambda cfg: {"kind": "server", "path": "/fake/server"})
    llm = LocalLLM({"path": "/fake/llama.gguf", "backend": "gguf", "family": "llama", "identity": "abc"}, cfg)
    def missing_gpu(*args, **kwargs):
        assert kwargs["require_gpu"] is True
        raise RuntimeError("no CUDA device")
    monkeypatch.setattr("models.check_gguf_runtime", missing_gpu)
    with pytest.raises(RuntimeError, match="no CUDA device"):
        llm.load()
    assert llm.model is None
    cfg["models"]["gguf"]["n_gpu_layers"] = 1
    with pytest.raises(RuntimeError, match="n_gpu_layers"):
        llm.load()


@pytest.mark.parametrize(("offloaded", "reported_context", "error"), [
    (32, 131072, "full layer offload"),
    (33, 32768, "below the requested 131072"),
    (33, 131072, None),
])
def test_native_verifies_gpu_offload_and_context(cfg, tmp_path, monkeypatch, offloaded, reported_context, error):
    from contextlib import nullcontext
    from models import LocalGGUFServer
    cfg["models"]["gguf"]["n_ctx"] = 131072
    monkeypatch.setenv("FINANCIAL_BACKEND_LOG_DIR", str(tmp_path))
    monkeypatch.setattr("models.os.killpg", lambda *args: None)
    probe = SimpleNamespace(bind=lambda address: None, getsockname=lambda: ("127.0.0.1", 12345))
    monkeypatch.setattr("models.socket.socket", lambda: nullcontext(probe))
    commands = []
    def fake_popen(command, **kwargs):
        commands.append(command)
        kwargs["stdout"].write(f"load_tensors: offloaded {offloaded}/33 layers to GPU\n")
        kwargs["stdout"].flush()
        return SimpleNamespace(pid=999999, poll=lambda: None, wait=lambda timeout: None)
    monkeypatch.setattr("models.subprocess.Popen", fake_popen)
    server = LocalGGUFServer({"path": "/fake/qwen.gguf", "family": "qwen"}, cfg, {"path": "/fake/server"})
    monkeypatch.setattr(server, "request", lambda path, **kwargs:
                        {"status": "ok"} if path == "/health" else {
                            "model_path": "/fake/qwen.gguf",
                            "default_generation_settings": {"n_ctx": reported_context},
                        })
    try:
        if error is None:
            server.start()
            assert server.session["gpu_layers"] == {"offloaded": 33, "total": 33}
            assert server.session["context_size"] == 131072
        else:
            with pytest.raises(ValueError, match=error):
                server.start()
        command = commands[0]
        assert command[command.index("--ctx-size") + 1] == "131072"
        assert command[command.index("--reasoning") + 1] == "on"
    finally:
        server.close()


def test_schema_and_gold_separation(cfg):
    row = {"Question": "  What is ACME revenue in 2023? ", "Answer": "$1 million", "Company": "ACME",
           "Period": "2023", "Reasoning": "private chain", "ID": "a"}
    ex = normalize_example(row, cfg["data"]["fields"], "/0")
    public = inference_input({**ex, "dataset_version": "v1"})
    assert ex["cutoff"] == "2023-12-31" and ex["gold_answer"] == "$1 million"
    assert "gold_answer" not in public and "private chain" not in json.dumps(public)
    assert remove_labels({"data": {"Answer": "SECRET", "revenue": 3}}) == {"data": {"revenue": 3}}
    assert date_end("2024-Q1") == "2024-03-31"
    assert date_end("2024-02") == "2024-02-29"
    assert date_end("2024-02-29T10:30:00Z") == "2024-02-29"
    assert date_end(["2023-01-01", "2024-01-01"]) is None
    with pytest.raises(ValueError):
        normalize_example({"question": "x"}, cfg["data"]["fields"], "/1")


@pytest.mark.parametrize("value, expected", [("$1.2 million", (1200000, "usd")),
    ("5%", (.05, "percent")), ("(£1,200)", (-1200, "gbp")), ("3 percentage points", (.03, "percentage_points"))])
def test_financial_numbers(value, expected):
    assert financial_number(value) == expected


def test_numerical_calculations():
    assert percent_change(100, 110) == pytest.approx(10)
    assert percent_change(0, 3) is None
    docs = [sample_doc("a", "2023-01-01", structured={"close": 100}),
            sample_doc("b", "2023-02-01", structured={"close": 110})]
    finding = deterministic_findings(docs, "technical")[-1]
    assert finding["value"] == pytest.approx(10) and finding["evidence_ids"] == ["a", "b"]
    table = sample_doc(role="financial", structured={"revenue": "$100 million", "net_income": "$20 million"})
    assert deterministic_findings([table], "financial")[0]["value"] == 20


def test_answer_parsing():
    parsed = parse_answer('<think>wrong intermediate 9</think>```json\n{"answer":"4","evidence_ids":["d"]}\n```')
    assert parsed["answer"] == "4" and parsed["parse_status"] == "json"
    assert parse_answer("<think>still thinking")["parse_status"] == "unfinished_reasoning"
    assert parse_answer("positive")["answer"] == "positive"


def test_official_nested_qa_and_news_schema(cfg):
    from data import question_cutoff, source_document
    from evaluation import score_example
    row = {"uuid": "official-style", "question": "Compare ACME and OTHER on July 15, 2022.",
           "answers": [{"answer": "110", "explanation": "PRIVATE reasoning", "source": ["StockPrice-1"]},
                       {"answer": "110.0", "source": ["StockPrice-1"]}],
           "type": "StockPrice", "subtask": ["Comparison"]}
    ex = normalize_example(row, cfg["data"]["fields"], "/0")
    assert ex["id"] == "official-style" and ex["gold_answers"] == ["110", "110.0"]
    assert ex["cutoff"] == "2022-07-15" and ex["evidence_refs"] == ["StockPrice-1", "StockPrice-1"]
    assert "PRIVATE" not in json.dumps(inference_input(ex))
    assert score_example("110.0", ex)["exact_match"] == 1
    assert question_cutoff("From June 1, 2022 to July 15, 2022") == "2022-07-15"
    doc = source_document({"uuid": "News-1", "Company": ["ACME", "OTHER"], "Symbol": ["AC", "OT"],
                           "Date": "2022-07-15", "Text": "supported news"}, {}, "sentiment", "/0", "data/News.json")
    assert doc["companies"] == ["ACME", "OTHER"] and doc["id"] == "News-1"
    assert "Text" not in doc["structured"]
    assert eligible_document(doc, {"company": "OTHER", "cutoff": "2022-07-15"})


def test_temporal_filter_and_retrieval(cfg):
    ex = sample_example()
    assert not eligible_document(sample_doc(timestamp="2024-01-01"), ex)
    assert not eligible_document(sample_doc(timestamp=None), ex)
    assert not eligible_document(sample_doc(company="OTHER"), ex)
    docs = [sample_doc("past"), sample_doc("future", "2024-01-01")]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    r = Retriever(cfg)
    r.build()
    result = r.search(ex["question"], ex, top_k=1)
    assert [d["id"] for d in result] == ["past"]
    assert r.search(ex["question"], ex, top_k=1) == result


def test_news_retrieval_respects_source_and_date_range(cfg):
    question = "Was there positive news about ACME between February 1, 2022 and 2022-07-13?"
    example = {**sample_example(), "task": "NewsSentiment", "cutoff": "2022-07-13"}
    docs = [
        sample_doc("stock", "2022-07-13", text=question),
        sample_doc("old-news", "2022-01-31", "sentiment", text=question),
        sample_doc("future-news", "2022-07-14", "sentiment", text=question),
        sample_doc("tag-only", "2022-02-01", "sentiment", companies=["ACME", "OTHER"],
                   text='{"Company": ["ACME", "OTHER"], "Text": "Positive news about a different company"}'),
        sample_doc("news-0", "2022-05-02", "sentiment", text="ACME announces positive strategy", parent_id="news"),
        sample_doc("news-1", "2022-05-02", "sentiment", text="ACME news", parent_id="news"),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    result = Retriever(cfg).search(question, example)
    assert len(result) == 2 and result[0]["parent_id"] == "news"
    assert result[1]["id"] == "tag-only"


def test_stock_retrieval_matches_date_metric_and_companies(cfg):
    question = "Compare the minimum stock prices of ACME and OTHER on July 15, 2022."
    example = {**sample_example(), "task": "StockPrice", "companies": ["ACME", "A1"], "cutoff": "2022-07-15"}
    docs = [
        sample_doc("wrong-metric", "2022-07-15", text=question, structured={"indicator_name": "closePrice"}),
        sample_doc("wrong-date", "2022-07-14", text=question, structured={"indicator_name": "lowPrice"}),
        sample_doc("acme", "2022-07-15", symbols=["A1"], structured={"indicator_name": "lowPrice"}),
        sample_doc("other", "2022-07-15", company="Other Corporation", structured={"indicator_name": "lowPrice"}),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    assert {d["id"] for d in Retriever(cfg).search(question, example, top_k=2)} == {"acme", "other"}


def test_financial_retrieval_covers_requested_reporting_intervals(cfg):
    question = "How did ACME's current net receivables change from Q4 2022 to the end of 2022?"
    example = {**sample_example(), "task": "FinancialTable", "cutoff": "2022-12-31"}
    docs = [
        sample_doc("weak", "2022-12-31", "financial", text=question,
                   structured={"indicator_name": "totalRevenue", "Interval": "Year"}),
        sample_doc("quarter", "2022-12-02", "financial",
                   structured={"indicator_name": "currentNetReceivables", "Interval": "Quarter"}),
        sample_doc("year", "2022-12-31", "financial",
                   structured={"indicator_name": "currentNetReceivables", "Interval": "Year"}),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    assert {d["id"] for d in Retriever(cfg).search(question, example, top_k=2)} == {"quarter", "year"}


def test_mixed_retrieval_covers_sources_and_honors_as_of(cfg):
    question = "What was ACME's P/E ratio as of 2022-07-16, given 1000 outstanding shares?"
    example = {**sample_example(), "task": "MultiPriceTable", "cutoff": "2022-07-31"}
    docs = [
        sample_doc("later", "2022-07-18", text=question, structured={"indicator_name": "closePrice"}),
        sample_doc("close", "2022-07-15", structured={"indicator_name": "closePrice"}),
        sample_doc("profit", "2022-07-08", "financial", structured={"indicator_name": "netIncome"}),
        sample_doc("shares", "2022-07-16", "financial", text=question,
                   structured={"indicator_name": "commonStockSharesOutstanding"}),
        sample_doc("news", "2022-07-16", "sentiment", text=question),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    assert {d["id"] for d in Retriever(cfg).search(question, example, top_k=2)} == {"close", "profit"}


def test_mixed_route_uses_share_counts_given_for_both_companies():
    from evidence_routing import route_evidence

    query = "Is ACME's P/S higher than OTHER's, given ACME has 1000 outstanding shares and OTHER has 2000?"
    route = route_evidence(query, {"task": "MultiPriceTable"}, {}, company_count=2)
    assert route.metrics["financial"] == {"totalrevenue"}
    assert set(route.sources) == {"technical", "financial"}


def test_hhem_direction(cfg, monkeypatch):
    from detectors import HHEMDetector
    monkeypatch.setattr("detectors.detector_path", lambda *args: None)
    result = HHEMDetector(cfg).score("evidence", "claim")
    assert result["status"] == "unavailable" and result["unsupported"] is None
    # A separate real-checkpoint smoke run is still needed to verify model.predict.


@pytest.mark.parametrize("specialist_budget", [None, 4096, "auto"])
def test_multiagent_structure_and_aggregation(cfg, specialist_budget):
    cfg["generation"]["max_new_tokens"] = 8192
    if specialist_budget is not None:
        cfg["experiments"]["specialist_max_new_tokens"] = specialist_budget
    llm = FakeLLM()
    runner = ResearchSystems(llm, cfg)
    example = sample_example()
    docs = [sample_doc("t1"), sample_doc("s1", role="sentiment"), sample_doc("f1", role="financial")]
    out = runner.run("multiagent", example, docs)
    assert [s["role"] for s in out["specialists"]] == ["technical", "sentiment", "financial"]
    assert all(s["consulted"] for s in out["specialists"])
    assert all("Work independently" in prompt and "SPECIALIST REPORTS" not in prompt for prompt in llm.calls[:3])
    assert out["llm_calls"] == 4 and "SPECIALIST REPORTS" in llm.calls[-1]
    assert "original evidence" in llm.calls[-1] and out["status"] == "ok"
    assert llm.output_budgets == [specialist_budget or 8192] * 3 + [8192]
    runner.run("baseline", example, docs)
    assert llm.output_budgets[-1] == 8192


def test_aggregator_answers_directly_changes_only_the_aggregator_instruction(cfg):
    from systems import AGGREGATOR_INSTRUCTION, DIRECT_AGGREGATOR_INSTRUCTION

    docs = [sample_doc("t1"), sample_doc("s1", role="sentiment"), sample_doc("f1", role="financial")]
    off = FakeLLM()
    ResearchSystems(off, cfg).run("multiagent", sample_example(), docs)
    ResearchSystems(off, cfg).run("baseline", sample_example(), docs)
    assert off.calls[3].endswith(AGGREGATOR_INSTRUCTION)
    # The flag-off prompt is the one earlier runs cached, so their aggregator calls still replay.
    assert AGGREGATOR_INSTRUCTION.endswith("Report conflicts and unresolved gaps. Preserve numbers, units and "
                                           "reporting periods. A specialist assertion is not evidence by itself. "
                                           "Return final JSON.")

    cfg["experiments"]["aggregator_answers_directly"] = True
    on = FakeLLM()
    ResearchSystems(on, cfg).run("multiagent", sample_example(), docs)
    ResearchSystems(on, cfg).run("baseline", sample_example(), docs)
    # Specialists and C1 are unchanged, so they replay from the cache; only the aggregator call is new.
    assert on.calls[:3] == off.calls[:3] and on.calls[4] == off.calls[4]
    assert on.calls[3] == off.calls[3][:-len(AGGREGATOR_INSTRUCTION)] + DIRECT_AGGREGATOR_INSTRUCTION
    assert "SPECIALIST REPORTS" in on.calls[3] and "cross-check" in DIRECT_AGGREGATOR_INSTRUCTION
    assert "unresolved gaps" not in DIRECT_AGGREGATOR_INSTRUCTION


def test_removed_guarded_system_is_rejected(cfg):
    from main import parser
    with pytest.raises(SystemExit) as exc:
        parser().parse_args(["run", "--system", "guarded"])
    assert exc.value.code == 2
    llm = FakeLLM()
    with pytest.raises(ValueError, match="Unsupported system"):
        ResearchSystems(llm, cfg).run("guarded", sample_example(), [sample_doc()])
    assert not llm.calls


def test_results_ignore_removed_guarded_system(cfg):
    from evaluation import load_results
    for system in ("baseline", "guarded", "multiagent"):
        write_jsonl(Path(cfg["paths"]["artifacts"]) / "results" / system / "qwen/cohort.jsonl",
                    [{"example_id": "q1", "system": system}])
    assert {r["system"] for r in load_results(cfg, "qwen")} == {"baseline", "multiagent"}


def test_scoring_units_periods_and_paired():
    assert score_answer("$1 million", "$1,000,000")["exact_match"] == 1
    assert score_answer("5%", "5")["numeric_status"] == "unit_mismatch"
    assert score_answer("5%", "6%")["numeric_absolute_error"] == pytest.approx(.01)
    assert score_answer("2", "0")["numeric_relative_error"] is None
    assert score_answer("profit is 2 in 2023", "2")["numeric_absolute_error"] is None
    baseline = [{"example_id": "a", "exact_match": 0}, {"example_id": "b", "exact_match": 1}]
    treatment = [{"example_id": "a", "exact_match": 1}, {"example_id": "b", "exact_match": 1}]
    first = paired_comparison(baseline, treatment, 542, 100)
    assert first == paired_comparison(baseline, treatment, 542, 100)
    assert first["delta"] == .5 and first["paired_n"] == 2


def test_answer_match_credits_short_company_and_implied_stock_price_unit():
    from evaluation import score_example

    company = {
        "question": "As of December 31, 2022, which company has the higher annual total revenue, Nvidia or PayPal?",
        "gold_answers": ["PayPal has the higher annual total revenue."],
    }
    assert score_example("PayPal", company)["answer_match"] == 1
    assert score_example("PayPal", company)["exact_match"] == 0
    assert score_example("Nvidia", company)["answer_match"] == 0

    price = {
        "question": "What was the low stock price of Take-Two Interactive on 2022-11-01?",
        "gold_answer": "115.96 USD",
    }
    assert score_example("115.96", price)["answer_match"] == 1
    assert score_example("115.96", price)["exact_match"] == 0
    assert score_example("115.96 EUR", price)["answer_match"] == 0
    assert score_example("115.97", price)["answer_match"] == 0
    assert score_example("", price)["answer_match"] == 0
    change = {"question": "What was the percent change in stock price?", "gold_answer": "5%"}
    assert score_example("5", change)["answer_match"] == 0


def test_assertion_parser_uses_final_answer_markers():
    from assertions import extract_assertion

    raw = "<think>FINAL_ANSWER: 99</think>\nFINAL_ANSWER: 1\nFINAL_ANSWER: 2\n#### 3"
    assert extract_assertion({"text": raw}) == ("2", "explicit")
    assert extract_assertion({"text": r"\boxed{\frac{4}{3}} #### 5"}) == (r"\frac{4}{3}", "boxed")
    assert extract_assertion({"text": "#### 1\n#### 2"}) == ("2", "numeric_marker")
    assert extract_assertion({"text": '<think>{"answer":"4"}'}) == (None, "unfinished_reasoning")
    assert extract_assertion({"text": '{"answer":"4","explanation":"5"}'}) == ("4", "json")
    assert extract_assertion({"text": '{"answer":null,"explanation":{"answer":"5"}}'}) == (None, "json")


def test_assertion_grades_only_a_completed_final_answer():
    from evaluation import grade_assertion

    def grade(text, question, gold, finish="stop", **example_fields):
        result = {"status": "ok", "final": {"text": text, "status": "ok", "finish_reason": finish}}
        return grade_assertion(result, {"question": question, "gold_answer": gold, **example_fields})

    exact = grade("FINAL_ANSWER: $110$", "What value was reported?", "110")
    assert exact["correct"] is True and exact["scoring_mode"] == "normalized_exact"
    wrong = grade("FINAL_ANSWER: 110 EUR", "What value was reported?", "110 USD")
    assert wrong["correct"] is False and wrong["scoring_success"] is True
    for row in (grade("FINAL_ANSWER: 110", "What value was reported?", "110", finish="length"),
                grade("In my derivation I found 110", "What value was reported?", "110"),
                grade("FINAL_ANSWER: approximately the same", "What changed?", "No change")):
        assert row["correct"] is None and row["assertion_point"] == 0 and row["answer_path"] is True
    assert grade("FINAL_ANSWER: 110", "What value was reported?", None)["assertion_eligible"] is False
    abstention = grade("FINAL_ANSWER: Insufficient evidence", "What value was reported?", "110")
    assert abstention["correct"] is False and abstention["answer_path"] is False
    company = grade("FINAL_ANSWER: PayPal", "Which company has the higher annual total revenue?",
                    "PayPal has the higher annual total revenue.")
    assert company["correct"] is True and company["scoring_mode"] == "question_format"
    price = grade("FINAL_ANSWER: 115.96", "What was the low stock price of Take-Two?", "115.96 USD")
    assert price["correct"] is True and price["scoring_mode"] == "question_format"


def test_assertion_math_verify_grades_equivalent_fractions():
    pytest.importorskip("math_verify")
    from evaluation import compare_assertion

    assert compare_assertion("4/3", r"\frac43", {}) == (True, "math_verify", None)
    assert compare_assertion("5/3", r"\frac43", {}) == (False, "math_verify", None)


def test_complete_answer_accuracy_credits_only_closed_answers_at_limit():
    from evaluation import grade_assertion

    example = {"question": "What was the low stock price of Take-Two?", "gold_answer": "115.96 USD"}
    response = {"status": "ok", "final": {"status": "ok", "finish_reason": "length"}}
    for text in ('{"answer":"115.96"}', 'FINAL_ANSWER: 115.96\n', r'\boxed{115.96}'):
        response["final"]["text"] = text
        assert grade_assertion(response, example)["correct"] is None
        assert grade_assertion(response, example, accept_complete_at_limit=True)["correct"] is True
    for text in ('{"answer":"115.96"', '<think>{"answer":"115.96"}', 'FINAL_ANSWER: 115.96'):
        response["final"]["text"] = text
        grade = grade_assertion(response, example, accept_complete_at_limit=True)
        assert grade["correct"] is None and grade["assertion_point"] == 0


def test_assertion_reports_include_unstarted_eligible_rows(cfg):
    from evaluation import evaluate, report

    root = Path(cfg["paths"]["artifacts"]) / "results"
    data = Path(cfg["paths"]["data"]) / "processed"
    examples = [{"id": eid, "question": "What was the value?", "gold_answer": "1", "task": "value",
                 "dataset_version": "v1", "eligibility": "excluded" if eid == "d" else "eligible"}
                for eid in ("a", "b", "c", "d")]
    write_jsonl(data / "examples.jsonl", examples)
    write_json(root / "manifests/qwen-test.json", {"cohort_id": "test", "checkpoint": {"family": "qwen"},
                                                 "dataset_versions": ["v1"], "systems": ["baseline", "multiagent"],
                                                 "example_ids": [row["id"] for row in examples]})
    for system, first_answer in (("baseline", "1"), ("multiagent", "2")):
        write_jsonl(root / system / "qwen/test.jsonl", [
            {"cohort_id": "test", "example_id": eid, "model": "qwen", "system": system,
             "status": "ok", "dataset_version": "v1", "task": "value",
             "final": {"text": json.dumps({"answer": answer}), "status": "ok", "finish_reason": finish}}
            for eid, answer, finish in (("a", first_answer, "stop"), ("b", "1", "length"))
        ])
    evaluate(cfg, "qwen")
    grades = read_jsonl(root / "summaries/evaluation-qwen.jsonl")
    assert len(grades) == 8
    assert all(row["scoring_error"] == "not_started" and row["correct"] is None
               for row in grades if row["example_id"] == "c")
    summary = {row["system"]: row for row in report(cfg, "qwen")}
    assert summary["baseline"]["assertion_accuracy"] == pytest.approx(1 / 3)
    assert summary["baseline"]["answer_coverage"] == pytest.approx(2 / 3)
    assert summary["baseline"]["ungraded_n"] == 2
    assert summary["baseline"]["complete_answer_accuracy"] == pytest.approx(2 / 3)
    assert summary["baseline"]["complete_answers_recovered_n"] == 1
    assert summary["multiagent"]["paired_assertion_accuracy_delta"] == pytest.approx(-1 / 3)


def test_cache_and_partial_resume(tmp_path):
    path = tmp_path / "trace.jsonl"
    append_jsonl(path, {"id": "a", "answer": "1"})
    with path.open("a") as stream:
        stream.write('{"id":')
    assert len(read_jsonl(path, tolerate_partial=True)) == 1
    append_jsonl(path, {"id": "b", "answer": "2"})
    assert [r["id"] for r in read_jsonl(path)] == ["a", "b"]
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})


def test_numbered_runs_preserve_outputs_and_separate_resume_attempts(tmp_path):
    from utils import (reserve_numbered_run, begin_run_attempt,
                       finish_run_attempt, update_run_model)
    root = tmp_path / "runs"
    first = reserve_numbered_run(root)
    second = reserve_numbered_run(root)
    assert first.name == "run_0001" and second.name == "run_0002"
    request = {"model": "all", "limit": "10", "no_cache": False}
    attempt1 = begin_run_attempt(first, request, "job-1")
    saved = first / "results.txt"
    saved.write_text("previous answers")
    update_run_model(first, "qwen", status="completed", status_counts={"ok": 8, "excluded": 2})
    finish_run_attempt(first, attempt1.name, 1)
    assert reserve_numbered_run(root, "run_0001") == first
    attempt2 = begin_run_attempt(first, None, "job-2")
    assert attempt1.name == "attempt_0001" and attempt2.name == "attempt_0002"
    assert (attempt1 / "qwen").is_dir() and (attempt2 / "phi").is_dir()
    assert saved.read_text() == "previous answers"
    metadata = json.loads((first / "run.json").read_text())
    assert metadata["request"] == request
    assert metadata["models"]["qwen"]["status_counts"]["ok"] == 8
    assert metadata["attempts"][0]["status"] == "failed"
    finish_run_attempt(first, attempt2.name, 0)
    assert json.loads((first / "run.json").read_text())["status"] == "completed"
    with pytest.raises(ValueError, match="run ID"):
        reserve_numbered_run(root, "../run_0001")
    with pytest.raises(ValueError, match="metadata"):
        reserve_numbered_run(root, "run_0999")


def test_run_numbers_are_unique_for_concurrent_reservations(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from utils import reserve_numbered_run
    with ThreadPoolExecutor(max_workers=4) as workers:
        paths = list(workers.map(lambda _: reserve_numbered_run(tmp_path / "runs"), range(8)))
    assert len({path.name for path in paths}) == 8
    assert {path.name for path in paths} == {f"run_{i:04d}" for i in range(1, 9)}


def test_multiagent_resume_requires_matching_launcher(tmp_path):
    from utils import begin_run_attempt, reserve_numbered_run
    run = reserve_numbered_run(tmp_path / "runs")
    begin_run_attempt(run, {"model": "all"}, "job-1", system="multiagent")
    run_metadata = run / "run.json"
    saved = run_metadata.read_text()
    assert json.loads(saved)["system"] == "multiagent"
    with pytest.raises(ValueError, match="matching launcher"):
        begin_run_attempt(run, None, "wrong-job", system="baseline")
    assert run_metadata.read_text() == saved
    attempt = begin_run_attempt(run, None, "job-2", system="multiagent")
    assert attempt.name == "attempt_0002"


def test_interrupted_attempt_and_uncached_resume(tmp_path):
    from utils import reserve_numbered_run, begin_run_attempt
    run = reserve_numbered_run(tmp_path / "runs")
    begin_run_attempt(run, {"no_cache": False}, "old-job")
    begin_run_attempt(run, None, "new-job")
    metadata = json.loads((run / "run.json").read_text())
    assert metadata["attempts"][0]["status"] == "interrupted"
    timing = reserve_numbered_run(tmp_path / "runs")
    begin_run_attempt(timing, {"no_cache": True}, "timing-job")
    with pytest.raises(ValueError, match="timing runs"):
        begin_run_attempt(timing, None, "retry")


def test_progress_monitor_partial_records_retries_and_replacement(tmp_path):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts/monitor_progress.py"
    spec = importlib.util.spec_from_file_location("progress_display", path)
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"example_id":"a","status":"ok"}\n{"example_id":"b"')
    tail = monitor.TraceTail(trace)
    tail.update()
    assert tail.counts() == {"processed": 1, "answered": 1, "excluded": 0, "errors": 0}
    with trace.open("a") as stream:
        stream.write(',"status":"error"}\n{"example_id":"a","status":"excluded"}\n')
    tail.update()
    assert tail.counts() == {"processed": 2, "answered": 0, "excluded": 1, "errors": 1}
    replacement = tmp_path / "replacement"
    replacement.write_text('{"example_id":"c","status":"ok"}\n')
    replacement.replace(trace)
    tail.update()
    assert tail.counts()["processed"] == 1 and tail.counts()["answered"] == 1


def test_progress_monitor_selected_total_and_stage(tmp_path):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts/monitor_progress.py"
    spec = importlib.util.spec_from_file_location("progress_display", path)
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    metadata = {"request": {"limit": "all"}, "latest_attempt": "attempt_0001"}
    write_json(tmp_path / "dataset_report.json", {"examples": 5, "invalid_examples": 1})
    assert monitor.selected_total(tmp_path, metadata, "qwen") == 6
    write_json(tmp_path / "results/manifests/qwen-cohort.json", {"example_ids": ["a", "b"]})
    assert monitor.selected_total(tmp_path, metadata, "qwen") == 2
    log = tmp_path / "logs/attempt_0001/status.log"
    log.parent.mkdir(parents=True)
    log.write_text('[qwen/01_generate] Log: example.log\n[qwen/01_generate] Exit status: 0\n')
    assert monitor.current_stage(tmp_path, metadata) == "qwen/01_generate (exit 0)"


def test_deadline_preserves_progress_for_resume(cfg, monkeypatch):
    import main
    from models import RunDeadlineReached

    processed = Path(cfg["paths"]["data"]) / "processed"
    example = {**sample_example(), "eligibility": "eligible"}
    write_jsonl(processed / "examples.jsonl", [example, {**example, "id": "q2"}])
    write_jsonl(processed / "documents.jsonl", [sample_doc()])
    (Path(cfg["paths"]["models"]) / "qwen.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr("models.LocalLLM", FakeLLM)
    monkeypatch.setattr("models.hardware", lambda: {"cuda_available": False})
    budgets = iter([True, False])

    def check_deadline():
        if not next(budgets):
            raise RunDeadlineReached

    args = SimpleNamespace(model="qwen", system="baseline", command="run", limit=None,
                           no_cache=False, retry_errors=False)
    monkeypatch.setattr(main, "check_run_deadline", check_deadline)
    with pytest.raises(RunDeadlineReached):
        main.run_experiments(cfg, args)
    trace, = (Path(cfg["paths"]["artifacts"]) / "results/baseline/qwen").glob("*.jsonl")
    assert len(read_jsonl(trace)) == 1
    monkeypatch.setattr(main, "check_run_deadline", lambda: None)
    main.run_experiments(cfg, args)
    assert {row["example_id"] for row in read_jsonl(trace)} == {"q1", "q2"}


def test_mock_end_to_end(cfg, monkeypatch):
    """Actual normalize/index/CLI orchestration/evaluate/report; only LLM is fake."""
    import main
    from evaluation import evaluate, report
    raw = Path(cfg["paths"]["data"]) / "raw"
    for name, kind in SOURCE_FILES.items():
        rows = ([{"uuid": "q1", "question": "What is ACME's close on 2023-06-30?",
                  "answers": [{"answer": "110", "explanation": "PRIVATE reference reasoning", "source": ["StockPrice-1"]}],
                  "type": "StockPrice", "subtask": ["Extraction"]}] if kind == "qa" else
                [{"company": "ACME", "date": "2023-06-30", "close": 110, "content": "ACME close stock price is 110"}])
        write_json(raw / name, rows)
    summary = prepare_dataset(cfg)
    assert summary["eligible"] == 1
    (Path(cfg["paths"]["models"]) / "qwen.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr("models.LocalLLM", FakeLLM)
    monkeypatch.setattr("models.hardware", lambda: {"cuda_available": False})
    args = SimpleNamespace(model="qwen", system="all", command="smoke", limit=1,
                           no_cache=False, retry_errors=False)
    receipts = main.run_experiments(cfg, args)
    assert len(receipts["runs"]) == 2
    assert {r["system"] for r in receipts["runs"]} == {"baseline", "multiagent"}
    rows = evaluate(cfg, "qwen")
    assert len(rows) == 2 and all(r["status"] == "ok" for r in rows)
    assert all(r.get("exact_match") == 1 for r in rows if r["status"] == "ok")
    assert all(r["answer_match"] == 1 for r in rows)
    assert all(r["correct"] is True for r in rows)
    tables = report(cfg, "qwen")
    assert len(tables) == 2
    assert all(r["answer_match_over_attempted"] == 1 for r in tables)
    assert next(r for r in tables if r["system"] == "multiagent")["paired_answer_match_delta"] == 0
    assert all(r["assertion_accuracy"] == 1 for r in tables)
    assert list((Path(cfg["paths"]["artifacts"]) / "plots").glob("*.png"))



def test_all_runs_the_config_systems_c1_to_c4(cfg, monkeypatch):
    """experiments.systems turns system 'all' into a C1-C4 sweep (train.sh and utils only know 'all')."""
    import main
    import systems as systems_module
    from evaluation import evaluate, report
    raw = Path(cfg["paths"]["data"]) / "raw"
    for name, kind in SOURCE_FILES.items():
        rows = ([{"uuid": "q1", "question": "What is ACME's close on 2023-06-30?",
                  "answers": [{"answer": "110", "explanation": "PRIVATE reference reasoning", "source": ["StockPrice-1"]}],
                  "type": "StockPrice", "subtask": ["Extraction"]}] if kind == "qa" else
                [{"company": "ACME", "date": "2023-06-30", "close": 110, "content": "ACME close stock price is 110"}])
        write_json(raw / name, rows)
    prepare_dataset(cfg)
    (Path(cfg["paths"]["models"]) / "qwen.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr("models.LocalLLM", FakeLLM)
    monkeypatch.setattr("models.hardware", lambda: {"cuda_available": False})

    class PassingDetector:
        def __init__(self, path, device="cpu"):
            pass

        def __call__(self, passages, question, answer, min_confidence):
            return {"spans": [], "latency_s": 0.0, "checked_answer": answer}

    monkeypatch.setattr(systems_module, "LettuceDetector", PassingDetector)
    cfg["experiments"]["systems"] = ["baseline", "retry", "multiagent", "guard"]
    cfg["experiments"]["guard"] = {"detector_path": "unused"}
    args = SimpleNamespace(model="qwen", system="all", command="smoke", limit=1, no_cache=False, retry_errors=False)
    receipts = main.run_experiments(cfg, args)
    assert receipts["systems"] == ["baseline", "retry", "multiagent", "guard"]
    assert [r["system"] for r in receipts["runs"]] == ["baseline", "retry", "multiagent", "guard"]
    assert {r["system"] for r in evaluate(cfg, "qwen")} == {"baseline", "guard", "multiagent", "retry"}
    assert {r["system"] for r in report(cfg, "qwen")} == {"baseline", "guard", "multiagent", "retry"}
    cfg["experiments"]["systems"] = ["baseline", "C5"]
    with pytest.raises(ValueError, match="Unknown systems"):
        main.run_experiments(cfg, args)

def test_multiagent_skips_specialists_without_routed_evidence(cfg):
    llm = FakeLLM()
    out = ResearchSystems(llm, cfg).run("multiagent", sample_example(), [sample_doc()])
    consulted = {s["role"]: s["consulted"] for s in out["specialists"]}
    assert consulted == {"technical": True, "sentiment": False, "financial": False}
    assert out["llm_calls"] == 2 and len(llm.calls) == 2 and out["status"] == "ok"
    assert "SPECIALIST ROLE: technical" in llm.calls[0] and "Not consulted" in llm.calls[-1]
    empty = ResearchSystems(FakeLLM(), cfg).run("multiagent", sample_example(), [])
    assert empty["llm_calls"] == 1 and not any(s["consulted"] for s in empty["specialists"])


@pytest.mark.parametrize(("query", "expected"), [
    ("What was the stock price of ACME on 2022-03-04?", set()),  # no metric filter: every OHLC row already passes
    ("How did the stock price of ACME change from 2022-03-01 to 2022-03-04?",
     {"openprice", "highprice", "lowprice", "closeprice"}),
    ("Which company has the higher P/E ratio on December 31, 2022, given ACME has 1000 shares and OTHER has 2000 shares?",
     {"openprice", "highprice", "lowprice", "closeprice"}),
    ("What was the closing stock price of ACME on 2022-03-04?", {"closeprice"}),
    ("What was the high stock price of ACME on 2022-03-04?", {"highprice"}),
])
def test_focused_routing_admits_ohlc_for_generic_stock_price(query, expected):
    from evidence_routing import metric_pattern, route_evidence
    patterns = {"technical": {name.lower(): metric_pattern(name) for name in ("openPrice", "highPrice", "lowPrice", "closePrice")}}
    focused = route_evidence(query, {"task": "StockPrice"}, patterns, company_count=2, focused=True)
    assert focused.metrics["technical"] == expected
    legacy = route_evidence(query, {"task": "StockPrice"}, patterns, company_count=2, focused=False)
    assert legacy.metrics["technical"] <= {"closeprice", "highprice"}


def test_bm25_reserves_exact_inputs_and_reports_missing_values(cfg):
    cfg["retrieval"]["mode"] = "bm25"
    query = "What were the closing stock prices for ACME and Other on June 30, 2023?"
    example = {**sample_example(), "question": query, "task": "StockPrice", "companies": ["ACME", "Other"]}
    row = {"indicator_name": "closePrice", "indicator_value": "110", "unit": "USD"}
    docs = [
        sample_doc("acme", structured={**row, "other_field": "unrelated"}, text="unrelated text"),
        sample_doc("other-future", "2023-07-01", company="Other", structured=row),
        sample_doc("other-missing", company="Other", structured={**row, "indicator_value": "N/A"}),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    found = retriever.search(query, example, trace=trace)
    assert [doc["id"] for doc in found] == ["acme"]
    assert json.loads(found[0]["text"]) == {"indicator_name": "closePrice", "indicator_value": "110", "unit": "USD"}
    by_company = {item["company"]: item for item in trace["required_inputs"]}
    assert by_company["ACME"]["evidence_id"] == "acme"
    assert by_company["Other"]["status"] == "no_matching_candidate"
    llm = FakeLLM()
    ResearchSystems(llm, cfg).run("baseline", example, found, missing_inputs=(by_company["Other"],))
    assert "RETRIEVAL GAPS" in llm.calls[0] and "closeprice" in llm.calls[0]


def test_bm25_news_excerpts_keep_the_company_and_matching_fact(cfg):
    cfg["retrieval"]["mode"] = "bm25"
    cfg["retrieval"]["max_evidence_chars"] = 800
    query = "Is there positive financial news about ACME between June 1, 2023 and June 30, 2023?"
    example = {**sample_example(), "question": query, "task": "NewsSentiment"}
    body = "Unrelated background. " * 100 + "ACME reported earnings above expectations and revenue growth."
    doc = sample_doc("story", role="sentiment", text=json.dumps({"Text": body}))
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", [doc])
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    found = retriever.search(query, example, trace=trace)
    assert len(found) == 1 and "ACME reported earnings above expectations" in found[0]["text"]
    assert trace["evidence_chars"] <= 800
    assert trace["required_inputs"][0]["evidence_id"] == "story"


@pytest.mark.parametrize("system", ["baseline", "multiagent"])
def test_verified_table_change_uses_both_periods_and_skips_inference(cfg, system):
    cfg["retrieval"]["mode"] = "bm25"
    question = "How did ACME's current net receivables change from Q4 2022 to the end of 2022?"
    example = {**sample_example(), "question": question, "task": "FinancialTable", "cutoff": "2022-12-31"}
    metric = {"indicator_name": "currentNetReceivables", "indicator_value": "2,070,000,000", "unit": "USD"}
    docs = [
        sample_doc("quarter", "2022-12-02", "financial",
                   structured={**metric, "Date": "2022-12-02", "Interval": "Quarter"}),
        sample_doc("year", "2022-12-31", "financial",
                   structured={**metric, "Date": "2022-12-31", "Interval": "Year"}),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    found = retriever.search(question, example, trace=trace)
    inputs = tuple(trace["required_inputs"])
    llm = FakeLLM()
    runner = ResearchSystems(llm, cfg)
    default = runner.run(system, example, found, required_inputs=inputs)
    assert default["answer_source"] == "model" and llm.calls
    assert "VERIFIED TABLE FINDING" not in llm.calls[-1]
    cfg["experiments"]["verified_table_findings"] = True
    with_finding = runner.run(system, example, found, required_inputs=inputs)
    assert with_finding["answer_source"] == "model" and len(llm.calls) == default["llm_calls"] * 2
    assert '"answer": "No change"' in llm.calls[-1]
    assert {doc["id"]: (doc["structured"]["record_date"], doc["structured"]["interval"]) for doc in found} == {
        "quarter": ("2022-12-02", "Quarter"), "year": ("2022-12-31", "Year"),
    }
    assert "question_period" not in llm.calls[-1]
    cfg["experiments"]["verified_table_answers"] = True
    out = runner.run(system, example, found, required_inputs=inputs)
    assert out["answer_source"] == "verified_table" and out["llm_calls"] == 0
    assert out["final"]["parsed_answer"]["answer"] == "No change"
    assert out["final"]["parsed_answer"]["evidence_ids"] == ["quarter", "year"]
    assert out["invalid_citations"] == []

    ambiguous = ({**inputs[0], "matching_parents": 2}, inputs[1])
    fallback = runner.run(system, example, found, required_inputs=ambiguous)
    assert fallback["answer_source"] == "model" and llm.calls


def test_verified_price_lookup_preserves_company_pairs(cfg):
    cfg["retrieval"]["mode"] = "bm25"
    cfg["experiments"]["verified_table_answers"] = True
    question = "What were the closing stock prices for ACME and Other on June 30, 2023?"
    example = {**sample_example(), "question": question, "task": "StockPrice", "companies": ["ACME", "Other"]}
    row = {"indicator_name": "closePrice", "unit": "USD"}
    docs = [
        sample_doc("acme", structured={**row, "indicator_value": "121.89"}),
        sample_doc("other", company="Other", structured={**row, "indicator_value": "56.17"}),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    found = retriever.search(question, example, trace=trace)
    llm = FakeLLM()
    runner = ResearchSystems(llm, cfg)
    out = runner.run("baseline", example, found, required_inputs=tuple(trace["required_inputs"]))
    assert json.loads(out["final"]["text"])["answer"] == {"ACME": "121.89 USD", "Other": "56.17 USD"}
    assert out["llm_calls"] == 0
    partial = runner.run("baseline", example, found, required_inputs=tuple(trace["required_inputs"][:1]))
    assert partial["answer_source"] == "model"
    comparison = {**example, "question": "What was the closing price of ACME compared to Other on June 30, 2023?"}
    assert runner.run("baseline", comparison, found, required_inputs=tuple(trace["required_inputs"]))[
        "answer_source"] == "model"
    cfg["experiments"]["verified_table_answers"] = False
    model = runner.run("baseline", example, found, required_inputs=tuple(trace["required_inputs"]))
    assert model["answer_source"] == "model" and model["llm_calls"] == 1


def test_financial_routing_prefers_full_metric_with_punctuation():
    from evidence_routing import metric_pattern, route_evidence

    metrics = {name.lower(): metric_pattern(name) for name in ("amortization", "depreciationDepletionAndAmortization")}
    question = "How did ACME's depreciation, depletion, and amortization change from Q1 2022 to Q3 2022?"
    result = route_evidence(question, {"task": "FinancialTable"}, {"financial": metrics}, focused=True)
    assert result.metrics["financial"] == {"depreciationdepletionandamortization"}


@pytest.mark.parametrize("question", [
    "What was ACME's quarterly gross profit on May 4, 2022?",
    "As of May 4, 2022, what was ACME's quarterly gross profit?",
])
def test_bm25_financial_snapshots_use_latest_available_report(cfg, question):
    cfg["retrieval"]["mode"] = "bm25"
    example = {**sample_example(), "question": question, "task": "FinancialTable",
               "period": None, "cutoff": "2022-06-30"}
    row = {"indicator_name": "grossProfit", "indicator_value": "360000", "unit": "USD", "interval": "Quarter"}
    docs = [
        sample_doc("older", "2022-05-04", "financial", structured={**row, "Date": "2022-03-31"}),
        sample_doc("closest", "2022-05-03", "financial", period="2022-04-29", structured=row),
        sample_doc("late", "2022-05-05", "financial", period="2022-04-30", structured=row),
        sample_doc("annual", "2022-05-04", "financial", period="2022-05-04",
                   structured={**row, "interval": "Year"}),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    found = retriever.search(question, example, trace=trace)
    assert [doc["id"] for doc in found] == ["closest"]
    assert trace["required_inputs"][0]["matching_parents"] == 1
    assert found[0]["structured"]["period"] == "2022-04-29"
    assert found[0]["structured"]["interval"] == "Quarter"
    assert "question_period" not in found[0]["structured"]
    assert "period_match" not in found[0]["structured"]
    assert trace["required_inputs"][0]["match_policy"] == "latest_on_or_before"


def test_bm25_keeps_extra_financial_rows_when_a_required_period_is_missing(cfg):
    cfg["retrieval"]["mode"] = "bm25"
    question = "How did ACME's gross profit change from Q1 2022 to Q2 2022?"
    example = {**sample_example(), "question": question, "task": "FinancialTable",
               "period": None, "cutoff": "2022-06-30"}
    row = {"indicator_name": "grossProfit", "indicator_value": "360000", "unit": "USD", "interval": "Quarter"}
    docs = [
        sample_doc("quarter", "2022-03-31", "financial", structured=row),
        sample_doc("extra", "2022-06-30", "financial", structured={**row, "interval": "Year"}),
    ]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    found = retriever.search(question, example, trace=trace)
    assert [doc["id"] for doc in found] == ["quarter", "extra"]
    assert [item["status"] for item in trace["required_inputs"]] == ["packed", "no_matching_candidate"]
    assert "question_period" not in found[1]["structured"]
    cfg["retrieval"]["keep_partial_sources"] = False
    assert [doc["id"] for doc in retriever.search(question, example)] == ["quarter"]


def test_metric_bundle_routing_is_optional_and_off_by_default():
    from evidence_routing import metric_pattern, route_evidence

    names = ("netIncome", "totalRevenue", "grossProfit", "costOfRevenue", "operatingIncome", "totalCurrentAssets",
             "totalCurrentLiabilities", "totalShareholderEquity", "longTermDebt", "shortTermDebt")
    patterns = {"financial": {name.lower(): metric_pattern(name) for name in names}}
    example = {"task": "FinancialTable"}
    question = "What was ACME's gross profit margin in Q1 2022?"
    plan = route_evidence(question, example, patterns, focused=True, options={"metric_bundles": True})
    assert plan.bundle_financial == {"netincome", "costofrevenue", "operatingincome"}
    assert not plan.concept_financial  # "profit" is already covered by the requested income lines
    assert {slot[-1] for slot in plan.required_slots({"acme"})} == {"grossprofit", "totalrevenue"}
    first, second = plan.optional_slots({"acme"})
    assert not first and {slot[-1] for slot in second} == {"netincome", "costofrevenue", "operatingincome"}
    off = route_evidence(question, example, patterns, focused=True, options={})
    assert off.metrics["financial"] == {"grossprofit", "totalrevenue"} and off.optional_slots({"acme"}) == (set(), set())
    debt = route_evidence("Does ACME rely more on borrowings than on equity financing as of 2022-06-30?", example,
                          patterns, focused=True, options={"metric_bundles": True})
    assert debt.concept_financial == {"longtermdebt", "shorttermdebt", "totalshareholderequity"}
    assert not debt.bundle_financial
    news = route_evidence("Is there positive news about ACME's debt in 2022?", {"task": "NewsSentiment"}, patterns,
                          focused=True, options={"metric_bundles": True})
    assert news.metrics["financial"] == set() and not news.bundles


def test_metric_bundles_pack_neighbouring_lines_after_required_ones(cfg):
    cfg["retrieval"]["mode"] = "bm25"
    question = "What was ACME's net profit margin in Q1 2022?"
    example = {**sample_example(), "question": question, "task": "FinancialTable",
               "period": None, "cutoff": "2022-03-31"}
    names = ("netIncome", "totalRevenue", "grossProfit", "operatingIncome", "researchAndDevelopment")
    docs = [sample_doc(name, "2022-03-31", "financial", structured={
        "indicator_name": name, "indicator_value": str(100 + i), "unit": "USD", "interval": "Quarter"})
        for i, name in enumerate(names)]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    assert {doc["id"] for doc in retriever.search(question, example, trace=trace)} == {"netIncome", "totalRevenue"}
    assert "optional_inputs" not in trace
    cfg["retrieval"]["metric_bundles"] = True
    trace = {}
    found = retriever.search(question, example, trace=trace)
    assert {doc["id"] for doc in found} == {"netIncome", "totalRevenue", "grossProfit", "operatingIncome"}
    assert [(item["metric"], item["status"]) for item in trace["required_inputs"]] == [
        ("netincome", "packed"), ("totalrevenue", "packed")]
    assert {item["metric"]: (item["tier"], item["status"]) for item in trace["optional_inputs"]} == {
        "grossprofit": (2, "packed"), "operatingincome": (2, "packed")}
    llm = FakeLLM()
    ResearchSystems(llm, cfg).run("baseline", example, found, required_inputs=tuple(trace["required_inputs"]))
    assert "RETRIEVAL GAPS" not in llm.calls[0]


def test_metric_bundles_fill_unpaired_company_periods_and_concepts(cfg):
    cfg["retrieval"]["mode"] = "bm25"
    cfg["retrieval"]["top_k"] = 12
    question = "How did the liquidity of ACME and Other change from March 31, 2022 to June 30, 2022?"
    example = {**sample_example(), "question": question, "task": "FinancialTable", "companies": ["ACME", "Other"],
               "period": None, "cutoff": "2022-06-30"}
    docs = [sample_doc(f"{company}-{name}-{day}", day, "financial", company=company, structured={
        "indicator_name": name, "indicator_value": "100", "unit": "USD", "interval": "Quarter"})
        for company in ("ACME", "Other") for name in ("totalCurrentAssets", "totalCurrentLiabilities")
        for day in ("2022-03-31", "2022-06-30")]
    docs.append(sample_doc("distractor", "2022-06-30", "financial", structured={
        "indicator_name": "researchAndDevelopment", "indicator_value": "5", "unit": "USD", "interval": "Quarter"}))
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    assert "distractor" in {doc["id"] for doc in retriever.search(question, example, trace=trace)}
    assert trace["required_inputs"] == []
    cfg["retrieval"]["metric_bundles"] = True
    trace = {}
    found = {doc["id"] for doc in retriever.search(question, example, trace=trace)}
    assert found == {doc["id"] for doc in docs} - {"distractor"}
    assert trace["required_inputs"] == []
    assert len(trace["optional_inputs"]) == 8
    assert all(item["tier"] == 1 and item["status"] == "packed" for item in trace["optional_inputs"])


def test_metric_bundles_keep_in_range_rows_of_the_requested_line(cfg):
    cfg["retrieval"]["mode"] = "bm25"
    cfg["retrieval"]["top_k"] = 12
    question = "Which company, ACME or Other, grew gross profit more from Q1 2022 to Q4 2022?"
    example = {**sample_example(), "question": question, "task": "FinancialTable", "companies": ["ACME", "Other"],
               "period": None, "cutoff": "2022-12-31"}
    quarters = ("2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31")

    def row(company, name, day):
        return sample_doc(f"{company}-{name}-{day}", day, "financial", company=company, structured={
            "indicator_name": name, "indicator_value": "100", "unit": "USD", "interval": "Quarter"})

    gross = [row(company, "grossProfit", day) for company in ("ACME", "Other") for day in quarters]
    extra = [row(company, name, day) for company in ("ACME", "Other")
             for name in ("netIncome", "totalRevenue", "costOfRevenue", "operatingIncome") for day in quarters[::3]]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", gross + extra)
    retriever = Retriever(cfg)
    retriever.build()
    off = {doc["id"] for doc in retriever.search(question, example)}
    cfg["retrieval"]["metric_bundles"] = True
    on = {doc["id"] for doc in retriever.search(question, example)}
    assert {doc["id"] for doc in gross} <= off and {doc["id"] for doc in gross} <= on
    assert len(on) == 12 and len(on - off) == 4


def test_news_guidance_is_experimental_and_applies_only_to_yes_no_news(cfg):
    example = {**sample_example(), "task": "NewsSentiment", "question": "Is there any positive news about ACME?"}
    llm = FakeLLM()
    runner = ResearchSystems(llm, cfg)
    docs = [sample_doc(role="sentiment")]
    runner.run("baseline", example, docs)
    assert "one in-window excerpt" not in llm.calls[-1]
    cfg["experiments"]["news_yes_no_guidance"] = True
    runner.run("multiagent", example, docs)
    assert all("one in-window excerpt" in prompt for prompt in llm.calls[-2:])
    runner.run("baseline", {**example, "question": "What did the news about ACME say?"}, docs)
    assert "one in-window excerpt" not in llm.calls[-1]


def test_forced_answer_changes_only_final_prompts(cfg, monkeypatch):
    from systems import FORCED_ANSWER_SYSTEM_PROMPT, SYSTEM_PROMPT

    llm = FakeLLM()
    prompts = []
    generate = llm.generate

    def record(prompt, **kwargs):
        prompts.append(kwargs["system_prompt"])
        return generate(prompt, **kwargs)

    monkeypatch.setattr(llm, "generate", record)
    runner = ResearchSystems(llm, cfg)
    runner.run("baseline", sample_example(), [])
    assert prompts[-1] == SYSTEM_PROMPT
    assert "State insufficient evidence." in llm.calls[-1]

    cfg["experiments"]["force_final_answer"] = True
    runner.run("baseline", sample_example(), [])
    assert prompts[-1] == FORCED_ANSWER_SYSTEM_PROMPT
    assert "State insufficient evidence." not in llm.calls[-1]
    assert '"Best guess:"' in prompts[-1]

    runner.run("multiagent", sample_example(), [sample_doc()])
    assert prompts[-2:] == [SYSTEM_PROMPT, FORCED_ANSWER_SYSTEM_PROMPT]


def test_calculation_rules_reach_every_call_only_when_enabled(cfg, monkeypatch):
    from systems import CALCULATION_RULES, FORCED_ANSWER_SYSTEM_PROMPT, SYSTEM_PROMPT

    llm = FakeLLM()
    prompts = []
    generate = llm.generate

    def record(prompt, **kwargs):
        prompts.append(kwargs["system_prompt"])
        return generate(prompt, **kwargs)

    monkeypatch.setattr(llm, "generate", record)
    runner = ResearchSystems(llm, cfg)
    runner.run("multiagent", sample_example(), [sample_doc()])
    assert prompts[-2:] == [SYSTEM_PROMPT, SYSTEM_PROMPT]

    cfg["experiments"]["calculation_rules"] = True
    runner.run("baseline", sample_example(), [sample_doc()])
    assert prompts[-1] == SYSTEM_PROMPT + " " + CALCULATION_RULES
    runner.run("multiagent", sample_example(), [sample_doc()])
    assert prompts[-2:] == [SYSTEM_PROMPT + " " + CALCULATION_RULES] * 2

    cfg["experiments"]["force_final_answer"] = True
    runner.run("multiagent", sample_example(), [sample_doc()])
    assert prompts[-2:] == [SYSTEM_PROMPT + " " + CALCULATION_RULES,
                            FORCED_ANSWER_SYSTEM_PROMPT + " " + CALCULATION_RULES]
    assert "use them directly" in CALCULATION_RULES and "P/E = stock price / earnings per share" in CALCULATION_RULES


def test_explanation_first_reorders_keys_in_every_prompt_only_when_enabled(cfg, monkeypatch):
    from systems import CALCULATION_RULES, FORCED_ANSWER_SYSTEM_PROMPT, SYSTEM_PROMPT, explanation_first

    llm = FakeLLM()
    prompts = []
    generate = llm.generate

    def record(prompt, **kwargs):
        prompts.append(kwargs["system_prompt"])
        return generate(prompt, **kwargs)

    monkeypatch.setattr(llm, "generate", record)
    runner = ResearchSystems(llm, cfg)
    runner.run("multiagent", sample_example(), [sample_doc()])
    assert prompts[-2:] == [SYSTEM_PROMPT, SYSTEM_PROMPT]

    cfg["experiments"]["explanation_first"] = True
    for base in (SYSTEM_PROMPT, FORCED_ANSWER_SYSTEM_PROMPT):
        rewritten = explanation_first(base)
        assert rewritten.index("explanation (") < rewritten.index("answer (") < rewritten.index("evidence_ids (")
    runner.run("multiagent", sample_example(), [sample_doc()])
    assert prompts[-2:] == [explanation_first(SYSTEM_PROMPT)] * 2

    cfg["experiments"].update(calculation_rules=True, force_final_answer=True)
    runner.run("multiagent", sample_example(), [sample_doc()])
    assert prompts[-2:] == [explanation_first(SYSTEM_PROMPT) + " " + CALCULATION_RULES,
                            explanation_first(FORCED_ANSWER_SYSTEM_PROMPT) + " " + CALCULATION_RULES]
    with pytest.raises(ValueError):
        explanation_first("Return a JSON object with keys answer and explanation.")


@pytest.mark.parametrize(("wording", "expected"), [
    ("working capital", {"totalcurrentassets", "totalcurrentliabilities"}),
    ("ROE", {"netincome", "totalshareholderequity"}),
    ("return on assets", {"netincome", "totalassets"}),
    ("book value per share", {"totalshareholderequity", "commonstocksharesoutstanding"}),
    ("undervalued", {"totalshareholderequity", "commonstocksharesoutstanding"}),
    ("relies on debt", {"shortlongtermdebttotal", "shorttermdebt", "longtermdebt", "totalshareholderequity"}),
])
def test_derived_financial_metric_inputs(wording, expected):
    from evidence_routing import route_evidence

    plan = route_evidence(f"How does ACME compare by {wording} in 2022?", {"task": "FinancialTable"}, {},
                          focused=True, options={"derived_metrics": True})
    assert plan.metrics["financial"] == expected


def test_expanded_financial_metric_matching():
    from evidence_routing import metric_pattern, route_evidence

    names = ["paymentsForRepurchaseOfCommonStock", "commonStock", "shortLongTermDebtTotal",
             "dividendPayout", "dividendPayoutCommonStock", "netIncome", "netIncomeFromContinuingOperations"]
    patterns = {"financial": {name.lower(): metric_pattern(name, expanded=True) for name in names}}
    public = {"task": "FinancialTable"}
    options = {"expanded_metric_matching": True}
    repurchase = route_evidence("What was the payment for repurchase of common stock in 2022?", public, patterns,
                                focused=True, options=options)
    assert repurchase.metrics["financial"] == {"paymentsforrepurchaseofcommonstock"}
    debt = route_evidence("What was ACME's total debt in 2022?", public, patterns, options=options)
    assert debt.metrics["financial"] == {"shortlongtermdebttotal"}
    combined = route_evidence("What were ACME's dividend payout and net income in 2022?", public, patterns,
                              options=options)
    assert combined.metrics["financial"] == {"dividendpayout", "dividendpayoutcommonstock",
                                             "netincome", "netincomefromcontinuingoperations"}
    assert {slot[-1] for slot in combined.required_slots({"acme"})} == {"dividendpayout", "netincome"}


def test_bm25_quarter_questions_pack_all_four_quarters(cfg):
    cfg["retrieval"]["mode"] = "bm25"
    question = "In which quarters did ACME incur an interest expense greater than 15 million USD in 2022?"
    example = {**sample_example(), "task": "FinancialTable", "question": question, "cutoff": "2022-12-31"}
    row = {"indicator_name": "interestExpense", "indicator_value": 20_000_000, "unit": "USD"}
    docs = [sample_doc(f"q{i}", date, "financial", structured={**row, "interval": "Quarter"})
            for i, date in enumerate(("2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31"), 1)]
    docs.append(sample_doc("annual", "2022-12-31", "financial", structured={**row, "interval": "Year"}))
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    assert {doc["id"] for doc in retriever.search(question, example, trace=trace)} == {"q1", "q2", "q3", "q4"}
    assert len(trace["required_inputs"]) == 4
    assert all(item["status"] == "packed" and item["interval"] == "quarter" for item in trace["required_inputs"])
    cfg["retrieval"]["quarter_coverage"] = False
    assert {doc["id"] for doc in retriever.search(question, example)} == {"annual"}


@pytest.mark.parametrize(("phrase", "window"), [
    ("last quarter of 2022", ("2022-10-01", "2022-12-31", "quarter")),
    ("fourth quarter of 2022", ("2022-10-01", "2022-12-31", "quarter")),
    ("first half of 2022", ("2022-01-01", "2022-06-30", None)),
    ("second half of 2022", ("2022-07-01", "2022-12-31", None)),
])
def test_spelled_out_question_periods(phrase, window):
    from evidence_routing import Period, route_evidence

    plan = route_evidence(f"What was ACME's gross profit in the {phrase}?", {"task": "FinancialTable"}, {},
                          options={"period_phrases": True})
    assert plan.periods == (Period(*window),)


def test_following_quarters_extend_cutoff_and_pack_later_rows(cfg):
    from data import question_cutoff

    cfg["retrieval"]["mode"] = "bm25"
    query = ("If ACME's cost of revenue had been 5% lower on 2022-03-31, "
             "how would this affect it in the following quarters?")
    example = {**sample_example(), "task": "FinancialTable", "question": query, "cutoff": "2022-03-31"}
    value = {"indicator_name": "costOfRevenue", "indicator_value": 110, "interval": "Quarter", "unit": "USD"}
    docs = [sample_doc(f"q{i}", date, "financial", structured=value)
            for i, date in enumerate(("2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31", "2023-03-31"), 1)]
    write_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl", docs)
    retriever = Retriever(cfg)
    retriever.build()
    trace = {}
    assert question_cutoff(query) == "2022-03-31"
    assert question_cutoff(query, extend_following=True) == "2022-12-31"
    assert {doc["id"] for doc in retriever.search(query, example, trace=trace)} == {"q1", "q2", "q3", "q4"}
    assert trace["extended_cutoff"] == "2022-12-31"
    assert len(trace["required_inputs"]) == 4 and all(x["status"] == "packed" for x in trace["required_inputs"])
    cfg["retrieval"]["extend_following_cutoff"] = False
    assert {doc["id"] for doc in retriever.search(query, example)} == {"q1"}


def test_inference_input_can_withhold_the_task_label():
    ex = {"id": "x", "question": "Q?", "task": "FinancialTable", "company": "ACME", "companies": ["ACME"],
          "period": None, "cutoff": "2022-12-31", "dataset_version": "v1", "gold_answers": ["PRIVATE"]}
    assert inference_input(ex)["task"] == "FinancialTable"
    hidden = inference_input(ex, expose_task=False)
    assert "task" not in hidden and "PRIVATE" not in json.dumps(hidden)
    assert hidden == {k: v for k, v in inference_input(ex).items() if k != "task"}


@pytest.mark.parametrize("question, expected", [
    ("Is there any positive news about ACME from 2022-02-01 to 2022-07-13?", ("sentiment",)),
    ("What was ACME's closing stock price on 2022-07-13?", ("technical",)),
    ("How did ACME's total revenue change from Q1 2022 to Q3 2022?", ("financial",)),
    ("What happened with ACME in 2022?", ()),
])
def test_routing_without_a_task_label_uses_the_question_wording(question, expected):
    from evidence_routing import metric_pattern, route_evidence
    patterns = {"financial": {"totalrevenue": metric_pattern("totalRevenue")},
                "technical": {"closeprice": metric_pattern("closePrice")}}
    route = route_evidence(question, {"question": question}, patterns, focused=True)
    assert route.sources == expected  # () searches every source


def test_predicted_task_steers_retrieval_but_never_the_prompt_input():
    from data import retrieval_input
    public = inference_input({**sample_example(), "task": "StockPrice"}, expose_task=False)
    prediction = {"id": "q1", "dataset_version": "v1", "task": "StockPrice", "confidence": 0.9}
    search, record = retrieval_input(public, prediction, 0.5)
    assert search["task"] == "StockPrice" and "task" not in public
    assert record == {"predicted": "StockPrice", "confidence": 0.9, "min_confidence": 0.5, "used": True}
    unsure, record = retrieval_input(public, {**prediction, "confidence": 0.4}, 0.5)
    assert unsure is public and record["used"] is False
    with pytest.raises(ValueError, match="without the task label"):
        retrieval_input({**public, "task": "StockPrice"}, prediction, 0.5)
    with pytest.raises(ValueError, match="dataset version"):
        retrieval_input(public, {**prediction, "dataset_version": "v2"}, 0.5)


def test_load_task_predictions_rejects_unknown_types(tmp_path):
    from data import load_task_predictions
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [{"id": "q1", "dataset_version": "v1", "task": "NewsEvent", "confidence": 0.8}])
    assert load_task_predictions(path)["q1"]["task"] == "NewsEvent"
    write_jsonl(path, [{"id": "q1", "dataset_version": "v1", "task": "Chart", "confidence": 0.8}])
    with pytest.raises(ValueError, match="Malformed"):
        load_task_predictions(path)


def test_run_routes_retrieval_by_predicted_task(cfg, monkeypatch):
    import main
    processed = Path(cfg["paths"]["data"]) / "processed"
    example = {**sample_example(), "task": "StockPrice", "eligibility": "eligible"}
    write_jsonl(processed / "examples.jsonl", [example])
    write_jsonl(processed / "documents.jsonl", [sample_doc()])
    (Path(cfg["paths"]["models"]) / "qwen.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr("models.LocalLLM", FakeLLM)
    monkeypatch.setattr("models.hardware", lambda: {"cuda_available": False})
    predictions = Path(cfg["paths"]["data"]) / "predictions.jsonl"
    write_jsonl(predictions, [{"id": "q1", "dataset_version": "v1", "task": "StockPrice", "confidence": 0.95}])
    cfg["experiments"].update(expose_task_label=False, retrieval_task_predictions=str(predictions))
    args = SimpleNamespace(model="qwen", system="baseline", command="run", limit=None,
                           no_cache=False, retry_errors=False)
    main.run_experiments(cfg, args)
    row, = read_jsonl(next((Path(cfg["paths"]["artifacts"]) / "results/baseline/qwen").glob("*.jsonl")))
    assert row["retrieval_task"]["predicted"] == "StockPrice" and row["retrieval_task"]["used"]
    assert "StockPrice" not in row["final"]["prompt"]
    assert row["task"] == "StockPrice"  # the evaluation record keeps the benchmark label
    cfg["experiments"]["expose_task_label"] = True
    with pytest.raises(ValueError, match="expose_task_label: false"):
        main.run_experiments(cfg, args)
    cfg["experiments"]["expose_task_label"] = False
    write_jsonl(predictions, [{"id": "other", "dataset_version": "v1", "task": "StockPrice", "confidence": 0.95}])
    with pytest.raises(ValueError, match="no task prediction"):
        main.run_experiments(cfg, args)


def test_generation_cache_seed_replays_only_identical_calls(cfg, monkeypatch, tmp_path):
    import main
    calls = []

    class Backend:
        def create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"content": '{"answer":"5%"}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 4}}
    monkeypatch.setattr("models.hardware", lambda: {"cuda_available": False})
    monkeypatch.setattr("models.resolve_gguf_backend", lambda cfg: {"kind": "python"})
    monkeypatch.setattr(LocalLLM, "load", lambda self: setattr(self, "model", Backend()))
    checkpoint = {"path": "/fake/qwen.gguf", "backend": "gguf", "family": "qwen", "identity": "abc"}
    context = {"id": "q1", "dataset_version": "v1"}
    earlier = LocalLLM(checkpoint, cfg).generate("Question", seed=542, cache_context=context)
    assert len(calls) == 1 and calls[0]["seed"] == 542
    seed_dir = Path(cfg["paths"]["artifacts"]) / "cache/generations"
    (seed_dir / "partial.json.tmp123").write_text("{}")  # an interrupted write is never linked

    later_cfg = {**cfg, "paths": {**cfg["paths"], "artifacts": str(tmp_path / "later")},
                 "experiments": {**cfg["experiments"], "generation_cache_seeds": {"qwen": str(seed_dir)}}}
    assert main.seed_generation_cache(later_cfg, "phi") == 0
    assert main.seed_generation_cache(later_cfg, "qwen") == 1
    assert main.seed_generation_cache(later_cfg, "qwen") == 0  # existing entries are kept
    linked = tmp_path / "later/cache/generations" / f"{earlier['cache_key']}.json"
    assert linked.is_file() and not (tmp_path / "later/cache/generations/partial.json.tmp123").exists()
    later = LocalLLM(checkpoint, later_cfg)
    replayed = later.generate("Question", seed=542, cache_context=context)
    assert len(calls) == 1 and replayed["cache_hit"] and replayed["cache_key"] == earlier["cache_key"]
    fresh = later.generate("Another question", seed=542, cache_context=context)
    assert len(calls) == 2 and not fresh["cache_hit"] and calls[1]["seed"] == 542
    with pytest.raises(ValueError, match="map model families"):
        main.seed_generation_cache({**later_cfg, "experiments": {"generation_cache_seeds": [str(seed_dir)]}}, "qwen")


def test_predicted_sources_override_task_routing():
    from evidence_routing import route_evidence

    query = "What is ACME's P/B ratio as of 2022-06-30?"
    by_task = route_evidence(query, {"task": "FinancialTable"}, {}, company_count=1, focused=True)
    assert by_task.sources == ("financial",)
    multi = route_evidence(query, {"task": "FinancialTable", "sources": ["technical", "financial"]}, {},
                           company_count=1, focused=True)
    assert multi.sources == ("technical", "financial")


def test_source_retrieval_input_policies():
    from data import source_retrieval_input

    public = {"id": "q1", "question": "Q", "dataset_version": "v1"}
    by_task = {**public, "task": "FinancialTable"}
    multi = {"id": "q1", "dataset_version": "v1", "source_class": "multi", "confidence": 0.8}
    single = {**multi, "source_class": "technical"}
    search, record = source_retrieval_input(public, by_task, multi, 0.5, "replace")
    assert search["sources"] == ["technical", "financial"] and "task" not in search and record["used"]
    search, _ = source_retrieval_input(public, by_task, multi, 0.5, "union")
    assert search["sources"] == ["technical", "financial"] and search["task"] == "FinancialTable"
    search, _ = source_retrieval_input(public, by_task, single, 0.5, "replace")
    assert search["task"] == "StockPrice" and "sources" not in search
    search, _ = source_retrieval_input(public, by_task, single, 0.5, "union")
    assert search is by_task
    search, record = source_retrieval_input(public, by_task, {**multi, "confidence": 0.4}, 0.5, "replace")
    assert search is by_task and record["used"] is False
    assert "sources" not in public and "task" not in public  # the prompt input is never changed
    with pytest.raises(ValueError, match="retrieval_source_policy"):
        source_retrieval_input(public, by_task, multi, 0.5, "both")
    with pytest.raises(ValueError, match="without the task label"):
        source_retrieval_input(by_task, by_task, multi, 0.5, "replace")
    with pytest.raises(ValueError, match="dataset version"):
        source_retrieval_input(public, by_task, {**multi, "dataset_version": "v2"}, 0.5, "replace")


def test_load_source_predictions_rejects_unknown_classes(tmp_path):
    from data import load_source_predictions
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [{"id": "q1", "dataset_version": "v1", "source_class": "multi", "confidence": 0.8}])
    assert load_source_predictions(path)["q1"]["source_class"] == "multi"
    write_jsonl(path, [{"id": "q1", "dataset_version": "v1", "source_class": "chart", "confidence": 0.8}])
    with pytest.raises(ValueError, match="Malformed"):
        load_source_predictions(path)


def test_run_routes_retrieval_by_predicted_sources(cfg, monkeypatch):
    import main
    processed = Path(cfg["paths"]["data"]) / "processed"
    example = {**sample_example(), "task": "StockPrice", "eligibility": "eligible"}
    write_jsonl(processed / "examples.jsonl", [example])
    write_jsonl(processed / "documents.jsonl", [sample_doc()])
    (Path(cfg["paths"]["models"]) / "qwen.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr("models.LocalLLM", FakeLLM)
    monkeypatch.setattr("models.hardware", lambda: {"cuda_available": False})
    predictions = Path(cfg["paths"]["data"]) / "sources.jsonl"
    write_jsonl(predictions, [{"id": "q1", "dataset_version": "v1", "source_class": "multi", "confidence": 0.9}])
    cfg["experiments"].update(expose_task_label=False, retrieval_source_predictions=str(predictions))
    args = SimpleNamespace(model="qwen", system="baseline", command="run", limit=None,
                           no_cache=False, retry_errors=False)
    main.run_experiments(cfg, args)
    row, = read_jsonl(next((Path(cfg["paths"]["artifacts"]) / "results/baseline/qwen").glob("*.jsonl")))
    assert row["retrieval_source"] == {"predicted": "multi", "confidence": 0.9, "min_confidence": 0.5,
                                       "policy": "replace", "used": True}
    assert "multi" not in row["final"]["prompt"] and "retrieval_task" not in row
    cfg["experiments"]["retrieval_source_policy"] = "union"
    with pytest.raises(ValueError, match="set retrieval_task_predictions"):
        main.run_experiments(cfg, args)


def test_calculator_evaluates_model_notation_and_rejects_code():
    from calculator import evaluate, format_number

    assert evaluate("$2,590,000,000 / 1,000,000,000") == pytest.approx(2.59)
    assert evaluate("((135.82 - 133.41) / 133.41) * 100") == pytest.approx(1.806461)
    assert evaluate("5% * 200") == pytest.approx(10)
    assert evaluate("2.5 billion / 1e9") == pytest.approx(2.5)
    assert evaluate("120.46 × (175631465 ÷ 13843000000)") == pytest.approx(1.528, rel=1e-3)
    assert evaluate("avg(1, 2, 3)") == evaluate("avg([1, 2, 3])") == 2
    assert evaluate("round(2/3, 2)") == pytest.approx(0.67)
    assert format_number(67181454000.0) == "67181454000" and format_number(0.00476756) == "0.00476756"
    for bad in ("__import__('os').system('ls')", "open('x')", "2 ** 100", "a + 1", "1 / 0", "[1, 2]", ""):
        with pytest.raises((ValueError, SyntaxError, ZeroDivisionError)):
            evaluate(bad)


def test_requested_calculations_reads_json_and_malformed_requests():
    from calculator import requested_calculations, run_calculations

    items, found = requested_calculations(
        '{"calculations": [{"label": "EPS", "expression": "2590000000 / 1000000000"}, "1 + 1"]}')
    assert found == "json" and [i["expression"] for i in items] == ["2590000000 / 1000000000", "1 + 1"]
    items, found = requested_calculations('{"calculations": [{"label": "P/E", "expression": "120 / 2.59"} oops')
    assert found == "lenient" and items == [{"label": "P/E", "expression": "120 / 2.59"}]
    assert requested_calculations('{"answer": "Yes", "explanation": "x"}') == ([], "none")
    assert requested_calculations('{"calculations": []}') == ([], "none")
    rows = run_calculations([{"label": "", "expression": "1/0"}, {"label": "x", "expression": "6*7"}])
    assert "error" in rows[0] and rows[1]["result"] == "42"


def test_baseline_calculator_computes_formulas_then_answers(cfg):
    from systems import ResearchSystems

    class Scripted:
        def __init__(self, replies):
            self.replies, self.prompts = list(replies), []
        def generate(self, prompt, **kwargs):
            self.prompts.append(prompt)
            text = self.replies.pop(0)
            return {"text": text, "parsed_answer": parse_answer(text), "status": "ok", "finish_reason": "stop"}

    cfg["experiments"]["calculator"] = True
    example = {k: v for k, v in sample_example().items() if k != "task"}
    llm = Scripted(['{"calculations": [{"label": "EPS", "expression": "$2,590,000,000 / 1,000,000,000"}]}',
                    '{"answer": "2.59", "explanation": "EPS from the calculator", "evidence_ids": []}'])
    out = ResearchSystems(llm, cfg).baseline(example, [sample_doc()])
    assert "CALCULATOR:" in llm.prompts[0] and "CALCULATOR" not in llm.prompts[0].split("CALCULATOR:")[0]
    assert "1. EPS: $2,590,000,000 / 1,000,000,000 = 2.59" in llm.prompts[1]
    assert "CALCULATOR:" not in llm.prompts[1]
    assert out["final"]["parsed_answer"]["answer"] == "2.59" and len(out["generations"]) == 2
    assert out["calculator"]["requested"] and out["calculator"]["calculations"][0]["result"] == "2.59"
    direct = Scripted(['{"answer": "110", "explanation": "Reported close", "evidence_ids": []}'])
    out = ResearchSystems(direct, cfg).baseline(example, [sample_doc()])
    assert len(direct.prompts) == 1 and out["calculator"] == {"requested": False, "found": "none", "calculations": []}
    cfg["experiments"]["calculator"] = False
    plain = Scripted(['{"answer": "110", "explanation": "Reported close", "evidence_ids": []}'])
    out = ResearchSystems(plain, cfg).baseline(example, [sample_doc()])
    assert "CALCULATOR" not in plain.prompts[0] and "calculator" not in out


def test_specialist_direct_answers_replaces_the_hedging_instruction(cfg):
    from systems import ResearchSystems

    example = {k: v for k, v in sample_example().items() if k != "task"}
    for flag, present, absent in ((False, "identify what evidence would resolve", "same rules as answering it"),
                                  (True, "same rules as answering it directly", "identify what evidence")):
        cfg["experiments"]["specialist_direct_answers"] = flag
        llm = FakeLLM()
        ResearchSystems(llm, cfg).multiagent(example, [sample_doc()])
        specialist, aggregator = llm.calls
        assert present in specialist and absent not in specialist
        assert present not in aggregator
    assert "only the technical part" in specialist


def test_calculator_compares_reuses_labels_and_takes_single_values():
    from calculator import evaluate, run_calculations

    assert evaluate("6481400000 > 5937580000") == 1 and evaluate("1 < 2 < 1") == 0
    assert evaluate("sum([1 if 173800000 > 300000000 else 0, 1 if 342000000 > 300000000 else 0])") == 1
    assert evaluate("min(82.07)") == pytest.approx(82.07) and evaluate("max(1, 3, 2)") == 3
    rows = run_calculations([{"label": "Copart P/S", "expression": "300 * 2 / 100"},
                             {"label": "Lululemon P/S", "expression": "150 / 50"},
                             {"label": "gap", "expression": "Copart P/S - Lululemon P/S"},
                             {"label": "", "expression": "Copart P/S > Lululemon P/S"}])
    assert [r["result"] for r in rows] == ["6", "3", "3", "true"]
    assert rows[2]["normalized"] == "(6) - (3)"


@pytest.mark.parametrize("answer, explanation, repaired", [
    ("25", "Gross margin = 5000 / 2000 = 25", "2.5"),                                  # slip in a ratio
    ("Revenue increased by 25%", "(120 - 100) / 100 * 100 = 25%", "Revenue increased by 20%"),
    ("25%", "(120-100)/100 = 25%", "20%"),                                              # ratio written as a percent
    ("Decreased by 15%", "(90 - 100) / 100 * 100 = -15%", "Decreased by 10%"),         # unsigned in the answer
    ("$1,250,000", "500,000 + 700,000 = 1,250,000", "$1,200,000"),                      # keeps commas and $
    ("140%", "ratio = 6 / 4 = 1.4, so 1.4 * 100 = 140%", "150%"),                      # error carried forward
    ("7.10", "3,548,000,000 / 500,000,000 = 7.096", None),                              # correct, rounded
    ("125%", "ratio = 5 / 4 = 1.2, so 1.2 * 100 = 125%", None),                         # rounded intermediate
    ("Increased by 5%", "(90 - 100) / 100 * 100 = 5%", None),                           # would flip the direction
    ("Microsoft", "Microsoft P/E = 250 / 10 = 30; Apple = 150 / 10 = 15", None),        # not a number
    ("10", "5 + 5 = 10 and 4 * 3 = 10", None),                                          # also a correct result
    ("1 year", "2022 - 2021 = 2", None),                                                # years are not values
    ("up $36,410,000", "$70,026,000,000 - $66,385,000,000 = $36,410,000", "up $3,641,000,000"),  # no unit: no rescaling
    ("0.0833", "(5848 / 12743) + (6248 / 15009) = 0.0833 + 0.0417 = 0.125", None),     # right side is an expression
    ("3.64 billion", "70,026,000,000 - 66,385,000,000 = 3.94", None),                   # answer unit differs from step
])
def test_repair_answer_fixes_only_numbers_that_come_from_a_wrong_step(answer, explanation, repaired):
    from calculator import repair_answer

    assert (repair_answer(answer, explanation) or {}).get("answer") == repaired


def test_repair_answer_reports_no_steps_and_rewrites_only_the_answer_field():
    from calculator import repair_answer, repair_answer_text

    reported_total = "Total = 1000000000 + 2000000000 + 25000000000 = 33067000000"
    assert repair_answer("33067000000", reported_total, "totalCurrentLiabilities: 33,067,000,000")["answer"] is None
    assert repair_answer("33067000000", reported_total, "no such figure")["answer"] == "28000000000"

    assert repair_answer("Yes", "Two positive articles") is None
    text = '<think>25</think>{"answer": "Margin is 25", "explanation": "5000 / 2000 = 25", "evidence_ids": []}'
    fixed = repair_answer_text(text, "Margin is 25", [("25", "2.5")])
    assert fixed == '<think>25</think>{"answer": "Margin is 2.5", "explanation": "5000 / 2000 = 25", "evidence_ids": []}'
    assert repair_answer_text('{"answer": 125, "explanation": "x"}', "125", [("125", "120")]) == \
        '{"answer": 120, "explanation": "x"}'
    assert repair_answer_text('{"answer": "other"}', "Margin is 25", [("25", "2.5")]) is None


def test_arithmetic_repair_copies_the_final_and_follows_the_model_family(cfg):
    from grading import extract_final_assertion
    from systems import ResearchSystems

    reply = '{"answer": "25", "explanation": "Margin = 5000 / 2000 = 25", "evidence_ids": []}'

    class Scripted:
        checkpoint = {"family": "phi"}
        def __init__(self):
            self.prompts = []
        def generate(self, prompt, **kwargs):
            self.prompts.append(prompt)
            return {"text": reply, "parsed_answer": parse_answer(reply), "status": "ok", "finish_reason": "stop"}

    example = {k: v for k, v in sample_example().items() if k != "task"}
    cfg["experiments"]["arithmetic_repair"] = ["phi", "llama"]
    llm = Scripted()
    out = ResearchSystems(llm, cfg).baseline(example, [sample_doc()])
    assert out["final"]["parsed_answer"]["answer"] == "2.5"
    assert extract_final_assertion(out["final"]["text"])[0] == "2.5"           # what grading reads
    assert out["generations"][0]["text"] == reply                                # the model's own call is unchanged
    assert out["arithmetic_repair"]["repaired"] and out["arithmetic_repair"]["original_answer"] == "25"
    assert "CALCULATOR" not in llm.prompts[0]                                    # the prompt is unchanged
    llm.checkpoint = {"family": "qwen"}
    out = ResearchSystems(llm, cfg).baseline(example, [sample_doc()])
    assert out["final"]["parsed_answer"]["answer"] == "25" and "arithmetic_repair" not in out
    cfg["experiments"]["arithmetic_repair"] = True
    out = ResearchSystems(llm, cfg).multiagent(example, [sample_doc()])
    assert out["final"]["parsed_answer"]["answer"] == "2.5" and out["arithmetic_repair"]["repaired"]


def test_refusal_retry_c4_only_for_gapless_c1_refusals(cfg):
    from systems import ResearchSystems

    class Scripted:
        checkpoint = {"family": "llama"}
        def __init__(self, replies):
            self.replies, self.prompts = list(replies), []
        def generate(self, prompt, **kwargs):
            self.prompts.append(prompt)
            text = self.replies.pop(0)
            return {"text": text, "parsed_answer": parse_answer(text), "status": "ok", "finish_reason": "stop"}

    example = {k: v for k, v in sample_example().items() if k != "task"}
    refuse = '{"answer": "Insufficient evidence", "explanation": "No P/B ratio is given", "evidence_ids": []}'
    unquoted = '{\n  "answer": insufficient evidence,\n  "explanation": none given\n}'
    answer = '{"answer": "2.5", "explanation": "5000 / 2000 = 2.5", "evidence_ids": []}'
    gap = {"source": "financial", "company": "Other", "metric": "dividendpayout", "status": "missing"}
    cfg["experiments"]["refusal_retry"] = ["phi", "llama"]
    for first in (refuse, unquoted):                                   # the graders' refusal test, broken JSON included
        llm = Scripted([first, answer])
        out = ResearchSystems(llm, cfg).baseline(example, [sample_doc()])
        assert len(llm.prompts) == 2 and llm.prompts[1].startswith(llm.prompts[0])
        assert "YOUR PREVIOUS ANSWER\n" + first in llm.prompts[1] and "SECOND LOOK" in llm.prompts[1]
        assert out["final"]["text"] == answer and len(out["generations"]) == 2
        assert out["refusal_retry"]["retried"] and out["refusal_retry"]["original_answer"].lower() == "insufficient evidence"
    gapped = Scripted([refuse])                                        # a reported gap: recorded, not retried
    out = ResearchSystems(gapped, cfg).baseline(example, [sample_doc()], (gap,))
    assert len(gapped.prompts) == 1 and out["refusal_retry"] == {"retried": False, "gaps": 1,
                                                                 "original_answer": "Insufficient evidence"}
    answered = Scripted([answer])                                      # not a refusal: no record, no call
    out = ResearchSystems(answered, cfg).baseline(example, [sample_doc()])
    assert len(answered.prompts) == 1 and "refusal_retry" not in out
    c3 = Scripted([refuse, refuse])                                    # C3 never retries: specialist + aggregator only
    out = ResearchSystems(c3, cfg).multiagent(example, [sample_doc()])
    assert len(c3.prompts) == 2 and "SECOND LOOK" not in c3.prompts[1] and "refusal_retry" not in out
    other = Scripted([refuse])
    other.checkpoint = {"family": "qwen"}                              # family not listed
    out = ResearchSystems(other, cfg).baseline(example, [sample_doc()])
    assert len(other.prompts) == 1 and "refusal_retry" not in out
    cfg["experiments"]["refusal_retry"] = False
    off = Scripted([refuse])
    out = ResearchSystems(off, cfg).baseline(example, [sample_doc()])
    assert len(off.prompts) == 1 and "refusal_retry" not in out and "SECOND LOOK" not in off.prompts[0]


def test_specialist_direct_answers_takes_a_list_of_families(cfg):
    from systems import ResearchSystems

    example = {k: v for k, v in sample_example().items() if k != "task"}
    cfg["experiments"]["specialist_direct_answers"] = ["qwen", "phi"]
    for family, direct in (("phi", True), ("llama", False)):
        llm = FakeLLM()
        llm.checkpoint = {"family": family}
        ResearchSystems(llm, cfg).multiagent(example, [sample_doc()])
        assert ("same rules as answering it directly" in llm.calls[0]) is direct
    cfg["experiments"]["specialist_direct_answers"] = False


def test_arithmetic_check_asks_again_only_when_a_written_step_is_wrong(cfg):
    from systems import ResearchSystems

    class Scripted:
        checkpoint = {"family": "llama"}
        def __init__(self, replies):
            self.replies, self.prompts = list(replies), []
        def generate(self, prompt, **kwargs):
            self.prompts.append(prompt)
            text = self.replies.pop(0)
            return {"text": text, "parsed_answer": parse_answer(text), "status": "ok", "finish_reason": "stop"}

    example = {k: v for k, v in sample_example().items() if k != "task"}
    cfg["experiments"]["arithmetic_check"] = ["phi", "llama"]
    wrong = '{"answer": "Lower margin: A", "explanation": "A = 5000 / 2000 = 25; B = 300 / 100 = 3", "evidence_ids": []}'
    fixed = '{"answer": "Lower margin: A", "explanation": "A = 2.5; B = 3", "evidence_ids": []}'
    llm = Scripted([wrong, fixed])
    out = ResearchSystems(llm, cfg).baseline(example, [sample_doc()])
    assert len(llm.prompts) == 2 and llm.prompts[1].startswith(llm.prompts[0])
    assert "YOUR PREVIOUS ANSWER\n" + wrong in llm.prompts[1]
    assert "1. 5000 / 2000 = 25 is wrong; the correct result is 2.5\n" in llm.prompts[1]
    assert "300 / 100" not in llm.prompts[1].split("CALCULATOR CHECK")[1]               # correct steps are not listed
    assert out["final"]["text"] == fixed and len(out["generations"]) == 2 and out["status"] == "ok"
    assert out["arithmetic_check"]["rechecked"] and out["arithmetic_check"]["original_answer"] == "Lower margin: A"
    right = Scripted(['{"answer": "2.5", "explanation": "5000 / 2000 = 2.5", "evidence_ids": []}'])
    out = ResearchSystems(right, cfg).baseline(example, [sample_doc()])
    assert len(right.prompts) == 1 and out["arithmetic_check"] == {"steps": 1, "wrong": [], "rechecked": False}
    other = Scripted([wrong])
    other.checkpoint = {"family": "qwen"}
    out = ResearchSystems(other, cfg).baseline(example, [sample_doc()])
    assert len(other.prompts) == 1 and "arithmetic_check" not in out
    cfg["experiments"]["arithmetic_check"] = False


def price_row(doc_id, company, day, name, value, unit="USD", interval="Date"):
    row = {"indicator_name": name, "indicator_value": value, "interval": interval, "record_date": day, "unit": unit}
    return sample_doc(doc_id, timestamp=day, role="technical" if interval == "Date" else "financial", company=company,
                      text=json.dumps(row), structured=row)


def test_evidence_table_restates_rows_by_company_and_date():
    from systems import evidence_table

    example = {"question": "Did Beta rise more than ACME?", "company": "Beta", "companies": ["Beta", "ACME"]}
    docs = [price_row("a2", "ACME", "2023-06-30", "closePrice", 110.5),
            price_row("a1", "ACME", "2023-06-29", "closePrice", 100),
            price_row("b2", "Beta", "2023-06-30", "closePrice", 20),
            price_row("b3", "Beta", "2023-06-30", "openPrice", 19),
            price_row("b3-dup", "Beta", "2023-06-30", "openPrice", 19),               # same value twice: one entry
            price_row("f1", "ACME", "2023-03-31", "totalRevenue", "2070000000", interval="Quarter"),
            sample_doc("n1", role="sentiment", company="ACME", symbols=["ACM"],
                       text="Markets were mixed. * Other Corp: target cut. * ACME Inc ACM.O: Barclays raises target"),
            sample_doc("n2", role="sentiment", company="ACME", text="No mention here.")]
    assert evidence_table(example, docs).splitlines() == [
        "Beta | 2023-06-30 (day) | openPrice 19 USD; closePrice 20 USD",             # the question's company first
        "ACME | 2023-03-31 (quarter) | totalRevenue 2070000000 USD (= 2.07 billion)",
        "ACME | 2023-06-29 (day) | closePrice 100 USD",
        "ACME | 2023-06-30 (day) | closePrice 110.5 USD",
        "News | 2023-06-30 | …ACME Inc ACM.O: Barclays raises target",               # the sentence naming the company
        "News | 2023-06-30 | No mention here.",
    ]
    assert evidence_table(example, []) == "(no evidence rows)"


def test_refusal_retry_table_drops_the_previous_answer(cfg):
    from systems import REFUSAL_RETRY_TABLE, ResearchSystems

    class Scripted:
        checkpoint = {"family": "phi"}
        def __init__(self, replies):
            self.replies, self.prompts = list(replies), []
        def generate(self, prompt, **kwargs):
            self.prompts.append(prompt)
            text = self.replies.pop(0)
            return {"text": text, "parsed_answer": parse_answer(text), "status": "ok", "finish_reason": "stop"}

    example = {k: v for k, v in sample_example().items() if k != "task"}
    docs = [price_row("c1", "ACME", "2023-06-30", "closePrice", 110)]
    refuse = '{"answer": "Insufficient evidence", "explanation": "No close is given", "evidence_ids": []}'
    answer = '{"answer": "110", "explanation": "closePrice", "evidence_ids": ["c1"]}'
    cfg["experiments"]["refusal_retry"] = True
    cfg["experiments"]["refusal_retry_table"] = ["phi", "llama"]
    llm = Scripted([refuse, answer])
    out = ResearchSystems(llm, cfg).baseline(example, docs)
    assert len(llm.prompts) == 2 and llm.prompts[1] == llm.prompts[0] + REFUSAL_RETRY_TABLE.format(
        table="ACME | 2023-06-30 (day) | closePrice 110 USD", question=example["question"])
    assert "YOUR PREVIOUS ANSWER" not in llm.prompts[1] and "No close is given" not in llm.prompts[1]
    assert out["final"]["text"] == answer and out["refusal_retry"] == {
        "retried": True, "gaps": 0, "original_answer": "Insufficient evidence", "style": "table"}
    other = Scripted([refuse, answer])                                 # a family not listed keeps the first retry
    other.checkpoint = {"family": "qwen"}
    out = ResearchSystems(other, cfg).baseline(example, docs)
    assert "YOUR PREVIOUS ANSWER\n" + refuse in other.prompts[1] and "EVIDENCE TABLE" not in other.prompts[1]
    assert "style" not in out["refusal_retry"]
    cfg["experiments"]["refusal_retry"] = cfg["experiments"]["refusal_retry_table"] = False


def test_aggregator_evidence_table_changes_only_the_aggregator_prompt(cfg):
    from systems import AGGREGATOR_EVIDENCE_TABLE, DIRECT_AGGREGATOR_INSTRUCTION, evidence_table

    example = sample_example()
    docs = [price_row("t1", "ACME", "2023-06-30", "closePrice", 110), sample_doc("s1", role="sentiment"),
            price_row("f1", "ACME", "2023-03-31", "totalRevenue", 5, interval="Quarter")]
    cfg["experiments"]["aggregator_answers_directly"] = True
    off = FakeLLM()
    ResearchSystems(off, cfg).run("multiagent", example, docs)
    ResearchSystems(off, cfg).run("baseline", example, docs)
    assert off.calls[3].endswith("]" + DIRECT_AGGREGATOR_INSTRUCTION)       # flag off: the prompt earlier runs cached
    cfg["experiments"]["aggregator_evidence_table"] = ["llama"]
    on = FakeLLM()
    on.checkpoint = {"family": "llama"}
    ResearchSystems(on, cfg).run("multiagent", example, docs)
    ResearchSystems(on, cfg).run("baseline", example, docs)
    # Specialists and C1 replay from the cache; the table goes between the specialist reports and the instruction.
    assert on.calls[:3] == off.calls[:3] and on.calls[4] == off.calls[4]
    head = off.calls[3][:-len(DIRECT_AGGREGATOR_INSTRUCTION)]
    assert on.calls[3] == (head + AGGREGATOR_EVIDENCE_TABLE.format(table=evidence_table(example, docs)) +
                           DIRECT_AGGREGATOR_INSTRUCTION)
    assert "ACME | 2023-06-30 (day) | closePrice 110 USD" in on.calls[3]
    qwen = FakeLLM()
    qwen.checkpoint = {"family": "qwen"}
    ResearchSystems(qwen, cfg).run("multiagent", example, docs)
    assert qwen.calls[3] == off.calls[3]
    cfg["experiments"]["aggregator_evidence_table"] = cfg["experiments"]["aggregator_answers_directly"] = False

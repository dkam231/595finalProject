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


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_ROOT", raising=False)
    c = load_config()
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
    def generate(self, prompt, **kwargs):
        self.calls.append(prompt)
        answer = '{"answer":"110","explanation":"Reported close","evidence_ids":[]}'
        return {"text": answer, "parsed_answer": parse_answer(answer), "status": "ok",
                "input_tokens": 20, "output_tokens": 10, "latency_s": .01,
                "inference_latency_s": .01, "cache_hit": False, "prompt": prompt}
    def close(self):
        pass


def test_external_model_paths(cfg, tmp_path, monkeypatch):
    external = tmp_path / "external"
    external.mkdir()
    monkeypatch.setenv("MODEL_ROOT", str(external))
    loaded = load_config()
    assert loaded["paths"]["models"] == str(external)
    assert Path(load_config()["paths"]["data"]).is_absolute()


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
    with pytest.raises(ValueError, match="exceeds context"):
        server.create_chat_completion([], 10, 0.0, 542)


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


@pytest.mark.parametrize("offloaded", [32, 33])
def test_native_verifies_full_gpu_offload(cfg, tmp_path, monkeypatch, offloaded):
    from contextlib import nullcontext
    from models import LocalGGUFServer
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
                        {"status": "ok"} if path == "/health" else {"model_path": "/fake/qwen.gguf"})
    try:
        if offloaded == 33:
            server.start()
            assert server.session["gpu_layers"] == {"offloaded": 33, "total": 33}
        else:
            with pytest.raises(ValueError, match="full layer offload"):
                server.start()
        command = commands[0]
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


def test_hhem_direction(cfg, monkeypatch):
    from detectors import HHEMDetector
    monkeypatch.setattr("detectors.detector_path", lambda *args: None)
    result = HHEMDetector(cfg).score("evidence", "claim")
    assert result["status"] == "unavailable" and result["unsupported"] is None
    # A separate real-checkpoint smoke run is still needed to verify model.predict.


def test_multiagent_structure_and_aggregation(cfg):
    llm = FakeLLM()
    runner = ResearchSystems(llm, cfg)
    out = runner.run("multiagent", sample_example(), [sample_doc()])
    assert [s["role"] for s in out["specialists"]] == ["technical", "sentiment", "financial"]
    assert out["llm_calls"] == 4 and "SPECIALIST REPORTS" in llm.calls[-1]
    assert "original evidence" in llm.calls[-1] and out["status"] == "ok"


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
    tables = report(cfg, "qwen")
    assert len(tables) == 2
    assert list((Path(cfg["paths"]["artifacts"]) / "plots").glob("*.png"))

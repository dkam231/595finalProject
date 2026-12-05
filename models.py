"""Bounded local checkpoint discovery and frozen GGUF / Transformers generation."""
from __future__ import annotations

import gc
import atexit
import importlib.util
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from utils import file_hash, parse_answer, stable_hash, write_json


class RunDeadlineReached(Exception):
    """Generation stopped at a checkpoint boundary for a Slurm requeue."""


def check_run_deadline() -> None:
    deadline = os.environ.get("FINANCIAL_STOP_AT")
    if deadline and time.time() >= int(deadline):
        raise RunDeadlineReached("Reached the allocation checkpoint deadline")


def resolve_gguf_backend(cfg: dict) -> dict:
    """Choose an existing local runtime without importing a binding or loading weights.

    Auto prefers the separately compiled native executable, avoiding Python ABI
    dependencies. Explicit server/python choices fail instead of silently changing.
    """
    opts = cfg["models"]["gguf"]
    preference = opts.get("backend", "auto")
    if preference not in {"auto", "server", "python"}:
        raise ValueError("models.gguf.backend must be auto, server or python")
    configured = os.environ.get("LLAMA_SERVER") or opts.get("server_path")
    if preference != "python" and configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        if path.is_file() and os.access(path, os.X_OK):
            return {"kind": "server", "path": str(path.resolve()), "sha256": file_hash(path)}
        if preference == "server" or os.environ.get("LLAMA_SERVER"):
            raise FileNotFoundError(f"Configured native llama-server missing or not executable: {path}")
    if preference == "server":
        raise FileNotFoundError("Set models.gguf.server_path or LLAMA_SERVER to an existing executable")
    if importlib.util.find_spec("llama_cpp") is not None:
        return {"kind": "python"}
    raise ImportError("No usable GGUF runtime. Set LLAMA_SERVER to your existing CUDA llama-server, "
                      "or explicitly install compatible llama-cpp-python bindings.")


def check_gguf_runtime(cfg: dict, require_gpu: bool = False) -> dict:
    """Runtime preflight, called only when the user runs the GPU launcher."""
    info = resolve_gguf_backend(cfg)
    if info["kind"] == "server":
        result = subprocess.run([info["path"], "--list-devices"], capture_output=True,
                                text=True, timeout=30, check=False)
        diagnostic = result.stdout + result.stderr
        if result.returncode:
            raise RuntimeError(f"Native backend cannot start. Load its CUDA module (this build uses "
                               f"cuda/12.8.2). Exit {result.returncode}: {diagnostic[-2500:]}")
        if require_gpu and re.search(r"(?m)^\s*CUDA\d+\s*:", diagnostic) is None:
            raise RuntimeError(f"Native backend reports no CUDA device: {diagnostic}")
        return {**info, "devices": diagnostic.strip()}
    import llama_cpp
    if require_gpu and not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("Installed llama-cpp-python has no GPU offload; use an existing CUDA llama-server")
    return info


def output_budget(requested: int | str, prompt_tokens: int, context_size: int | None) -> int:
    remaining = context_size - prompt_tokens if context_size else None
    if requested == "auto":
        if remaining is None:
            raise ValueError("Automatic output budget requires a known context size")
        if remaining < 1:
            raise ValueError("Prompt fills the context window; reduce passage length/top_k or increase context")
        return remaining
    if not isinstance(requested, int) or isinstance(requested, bool) or requested < 1:
        raise ValueError("max_new_tokens must be a positive integer or auto")
    if remaining is not None and requested > remaining:
        raise ValueError("Prompt plus output budget exceeds context; reduce passage length/top_k or output budget")
    return requested


class LocalGGUFServer:
    """Own one short-lived localhost native process; no external inference service.

    Starts only on real generation, logs within the current run/attempt, and
    terminates its owned process on close, startup error, normal exit or SIGTERM.
    """
    def __init__(self, checkpoint: dict, cfg: dict, backend: dict):
        self.checkpoint, self.cfg, self.backend = checkpoint, cfg, backend
        self.template_kwargs = dict(cfg["models"].get("chat_template_kwargs", {}).get(checkpoint.get("family"), {}))
        self.process = self.log_stream = None
        self.endpoint = None
        self.session = {}
        self.session_path = None
        self.context_size = None
        self._old_sigterm = None
        # Explicitly bypass proxy environment variables for local-only requests.
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        if not self.endpoint:
            raise RuntimeError("Local backend is not started")
        body = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.endpoint + path, data=body,
                                         headers={"Content-Type": "application/json"})
        try:
            with self.http.open(request, timeout=timeout or self.cfg["models"]["gguf"].get("request_timeout_s", 1800)) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read(3000).decode(errors="replace")
            raise RuntimeError(f"Local backend HTTP {exc.code} on {path}: {detail}") from exc

    def start(self) -> None:
        opts = self.cfg["models"]["gguf"]
        directory = Path(os.environ.get("FINANCIAL_BACKEND_LOG_DIR") or
                         str(Path(self.cfg["paths"]["artifacts"]) / "logs/backend"))
        directory.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f"backend-{self.checkpoint.get('family', 'model')}-", suffix=".log", dir=directory)
        self.log_stream = os.fdopen(fd, "w")
        self.session_path = Path(name).with_suffix(".json")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.endpoint = f"http://127.0.0.1:{port}"
        layers = "all" if opts["n_gpu_layers"] == -1 else str(opts["n_gpu_layers"])
        command = [self.backend["path"], "--model", self.checkpoint["path"],
                   "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
                   "--ctx-size", str(opts["n_ctx"]), "--n-gpu-layers", layers,
                   "--threads", str(opts["n_threads"]), "--threads-batch", str(opts["n_threads"]),
                   "--jinja", "--no-webui", "--no-context-shift", "--reasoning-format", "none"]
        thinking = self.template_kwargs.get("enable_thinking")
        if thinking is not None:
            command += ["--reasoning", "on" if thinking else "off"]
        self.session = {"backend": self.backend, "checkpoint": self.checkpoint["path"],
                        "chat_template_kwargs": self.template_kwargs,
                        "command": command, "log": name, "status": "starting"}
        atexit.register(self.close)
        if threading.current_thread() is threading.main_thread():
            self._old_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self._terminate)
        started = time.perf_counter()
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=self.log_stream, stderr=subprocess.STDOUT,
                                            start_new_session=True)
            self.session["pid"] = self.process.pid
            write_json(self.session_path, self.session)
            deadline = started + opts.get("startup_timeout_s", 300)
            while time.perf_counter() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Native backend exited {self.process.returncode}; inspect {name}")
                try:
                    if self.request("/health", timeout=1).get("status") == "ok":
                        props = self.request("/props", timeout=2)
                        if Path(props.get("model_path", "")).resolve() != Path(self.checkpoint["path"]).resolve():
                            raise ValueError("Local port belongs to a different model; refusing inference")
                        reported_context = props.get("default_generation_settings", {}).get("n_ctx")
                        if reported_context is not None and reported_context < opts["n_ctx"]:
                            raise ValueError(f"Native backend loaded context {reported_context}, "
                                             f"below the requested {opts['n_ctx']}; inspect {name}")
                        self.context_size = opts["n_ctx"]
                        self.session["context_size"] = self.context_size
                        if self.cfg["models"].get("require_gpu", False):
                            diagnostics = Path(name).read_text(errors="replace")
                            offload = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", diagnostics)
                            if not offload or int(offload[-1][0]) != int(offload[-1][1]) or int(offload[-1][1]) == 0:
                                raise ValueError("GPU-only inference requires confirmed full layer offload; "
                                                   f"inspect {name}. No CPU fallback is permitted.")
                            self.session["gpu_layers"] = {"offloaded": int(offload[-1][0]),
                                                          "total": int(offload[-1][1])}
                        self.session.update(status="ready", load_latency_s=time.perf_counter() - started)
                        write_json(self.session_path, self.session)
                        return
                except (urllib.error.URLError, TimeoutError, RuntimeError):
                    pass  # Model loading reports HTTP 503 until ready.
                time.sleep(.25)
            raise TimeoutError(f"Native model load timed out; inspect {name}")
        except BaseException as exc:
            self.session["error"] = f"{type(exc).__name__}: {exc}"
            self.close()
            raise

    def create_chat_completion(self, messages: list[dict], max_tokens: int | str,
                               temperature: float, seed: int) -> dict:
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Owned native backend process is not running")
        template_request = {"messages": messages, "reasoning_format": "none"}
        if self.template_kwargs:
            template_request["chat_template_kwargs"] = self.template_kwargs
        prompt = self.request("/apply-template", template_request)["prompt"]
        tokens = self.request("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
        context = self.context_size or self.cfg["models"]["gguf"]["n_ctx"]
        budget = output_budget(max_tokens, len(tokens), context)
        result = self.request("/v1/chat/completions", {**template_request, "max_tokens": budget,
                              "temperature": temperature, "seed": seed, "stream": False,
                              "cache_prompt": False})
        return {**result, "output_token_budget": budget}

    def _terminate(self, signum: int, frame: object) -> None:
        self.close()
        raise SystemExit(128 + signum)

    def close(self) -> None:
        process, self.process = self.process, None
        try:
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                except ProcessLookupError:
                    process.wait(timeout=5)
        finally:
            if self.log_stream is not None:
                self.log_stream.close()
                self.log_stream = None
            if self.session_path is not None:
                self.session["status"] = "stopped"
                write_json(self.session_path, self.session)
            atexit.unregister(self.close)
            if threading.current_thread() is threading.main_thread() and self._old_sigterm is not None:
                if signal.getsignal(signal.SIGTERM) == self._terminate:
                    signal.signal(signal.SIGTERM, self._old_sigterm)
                self._old_sigterm = None


def discover_checkpoints(root: str | Path, max_depth: int = 7) -> list[dict]:
    """Never follow directory symlinks or cross mounts; skip caches and git trees."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Model root does not exist: {root}. Set MODEL_ROOT.")
    if root in [Path(x) for x in ("/", "/home", "/nfs", "/nfs/turbo", "/nfs/locker", "/dept", "/scratch", "/gpfs")] or (
            root.parent == Path("/") and root.name.startswith("sw")):
        raise ValueError("Model discovery requires a specific model directory, not a shared root")
    dev = root.stat().st_dev
    found = []
    for base, dirs, files in os.walk(root, followlinks=False):
        directory = Path(base)
        depth = len(directory.relative_to(root).parts)
        dirs[:] = [d for d in sorted(dirs) if not d.startswith(".") and d not in {"cache", "blobs"}
                   and not (directory / d).is_symlink() and (directory / d).stat().st_dev == dev
                   and depth < max_depth]
        for name in sorted(files):
            if name.lower().endswith(".gguf") and "mmproj" not in name.lower():
                found.append(describe(directory / name, "gguf"))
        if "config.json" in files and any(f.endswith((".safetensors", ".bin")) or
                                           f.endswith(".index.json") for f in files):
            found.append(describe(directory, "hf"))
    return found


def describe(path: Path, backend: str) -> dict:
    name = str(path).lower()
    role = "llm"
    if "hhem" in name or "hallucination_evaluation_model" in name:
        role = "hhem"
    elif (path.is_dir() and (path / "modules.json").exists()) or "embedding" in name:
        role = "embedding"
    family = next((x for x in ("qwen", "llama", "phi") if x in name), None)
    config = {}
    if path.is_dir() and (path / "config.json").exists():
        config = json.loads((path / "config.json").read_text())
        architectures = " ".join(config.get("architectures", [])).lower()
        if role == "llm" and "causallm" not in architectures and "conditionalgeneration" not in architectures:
            role = "unknown"
    # A metadata identity detects ordinary replacements without reading all weights.
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file())
    identity = stable_hash([(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files])
    return {"path": str(path), "backend": backend, "role": role, "family": family,
            "identity": identity, "model_type": config.get("model_type"),
            "architectures": config.get("architectures", []),
            "visual_metadata": bool(config.get("vision_config"))}


def resolve_checkpoint(cfg: dict, family: str) -> dict:
    root = Path(cfg["paths"]["models"])
    override = cfg["models"].get("checkpoints", {}).get(family)
    if override:
        path = Path(override).expanduser()
        path = path if path.is_absolute() else root / path
        if not path.exists():
            raise FileNotFoundError(f"Configured {family} checkpoint missing: {path}")
        return {**describe(path.resolve(), "gguf" if path.suffix.lower() == ".gguf" else "hf"),
                "family": family}
    candidates = [m for m in discover_checkpoints(root, cfg["models"]["discovery_depth"])
                  if m["role"] == "llm" and m["family"] == family]
    if len(candidates) != 1:
        raise ValueError(f"Expected one {family} checkpoint, found {len(candidates)}. "
                         "Set models.checkpoints explicitly. Candidates: " + str([m["path"] for m in candidates]))
    return candidates[0]


def _gpu_hardware() -> dict:
    try:
        import torch
    except ImportError:
        return {"cuda_available": None, "torch": "not installed"}
    return {
        "cuda_available": torch.cuda.is_available(),
        "gpus": [{"name": torch.cuda.get_device_name(i),
                  "free_bytes": torch.cuda.mem_get_info(i)[0],
                  "total_bytes": torch.cuda.get_device_properties(i).total_memory}
                 for i in range(torch.cuda.device_count())],
    }


def hardware() -> dict:
    """Report hardware without retaining a CUDA context in the calling process."""
    result = {"platform": platform.platform(), "cpu_count": os.cpu_count()}
    try:
        result["ram_available_bytes"] = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        result["ram_available_bytes"] = None
    # The memory query can claim an exclusive-process GPU until this probe exits.
    try:
        probe = subprocess.run(
            [sys.executable, "-c", "import json; from models import _gpu_hardware; print(json.dumps(_gpu_hardware()))"],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=30, check=True,
        )
        result.update(json.loads(probe.stdout))
    except subprocess.CalledProcessError as exc:
        result.update(cuda_available=None, gpu_probe_error=(exc.stderr or str(exc)).strip()[-1000:])
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        result.update(cuda_available=None, gpu_probe_error=str(exc))
    return result


class LocalLLM:
    def __init__(self, checkpoint: dict, cfg: dict, cache: bool = True):
        self.checkpoint, self.cfg, self.use_cache = checkpoint, cfg, cache
        self.template_kwargs = dict(cfg["models"].get("chat_template_kwargs", {}).get(checkpoint.get("family"), {}))
        self.model = self.tokenizer = None
        self.backend_info = resolve_gguf_backend(cfg) if checkpoint["backend"] == "gguf" else {"kind": "hf"}
        from importlib.metadata import PackageNotFoundError, version
        self.backend_versions = {}
        for name in ("llama-cpp-python", "torch", "transformers"):
            try:
                self.backend_versions[name] = version(name)
            except PackageNotFoundError:
                self.backend_versions[name] = None
        self.implementation = stable_hash([file_hash(Path(__file__)),
                                           file_hash(Path(__file__).with_name("utils.py"))])

    def load(self) -> None:
        if self.model is not None:
            return
        cp, settings = self.checkpoint, self.cfg["models"]
        if cp["backend"] == "gguf":
            if settings.get("require_gpu", False):
                if settings["gguf"]["n_gpu_layers"] != -1:
                    raise RuntimeError("GPU-only GGUF inference requires n_gpu_layers: -1")
                check_gguf_runtime(self.cfg, require_gpu=True)
            if self.backend_info["kind"] == "server":
                self.model = LocalGGUFServer(cp, self.cfg, self.backend_info)
                try:
                    self.model.start()
                except BaseException:
                    self.model.close()
                    self.model = None
                    raise
            else:
                if self.template_kwargs:
                    raise ValueError("Configured chat_template_kwargs require the native llama-server "
                                     "for GGUF inference; set models.gguf.backend: server.")
                from llama_cpp import Llama
                options = {key: settings["gguf"][key] for key in ("n_ctx", "n_gpu_layers", "n_threads")}
                self.model = Llama(model_path=cp["path"], **options,
                                   seed=self.cfg["project"]["seed"], verbose=False)
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            device = settings["device"]
            if settings.get("require_gpu", False) and (
                    not str(device).startswith("cuda") or not torch.cuda.is_available()):
                raise RuntimeError("GPU-only HF inference requires a CUDA device; no CPU fallback is permitted")
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            kwargs = {"local_files_only": True, "trust_remote_code": settings["trust_local_code"]}
            self.tokenizer = AutoTokenizer.from_pretrained(cp["path"], **kwargs)
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(cp["path"], torch_dtype=dtype,
                                                            **kwargs).to(device).eval()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)

    def generate(self, prompt: str, system_prompt: str | None = None,
                 max_new_tokens: int | str = 1024, temperature: float = 0.0, seed: int = 542,
                 cache_context: dict | None = None) -> dict:
        check_run_deadline()
        settings = {"max_new_tokens": max_new_tokens, "temperature": temperature, "seed": seed,
                    "chat_template_kwargs": self.template_kwargs}
        key = stable_hash({"model": self.checkpoint, "prompt": prompt, "system": system_prompt,
                           "settings": settings, "context": cache_context,
                           "loader": self.cfg["models"], "versions": self.backend_versions,
                           "implementation": self.implementation, "backend": self.backend_info})
        path = Path(self.cfg["paths"]["artifacts"]) / "cache/generations" / (key + ".json")
        if self.use_cache and path.exists():
            cached = json.loads(path.read_text())
            if cached.get("status") == "ok" and cached.get("cache_key") == key:
                return {**cached, "cache_hit": True, "served_latency_s": 0.0}
        started = time.perf_counter()
        output = {"model_identifier": self.checkpoint.get("family"),
                  "checkpoint_path": self.checkpoint["path"], "model_identity": self.checkpoint["identity"],
                  "inference_backend": self.backend_info,
                  "prompt": prompt, "system_prompt": system_prompt, "settings": settings,
                  "cache_key": key, "cache_hit": False}
        try:
            self.load()
            check_run_deadline()
            messages = ([{"role": "system", "content": system_prompt}] if system_prompt else [])
            messages.append({"role": "user", "content": prompt})
            inference_started = time.perf_counter()
            if self.checkpoint["backend"] == "gguf":
                # The Python binding resolves None against its own rendered chat prompt.
                request_budget = (None if max_new_tokens == "auto" and self.backend_info["kind"] == "python"
                                  else max_new_tokens)
                result = self.model.create_chat_completion(messages=messages, max_tokens=request_budget,
                                                           temperature=temperature, seed=seed)
                text = result["choices"][0]["message"]["content"] or ""
                input_tokens = result["usage"]["prompt_tokens"]
                output_tokens = result["usage"]["completion_tokens"]
                finish = result["choices"][0].get("finish_reason")
                budget = result.get("output_token_budget", request_budget)
                if budget is None:
                    budget = output_budget("auto", input_tokens, self.model.n_ctx())
                reasoning = result["choices"][0]["message"].get("reasoning_content")
                if not text and reasoning:
                    text = "<think>" + reasoning  # Reasoning-only output is not a final answer.
            else:
                import torch
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                torch.use_deterministic_algorithms(True, warn_only=True)
                text_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                                 add_generation_prompt=True,
                                                                 **self.template_kwargs)
                batch = self.tokenizer(text_prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
                input_tokens = batch["input_ids"].shape[1]
                context = getattr(self.model.config, "max_position_embeddings", None)
                budget = output_budget(max_new_tokens, input_tokens, context)
                opts = {"max_new_tokens": budget, "do_sample": temperature > 0,
                        "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id}
                if temperature > 0:
                    opts["temperature"] = temperature
                with torch.inference_mode():
                    ids = self.model.generate(**batch, **opts)[0, input_tokens:]
                text, output_tokens = self.tokenizer.decode(ids, skip_special_tokens=True), len(ids)
                finish = "length" if output_tokens == budget else "stop"
            output.update(text=text, parsed_answer=parse_answer(text), input_tokens=input_tokens,
                          output_tokens=output_tokens, output_token_budget=budget, finish_reason=finish, status="ok",
                          inference_latency_s=time.perf_counter() - inference_started)
        except RunDeadlineReached:
            raise
        except Exception as exc:
            output.update(text="", parsed_answer=parse_answer(""), input_tokens=None,
                          output_tokens=None, status="error", error=f"{type(exc).__name__}: {exc}")
        output["latency_s"] = time.perf_counter() - started
        output["served_latency_s"] = output["latency_s"]
        if output["status"] == "ok" and self.use_cache:
            write_json(path, output)
        return output

    def close(self) -> None:
        if self.checkpoint["backend"] == "gguf" and self.model is not None:
            self.model.close()
        self.model = self.tokenizer = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

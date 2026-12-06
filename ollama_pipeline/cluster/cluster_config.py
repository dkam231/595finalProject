"""
Copy a baseline run's config.yaml for this machine: only paths change.

The baseline run's config snapshot (artifacts/runs/run_NNNN/config.yaml) holds the paths of
the machine it ran on. This writes a copy where only these entries change:

    paths.models                       --models-root
    models.checkpoints.<family>        --checkpoint family=file   (repeatable)
    models.gguf.server_path            --server
    paths.artifacts                    --artifacts   (llama-server logs go here)

Everything that affects generation (n_ctx, n_gpu_layers, chat_template_kwargs, generation,
seed) is copied unchanged and printed, so it can be checked against the baseline.

    python cluster/cluster_config.py run_0007/config.yaml --out cluster/run_config.cluster.yaml \\
        --models-root ~/gguf --server ~/.local/src/llama.cpp-b9148/build-a40/bin/llama-server \\
        --checkpoint qwen=qwen/Qwen3.5-4B-Q4_K_M.gguf --checkpoint phi=... --checkpoint llama=...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def absolute(value: str) -> str:
    return str(Path(value).expanduser().resolve())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", help="the baseline run's config.yaml")
    parser.add_argument("--out", required=True, help="where to write the copy")
    parser.add_argument("--models-root", required=True, help="folder holding the GGUF files")
    parser.add_argument("--server", required=True, help="llama-server executable")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="FAMILY=FILE",
                        help="GGUF file of one family, relative to --models-root or absolute")
    parser.add_argument("--artifacts", default="outputs/external/artifacts",
                        help="folder for llama-server logs (default: %(default)s)")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.snapshot).read_text(encoding="utf-8"))
    models_root = Path(absolute(args.models_root))
    cfg["paths"]["models"] = str(models_root)
    cfg["paths"]["artifacts"] = absolute(args.artifacts)
    server = Path(absolute(args.server))
    if not server.is_file():
        raise SystemExit(f"llama-server not found: {server}")
    cfg["models"]["gguf"]["server_path"] = str(server)

    checkpoints = {}
    for item in args.checkpoint:
        family, sep, file = item.partition("=")
        if not sep or family not in {"qwen", "phi", "llama"}:
            raise SystemExit(f"--checkpoint must look like qwen=path/to/file.gguf, got {item!r}")
        path = Path(file).expanduser()
        full = path if path.is_absolute() else models_root / path
        if not full.is_file():
            raise SystemExit(f"{family} checkpoint not found: {full}")
        checkpoints[family] = str(full.resolve())
    cfg["models"]["checkpoints"] = {**(cfg["models"].get("checkpoints") or {}), **checkpoints}
    for family in cfg["models"].get("enabled", []):
        p = cfg["models"]["checkpoints"].get(family)
        if p is None:
            print(f"warning: no checkpoint for {family}; the root code will search {models_root}")
        elif not (Path(p) if Path(p).is_absolute() else models_root / p).is_file():
            print(f"warning: {family} checkpoint not found: {p}; pass --checkpoint {family}=...")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    gguf = cfg["models"]["gguf"]
    print(f"wrote {out}")
    print(json.dumps({
        "checkpoints": cfg["models"]["checkpoints"],
        "server_path": gguf["server_path"],
        "unchanged (check against the baseline)": {
            "n_ctx": gguf.get("n_ctx"), "n_gpu_layers": gguf.get("n_gpu_layers"),
            "backend": gguf.get("backend"),
            "chat_template_kwargs": cfg["models"].get("chat_template_kwargs"),
            "generation": cfg.get("generation"), "seed": cfg.get("project", {}).get("seed"),
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

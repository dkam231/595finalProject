"""
Does the root code's LocalLLM run on this machine? Starts llama-server through team_llm.py,
generates twice with temperature 0, checks that both answers are identical and that the
server is stopped afterwards.

    python tests/check_team_llm.py                         # configs/local_test.yaml, family qwen
    python tests/check_team_llm.py --config PATH --family phi
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from team_llm import TeamGenerator          # noqa: E402

SYSTEM_PROMPT = ("You answer financial benchmark questions using only supplied evidence. If information is "
                 "missing say insufficient evidence. Return a JSON object with keys answer, explanation "
                 "and evidence_ids.")
PROMPT = ("QUESTION METADATA\n{\"question\": \"How did ACME's net income change from Q2 2022 to Q4 2022?\"}\n"
          "EVIDENCE\n[financial-1] company=ACME date=2022-06-30 type=financial\nnetIncome = 683000000 USD\n\n"
          "[financial-2] company=ACME date=2022-12-31 type=financial\nnetIncome = 734000000 USD\n"
          "Return the final JSON answer.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "configs" / "local_test.yaml"))
    parser.add_argument("--family", default="qwen")
    args = parser.parse_args()
    ok = True

    gen = TeamGenerator(args.config, args.family)
    server = gen.cfg["models"]["gguf"].get("server_path")
    version = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=30)
    print("llama-server:", (version.stdout + version.stderr).strip().splitlines()[-2:])
    print("model:", gen.identity())

    settings = {"max_new_tokens": gen.cfg["generation"]["max_new_tokens"], "temperature": 0.0, "seed": 542}
    started = time.perf_counter()
    first = gen.generate(PROMPT, SYSTEM_PROMPT, settings)
    print(f"\n1st call ({time.perf_counter() - started:.1f}s incl. server start): status={first['status']}"
          f"{' error=' + first.get('error', '') if first['status'] != 'ok' else ''}")
    if first["status"] != "ok":
        log = gen.llm.model.session.get("log") if gen.llm.model else None
        print("server log:", log)
        gen.close()
        return 1
    second = gen.generate(PROMPT, SYSTEM_PROMPT, settings)
    session = gen.llm.model.session
    process = gen.llm.model.process
    print("text:", first["text"][:300])
    print("parsed:", json.dumps(first["parsed_answer"])[:200])
    print(f"tokens in/out: {first['input_tokens']}/{first['output_tokens']}, finish: {first['finish_reason']}, "
          f"output budget: {first.get('output_token_budget')}")
    print("GPU layers:", session.get("gpu_layers"), "| context:", session.get("context_size"),
          "| server log:", session.get("log"))

    same = first["text"] == second["text"]
    ok &= same and first["parsed_answer"].get("parse_status") == "json"
    print(f"\nsame answer twice (temperature 0): {same}")
    print(f"answer is JSON: {first['parsed_answer'].get('parse_status') == 'json'}")

    gen.close()
    time.sleep(1)
    stopped = process.poll() is not None
    ok &= stopped
    print(f"llama-server stopped after close(): {stopped}")
    print("\nALL OK" if ok else "\nSOMETHING FAILED (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

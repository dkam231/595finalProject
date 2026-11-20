import time
import ollama

MODELS = ["qwen3.5:4b", "phi4-mini:3.8b", "llama3.2:3b"]
THINKING_MODELS = {"qwen3.5:4b", "qwen3.5:9b"}
OPTIONS = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 42, "num_ctx": 20480,
           "num_predict": 1024}   # num_predict: max answer tokens; matches prompts.OUTPUT_RESERVE_TOKENS # fits prompts up to 60,000 chars (make_subset.py); 32768 pushed phi4-mini partly onto the CPU

def generate(model: str, prompt: str, options: dict | None = None,
             schema: dict | None = None) -> dict:
    """schema: optional JSON schema; Ollama then constrains the output to it (answer_format.py)."""
    kwargs = {"think": False} if model in THINKING_MODELS else {}
    if schema is not None:
        kwargs["format"] = schema
    start = time.perf_counter()
    resp = ollama.chat(model=model,
                       messages=[{"role": "user", "content": prompt}],
                       options={**OPTIONS, **(options or {})}, **kwargs)
    return {
        "model": model,
        "answer": resp.message.content,
        "latency_s": round(time.perf_counter() - start, 3),
        "prompt_tokens": resp.prompt_eval_count,
        "output_tokens": resp.eval_count,
    }

if __name__ == "__main__":
    for m in MODELS:
        print(generate(m, "In one sentence, what is a stock split?"))
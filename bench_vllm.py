"""Optional: throughput of the merged LoRA model under vLLM (run: python train.py --mode lora --out runs/lora --merge)."""
import argparse
import json
import os
import time
from common import dir_size_mb, setup_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_path", nargs="?", default="runs/lora/merged")
    ap.add_argument("--optional", action="store_true",
                    help="Record skipped/failed status to results/bench_vllm.json and exit 0 if vLLM is unavailable or incompatible.")
    a = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    logger = setup_logger("bench_vllm", "results/logs/bench_vllm.log")

    try:
        from datasets import load_dataset
        from vllm import LLM, SamplingParams
        from common import build_prompt
    except Exception as exc:
        r = {"status": "skipped", "model": a.model_path, "reason": f"Import failed: {exc}"}
        with open("results/bench_vllm.json", "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=2)
        logger.warning("Skipping vLLM benchmark: %s", exc)
        print(r)
        if a.optional:
            return
        raise SystemExit(1)

    if not os.path.exists(a.model_path):
        r = {"status": "skipped", "model": a.model_path, "reason": f"Merged model path not found: {a.model_path}"}
        with open("results/bench_vllm.json", "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=2)
        logger.warning("Skipping vLLM benchmark: %s", r["reason"])
        print(r)
        if a.optional:
            return
        raise SystemExit(1)

    try:
        ps = [build_prompt(e) for e in load_dataset("google-research-datasets/mbpp", "full")["test"].select(range(128))]
        llm = LLM(a.model_path, dtype="float16", gpu_memory_utilization=0.6, max_model_len=2048, seed=0)
        sp = SamplingParams(temperature=0, max_tokens=128, min_tokens=128)
        llm.generate(ps[:4], sp)
        t = time.perf_counter()
        out = llm.generate(ps, sp)
        dt = time.perf_counter() - t
        n = sum(len(o.outputs[0].token_ids) for o in out)
        r = {
            "status": "ok",
            "model": a.model_path,
            "model_size_mb": dir_size_mb(a.model_path),
            "requests": len(ps),
            "total_tokens": n,
            "elapsed_s": round(dt, 3),
            "tok_per_s": round(n / dt, 1),
        }
        with open("results/bench_vllm.json", "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=2)
        logger.info("vLLM benchmark complete: %s", r)
        print(r)
    except Exception as exc:
        r = {"status": "failed", "model": a.model_path, "reason": str(exc)}
        with open("results/bench_vllm.json", "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=2)
        logger.error("vLLM benchmark failed: %s", exc)
        print(r)
        if a.optional:
            return
        raise


if __name__ == "__main__":
    main()

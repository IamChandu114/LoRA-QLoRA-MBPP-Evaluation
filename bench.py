"""Inference benchmark (HF generate): batch-1 latency, batch-16 throughput, weight and peak GPU memory."""
import argparse
import json
import os
import statistics as st
import time
import torch
from datasets import load_dataset
from common import build_prompt, dir_size_mb, load_model, setup_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--adapter")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--new", type=int, default=128)
    a = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    logger = setup_logger(f"bench.{a.name}", f"results/logs/bench_{a.name}.log")

    prompts = [build_prompt(e) for e in load_dataset("google-research-datasets/mbpp", "full")["test"].select(range(a.n))]
    torch.cuda.empty_cache()
    tok, m = load_model(a.model, a.adapter, a.load_4bit)
    weights_gb = torch.cuda.memory_allocated() / 2**30

    def gen(ps):
        x = tok(ps, return_tensors="pt", padding=True).to(m.device)
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            o = m.generate(
                **x,
                max_new_tokens=a.new,
                min_new_tokens=a.new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        torch.cuda.synchronize()
        return time.perf_counter() - t, (o.shape[1] - x["input_ids"].shape[1]) * len(ps)

    gen(prompts[:2])
    torch.cuda.reset_peak_memory_stats()
    lat = [gen([p])[0] for p in prompts]
    tps = []
    for s in range(0, a.n, 16):
        dt, nt = gen(prompts[s:s + 16])
        tps.append(nt / dt)

    p95_idx = max(0, min(len(lat) - 1, int(0.95 * len(lat)) - 1))
    r = {
        "name": a.name,
        "model": a.model,
        "adapter": a.adapter,
        "load_4bit": a.load_4bit,
        "dtype": "4bit-nf4" if a.load_4bit else "fp16",
        "adapter_size_mb": dir_size_mb(a.adapter) if a.adapter else None,
        "weights_gb": round(weights_gb, 3),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "bs1_latency_s_median": round(st.median(lat), 3),
        "bs1_latency_s_mean": round(st.mean(lat), 3),
        "bs1_latency_s_p95": round(sorted(lat)[p95_idx], 3),
        "bs1_tok_per_s": round(a.new / st.median(lat), 1),
        "bs16_tok_per_s": round(st.median(tps), 1),
        "new_tokens": a.new,
        "n_prompts": a.n,
        "gpu": torch.cuda.get_device_name(0),
    }
    with open(f"results/bench_{a.name}.json", "w", encoding="utf-8") as fh:
        json.dump(r, fh, indent=2)
    logger.info("Benchmark %s: %s", a.name, r)
    print(r)


if __name__ == "__main__":
    main()

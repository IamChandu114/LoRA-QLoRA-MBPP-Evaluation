"""Greedy pass@1 on MBPP test (500 problems): zero-shot, same prompt for every model. Saves per-problem 0/1 vector."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
import torch
from datasets import load_dataset
from common import build_prompt, extract_code, load_model, setup_logger, verify_splits
from executor import run_tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--adapter")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    logger = setup_logger(f"eval.{a.name}", f"results/logs/eval_{a.name}.log")

    ds = load_dataset("google-research-datasets/mbpp", "full")
    verify_splits(ds)
    test = ds["test"]
    if a.n:
        test = test.select(range(a.n))

    logger.info("Evaluating name=%s model=%s adapter=%s load_4bit=%s n=%d bs=%d",
                a.name, a.model, a.adapter, a.load_4bit, len(test), a.bs)
    tok, model = load_model(a.model, a.adapter, a.load_4bit)

    prompts = [build_prompt(e) for e in test]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    gens = [None] * len(prompts)

    t0 = time.perf_counter()
    for s in range(0, len(order), a.bs):
        idx = order[s:s + a.bs]
        x = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **x,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for i, o in zip(idx, out):
            gens[i] = tok.decode(o[x["input_ids"].shape[1]:], skip_special_tokens=True)
    gen_seconds = time.perf_counter() - t0

    codes = [extract_code(g) for g in gens]
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda p: int(run_tests(p[0], p[1]["test_list"], p[1]["test_setup_code"])), zip(codes, test)))

    passed = sum(ok)
    pass_at_1 = passed / len(ok)
    payload = {
        "name": a.name,
        "model": a.model,
        "adapter": a.adapter,
        "load_4bit": a.load_4bit,
        "max_new_tokens": 256,
        "do_sample": False,
        "num_total": len(ok),
        "num_passed": passed,
        "pass_at_1": round(pass_at_1, 4),
        "eval_gen_seconds": round(gen_seconds, 2),
        "task_ids": [e["task_id"] for e in test],
        "pass": ok,
    }
    with open(f"results/pass_{a.name}.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(f"results/gen_{a.name}.json", "w", encoding="utf-8") as fh:
        json.dump([{"task_id": e["task_id"], "gen": g, "code": c, "passed": p}
                   for e, g, c, p in zip(test, gens, codes, ok)], fh, indent=2)

    logger.info("%s pass@1 = %.4f (%d/%d) in %.1fs", a.name, pass_at_1, passed, len(ok), gen_seconds)
    print(a.name, "pass@1 =", pass_at_1, f"({passed}/{len(ok)})")


if __name__ == "__main__":
    main()

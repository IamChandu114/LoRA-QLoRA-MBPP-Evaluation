"""python compare.py base lora qlora -> results/results.json + results/results.md (first name is the baseline)."""
import json
import os
import sys
from stats import bootstrap_ci, mcnemar_exact, paired_diff


def compare_models(names, results_dir="results"):
    if len(names) < 2:
        raise ValueError("Provide at least two model names: baseline and one or more fine-tuned models.")
    P = {}
    for n in names:
        with open(os.path.join(results_dir, f"pass_{n}.json"), encoding="utf-8") as fh:
            P[n] = json.load(fh)
    base = names[0]
    if not P[base]["task_ids"]:
        raise ValueError("Empty task_ids in baseline results.")
    if not all(P[n]["task_ids"] == P[base]["task_ids"] for n in names):
        raise ValueError("Task IDs do not match across compared models; paired comparison would be invalid.")

    rows = {}
    md = [
        "| model | passed | pass@1 | 95% CI | Δ vs base | Δ 95% CI | McNemar p | only-base / only-model |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in names:
        vec = P[n]["pass"]
        m, ci = bootstrap_ci(vec)
        passed_str = f"{sum(vec)}/{len(vec)}"
        if n == base:
            rows[n] = {"passed": int(sum(vec)), "total": len(vec), "pass@1": m, "ci": ci}
            md.append(f"| {n} | {passed_str} | {m:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | | | | |")
            continue
        d, dci = paired_diff(P[base]["pass"], vec)
        a, b, p = mcnemar_exact(P[base]["pass"], vec)
        rows[n] = {
            "passed": int(sum(vec)),
            "total": len(vec),
            "pass@1": m,
            "ci": ci,
            "delta": d,
            "delta_ci": dci,
            "mcnemar_p": p,
            "only_base": a,
            "only_model": b,
        }
        md.append(
            f"| {n} | {passed_str} | {m:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | "
            f"{d:+.3f} | [{dci[0]:+.3f}, {dci[1]:+.3f}] | {p:.4f} | {a} / {b} |"
        )

    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    md_text = "\n".join(md) + "\n"
    with open(os.path.join(results_dir, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(md_text)
    return rows, md_text


if __name__ == "__main__":
    _, table = compare_models(sys.argv[1:])
    print(table)

"""Generate verified plots from experiment outputs in results/ and runs/."""
import argparse
import glob
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def plot_pass_at_1(results_dir, plots_dir):
    data = _load_json(os.path.join(results_dir, "results.json"))
    if not data:
        return None
    names = list(data.keys())
    vals = [data[n]["pass@1"] * 100 for n in names]
    err_low = [(data[n]["pass@1"] - data[n]["ci"][0]) * 100 for n in names]
    err_high = [(data[n]["ci"][1] - data[n]["pass@1"]) * 100 for n in names]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"][:len(names)]
    bars = ax.bar(names, vals, yerr=[err_low, err_high], capsize=6, color=colors, edgecolor="#222222")
    ax.set_ylabel("pass@1 (%)")
    ax.set_title("MBPP Test Set pass@1 (95% Bootstrap CI)")
    ax.set_ylim(0, max(max(vals) + max(err_high) + 10, 15))
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for idx, (bar, n) in enumerate(zip(bars, names)):
        row = data[n]
        label = f"{row['pass@1']*100:.1f}%"
        if "delta" in row:
            label += f"\n(Δ {row['delta']*100:+.1f}pp, p={row['mcnemar_p']:.3f})"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + err_high[idx] + 1.2,
                label, ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out = os.path.join(plots_dir, "pass_at_1_comparison.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_inference_benchmarks(results_dir, plots_dir):
    bench_files = sorted(glob.glob(os.path.join(results_dir, "bench_*.json")))
    benches = []
    for p in bench_files:
        if os.path.basename(p) == "bench_vllm.json":
            continue
        d = _load_json(p)
        if d and "weights_gb" in d:
            benches.append(d)
    if not benches:
        return None

    names = [b["name"] for b in benches]
    weights = [b["weights_gb"] for b in benches]
    peaks = [b["peak_gb"] for b in benches]
    med_lat = [b["bs1_latency_s_median"] for b in benches]
    p95_lat = [b["bs1_latency_s_p95"] for b in benches]
    bs16_tps = [b["bs16_tok_per_s"] for b in benches]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = range(len(names))
    w = 0.36

    axes[0].bar([i - w / 2 for i in x], weights, width=w, label="Weights GB", color="#4c78a8")
    axes[0].bar([i + w / 2 for i in x], peaks, width=w, label="Peak GB", color="#e45756")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[0].set_ylabel("GPU Memory (GiB)")
    axes[0].set_title("GPU Memory Footprint")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar([i - w / 2 for i in x], med_lat, width=w, label="Median (s)", color="#72b7b2")
    axes[1].bar([i + w / 2 for i in x], p95_lat, width=w, label="p95 (s)", color="#f58518")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].set_ylabel("Latency (s / 128 tok)")
    axes[1].set_title("Batch-1 Inference Latency")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].bar(list(x), bs16_tps, color="#54a24b")
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels(names, rotation=20, ha="right")
    axes[2].set_ylabel("Tokens / sec")
    axes[2].set_title("Batch-16 Throughput (HF)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out = os.path.join(plots_dir, "inference_efficiency.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_training_curves(runs_dir, plots_dir):
    meta_files = sorted(glob.glob(os.path.join(runs_dir, "*", "train_meta.json")))
    metas = []
    for p in meta_files:
        d = _load_json(p)
        if d and d.get("log_history"):
            metas.append(d)
    if not metas:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in metas:
        label = m.get("mode", "run")
        hist = m["log_history"]
        tr_steps = [e["step"] for e in hist if "loss" in e]
        tr_loss = [e["loss"] for e in hist if "loss" in e]
        ev_epochs = [e["epoch"] for e in hist if "eval_loss" in e]
        ev_loss = [e["eval_loss"] for e in hist if "eval_loss" in e]
        if tr_steps:
            axes[0].plot(tr_steps, tr_loss, marker="o", markersize=3, label=label)
        if ev_epochs:
            axes[1].plot(ev_epochs, ev_loss, marker="s", markersize=5, label=label)

    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title("Training Loss (Prompt-Masked)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Loss")
    axes[1].set_title("Validation Eval Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    out = os.path.join(plots_dir, "training_curves.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def generate_all_plots(results_dir="results", runs_dir="runs"):
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    generated = []
    for fn, args in (
        (plot_pass_at_1, (results_dir, plots_dir)),
        (plot_inference_benchmarks, (results_dir, plots_dir)),
        (plot_training_curves, (runs_dir, plots_dir)),
    ):
        out = fn(*args)
        if out:
            generated.append(out)
    return generated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--runs-dir", default="runs")
    a = ap.parse_args()
    generated = generate_all_plots(a.results_dir, a.runs_dir)
    print("Generated plots:", generated)


if __name__ == "__main__":
    main()

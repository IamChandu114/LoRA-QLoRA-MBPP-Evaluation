# LoRA vs. QLoRA Evaluation on MBPP (`Qwen2.5-0.5B`)

An empirical evaluation and inference-efficiency study comparing **zero-shot base**, **fp16 LoRA**, and **4-bit NF4 QLoRA** fine-tuning of `Qwen/Qwen2.5-0.5B` on the **MBPP** Python code-generation benchmark.

> **Status:** All code, data-leakage checks, plotting, Colab T4 notebook, and CPU unit tests (`12 passed`) are validated. **GPU training/benchmark runs have not yet been executed** (local environment is CPU-only); run [colab_run.ipynb](colab_run.ipynb) or `bash run_all.sh` on a Google Colab T4 GPU to generate verified GPU metrics without fabricating results.

---

## Methodology

- **Model:** `Qwen/Qwen2.5-0.5B` (base causal LM).
- **Dataset & Leakage Prevention:** MBPP (`google-research-datasets/mbpp`, config `full`):
  - `train` (374 problems): supervised fine-tuning.
  - `validation` (90 problems): validation loss monitoring only.
  - `test` (500 problems): held-out evaluation run **once** per model.
  - `verify_data.py` (and `verify_splits()` in `common.py`) verifies exact split counts, unique `task_id`s, zero `task_id` overlap across splits, and zero exact `(text, code)` duplicate leakage into `test`.
- **Fine-Tuning (`train.py`):**
  - **LoRA:** `r=16`, `alpha=32`, dropout `0.05`, targeting all attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Base weights in `fp16`; trainable LoRA adapter parameters cast to `fp32` (`cast_trainable_to_fp32`) for stable PyTorch AMP `GradScaler` (`fp16=True`) mixed-precision training. Optionally merged via `--merge` into `runs/lora/merged`.
  - **QLoRA:** 4-bit NF4 base quantization with double quantization and `fp16` compute (`BitsAndBytesConfig` + `prepare_model_for_kbit_training`), same LoRA rank/targets and `fp32` trainable adapter weights.
  - **Shared hyperparameters:** Fixed seed (`20261211`), 3 epochs, micro-batch 4 × grad accum 4 (effective batch 16), cosine LR `2e-4`, warmup `0.03`, `max_len=768`, **prompt tokens masked out of cross-entropy loss (`labels=-100`)**.
- **Evaluation (`eval.py`, `executor.py`, `compare.py`, `stats.py`):**
  - Identical zero-shot prompt (`PROMPT` in `common.py`) across `base`, `lora`, and `qlora`.
  - Greedy decoding (`do_sample=False`, `max_new_tokens=256`).
  - Candidate solutions extracted via `extract_code()` and executed against MBPP `test_list` + `test_setup_code` in an isolated subprocess with a **10 s timeout**.
  - Statistical validation: `pass@1` with 95% bootstrap CI (10,000 resamples), **paired** bootstrap CI of `Δ vs base`, and exact two-sided McNemar test on discordant problem pairs (`only-base / only-model`).
- **Inference Benchmarking (`bench.py`, `bench_vllm.py`, `plot_results.py`):**
  - HF `generate` (fixed `128` new tokens, `do_sample=False`) for `base_fp16`, `base_4bit`, `lora_fp16`, and `qlora_4bit`: measures weight VRAM (`weights_gb`), peak VRAM (`peak_gb`), batch-1 latency (median, mean, p95 over 32 prompts), batch-1 throughput (`tok/s`), and batch-16 throughput (`tok/s`).
  - Optional `vLLM` throughput benchmark (`bench_vllm.py --optional`) on `runs/lora/merged` (128 prompts); gracefully records `skipped` or `failed` in `results/bench_vllm.json` if `vllm` is absent or incompatible without halting `run_all.sh`.

---

## Repository Structure

| File | Purpose |
|---|---|
| `common.py` | Prompt template, prompt-masked tokenization (`encode`), `extract_code`, `cast_trainable_to_fp32`, `verify_splits`, logging, model loader |
| `verify_data.py` | Standalone MBPP split & leakage audit (`results/data_audit.json`) |
| `train.py` | LoRA and QLoRA fine-tuning, peak VRAM & parameter tracking (`runs/<mode>/train_meta.json`) |
| `eval.py` | Batched greedy generation and subprocess test execution (`results/pass_<name>.json`, `results/gen_<name>.json`) |
| `executor.py` | Timeout-protected subprocess Python assert runner |
| `compare.py` | Paired bootstrap CIs and exact McNemar test (`results/results.json`, `results/results.md`) |
| `stats.py` | Bootstrap CI, paired difference CI, and exact McNemar test implementations |
| `bench.py` | HF `generate` GPU memory, latency, and throughput profiler (`results/bench_<name>.json`) |
| `bench_vllm.py` | Optional vLLM throughput benchmark on merged LoRA weights (`results/bench_vllm.json`) |
| `plot_results.py` | Generates comparison, efficiency, and training-loss plots (`results/plots/*.png`) |
| `run_all.sh` | End-to-end automated pipeline with structured logging (`results/logs/run_all.log`) |
| `colab_run.ipynb` | One-click Google Colab T4 notebook that runs the pipeline and packages artifacts |
| `tests/test_core.py` | CPU-compatible unit tests (`pytest -q`) |

---

## Setup & Reproducibility

### Option A: Google Colab T4 GPU (Recommended)

1. Open [colab_run.ipynb](colab_run.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run all cells in order. The notebook verifies CUDA/T4 availability, clones this repo, installs `requirements.txt`, runs `pytest -q`, executes `bash run_all.sh`, displays all tables/plots, and zips lightweight outputs into `artifacts_colab.zip` for download.

### Option B: Linux / Colab Terminal

```bash
git clone https://github.com/IamChandu114/LoRA-QLoRA-MBPP-Evaluation.git
cd LoRA-QLoRA-MBPP-Evaluation
pip install -r requirements.txt
pytest -q          # CPU-only unit tests
bash run_all.sh    # Full GPU pipeline (~45-60 min on T4)
```

---

## Expected Outputs & Downloading Artifacts

After `bash run_all.sh` completes on a T4 GPU, the following verified artifacts are generated (and git-ignored by `.gitignore` so model weights and local run outputs are never accidentally committed):

- **Data & Evaluation:**
  - `results/data_audit.json` — split counts and overlap/leakage check results
  - `results/pass_{base,lora,qlora}.json` — per-problem `0/1` pass vectors, `task_ids`, runtime
  - `results/gen_{base,lora,qlora}.json` — raw generations and extracted code
  - `results/results.json` & `results/results.md` — `pass@1`, 95% CIs, paired deltas, McNemar p-values
- **Training Metadata & Logs:**
  - `runs/lora/train_meta.json` & `runs/lora/train.log`
  - `runs/qlora/train_meta.json` & `runs/qlora/train.log`
  - `results/logs/run_all.log` and per-stage logs under `results/logs/`
- **Inference Benchmarks & Plots:**
  - `results/bench_{base_fp16,base_4bit,lora_fp16,qlora_4bit}.json`
  - `results/bench_vllm.json` (status `ok`, `skipped`, or `failed`)
  - `results/plots/pass_at_1_comparison.png`, `results/plots/inference_efficiency.png`, `results/plots/training_curves.png`

To download all lightweight artifacts from Google Colab without downloading multi-gigabyte model weights:

```bash
zip -r artifacts_colab.zip results/ runs/*/train_meta.json runs/*/train.log
```

Then run `from google.colab import files; files.download("artifacts_colab.zip")` (included in cell 7 of `colab_run.ipynb`).

---

## Results

_Pending GPU execution on Google Colab T4._

No synthetic or estimated numbers are reported here. Once `bash run_all.sh` has been executed on a Colab T4 GPU, populate this section directly from `results/results.md`, `results/bench_*.json`, `results/bench_vllm.json`, and `runs/*/train_meta.json` (and report any null or failed runs honestly).

---

## Limitations

- **Format learning vs. capability:** Comparing a zero-shot base model against fine-tuned models partly reflects prompt/output formatting adaptation, not purely algorithmic capability; 374 training problems is a small fine-tuning set.
- **Statistical power & single seed:** Evaluation uses one model (`0.5B`), one seed (`20261211`), and 500 test problems, which limits statistical power for small `pass@1` deltas.
- **Potential pretraining overlap:** MBPP is a public benchmark and may overlap with the base model's pretraining corpus.
- **Hardware-specific inference numbers:** Latency and VRAM depend on the specific GPU (e.g., Colab T4) and HF `generate` overhead; 4-bit `bitsandbytes` dequantization can be slower than `fp16` at small batch sizes on a 0.5B model.
- **Untrusted code execution:** `executor.py` isolates execution only via a subprocess and 10 s timeout; always run inside a sandboxed environment (Colab/container).

# LoRA vs. QLoRA Fine-Tuning & Inference-Efficiency Study on MBPP (`Qwen2.5-0.5B`)

An empirical evaluation and systems-benchmarking study comparing **zero-shot base**, **fp16 LoRA**, and **4-bit NF4 QLoRA** fine-tuning of [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B) on the **MBPP** (*Mostly Basic Programming Problems*) Python code-generation benchmark.

The repository is engineered for strict experimental hygiene: prompt-masked causal-LM training loss, automated dataset split & leakage auditing, identical zero-shot greedy decoding across models, timeout-isolated subprocess code execution, paired bootstrap & exact McNemar significance testing, and Hugging Face / optional vLLM inference-efficiency profiling.

> **Current Experiment Status:** Baseline evaluation (`154 / 500 = 30.8%` pass@1 on NVIDIA Tesla T4), dataset leakage audit, and unit tests are **completed and verified**. LoRA fine-tuning, QLoRA fine-tuning, fine-tuned pass@1 evaluations, HF inference benchmarks, optional vLLM throughput, and plots are **pending Colab T4 completion** after resolving a `transformers` v5.2+ `warmup_ratio` compatibility error in [`train.py`](train.py). No pending metrics are fabricated or estimated below.

---

## 1. Project Overview

Parameter-efficient fine-tuning (PEFT) methods such as **LoRA** and **QLoRA** are widely used to adapt small language models under tight VRAM budgets, yet two practical questions are often evaluated inconsistently:

1. **Statistical Capability vs. Noise:** On a small 0.5B base model fine-tuned on only 374 MBPP problems, is any pass@1 gain over zero-shot base statistically distinguishable from zero under paired significance testing (paired bootstrap CI and exact McNemar test)?
2. **4-Bit Quantization Trade-off at 0.5B Scale:** How much GPU VRAM does 4-bit NF4 quantization save during training and inference, and what latency/throughput penalty (if any) does `bitsandbytes` dequantization introduce relative to `fp16` on a Tesla T4 GPU?

### Experiment Execution Tracker

| Stage | Status | Source of Truth / Notes |
|---|---|---|
| CPU Unit Tests (`pytest -q`) | **Completed** | **12/12 passed** locally after latest fix (`11/11 passed` on prior Colab run) |
| MBPP Split & Leakage Audit ([`verify_data.py`](verify_data.py)) | **Completed** | Audited 374 / 90 / 500 splits; 0 `task_id` overlaps; 3 text overlaps; 1 exact `(text, code)` duplicate |
| Zero-Shot Baseline Eval (`base`) | **Completed** | **154 / 500 passed (30.8% pass@1)** in `285.5s` on NVIDIA Tesla T4 (`14.56 GB` VRAM) |
| LoRA Training & Merge (`runs/lora`) | **Pending** | Initial Colab run failed on `transformers` v5.2+ `warmup_ratio` removal; **fixed** via [`build_training_args()`](common.py) |
| QLoRA Training (`runs/qlora`) | **Pending** | Awaits Colab T4 re-run after pulling `train.py` fix |
| LoRA & QLoRA MBPP Test Evals | **Pending** | Awaits trained adapters (`runs/lora`, `runs/qlora`) |
| Paired Statistical Comparison ([`compare.py`](compare.py)) | **Pending** | Awaits `results/pass_{base,lora,qlora}.json` |
| HF Inference Benchmarks ([`bench.py`](bench.py)) | **Pending** | `base_fp16`, `base_4bit`, `lora_fp16`, `qlora_4bit` await Colab T4 run |
| Optional vLLM Benchmark ([`bench_vllm.py`](bench_vllm.py)) | **Optional / Pending** | Runs on `runs/lora/merged` if `vllm` is compatible; gracefully records `skipped`/`failed` otherwise |
| Plot Generation ([`plot_results.py`](plot_results.py)) | **Pending** | Generates `results/plots/*.png` after evaluations and benchmarks complete |

---

## 2. Benchmark Results

### 2.1 Code-Generation Accuracy & Paired Statistical Comparison (MBPP `test`, `n = 500`)

Evaluated zero-shot with identical prompts, greedy decoding (`do_sample=False`, `max_new_tokens=256`), and 10 s subprocess assert execution.

| Model | Mode / Precision | Passed / Total | pass@1 | 95% Bootstrap CI | Δ vs. Base | Δ 95% CI | McNemar `p` | Discordant (`only-base / only-model`) | Eval Gen Runtime | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` (`Qwen2.5-0.5B`) | Zero-shot `fp16` | **154 / 500** | **30.8%** | _Pending `compare.py`_ | — | — | — | — | **285.5 s** | **Completed** |
| `lora` (`r=16, α=32`) | Fine-tuned `fp16` base + `fp32` adapter | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | **Pending** |
| `qlora` (`r=16, α=32`) | Fine-tuned 4-bit NF4 base + `fp32` adapter | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | **Pending** |

> **Note:** Baseline `95% Bootstrap CI` is intentionally marked pending until `compare.py` executes `bootstrap_ci()` on the ordered `results/pass_base.json` vector alongside `pass_lora.json` and `pass_qlora.json`.

### 2.2 Training Efficiency & Parameter Footprint (MBPP `train`, `n = 374`, 3 Epochs)

| Configuration | Quantization | LoRA Rank / Alpha | Trainable Params | Total Params | Trainable % | Train Time (s) | Peak Train VRAM (GiB) | Final Train Loss | Final Val Loss | Saved Artifact Size (MiB) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `lora` | None (`fp16` base, `fp32` adapters) | `r=16, α=32` | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | **Pending** |
| `qlora` | 4-bit NF4 + double quant (`fp16` compute) | `r=16, α=32` | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | **Pending** |

### 2.3 Inference Latency, Throughput & GPU Memory Benchmark (HF `generate`, `128` New Tokens, `n = 32` Prompts)

| Benchmark Name | Precision / Adapter | Weight VRAM (GiB) | Peak VRAM (GiB) | Batch-1 Median (s) | Batch-1 Mean (s) | Batch-1 p95 (s) | Batch-1 Throughput (tok/s) | Batch-16 Throughput (tok/s) | Status |
|---|---|---|---|---|---|---|---|---|---|
| `base_fp16` | `fp16` | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | **Pending** |
| `base_4bit` | 4-bit NF4 | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | **Pending** |
| `lora_fp16` | `fp16` + LoRA adapter | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | **Pending** |
| `qlora_4bit` | 4-bit NF4 + QLoRA adapter | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | **Pending** |
| `vllm` (`runs/lora/merged`) | Merged `fp16` (`n=128` prompts) | — | — | — | — | — | — | _Pending (optional)_ | **Optional / Pending** |

---

## 3. Visualizations

Once `bash run_all.sh` completes on Colab T4, [`plot_results.py`](plot_results.py) (invoked as step 11 of [`run_all.sh`](run_all.sh)) reads `results/results.json`, `results/bench_*.json`, and `runs/*/train_meta.json` to render three figures under `results/plots/`:

1. **`results/plots/pass_at_1_comparison.png`** — Bar chart of `pass@1 (%)` with 95% bootstrap confidence-interval error bars for `base`, `lora`, and `qlora`, annotated with Δ vs. baseline (percentage points) and exact McNemar `p`-values.
2. **`results/plots/inference_efficiency.png`** — Three-panel comparison of weight vs. peak GPU memory (GiB), batch-1 median & p95 latency (s / 128 tokens), and batch-16 throughput (tokens/s) across `base_fp16`, `base_4bit`, `lora_fp16`, and `qlora_4bit`.
3. **`results/plots/training_curves.png`** — Prompt-masked training loss curves (per 5 logging steps) and per-epoch validation loss curves (`epoch` 1–3) comparing `lora` and `qlora`.

> **Plot Verification Status:** Because `results/` is excluded from Git by [`.gitignore`](.gitignore) and LoRA/QLoRA runs are still pending on T4, the PNG files are not yet committed or embedded here (avoiding broken image references). Plot generation itself is verified via [`test_plot_results_generates_pngs`](tests/test_core.py) in [`tests/test_core.py`](tests/test_core.py).

---

## 4. Methodology

### 4.1 Dataset Splits & Leakage Audit

We use [`google-research-datasets/mbpp`](https://huggingface.co/datasets/google-research-datasets/mbpp) (`full` configuration) with strict role separation:
- **`train` (`374` problems):** Supervised fine-tuning only.
- **`validation` (`90` problems):** Per-epoch validation cross-entropy loss monitoring only (never used for test selection or gradient updates).
- **`test` (`500` problems):** Held-out evaluation run once per model (`base`, `lora`, `qlora`).

#### Dataset Duplicate Investigation (`results/data_audit.json`)
Running [`verify_splits()`](common.py) on the official MBPP `full` configuration produced the following verified audit:

| Audit Metric | Observed Value | Interpretation |
|---|---|---|
| `train` / `validation` / `test` counts | `374` / `90` / `500` | Matches canonical MBPP `full` split sizes |
| Cross-split `task_id` overlaps (`train∩val`, `train∩test`, `val∩test`) | **`0` / `0` / `0`** | Official MBPP `task_id` ranges (`11–510` test, `511–600` val, `601–974` train) are strictly disjoint |
| Normalized prompt `text` overlaps (`train ∩ test`) | **`3`** | 3 distinct `task_id`s share identical whitespace/case-normalized task descriptions |
| Exact `(text, code)` duplicates (`train ∩ test`) | **`1`** | 1 test problem (`0.2%` of test set) has an identical normalized `(text, code)` pair in `train` under a different `task_id` |

**Why this happens & how we handle it:** Although Google Research partitioned MBPP splits cleanly by `task_id`, the underlying crowd-sourced problem pool contains a small number of paraphrased/repeated tasks across distinct `task_id`s (3 normalized text matches and 1 exact `(text, code)` duplicate between `train` and `test`). Rather than silently filtering the canonical 500-problem MBPP test set (which would break comparability with published MBPP baselines) or crashing the pipeline on upstream dataset quirks, [`verify_splits()`](common.py) enforces a hard failure on any `task_id` overlap while logging content-overlap counts—and now exact `(train_task_ids, test_task_ids)` pairs—into `results/data_audit.json` for transparent reporting.

### 4.2 Prompting & Loss Masking

Every model receives the exact same zero-shot prompt (`PROMPT` in [`common.py`](common.py)):

```text
You are a Python programmer. Write a function for the task.
Task: {text}
Your code should pass these tests:
{tests}
### Solution
```

During fine-tuning ([`encode()`](common.py)), prompt token labels are masked with `-100` up to `max_len=768`, so cross-entropy loss is computed **exclusively** on the reference solution tokens plus `eos_token`. Prompt-masking and truncation are unit-tested in [`test_prompt_is_masked_from_loss`](tests/test_core.py).

### 4.3 Fine-Tuning Configurations

| Hyperparameter | LoRA (`--mode lora`) | QLoRA (`--mode qlora`) |
|---|---|---|
| Base Model | `Qwen/Qwen2.5-0.5B` (`fp16`) | `Qwen/Qwen2.5-0.5B` (4-bit NF4, double quant, `fp16` compute) |
| Trainable Adapter Dtype | `fp32` (via `cast_trainable_to_fp32`) | `fp32` (via `prepare_model_for_kbit_training` + `cast_trainable_to_fp32`) |
| LoRA Target Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | Same 7 linear projections |
| Rank / Alpha / Dropout | `r=16`, `lora_alpha=32`, `lora_dropout=0.05` | `r=16`, `lora_alpha=32`, `lora_dropout=0.05` |
| Epochs / Effective Batch | `3` epochs, micro-batch `4` × grad accum `4` (`16`) | `3` epochs, micro-batch `4` × grad accum `4` (`16`) |
| Optimizer & LR Schedule | Cosine LR `2e-4`, `3%` warmup, `fp16` AMP, seed `20261211` | Cosine LR `2e-4`, `3%` warmup, `fp16` AMP, seed `20261211` |
| Adapter Merge | Saved + merged (`runs/lora/merged`) for optional vLLM | Saved unmerged adapter (`runs/qlora`) |

### 4.4 Evaluation Protocol & Statistical Testing

- **Deterministic Generation ([`eval.py`](eval.py)):** Prompts are sorted by character length for left-padded batched inference (`bs=16`) with greedy decoding (`do_sample=False`, `max_new_tokens=256`).
- **Code Extraction & Execution ([`common.py`](common.py), [`executor.py`](executor.py)):** `extract_code()` strips Markdown Python code fences and stops at `\n### `, `<|endoftext|>`, or `<|im_end|>`. Extracted code is concatenated with `test_setup_code` and `test_list` asserts and executed in an isolated temporary directory via `subprocess.run(..., timeout=10)`.
- **Paired Statistics ([`stats.py`](stats.py), [`compare.py`](compare.py)):**
  - `bootstrap_ci(..., B=10000, seed=0)`: 95% percentile bootstrap confidence intervals for each model's `pass@1`.
  - `paired_diff()`: 95% paired bootstrap confidence interval on the per-problem outcome difference `(model_i - base_i)`.
  - `mcnemar_exact()`: Two-sided exact binomial test (`scipy.stats.binomtest`) on discordant problem pairs `(only_base, only_model)`.

---

## 5. Hardware & Environment

### Verified Environments

| Environment | Purpose | Verified Specifications |
|---|---|---|
| **Google Colab T4 Runtime** | Baseline GPU evaluation & target training/benchmark host | **NVIDIA Tesla T4**, **14.56 GB VRAM** (CUDA/Python/library versions captured in Colab runtime logs upon pipeline completion) |
| **Local Development Host** | Code editing, static checks, CPU unit tests (`pytest -q`) | Windows, `Python 3.10.0rc2`, `torch 2.9.1+cpu` (`cuda: False`), `transformers 5.1.0`, `accelerate 1.12.0`, `scipy 1.15.3`, `numpy 2.2.6`, `matplotlib 3.10.8`, `pytest 9.0.3` |

### Dependency Bounds ([`requirements.txt`](requirements.txt))

- `torch`, `transformers>=4.46,<6.0`, `peft>=0.13`, `bitsandbytes>=0.45`, `accelerate>=0.34`, `datasets>=2.20`, `scipy`, `numpy`, `matplotlib`, `pytest` (`vllm` optional).

---

## 6. Engineering Details

- **LoRA Mixed-Precision AMP Fix:** Loading a base model in `torch.float16` causes `get_peft_model()` to initialize LoRA adapters in `float16`, which crashes PyTorch AMP `GradScaler` (`fp16=True`) with `ValueError: Attempting to unscale FP16 gradients.` [`cast_trainable_to_fp32()`](common.py) promotes only `requires_grad` adapter parameters to `float32` while keeping frozen base weights in `float16`.
- **Transformers v4/v5 Compatibility Fix:** Colab installed `transformers` v5.2+, where the deprecated `warmup_ratio` keyword argument was removed from `TrainingArguments.__init__` in favor of passing a float ratio to `warmup_steps` (`0.03`, verified via `TrainingArguments.get_warmup_steps()`). [`build_training_args()`](common.py) inspects `TrainingArguments.__init__` and the installed `transformers` major version to pass `warmup_steps=0.03` on v5+ and `warmup_ratio=0.03` on v4.x, preserving the exact 3% warmup schedule.
- **Reproducibility & Structured Logging:** Fixed `SEED = 20261211` across `transformers.set_seed`, `TrainingArguments.seed`, and `data_seed`; deterministic greedy decoding (`do_sample=False`); `setup_logger()` writes structured timestamped logs to `results/logs/` and `runs/*/train.log`, while [`run_all.sh`](run_all.sh) tees full execution output to `results/logs/run_all.log`.
- **Graceful Optional vLLM Handling:** [`bench_vllm.py`](bench_vllm.py) accepts `--optional` (used by [`run_all.sh`](run_all.sh)), recording `"status": "skipped"` or `"failed"` into `results/bench_vllm.json` if `vllm` is absent or incompatible on T4 without halting the core pipeline.
- **Automated CPU Unit Tests ([`tests/test_core.py`](tests/test_core.py)):** **12/12 tests passing** locally (`pytest -q`, `36.10s`) covering:
  - Subprocess code execution (pass, fail, syntax error, `test_setup_code`, timeout)
  - Code extraction from Markdown fences and stop delimiters (`### `, `<|im_end|>`)
  - Prompt loss-masking (`-100`) and `max_len` truncation
  - Bootstrap CIs, paired difference CIs, and exact McNemar test
  - `cast_trainable_to_fp32()` preserving frozen `fp16` weights while casting trainable params to `fp32`
  - `verify_splits()` split-count enforcement, `task_id` leakage rejection, and `(text, code)` duplicate reporting
  - `compare_models()` Markdown/JSON generation and `task_id` mismatch rejection
  - `generate_all_plots()` PNG creation on synthetic fixture inputs
  - `dir_size_mb()`, `setup_logger()`, and `bench_vllm.py --optional` skip handling
  - `build_training_args()` regression test across real `transformers` (`5.1.0`) plus mocked `5.2.0` and `4.46.0` signatures

---

## 7. Results Analysis

### What Is Observed So Far
- **Strong Zero-Shot Base Anchor (`30.8%` pass@1):** Without any MBPP fine-tuning, `Qwen/Qwen2.5-0.5B` already solves **154 / 500** MBPP problems under strict greedy decoding and 10 s assert verification (`285.5s` generation runtime on a T4 GPU). Because the base model already achieves non-trivial zero-shot pass@1, evaluating fine-tuning solely on raw pass@1 without paired CIs or McNemar tests would risk mistaking random flips or formatting improvements for genuine coding gains.
- **Upstream Dataset Leakage Quantification:** Auditing the official splits shows `0` `task_id` overlaps, `3` normalized prompt overlaps, and `1` exact `(text, code)` duplicate between `train` (374) and `test` (500). Even in the worst case, exact training-set memorization of that duplicate could account for at most `1 / 500 = 0.2%` pass@1—confirming that paired `base` vs. `lora`/`qlora` comparisons remain valid.

### Pending Analysis (Awaiting LoRA & QLoRA T4 Runs)
Once `runs/lora` and `runs/qlora` finish on Colab T4, this section will report the actual measured findings (including null or negative results if observed):
- Whether LoRA and QLoRA yield statistically significant paired gains (`McNemar p < 0.05` and Δ 95% CI excluding `0`) or statistically indistinguishable changes over the `30.8%` baseline.
- How much training and inference VRAM 4-bit NF4 QLoRA saves compared to `fp16` LoRA, and whether `bitsandbytes` 4-bit dequantization slows down batch-1 / batch-16 inference at 0.5B scale relative to `fp16`.

---

## 8. Limitations

1. **Small Fine-Tuning Corpus (`374` problems):** Fine-tuning on 374 MBPP training problems is small; gains (or lack thereof) may reflect adaptation to the `### Solution` completion format as much as algorithmic code-generation improvement.
2. **Limited Statistical Power & Single Seed:** A 500-problem test set with a single training seed (`20261211`) per configuration has finite power for detecting small `1–3` percentage-point pass@1 shifts.
3. **Public Benchmark & Pretraining Overlap:** MBPP is widely available online and may overlap with `Qwen2.5-0.5B`'s pretraining corpus; additionally, `verify_data.py` identified `1` exact `(text, code)` duplicate and `3` normalized text overlaps between `train` and `test`.
4. **Single-GPU & HF `generate` Measurements:** Latency, throughput, and VRAM are specific to an NVIDIA Tesla T4 and Hugging Face `generate` rather than a continuous-batching production engine; at `0.5B` parameters, 4-bit `bitsandbytes` dequantization overhead can make 4-bit inference slower than `fp16`.
5. **Subprocess-Only Sandboxing:** [`executor.py`](executor.py) isolates model-generated code only via subprocesses and a 10 s timeout; always execute inside an isolated container or Google Colab runtime.

---

## 9. Reproduction

### Option A: One-Click Google Colab T4 Notebook (Recommended)

Open [**`colab_run.ipynb`**](https://colab.research.google.com/github/IamChandu114/LoRA-QLoRA-MBPP-Evaluation/blob/main/colab_run.ipynb) in Google Colab, set **Runtime → Change runtime type → T4 GPU**, and run all cells (`1–7`). Cell 7 packages all lightweight outputs (`results/`, `runs/*/train_meta.json`, `runs/*/train.log`) into `artifacts_colab.zip` for download without downloading multi-gigabyte model weights.

### Option B: CLI Execution (Linux / Colab Terminal)

```bash
# 1. Clone and install dependencies
git clone https://github.com/IamChandu114/LoRA-QLoRA-MBPP-Evaluation.git
cd LoRA-QLoRA-MBPP-Evaluation
pip install -r requirements.txt

# 2. Run CPU-compatible unit tests and MBPP leakage audit
pytest -q
python verify_data.py

# 3. Run the complete automated pipeline (~35-60 min on Colab T4)
bash run_all.sh
```

Or run individual stages directly:

```bash
python eval.py --name base
python train.py --mode lora --out runs/lora --merge
python train.py --mode qlora --out runs/qlora
python eval.py --name lora --adapter runs/lora
python eval.py --name qlora --adapter runs/qlora --load-4bit
python compare.py base lora qlora
python bench.py --name base_fp16
python bench.py --name base_4bit --load-4bit
python bench.py --name lora_fp16 --adapter runs/lora
python bench.py --name qlora_4bit --adapter runs/qlora --load-4bit
python bench_vllm.py runs/lora/merged --optional
python plot_results.py
```

---

## 10. Repository Structure

```text
LoRA-QLoRA-MBPP-Evaluation/
├── .gitattributes        # Enforces LF line endings for .sh, .py, and .ipynb
├── .gitignore            # Excludes runs/, results/, weights, caches, and .env
├── README.md             # Project documentation, verified results, and methodology
├── requirements.txt      # Pinned compatible dependency bounds (Transformers v4.46–<6.0)
├── colab_run.ipynb       # End-to-end Google Colab T4 notebook & artifact packager
├── run_all.sh            # Full reproducible pipeline with logging to results/logs/run_all.log
├── common.py             # Prompt format, loss-masked encode(), cast_trainable_to_fp32(),
│                         # build_training_args(), verify_splits(), logging, model loader
├── verify_data.py        # Standalone MBPP split and leakage audit -> results/data_audit.json
├── train.py              # LoRA (fp16+fp32) & QLoRA (4-bit NF4+fp32) training -> train_meta.json
├── eval.py               # Length-sorted batched greedy pass@1 evaluation on MBPP test
├── executor.py           # Subprocess assert runner with 10 s timeout
├── stats.py              # Bootstrap CI, paired difference CI, exact two-sided McNemar test
├── compare.py            # Paired statistical comparison -> results/results.{json,md}
├── bench.py              # HF generate memory, latency (med/mean/p95), and throughput profiler
├── bench_vllm.py         # Optional vLLM throughput benchmark on merged LoRA weights
├── plot_results.py       # Generates pass@1, inference-efficiency, and training-loss PNG plots
└── tests/
    └── test_core.py      # 12 CPU-compatible unit & compatibility regression tests
```

---

## 11. Research Conclusion

### What the Experiments Currently Establish
1. **Verified Reproducible Evaluation Harness:** The full pipeline—prompt-masked causal-LM training, Transformers v4/v5 `warmup_steps`/`warmup_ratio` compatibility, fp16-base/fp32-adapter mixed-precision stability, deterministic greedy evaluation, subprocess assert sandboxing, and statistical testing—is implemented and verified (`12/12` CPU unit tests passing).
2. **Verified T4 Baseline & Dataset Audit:** On an NVIDIA Tesla T4 (`14.56 GB` VRAM), zero-shot `Qwen/Qwen2.5-0.5B` achieves **30.8% pass@1 (`154 / 500`)** in `285.5s`. Auditing `google-research-datasets/mbpp` (`full`) confirms `0` `task_id` overlaps across `374 / 90 / 500` splits while surfacing `3` normalized text overlaps and `1` exact `(text, code)` duplicate between `train` and `test`.

### What Is Not Yet Established
- Whether `r=16` LoRA or 4-bit QLoRA fine-tuning on 374 MBPP problems produces a statistically significant `pass@1` improvement over `30.8%`, and what exact VRAM/latency trade-off 4-bit NF4 quantization exhibits against `fp16` at `0.5B` scale on T4—both await completion of `colab_run.ipynb` / `run_all.sh` after the `train.py` compatibility fix.

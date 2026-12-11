#!/usr/bin/env bash
# Colab T4 (~1h total). Run `pip install -r requirements.txt` first.
# Run in a sandboxed environment: executes model-generated code.
set -euo pipefail

PYTHON_BIN="${PYTHON:-$(command -v python3 || command -v python)}"
mkdir -p results/logs results/plots
exec > >(tee -a results/logs/run_all.log) 2>&1

echo "[1/11] Running unit tests..."
"$PYTHON_BIN" -m pytest -q

echo "[2/11] Verifying MBPP splits and leakage checks..."
"$PYTHON_BIN" verify_data.py

echo "[3/11] Evaluating baseline model..."
"$PYTHON_BIN" eval.py --name base

echo "[4/11] Fine-tuning LoRA (fp16 base + fp32 adapters, merged)..."
"$PYTHON_BIN" train.py --mode lora --out runs/lora --merge

echo "[5/11] Fine-tuning QLoRA (4-bit NF4 base + fp32 adapters)..."
"$PYTHON_BIN" train.py --mode qlora --out runs/qlora

echo "[6/11] Evaluating LoRA..."
"$PYTHON_BIN" eval.py --name lora --adapter runs/lora

echo "[7/11] Evaluating QLoRA..."
"$PYTHON_BIN" eval.py --name qlora --adapter runs/qlora --load-4bit

echo "[8/11] Running paired statistical comparison..."
"$PYTHON_BIN" compare.py base lora qlora

echo "[9/11] Running HF inference latency, throughput & memory benchmarks..."
"$PYTHON_BIN" bench.py --name base_fp16
"$PYTHON_BIN" bench.py --name base_4bit --load-4bit
"$PYTHON_BIN" bench.py --name lora_fp16 --adapter runs/lora
"$PYTHON_BIN" bench.py --name qlora_4bit --adapter runs/qlora --load-4bit

echo "[10/11] Running optional vLLM throughput benchmark..."
"$PYTHON_BIN" bench_vllm.py runs/lora/merged --optional

echo "[11/11] Generating plots..."
"$PYTHON_BIN" plot_results.py

echo "Pipeline complete. Outputs saved under results/ and runs/*/train_meta.json."

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from common import (
    SEED,
    build_prompt,
    build_training_args,
    cast_trainable_to_fp32,
    dir_size_mb,
    encode,
    extract_code,
    setup_logger,
    verify_splits,
)
from compare import compare_models
from executor import run_tests
from plot_results import generate_all_plots
from stats import bootstrap_ci, mcnemar_exact, paired_diff


def test_executor_pass_fail_timeout_setup():
    assert run_tests("def f(x): return x+1", ["assert f(1)==2"])
    assert not run_tests("def f(x): return x", ["assert f(1)==2"])
    assert not run_tests("while True: pass", ["assert True"], timeout=1)
    assert run_tests("def f(): return K", ["assert f()==3"], setup="K=3")
    assert not run_tests("def f(:", ["assert True"])


def test_extract_code():
    assert extract_code("```python\ndef f(): pass\n```\nblah") == "def f(): pass"
    assert extract_code("def f(): pass\n### Solution\nmore") == "def f(): pass"
    assert extract_code("def f(): pass<|im_end|>tail") == "def f(): pass"


class Tok:  # char-level fake tokenizer
    eos_token = "!"

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in s]}


def test_prompt_is_masked_from_loss():
    ex = {"text": "add", "code": "x=1", "test_list": ["assert 1"]}
    e = encode(ex, Tok())
    n = len(build_prompt(ex))
    assert all(l == -100 for l in e["labels"][:n]) and e["labels"][n:] == e["input_ids"][n:]
    assert len(encode(ex, Tok(), max_len=10)["input_ids"]) == 10


def test_bootstrap_and_paired():
    x = np.r_[np.ones(60), np.zeros(40)]
    m, ci = bootstrap_ci(x, B=2000)
    assert ci[0] < 0.6 < ci[1]
    d, dci = paired_diff(x, x, B=500)
    assert d == 0 and dci == [0, 0]


def test_mcnemar():
    a = np.r_[np.ones(30), np.zeros(30), np.ones(10)]
    b = np.r_[np.zeros(30), np.ones(30), np.ones(10)]
    assert mcnemar_exact(a, b)[2] == 1.0
    a = np.zeros(40)
    b = np.ones(40)
    n10, n01, p = mcnemar_exact(a, b)
    assert (n10, n01) == (0, 40) and p < 1e-9


def test_cast_trainable_to_fp32():
    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Linear(4, 4).half()
            self.base.weight.requires_grad = False
            self.base.bias.requires_grad = False
            self.lora = torch.nn.Linear(4, 4).half()

    m = Dummy()
    cast_n = cast_trainable_to_fp32(m)
    assert cast_n == 2
    assert m.base.weight.dtype == torch.float16
    assert m.lora.weight.dtype == torch.float32
    assert m.lora.bias.dtype == torch.float32


def test_verify_splits_pass_and_leakage():
    ds_ok = {
        "train": [{"task_id": 1, "text": "a", "code": "c1"}, {"task_id": 2, "text": "b", "code": "c2"}],
        "validation": [{"task_id": 3, "text": "c", "code": "c3"}],
        "test": [{"task_id": 4, "text": "d", "code": "c4"}],
    }
    audit = verify_splits(ds_ok, expected_counts={"train": 2, "validation": 1, "test": 1})
    assert audit["counts"] == {"train": 2, "validation": 1, "test": 1}
    assert audit["id_overlaps"] == {"train_validation": 0, "train_test": 0, "validation_test": 0}

    ds_id_leak = {
        "train": [{"task_id": 1, "text": "a", "code": "c1"}],
        "validation": [{"task_id": 2, "text": "b", "code": "c2"}],
        "test": [{"task_id": 1, "text": "d", "code": "c4"}],
    }
    with pytest.raises(ValueError, match="Task ID leakage"):
        verify_splits(ds_id_leak, expected_counts=None)

    ds_pair_leak = {
        "train": [{"task_id": 1, "text": "Same Task", "code": "def f(): return 1"}],
        "validation": [{"task_id": 2, "text": "val", "code": "c2"}],
        "test": [{"task_id": 3, "text": "same   task", "code": "def f():  return 1"}],
    }
    leak_audit = verify_splits(ds_pair_leak, expected_counts=None)
    assert leak_audit["exact_pair_overlaps"]["train_test_exact_pairs"] == 1
    assert leak_audit["overlap_details"]["train_test_exact_pair_task_ids"] == [
        {"train_task_ids": [1], "test_task_ids": [3]}
    ]


def test_compare_models_and_mismatch(tmp_path):
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "pass_base.json").write_text(
        json.dumps({"name": "base", "task_ids": [1, 2, 3, 4], "pass": [1, 0, 0, 1]}), encoding="utf-8"
    )
    (res_dir / "pass_lora.json").write_text(
        json.dumps({"name": "lora", "task_ids": [1, 2, 3, 4], "pass": [1, 1, 0, 1]}), encoding="utf-8"
    )
    rows, md = compare_models(["base", "lora"], results_dir=str(res_dir))
    assert rows["base"]["passed"] == 2 and rows["lora"]["passed"] == 3
    assert rows["lora"]["only_base"] == 0 and rows["lora"]["only_model"] == 1
    assert "| lora |" in md
    assert (res_dir / "results.json").exists() and (res_dir / "results.md").exists()

    (res_dir / "pass_bad.json").write_text(
        json.dumps({"name": "bad", "task_ids": [1, 2, 3, 99], "pass": [1, 1, 1, 1]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Task IDs do not match"):
        compare_models(["base", "bad"], results_dir=str(res_dir))


def test_plot_results_generates_pngs(tmp_path):
    res_dir = tmp_path / "results"
    runs_dir = tmp_path / "runs"
    res_dir.mkdir()
    (runs_dir / "lora").mkdir(parents=True)

    (res_dir / "results.json").write_text(
        json.dumps({
            "base": {"pass@1": 0.20, "ci": [0.16, 0.24]},
            "lora": {"pass@1": 0.24, "ci": [0.20, 0.28], "delta": 0.04, "mcnemar_p": 0.08},
        }),
        encoding="utf-8",
    )
    (res_dir / "bench_base_fp16.json").write_text(
        json.dumps({
            "name": "base_fp16",
            "weights_gb": 0.95,
            "peak_gb": 1.15,
            "bs1_latency_s_median": 1.2,
            "bs1_latency_s_p95": 1.5,
            "bs16_tok_per_s": 180.0,
        }),
        encoding="utf-8",
    )
    (runs_dir / "lora" / "train_meta.json").write_text(
        json.dumps({
            "mode": "lora",
            "log_history": [
                {"step": 5, "loss": 1.5},
                {"step": 10, "loss": 1.2},
                {"epoch": 1.0, "eval_loss": 1.3},
                {"epoch": 2.0, "eval_loss": 1.15},
            ],
        }),
        encoding="utf-8",
    )

    generated = generate_all_plots(str(res_dir), str(runs_dir))
    assert len(generated) == 3
    for p in generated:
        assert os.path.exists(p) and os.path.getsize(p) > 0


def test_dir_size_mb_and_logger(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 1024)
    assert dir_size_mb(str(tmp_path)) >= 0.001
    assert dir_size_mb(str(tmp_path / "missing")) is None

    log_path = tmp_path / "logs" / "t.log"
    logger = setup_logger("test_logger_unique", str(log_path))
    logger.info("hello log")
    for h in logger.handlers:
        h.flush()
        h.close()
    assert log_path.exists() and "hello log" in log_path.read_text(encoding="utf-8")


def test_bench_vllm_optional_skip(tmp_path):
    repo_root = os.path.dirname(os.path.dirname(__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, os.path.join(repo_root, "bench_vllm.py"), "nonexistent_merged_dir", "--optional"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0
    out_json = tmp_path / "results" / "bench_vllm.json"
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["status"] == "skipped"


def test_build_training_args_warmup_compatibility(tmp_path):
    from transformers import TrainingArguments

    # Real Transformers TrainingArguments instantiation preserving 3% warmup schedule
    args = build_training_args(
        TrainingArguments,
        output_dir=str(tmp_path),
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        fp16=torch.cuda.is_available(),
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )
    assert args.get_warmup_steps(100) == 3
    assert str(args.eval_strategy).endswith("EPOCH")

    # Simulate Transformers v5.2+ where warmup_ratio is completely removed from TrainingArguments
    class ArgsV52:
        def __init__(self, output_dir, warmup_steps=0, eval_strategy="no", fp16=False):
            self.output_dir = output_dir
            self.warmup_steps = warmup_steps
            self.eval_strategy = eval_strategy
            self.fp16 = fp16

    v52 = build_training_args(ArgsV52, output_dir=str(tmp_path), warmup_ratio=0.03, eval_strategy="epoch", fp16=True, transformers_version="5.2.0")
    assert v52.warmup_steps == 0.03 and v52.eval_strategy == "epoch" and v52.fp16 is True

    # Simulate Transformers v4.46 where warmup_ratio and evaluation_strategy are used
    class ArgsV4:
        def __init__(self, output_dir, warmup_ratio=0.0, evaluation_strategy="no", fp16=False):
            self.output_dir = output_dir
            self.warmup_ratio = warmup_ratio
            self.evaluation_strategy = evaluation_strategy
            self.fp16 = fp16

    v4 = build_training_args(ArgsV4, output_dir=str(tmp_path), warmup_ratio=0.03, eval_strategy="epoch", fp16=True, transformers_version="4.46.0")
    assert v4.warmup_ratio == 0.03 and v4.evaluation_strategy == "epoch" and v4.fp16 is True

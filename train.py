"""LoRA / QLoRA fine-tuning of a small causal LM on MBPP train (374 problems). Validation split used only for eval loss."""
import argparse
import json
import os
import time
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)
from common import (
    SEED,
    build_training_args,
    cast_trainable_to_fp32,
    dir_size_mb,
    encode,
    setup_logger,
    verify_splits,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--mode", choices=["lora", "qlora"], default="lora")
    ap.add_argument("--out", required=True)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()

    set_seed(SEED)
    os.makedirs(a.out, exist_ok=True)
    logger = setup_logger(f"train.{a.mode}", os.path.join(a.out, "train.log"))
    logger.info("Starting training mode=%s model=%s r=%d alpha=%d lr=%g epochs=%d",
                a.mode, a.model, a.r, a.alpha, a.lr, a.epochs)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kw = {"torch_dtype": torch.float16, "device_map": {"": 0}}
    if a.mode == "qlora":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    model.config.use_cache = False
    if a.mode == "qlora":
        model = prepare_model_for_kbit_training(model)

    cfg = LoraConfig(
        r=a.r,
        lora_alpha=a.alpha,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, cfg)
    cast_n = cast_trainable_to_fp32(model)
    trainable, total = model.get_nb_trainable_parameters()
    logger.info("Trainable params=%d / %d (%.3f%%), cast_fp32_tensors=%d",
                trainable, total, 100 * trainable / total, cast_n)

    ds = load_dataset("google-research-datasets/mbpp", "full")
    split_audit = verify_splits(ds)
    logger.info("Verified MBPP splits: %s", split_audit)

    def enc(split):
        return ds[split].map(lambda ex: encode(ex, tok), remove_columns=ds[split].column_names)

    args = build_training_args(
        TrainingArguments,
        output_dir=a.out,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        fp16=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )
    tr = Trainer(
        model=model,
        args=args,
        train_dataset=enc("train"),
        eval_dataset=enc("validation"),
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train_res = tr.train()
    secs = time.time() - t0
    peak_mem_gb = round(torch.cuda.max_memory_allocated() / 2**30, 3)

    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)

    merged_size_mb = None
    if a.merge and a.mode == "lora":
        merged_dir = f"{a.out}/merged"
        model.config.use_cache = True
        model.merge_and_unload().save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        merged_size_mb = dir_size_mb(merged_dir)

    eval_losses = [
        {"epoch": entry.get("epoch"), "eval_loss": entry["eval_loss"]}
        for entry in tr.state.log_history
        if "eval_loss" in entry
    ]
    meta = {
        "mode": a.mode,
        "model": a.model,
        "r": a.r,
        "alpha": a.alpha,
        "lr": a.lr,
        "epochs": a.epochs,
        "seed": SEED,
        "fp16_amp": True,
        "trainable_dtype": "float32",
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "train_seconds": round(secs, 1),
        "peak_train_mem_gb": peak_mem_gb,
        "adapter_size_mb": dir_size_mb(a.out),
        "merged_size_mb": merged_size_mb,
        "final_train_loss": round(float(train_res.training_loss), 4) if train_res.training_loss is not None else None,
        "final_eval_loss": round(float(eval_losses[-1]["eval_loss"]), 4) if eval_losses else None,
        "eval_losses": eval_losses,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "split_audit": split_audit,
        "log_history": tr.state.log_history,
    }
    with open(f"{a.out}/train_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    summary = {k: v for k, v in meta.items() if k not in ("log_history", "split_audit")}
    logger.info("Training complete: %s", summary)
    print(summary)


if __name__ == "__main__":
    main()

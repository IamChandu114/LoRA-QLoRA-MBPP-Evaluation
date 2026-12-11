"""Shared prompt format, tokenisation, code extraction, split verification, logging, and model loading."""
import inspect
import logging
import os
import re

PROMPT = (
    "You are a Python programmer. Write a function for the task.\n"
    "Task: {text}\n"
    "Your code should pass these tests:\n{tests}\n"
    "### Solution\n"
)
SEED = 20261211
EXPECTED_MBPP_COUNTS = {"train": 374, "validation": 90, "test": 500}


def build_prompt(ex):
    return PROMPT.format(text=ex["text"].strip(), tests="\n".join(ex["test_list"]))


def encode(ex, tok, max_len=768):
    """Causal-LM example with the prompt masked out of the loss (labels=-100)."""
    p = tok(build_prompt(ex), add_special_tokens=False)["input_ids"]
    t = tok(ex["code"].replace("\r\n", "\n") + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p + t)[:max_len]
    labels = ([-100] * len(p) + t)[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def extract_code(gen):
    m = re.search(r"```(?:python)?\n(.*?)(?:```|$)", gen, re.S)
    if m:
        gen = m.group(1)
    return gen.split("\n### ")[0].split("<|endoftext|>")[0].split("<|im_end|>")[0].strip()


def cast_trainable_to_fp32(model):
    """Keep trainable adapter weights in fp32 so AMP GradScaler (fp16=True) never sees fp16 grads."""
    cast_count = 0
    for param in model.parameters():
        if param.requires_grad and param.dtype != param.data.float().dtype:
            param.data = param.data.float()
            cast_count += 1
    return cast_count


def build_training_args(
    args_cls,
    *,
    warmup_ratio=0.03,
    eval_strategy="epoch",
    transformers_version=None,
    **kwargs,
):
    """Build TrainingArguments compatibly across Transformers v4.46+ and v5.x (where warmup_ratio moved to warmup_steps)."""
    params = inspect.signature(args_cls.__init__).parameters
    if transformers_version is None:
        import transformers

        transformers_version = transformers.__version__
    major = int(str(transformers_version).split(".")[0])

    cfg = dict(kwargs)
    if major >= 5 or "warmup_ratio" not in params:
        cfg["warmup_steps"] = warmup_ratio
    else:
        cfg["warmup_ratio"] = warmup_ratio

    if "eval_strategy" in params:
        cfg["eval_strategy"] = eval_strategy
    elif "evaluation_strategy" in params:
        cfg["evaluation_strategy"] = eval_strategy

    return args_cls(**cfg)


def _norm_text(s):
    return " ".join((s or "").split()).strip().lower()


def verify_splits(ds, expected_counts=EXPECTED_MBPP_COUNTS):
    """Verify split presence, row counts, unique task_ids, and absence of train/val->test leakage."""
    required = ("train", "validation", "test")
    missing = [s for s in required if s not in ds]
    if missing:
        raise ValueError(f"Missing required dataset splits: {missing}")

    counts = {s: len(ds[s]) for s in required}
    if expected_counts:
        for split_name, expected in expected_counts.items():
            if counts[split_name] != expected:
                raise ValueError(
                    f"Split '{split_name}' has {counts[split_name]} rows, expected {expected}"
                )

    ids = {}
    texts = {}
    pairs = {}
    text_to_ids = {}
    pair_to_ids = {}
    for split_name in required:
        split_ids = [ex["task_id"] for ex in ds[split_name]]
        if len(split_ids) != len(set(split_ids)):
            raise ValueError(f"Duplicate task_id found inside split '{split_name}'")
        ids[split_name] = set(split_ids)
        texts[split_name] = set()
        pairs[split_name] = set()
        text_to_ids[split_name] = {}
        pair_to_ids[split_name] = {}
        for ex in ds[split_name]:
            nt = _norm_text(ex["text"])
            npair = (nt, _norm_text(ex["code"]))
            texts[split_name].add(nt)
            pairs[split_name].add(npair)
            text_to_ids[split_name].setdefault(nt, []).append(ex["task_id"])
            pair_to_ids[split_name].setdefault(npair, []).append(ex["task_id"])

    id_overlaps = {
        "train_validation": sorted(ids["train"] & ids["validation"]),
        "train_test": sorted(ids["train"] & ids["test"]),
        "validation_test": sorted(ids["validation"] & ids["test"]),
    }
    for pair_name, overlap in id_overlaps.items():
        if overlap:
            raise ValueError(f"Task ID leakage detected in {pair_name}: {overlap[:5]}")

    text_overlap_keys = sorted(texts["train"] & texts["test"])
    exact_overlap_keys = sorted(pairs["train"] & pairs["test"])
    pair_overlaps = {
        "train_test_exact_pairs": len(exact_overlap_keys),
        "validation_test_exact_pairs": len(pairs["validation"] & pairs["test"]),
    }

    return {
        "counts": counts,
        "id_overlaps": {k: len(v) for k, v in id_overlaps.items()},
        "text_overlaps": {
            "train_test": len(text_overlap_keys),
            "validation_test": len(texts["validation"] & texts["test"]),
        },
        "exact_pair_overlaps": pair_overlaps,
        "overlap_details": {
            "train_test_text_task_ids": [
                {"train_task_ids": text_to_ids["train"][k], "test_task_ids": text_to_ids["test"][k]}
                for k in text_overlap_keys
            ],
            "train_test_exact_pair_task_ids": [
                {"train_task_ids": pair_to_ids["train"][k], "test_task_ids": pair_to_ids["test"][k]}
                for k in exact_overlap_keys
            ],
        },
    }


def dir_size_mb(path):
    """Return total size in MiB of files under path, or None if path does not exist."""
    if not path or not os.path.exists(path):
        return None
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return round(total / (1024 ** 2), 3)


def setup_logger(name, log_file=None):
    """Configure a structured console + optional file logger without duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def load_model(name, adapter=None, load_4bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"torch_dtype": torch.float16, "device_map": {"": 0}}
    if load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    m = AutoModelForCausalLM.from_pretrained(name, **kw)
    if adapter:
        from peft import PeftModel

        m = PeftModel.from_pretrained(m, adapter)
    return tok, m.eval()

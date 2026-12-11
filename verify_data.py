"""Verify MBPP dataset splits and check for train/validation/test leakage."""
import json
import os
from datasets import load_dataset
from common import setup_logger, verify_splits


def main():
    os.makedirs("results", exist_ok=True)
    logger = setup_logger("verify_data", "results/logs/verify_data.log")
    ds = load_dataset("google-research-datasets/mbpp", "full")
    audit = verify_splits(ds)
    with open("results/data_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)
    logger.info("MBPP split audit passed: %s", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

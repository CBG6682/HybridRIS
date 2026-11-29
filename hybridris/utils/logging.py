"""Logging setup and Kaggle/Colab/local runtime environment detection."""

import logging
import os
import sys


def get_logger(name: str = "hybridris", level: int = logging.INFO) -> logging.Logger:
    """Return an idempotent stdout logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def detect_runtime_env() -> str:
    """Detect whether execution runs on Kaggle, Google Colab, or local machine."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.path.isdir("/content"):
        return "colab"
    return "local"


def get_default_data_dir() -> str:
    """Select fast temporary storage on Kaggle (/tmp) and Colab (/content)."""
    env = detect_runtime_env()
    if env == "kaggle":
        return "/tmp/hybridris_data"
    if env == "colab":
        return "/content/hybridris_data"
    return "./data"


__all__ = [
    "get_logger",
    "detect_runtime_env",
    "get_default_data_dir",
]

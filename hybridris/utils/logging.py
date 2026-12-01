"""Logging setup with secret redaction and Kaggle/Colab/local runtime detection."""

import logging
import os
import re
import sys

_HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")


def redact_secrets(text: str) -> str:
    """Mask HuggingFace tokens in strings before logging or printing."""
    if not text:
        return text
    masked = _HF_TOKEN_RE.sub("hf_***REDACTED***", text)
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if len(val) >= 8 and val in masked:
            masked = masked.replace(val, "***REDACTED***")
    return masked


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips HF tokens from log records and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            formatted = record.getMessage()
        except Exception:
            formatted = str(record.msg)
        record.msg = redact_secrets(formatted)
        record.args = None
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True


class _FlushingStreamHandler(logging.StreamHandler):
    """StreamHandler that flushes immediately so notebook/Kaggle logs stream live."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        try:
            self.flush()
        except Exception:
            pass


def get_tqdm():
    """Return tqdm.notebook.tqdm inside Jupyter/Kaggle notebook kernels, else tqdm.auto.tqdm."""
    try:
        from IPython import get_ipython

        shell = get_ipython()
        if shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell":
            import ipywidgets  # noqa: F401
            from tqdm.notebook import tqdm as notebook_tqdm

            return notebook_tqdm
    except Exception:
        pass
    from tqdm.auto import tqdm as auto_tqdm

    return auto_tqdm


def silence_hf_progress_bars() -> None:
    """Suppress noisy per-file HuggingFace Hub and Datasets progress bars."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
    try:
        import datasets

        datasets.disable_progress_bar()
        datasets.logging.set_verbosity_error()
    except Exception:
        pass


def get_logger(name: str = "hybridris", level: int = logging.INFO) -> logging.Logger:
    """Return an idempotent stdout logger with secret redaction and live flushing."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not any(isinstance(f, SecretRedactingFilter) for f in logger.filters):
        logger.addFilter(SecretRedactingFilter())
    if not logger.handlers:
        handler = _FlushingStreamHandler(sys.stdout)
        handler.setLevel(level)
        handler.addFilter(SecretRedactingFilter())
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def ensure_spawn_compatible() -> None:
    """
    Ensure sys.modules['__main__'] works with multiprocessing 'spawn' in Python 3.13+ / IPython %run.

    CPython's multiprocessing.spawn.get_preparation_data accesses `main_module.__spec__` directly,
    which raises AttributeError when IPython %run creates a temporary __main__ without __spec__.
    """
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return
    if not hasattr(main_mod, "__spec__"):
        try:
            main_mod.__spec__ = None
        except Exception:
            pass
    main_file = getattr(main_mod, "__file__", None)
    if isinstance(main_file, str):
        abs_file = os.path.abspath(main_file)
        if os.path.isfile(abs_file):
            try:
                main_mod.__file__ = abs_file
            except Exception:
                pass
        else:
            try:
                delattr(main_mod, "__file__")
            except Exception:
                try:
                    main_mod.__file__ = None
                except Exception:
                    pass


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
    "redact_secrets",
    "SecretRedactingFilter",
    "get_tqdm",
    "silence_hf_progress_bars",
    "get_logger",
    "ensure_spawn_compatible",
    "detect_runtime_env",
    "get_default_data_dir",
]

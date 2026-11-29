"""Deterministic seeding and RNG state capture/restore utilities."""

import os
import random
from typing import Any, Dict


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA random number generators."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def capture_rng_states() -> Dict[str, Any]:
    """Capture current Python, NumPy, and PyTorch CPU/CUDA RNG states."""
    states: Dict[str, Any] = {"python": random.getstate()}

    try:
        import numpy as np

        states["numpy"] = np.random.get_state()
    except ImportError:
        pass

    try:
        import torch

        states["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            states["torch_cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass

    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    """Restore previously captured RNG states safely across CPU/GPU environments."""
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])

    if "numpy" in states:
        try:
            import numpy as np

            np.random.set_state(states["numpy"])
        except ImportError:
            pass

    try:
        import torch

        if "torch_cpu" in states:
            torch.set_rng_state(states["torch_cpu"].cpu())
        if "torch_cuda" in states and torch.cuda.is_available():
            saved_cuda = states["torch_cuda"]
            if isinstance(saved_cuda, list) and len(saved_cuda) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([t.cpu() for t in saved_cuda])
    except ImportError:
        pass


__all__ = [
    "seed_everything",
    "capture_rng_states",
    "restore_rng_states",
]

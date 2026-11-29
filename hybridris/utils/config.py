"""YAML configuration loader, deep merge, and CLI override parsing."""

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override keys into a copy of base dict."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _parse_scalar(raw: str) -> Any:
    """Parse CLI scalar string into bool, None, int, float, list/dict, or string."""
    val = raw.strip()
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if (val.startswith("[") and val.endswith("]")) or (val.startswith("{") and val.endswith("}")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            pass
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def parse_cli_overrides(items: Sequence[str]) -> Dict[str, Any]:
    """Convert dotted CLI overrides ['a.b=1', 'x=true'] into nested dicts."""
    result: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got {item!r}")
        dotted_key, raw_val = item.split("=", 1)
        parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid override key in {item!r}")
        cursor = result
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = _parse_scalar(raw_val)
    return result


def load_config(
    path: Union[str, Path],
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load a YAML config file with optional _base_ inheritance and dict overrides."""
    import yaml

    cfg_path = Path(path).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_rel = cfg.pop("_base_", None)
    if base_rel is not None:
        base_path = (cfg_path.parent / base_rel).resolve()
        base_cfg = load_config(base_path)
        cfg = deep_merge(base_cfg, cfg)

    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def save_config(cfg: Dict[str, Any], path: Union[str, Path]) -> None:
    """Save configuration dictionary to YAML."""
    import yaml

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


__all__ = [
    "deep_merge",
    "parse_cli_overrides",
    "load_config",
    "save_config",
]

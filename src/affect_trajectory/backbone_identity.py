"""Backbone and warm-start provenance, without loading model weights.

The historical ``qwen_model`` configuration key remains a compatibility alias;
it can identify another supported text backbone such as Llama.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def _location(value: Any) -> str:
    return str(value).replace("\\", "/").rstrip("/")


def backbone_family(model_id: str, explicit: str | None = None) -> str:
    if explicit:
        return str(explicit).lower()
    config_path = Path(model_id) / "config.json"
    if config_path.is_file():
        model_type = json.loads(config_path.read_text(encoding="utf-8")).get("model_type")
        if model_type:
            return str(model_type).lower()
    name = str(model_id).lower()
    if "llama" in name:
        return "llama"
    if "qwen3.5" in name:
        return "qwen3_5"
    if "qwen" in name:
        return "qwen"
    return "unknown"


def backbone_identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    model_id = str(cfg["qwen_model"])
    config_path = Path(model_id) / "config.json"
    return {
        "llm_model": _location(model_id),
        "llm_family": backbone_family(model_id, cfg.get("llm_family")),
        "llm_model_name": str(cfg.get("llm_model_name") or _location(model_id).rsplit("/", 1)[-1]),
        "llm_revision": cfg.get("llm_revision", cfg.get("qwen_revision")),
        "llm_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()
        if config_path.is_file() else None,
    }


def training_identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dataset": cfg.get("dataset"),
        "cache": _location(cfg.get("cache", "")),
        "hidden": int(cfg.get("hidden", 128)),
        "ordinal_bins": int(cfg.get("ordinal_bins", 11)),
        "lora_r": int(cfg.get("lora_r", 16)),
        "lora_alpha": int(cfg.get("lora_alpha", 32)),
        "target_modules": sorted(cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
    }


def strict_backbone_identity(cfg: Mapping[str, Any]) -> bool:
    return bool(cfg.get("strict_backbone_identity",
                        backbone_family(str(cfg["qwen_model"]), cfg.get("llm_family")) == "llama"))


def validate_backbone_identity(recorded: Mapping[str, Any] | None,
                               cfg: Mapping[str, Any], *, context: str) -> None:
    """Require a matching new backbone when strict provenance is enabled."""
    if not strict_backbone_identity(cfg):
        return
    if not isinstance(recorded, Mapping):
        raise ValueError(f"{context} is missing backbone_identity")
    expected = backbone_identity(cfg)
    for key in ("llm_model", "llm_family", "llm_revision", "llm_config_sha256"):
        if recorded.get(key) != expected[key]:
            raise ValueError(f"{context} backbone mismatch for {key}: "
                             f"{recorded.get(key)!r} != {expected[key]!r}")


def validate_warmstart_identity(payload: Mapping[str, Any], cfg: Mapping[str, Any]) -> None:
    """Prevent a different dataset/backbone/adapter from initializing a new run.

    Old Qwen checkpoints without provenance continue to load under their old
    configuration. New Llama runs require metadata saved by train_lora.
    """
    if not strict_backbone_identity(cfg):
        return
    validate_backbone_identity(payload.get("backbone_identity"), cfg, context="Warm-start checkpoint")
    recorded = payload.get("training_identity")
    if not isinstance(recorded, Mapping):
        raise ValueError("Warm-start checkpoint is missing training_identity")
    for key, value in training_identity(cfg).items():
        if recorded.get(key) != value:
            raise ValueError(f"Warm-start checkpoint mismatch for {key}: "
                             f"{recorded.get(key)!r} != {value!r}")

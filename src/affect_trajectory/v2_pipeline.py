"""Auditable, incremental V2 diagnostics and stage bookkeeping.

This module deliberately keeps disagreement and attribution post-hoc.  It has
no trainable conflict head and never consumes test labels during fitting.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def audit_history(rows: list[dict[str, Any]], history: list[list[int]]) -> dict[str, Any]:
    """Check split/source/order/self-history invariants and return violations."""
    violations = []
    for i, seq in enumerate(history):
        seen = set()
        # The existing loader represents [causal history..., current target].
        # The final element is the target by contract and is allowed to equal i.
        prior = seq[:-1] if seq and seq[-1] == i else seq
        for j in prior:
            if j in seen:
                violations.append({"type": "duplicate_history", "index": i, "history_index": j})
            seen.add(j)
            if j == i:
                violations.append({"type": "self_history", "index": i})
            if j >= i:
                violations.append({"type": "future_history", "index": i, "history_index": j})
            if rows[j].get("split") != rows[i].get("split"):
                violations.append({"type": "cross_split", "index": i, "history_index": j})
            if rows[j].get("source") != rows[i].get("source"):
                violations.append({"type": "cross_source", "index": i, "history_index": j})
    return {"passed": not violations, "rows": len(rows), "violations": violations}


def transition_targets(labels: np.ndarray, history: list[list[int]], lengths: np.ndarray | None = None):
    """Build masked delta targets without fabricating a predecessor."""
    labels = np.asarray(labels, dtype=np.float32)
    max_len = max((len(s) for s in history), default=0)
    target = np.zeros((len(history), max_len), dtype=np.float32)
    valid = np.zeros((len(history), max_len), dtype=bool)
    for i, seq in enumerate(history):
        for t in range(1, len(seq)):
            target[i, t] = labels[seq[t]] - labels[seq[t - 1]]
            valid[i, t] = True
    return target, valid


def disagreement(projected: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Return model-derived pairwise feature disagreement proxies."""
    z = np.asarray(projected, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    def pair(a, b):
        value = 1.0 - np.sum(z[..., a, :] * z[..., b, :], axis=-1)
        return np.where(m[..., a] & m[..., b], value, np.nan)
    return {"text_audio": pair(0, 1), "text_vision": pair(0, 2), "audio_vision": pair(1, 2)}


def intervention_summary(labels, full, interventions: dict[str, Any]) -> dict[str, Any]:
    """Summarize post-hoc intervention influence; labels are evaluation-only."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(full, dtype=np.float64)
    base = np.abs(p - y)
    out = {}
    for name, value in interventions.items():
        pred = np.asarray(value, dtype=np.float64)
        err = np.abs(pred - y)
        delta = err - base
        out[name] = {
            "mean_delta_error": float(np.nanmean(delta)),
            "median_delta_error": float(np.nanmedian(delta)),
            "mean_prediction_delta": float(np.nanmean(pred - p)),
            "n": int(len(pred)),
        }
    return out


def write_stage_record(path: str | Path, *, stage: str, status: str, base_stage: str,
                       feature_version: str = "legacy", seed: int = 42,
                       valid_metrics: dict[str, Any] | None = None,
                       delta_vs_base: dict[str, Any] | None = None,
                       reason: str = "", next_stage: str | None = None, **extra):
    record = {"stage": stage, "promotion_status": status, "base_stage": base_stage,
              "feature_version": feature_version, "seed": seed,
              "valid_metrics": valid_metrics or {}, "delta_vs_base": delta_vs_base or {},
              "reason": reason, "next_stage": next_stage, **extra}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


def append_stage_csv(path: str | Path, record: dict[str, Any]):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["stage", "base_stage", "feature_version", "seed", "promotion_status",
              "MAE", "RMSE", "Corr", "CCC", "transition_MAE", "rho", "transition_lambda", "checkpoint"]
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists: writer.writeheader()
        row = {key: record.get(key, "") for key in fields}
        row.update({key: record.get("valid_metrics", {}).get(key.lower(), record.get("valid_metrics", {}).get(key, "")) for key in ["MAE", "RMSE", "Corr", "CCC"]})
        writer.writerow(row)


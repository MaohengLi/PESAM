"""Fit and verify independent frozen audio and vision states for TriModel_PE.

Cache rows contain centered 11-class logits. The two columns always follow
audio, vision; text states come from the existing frozen text cache.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from .text_route_cache import file_sha256


MODALITIES = ("audio", "vision")
ORDINAL_BINS = 11
FORMAT = "tri_model_pe_av_ordinal_v1"
SPLITS = ("train", "valid", "test")


def _row_ids_and_splits(rows):
    sample_ids = [str(row["sample_id"]) for row in rows]
    if not sample_ids or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("A/V state manifests must have nonempty, unique sample IDs")
    splits = {name: [] for name in SPLITS}
    source_splits = {}
    for index, row in enumerate(rows):
        split = row["split"]
        if split not in splits:
            raise ValueError(f"Unexpected feature split: {split!r}")
        source = str(row.get("source_id") or "")
        if not source:
            raise ValueError(f"Missing source_id in A/V state sample {sample_ids[index]}")
        if source_splits.setdefault(source, split) != split:
            raise ValueError(f"A/V state cache source occurs across data splits: {source!r}")
        splits[split].append(index)
    if any(not indices for indices in splits.values()):
        raise ValueError("A/V state calibration needs separate train, valid, and test splits")
    return sample_ids, {name: np.asarray(indices, dtype=np.int64) for name, indices in splits.items()}


def _feature_signature(feature_cache, cfg):
    root = Path(feature_cache)
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dims = list(map(int, metadata["dims"]))
    if len(dims) != 3 or min(dims) <= 0:
        raise ValueError(f"Expected positive text/audio/vision feature widths, got {dims}")
    if int(cfg.get("ordinal_bins", ORDINAL_BINS)) != ORDINAL_BINS:
        raise ValueError("TriModel_PE uses 11 ordinal bins for both A/V states")
    expected_dims = list(cfg.get("full_feature_expected_dims", dims))
    if dims != expected_dims:
        raise ValueError(f"A/V feature widths {dims} differ from configured widths {expected_dims}")
    return {
        "dataset": str(cfg["dataset"]),
        "feature_version": cfg.get("feature_version"),
        "feature_dims": dims,
        "manifest_sha256": file_sha256(root / "manifest.jsonl"),
        "feature_sha256": file_sha256(root / "features.npz"),
        "feature_metadata_sha256": file_sha256(metadata_path),
    }


def _read_masks(archive, n_rows, *, start_modality=1):
    mask = archive["masks"]
    if mask.shape != (n_rows, 3) or not np.isin(mask, (0, 1)).all():
        raise ValueError("Feature cache needs binary text/audio/vision masks aligned with its manifest")
    return mask.astype(bool, copy=False)[:, start_modality:]


class ModalityAffectStateHead(nn.Module):
    """Map one modality's current-segment feature to centered ordinal logits."""

    def __init__(self, in_dim, hidden):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(0.10), nn.Linear(hidden, ORDINAL_BINS),
        )

    def forward(self, features):
        logits = self.network(features)
        return logits - logits.mean(dim=-1, keepdim=True)


def _labels(rows, indices):
    scores = np.asarray([rows[index]["label"] for index in indices], dtype=np.float32)
    if not np.isfinite(scores).all() or np.abs(scores).max() > 1.00001:
        raise ValueError("A/V ordinal heads require finite train and validation labels in [-1, 1]")
    return torch.from_numpy(scores)


@torch.inference_mode()
def _predict(head, features, batch_size, device):
    head.eval()
    return torch.cat([head(batch.to(device)).cpu() for batch in features.split(batch_size)], dim=0)


def _fit_one(features, available, rows, splits, options, modality_index, device, *, modality_name=None):
    name = modality_name if modality_name is not None else MODALITIES[modality_index]
    train_ids = splits["train"][available[splits["train"]]]
    valid_ids = splits["valid"][available[splits["valid"]]]
    present_ids = np.flatnonzero(available)
    if not train_ids.size or not valid_ids.size:
        raise ValueError(f"No available train or validation {name} features for state calibration")
    if not np.isfinite(features[present_ids]).all():
        raise ValueError(f"Nonfinite feature in a row marked as available: {name}")
    # Test labels never enter this function. Validation labels choose the epoch.
    y_train = _labels(rows, train_ids)
    y_valid = _labels(rows, valid_ids)
    mean = features[train_ids].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = features[train_ids].std(axis=0, dtype=np.float64).clip(min=1e-5).astype(np.float32)

    def normalized(indices):
        return torch.from_numpy((features[indices] - mean) / scale)

    x_train, x_valid = normalized(train_ids), normalized(valid_ids)
    centers = torch.linspace(-1, 1, ORDINAL_BINS)
    # Gaussian soft targets, using the same scale and sigma as V7.4 ordinal loss.
    target = torch.softmax(-((y_train[:, None] - centers) / 0.18).square() / 2, dim=-1)
    seed = options["seed"] + modality_index
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = ModalityAffectStateHead(features.shape[1], options["hidden"]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
    batch_size = options["batch_size"]
    best_mae, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, options["epochs"] + 1):
        head.train()
        for indices in torch.randperm(train_ids.size, generator=generator).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            log_probs = head(x_train[indices].to(device)).log_softmax(dim=-1)
            loss = -(target[indices].to(device) * log_probs).sum(dim=-1).mean()
            loss.backward()
            optimizer.step()
        valid_pred = (_predict(head, x_valid, batch_size, device).softmax(dim=-1) * centers).sum(dim=-1)
        mae = float((valid_pred - y_valid).abs().mean())
        if not math.isfinite(mae):
            raise ValueError(f"Nonfinite validation MAE for the {name} state head")
        history.append(mae)
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        if epoch - best_epoch >= options["patience"]:
            break
    head.load_state_dict(best_state)
    head.requires_grad_(False)
    result = np.zeros((len(rows), ORDINAL_BINS), dtype=np.float32)
    result[present_ids] = _predict(head, normalized(present_ids), batch_size, device).numpy()
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite frozen logits for {name}")
    weights = {"state_dict": best_state, "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale)}
    metrics = {
        "training_rows": int(train_ids.size), "validation_rows": int(valid_ids.size),
        "available_rows": int(present_ids.size), "best_epoch": best_epoch,
        "valid_mae": best_mae, "valid_mae_history": history,
    }
    return result, weights, metrics


def _state_fit_options(cfg):
    options = {
        "seed": int(cfg.get("seed", 42)),
        "hidden": int(cfg.get("av_state_hidden", 128)),
        "epochs": int(cfg.get("av_state_epochs", 15)),
        "patience": int(cfg.get("av_state_patience", 4)),
        "batch_size": int(cfg.get("av_state_batch_size", 64)),
        "lr": float(cfg.get("av_state_lr", 5e-4)),
        "weight_decay": float(cfg.get("av_state_weight_decay", 1e-4)),
    }
    if min(options[key] for key in ("hidden", "epochs", "patience", "batch_size")) < 1:
        raise ValueError("A/V state width, epochs, patience, and batch size must be positive")
    if (not math.isfinite(options["lr"]) or options["lr"] <= 0
            or not math.isfinite(options["weight_decay"]) or options["weight_decay"] < 0):
        raise ValueError("Invalid optimizer settings for A/V state calibration")
    return options


def build_tri_modal_history_cache(path, feature_cache, cfg, *, device="cpu"):
    """Train separate train-only A/V heads and cache their frozen outputs."""
    path, feature_cache = Path(path), Path(feature_cache)
    if path.suffix != ".npz":
        raise ValueError("A/V routing cache path must have the .npz extension")
    options = _state_fit_options(cfg)
    root = path.parent
    root.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    with lock.open("x"):
        pass
    published = []
    try:
        outputs = (path, path.with_suffix(".pt"), path.with_suffix(".json"))
        if any(output.exists() for output in outputs):
            raise FileExistsError(f"A/V state artifacts already exist at {path}")
        signature = _feature_signature(feature_cache, cfg)
        rows = [json.loads(line) for line in (feature_cache / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        sample_ids, splits = _row_ids_and_splits(rows)
        with np.load(feature_cache / "features.npz", allow_pickle=False) as archive:
            features = archive["features"].astype(np.float32, copy=False)
            present = _read_masks(archive, len(rows))
        dims = signature["feature_dims"]
        if features.shape != (len(rows), sum(dims)):
            raise ValueError("Feature cache matrix does not match manifest size or modality widths")
        _, audio, vision = np.split(features, [dims[0], dims[0] + dims[1]], axis=1)
        logits, weights, metrics = [], {}, {}
        for index, (name, values) in enumerate(zip(MODALITIES, (audio, vision))):
            cached, weights[name], metrics[name] = _fit_one(
                values, present[:, index], rows, splits, options, index, torch.device(device),
            )
            logits.append(cached)
        with tempfile.TemporaryDirectory(dir=root) as staging:
            archive_path, weights_path, metadata_path = [Path(staging) / out.name for out in outputs]
            np.savez_compressed(archive_path, logits=np.stack(logits, axis=1), present=present,
                                sample_ids=np.asarray(sample_ids))
            torch.save({"heads": weights, "options": options, "feature_signature": signature}, weights_path)
            metadata = {
                **signature, "format": FORMAT, "modalities": list(MODALITIES),
                "class_count": ORDINAL_BINS, "labels_scale": [-1, 1], "logits_row_centered": True,
                "normalization_fit_split": "train", "supervision_split": "train",
                "checkpoint_selection_split": "valid", "checkpoint_selection_metric": "expected_score_mae",
                "test_labels_used": False, "rows": len(rows), "complete": True,
                "split_rows": {name: int(ids.size) for name, ids in splits.items()},
                "source_disjoint_splits": True, "options": options, "heads": metrics,
                "cache_sha256": file_sha256(archive_path), "heads_sha256": file_sha256(weights_path),
            }
            metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
            # Publish metadata last; its presence is the cache completion marker.
            for source, output in zip((archive_path, weights_path, metadata_path), outputs):
                source.replace(output)
                published.append(output)
        return metadata
    except BaseException:
        for output in published:
            output.unlink(missing_ok=True)
        raise
    finally:
        lock.unlink()


def load_tri_modal_history_cache(path, rows, feature_cache, cfg):
    """Return verified audio/vision states [rows, 2, 11] and their provenance."""
    path = Path(path)
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    sample_ids, splits = _row_ids_and_splits(rows)
    expected = {
        **_feature_signature(feature_cache, cfg),
        "format": FORMAT, "modalities": list(MODALITIES), "class_count": ORDINAL_BINS,
        "logits_row_centered": True, "test_labels_used": False, "complete": True,
        "source_disjoint_splits": True, "normalization_fit_split": "train",
        "supervision_split": "train", "checkpoint_selection_split": "valid",
        "rows": len(rows), "split_rows": {name: int(indices.size) for name, indices in splits.items()},
        "cache_sha256": file_sha256(path),
    }
    if mismatched := [key for key, value in expected.items() if metadata.get(key) != value]:
        raise ValueError(f"A/V route state cache provenance mismatch: {', '.join(mismatched)}")
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["sample_ids"].tolist()
        logits = archive["logits"]
        present = archive["present"]
    with np.load(Path(feature_cache) / "features.npz", allow_pickle=False) as archive:
        feature_presence = _read_masks(archive, len(rows))
    if ids != sample_ids or logits.shape != (len(rows), 2, ORDINAL_BINS) or logits.dtype != np.float32:
        raise ValueError("A/V route logits do not match the feature rows, order, or expected shape")
    if present.dtype != np.bool_ or not np.array_equal(present, feature_presence):
        raise ValueError("A/V route state availability differs from the original masks")
    if not np.isfinite(logits).all() or np.any(logits[~present] != 0):
        raise ValueError("A/V route state logits must be finite and zero for unavailable modalities")
    if not np.allclose(logits.mean(axis=-1), 0.0, rtol=0, atol=1e-5):
        raise ValueError("A/V route logits must be centered over the ordinal dimension")
    return logits, metadata

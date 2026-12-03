"""End-to-end supervised training for a decoder LoRA trajectory model."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import random
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import write_json
from .backbone_identity import backbone_identity, training_identity, validate_warmstart_identity
from .lora_model import (LoRATrajectoryRegressor, build_trajectory_prompt,
                         load_qwen_tokenizer, trajectory_tokenizer_kwargs)
from .metrics import SIMS_CLASSIFICATION_PROTOCOL, metrics
from .train import history_indices


class LoRASamples(Dataset):
    """A target row plus its causal feature history and text trajectory prompt."""

    def __init__(
        self,
        indices,
        history,
        rows,
        x,
        masks,
        y,
        tokenizer,
        text_input_mode="normal",
        text_context_mode="full",
        history_feature_mode="full",
        build_prompts=True,
    ):
        self.indices = list(indices)
        self.history = history
        self.rows = rows
        self.x = x
        self.masks = masks
        self.y = y
        self.text_input_mode = text_input_mode
        self.text_context_mode = str(text_context_mode)
        self.history_feature_mode = str(history_feature_mode)
        self.prompts = {}
        for i in (self.indices if build_prompts else ()):
            prompt_rows = [dict(rows[j]) for j in history[i]]
            if self.text_context_mode == "current_only" and prompt_rows:
                prompt_rows = [prompt_rows[-1]]
            if text_input_mode == "disabled":
                for row in prompt_rows:
                    row["text"] = "[text modality disabled]"
            self.prompts[i] = build_trajectory_prompt(prompt_rows, tokenizer)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        sequence = self.history[index]
        sequence_masks = self.masks[sequence]
        if self.history_feature_mode == "current_only" and len(sequence) > 1:
            sequence_masks = sequence_masks.copy()
            sequence_masks[:-1] = False
        return (
            self.x[sequence],
            sequence_masks,
            float(self.y[index]),
            index,
            self.prompts.get(index, ""),
            self.y[sequence],
        )


def make_collate(tokenizer, max_length: int, *, encode_prompt_batch=None):
    def collate(batch):
        max_steps = max(len(item[0]) for item in batch)
        feature_dim = batch[0][0].shape[-1]
        modality_count = batch[0][1].shape[-1]
        x = torch.zeros(len(batch), max_steps, feature_dim, dtype=torch.float32)
        masks = torch.zeros(len(batch), max_steps, modality_count, dtype=torch.bool)
        lengths = []
        labels = []
        indices = []
        prompts = []
        sequence_labels = torch.zeros(len(batch), max_steps, dtype=torch.float32)
        for row, (sequence, sequence_masks, label, index, prompt, seq_y) in enumerate(batch):
            length = len(sequence)
            x[row, :length] = torch.as_tensor(sequence, dtype=torch.float32)
            masks[row, :length] = torch.as_tensor(sequence_masks, dtype=torch.bool)
            lengths.append(length)
            labels.append(label)
            indices.append(index)
            prompts.append(prompt)
            sequence_labels[row, :length] = torch.as_tensor(seq_y, dtype=torch.float32)
        lengths = torch.tensor(lengths, dtype=torch.long)
        if encode_prompt_batch is None:
            encoded = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=int(max_length),
                return_tensors="pt",
                **trajectory_tokenizer_kwargs(tokenizer),
            )
        else:
            encoded = encode_prompt_batch(prompts, masks, lengths, indices)
        return (
            x,
            masks,
            lengths,
            torch.tensor(labels, dtype=torch.float32),
            indices,
            encoded,
            sequence_labels,
        )

    return collate


def _reorder_history(history, mode: str, seed: int):
    """Apply an ablation order while keeping the current step fixed last."""
    mode = str(mode or "original").lower()
    if mode in {"original", "pseudo", "verified"}:
        return history
    if mode not in {"shuffle", "shuffled", "random"}:
        raise ValueError(f"Unsupported history_order={mode!r}")
    reordered = []
    for index, sequence in enumerate(history):
        sequence = list(sequence)
        if len(sequence) <= 2:
            reordered.append(sequence)
            continue
        past = sequence[:-1]
        random.Random(int(seed) + int(index)).shuffle(past)
        reordered.append(past + [sequence[-1]])
    return reordered


def _predictions_by_index(rows, predictions):
    lookup = {str(row["sample_id"]): index for index, row in enumerate(rows)}
    return {
        lookup[str(item["sample_id"])]: item
        for item in predictions
        if str(item["sample_id"]) in lookup
    }


def _trajectory_metrics(rows, history, predictions):
    """Evaluate one-step sentiment changes without affecting checkpoint choice."""
    prediction_by_index = _predictions_by_index(rows, predictions)
    true_delta, pred_delta = [], []
    for index, item in prediction_by_index.items():
        sequence = history[index]
        if len(sequence) < 2:
            continue
        previous = sequence[-2]
        if previous not in prediction_by_index:
            continue
        true_delta.append(float(rows[index]["label"]) - float(rows[previous]["label"]))
        pred_delta.append(float(item["prediction"]) - float(prediction_by_index[previous]["prediction"]))
    if not true_delta:
        return {
            "trajectory_pairs": 0,
            "delta_mae": None,
            "delta_rmse": None,
            "delta_direction_accuracy": None,
            "delta_pearson": None,
        }
    true = np.asarray(true_delta, dtype=np.float64)
    pred = np.asarray(pred_delta, dtype=np.float64)
    direction = np.sign(true) == np.sign(pred)
    delta_pearson = None
    if true.std() > 0.0 and pred.std() > 0.0:
        delta_pearson = float(np.corrcoef(true, pred)[0, 1])
    return {
        "trajectory_pairs": int(true.size),
        "delta_mae": float(np.mean(np.abs(true - pred))),
        "delta_rmse": float(np.sqrt(np.mean((true - pred) ** 2))),
        "delta_direction_accuracy": float(np.mean(direction) * 100.0),
        "delta_pearson": delta_pearson,
    }


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_non_qwen_modules(model: LoRATrajectoryRegressor, device: torch.device, quantized: bool):
    if not quantized and not getattr(model.qwen, "pesh_offloaded_projections", ()):
        model.to(device)
        return
    # Quantized and CPU-offloaded weights have already been placed by the
    # backbone loader. Move the trainable fusion modules separately.
    for name, module in model.named_children():
        if name != "qwen":
            module.to(device)
    model.ordinal_centers.data = model.ordinal_centers.data.to(device)
    if hasattr(model, "af_alpha_eval"):
        model.af_alpha_eval.data = model.af_alpha_eval.data.to(device)


def _move_encoded(encoded, device):
    return {
        key: _move_encoded(value, device) if isinstance(value, dict) else value.to(device)
        for key, value in encoded.items()
    }


def _trainable_state_tensors(model):
    """Select the complete compact-checkpoint contract without copying tensors."""
    state = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad or (getattr(model, 'frozen_fusion_llm', False)
                                      and name.startswith('qwen.') and 'lora_' in name)
    }
    if hasattr(model, "af_alpha_eval"):
        state["af_alpha_eval"] = model.af_alpha_eval
    return state


def _trainable_state(model):
    return {name: tensor.detach().cpu().clone()
            for name, tensor in _trainable_state_tensors(model).items()}


def _load_trainable_state(model, state):
    """Restore a complete compact checkpoint, validating before any weight copy.

    Warm-start migration uses its own loader and may intentionally omit fresh
    modules. This restore path must contain exactly what ``_trainable_state``
    saves, including inherited frozen LoRA weights and the AF selection buffer.
    """
    if not isinstance(state, Mapping):
        raise RuntimeError("LoRA checkpoint state must be a parameter mapping")
    expected = _trainable_state_tensors(model)
    required, supplied = set(expected), set(state)
    if supplied != required:
        raise RuntimeError(
            f"LoRA checkpoint parameter mismatch: missing={sorted(required-supplied)[:5]}, "
            f"unexpected={sorted(supplied-required, key=str)[:5]}"
        )
    invalid_tensors = [name for name in expected if not isinstance(state[name], torch.Tensor)]
    if invalid_tensors:
        raise RuntimeError(f"LoRA checkpoint contains non-tensor parameters: {invalid_tensors[:5]}")
    shape_mismatch = [
        f"{name}: expected {tuple(tensor.shape)}, got {tuple(state[name].shape)}"
        for name, tensor in expected.items() if tensor.shape != state[name].shape
    ]
    if shape_mismatch:
        raise RuntimeError(f"LoRA checkpoint shape mismatch: {shape_mismatch[:5]}")
    if hasattr(model, "af_alpha_eval"):
        alpha = state["af_alpha_eval"]
        if (alpha.numel() != 1 or alpha.dtype != torch.float64
                or not bool(torch.isfinite(alpha).all()) or not 0 <= float(alpha) <= 1):
            raise RuntimeError("V7.5_AF checkpoint must include its selected float64 alpha")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_required = required.intersection(missing)
    if unexpected or missing_required:
        raise RuntimeError(
            f"LoRA checkpoint restore mismatch: missing={sorted(missing_required)[:5]}, "
            f"unexpected={unexpected[:5]}"
        )
    # Frozen parameters and static buffers outside the compact contract remain
    # at their model/initialization values and are intentionally absent.
    return missing


def _package_version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sha256_file(path: Path):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _soft_ordinal_loss(logits: torch.Tensor, score: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a soft target around the continuous label."""
    sigma = 0.18
    target = torch.softmax(-((score[:, None] - centers[None, :]) ** 2) / (2 * sigma * sigma), dim=-1)
    return -(target * torch.log_softmax(logits.float(), dim=-1)).sum(-1).mean()


def _inverse_frequency_weights(values: np.ndarray, classes: int) -> list[float]:
    """Return normalized inverse-frequency weights from TRAIN labels only."""
    counts = np.bincount(values.astype(np.int64), minlength=classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (float(classes) * counts)
    weights /= weights.mean()
    return weights.astype(np.float32).tolist()


def _selection_value(score: dict[str, float | None], cfg: dict[str, Any]) -> float:
    """Validation objective; old V1 keeps MAE-only selection by default."""
    mode = str(cfg.get("selection_metric", "mae"))
    if mode == "mae":
        return float(score["mae"])
    if mode == "ccc":
        # CCC is higher-is-better, so expose its negative direction through
        # the common lower-is-better selection interface.
        return 1.0 - float(score.get("ccc") or 0.0)
    if mode != "composite":
        raise ValueError(f"Unsupported selection_metric={mode!r}")
    # Normalize the heterogeneous metrics to a lower-is-better score.  The
    # regression terms retain priority, while CICA/Acc-3 prevent a checkpoint
    # from improving MAE by collapsing near the classification boundaries.
    weights = cfg.get(
        "selection_weights",
        {"mae": 0.35, "rmse": 0.15, "ccc": 0.20, "acc2": 0.15, "acc3": 0.15},
    )
    return float(
        float(weights.get("mae", 0.35)) * float(score["mae"]) / 0.5
        + float(weights.get("rmse", 0.15)) * float(score["rmse"]) / 0.5
        + float(weights.get("ccc", 0.20)) * (1.0 - float(score["ccc"] or 0.0))
        + float(weights.get("acc2", 0.15)) * (1.0 - float(score.get("acc2", 0.0)) / 100.0)
        + float(weights.get("acc3", 0.15)) * (1.0 - float(score.get("acc3", 0.0)) / 100.0)
    )


def _multimodal_contrastive_loss(
    features: torch.Tensor,
    masks: torch.Tensor,
    lengths: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Align same-step modality pairs and contrast different trajectory steps.

    The training batch is intentionally kept at one sample for Qwen3-8B.  A
    batch-only InfoNCE objective would therefore have no negatives.  We use
    valid steps in the causal history as negatives instead; the diagonal of
    each modality-pair similarity matrix is the positive same-step pair.
    Missing modalities and padded steps are excluded before constructing the
    matrix.  Pairs with fewer than two valid steps contribute zero safely.
    """
    if features.ndim != 4 or masks.ndim != 3:
        raise ValueError("contrastive features must be [B,T,M,D] and masks [B,T,M]")
    temperature = max(float(temperature), 1e-4)
    step_valid = torch.arange(features.shape[1], device=features.device)[None, :] < lengths[:, None]
    losses = []
    for first in range(features.shape[2]):
        for second in range(first + 1, features.shape[2]):
            valid = step_valid & masks[..., first].bool() & masks[..., second].bool()
            if int(valid.sum().item()) < 2:
                continue
            z_first = torch.nn.functional.normalize(features[..., first, :][valid].float(), dim=-1)
            z_second = torch.nn.functional.normalize(features[..., second, :][valid].float(), dim=-1)
            logits = z_first @ z_second.transpose(0, 1) / temperature
            target = torch.arange(logits.shape[0], device=logits.device)
            losses.append(
                0.5
                * (
                    torch.nn.functional.cross_entropy(logits, target)
                    + torch.nn.functional.cross_entropy(logits.transpose(0, 1), target)
                )
            )
    if not losses:
        return features.float().sum() * 0.0
    return torch.stack(losses).mean()


def _loss(outputs, labels, model, cfg, sequence_labels=None, lengths=None, epoch=0):
    prediction = outputs['prediction'].float()
    target = labels.float()
    primary_kind = str(cfg.get('primary_loss', 'smooth_l1'))
    if primary_kind == 'mae':
        primary = torch.nn.functional.l1_loss(prediction, target)
    elif primary_kind == 'smooth_l1':
        primary = torch.nn.functional.smooth_l1_loss(
            prediction, target, beta=float(cfg.get('primary_smooth_l1_beta', 1.0)))
    else:
        raise ValueError(f'Unsupported primary_loss: {primary_kind}')
    aux_score = torch.nn.functional.smooth_l1_loss(outputs["text_score"].float(), labels.float())
    direct_score = torch.nn.functional.smooth_l1_loss(outputs["text_prediction"].float(), labels.float())
    mm_score = torch.zeros((), device=labels.device)
    if "mm_prediction" in outputs:
        mm_score = torch.nn.functional.smooth_l1_loss(outputs["mm_prediction"].float(), labels.float())
    ordinal = _soft_ordinal_loss(outputs["ordinal_logits"], labels, model.ordinal_centers)
    aux_weight = float(cfg.get("aux_loss_weight", 0.10))
    text_weight = float(cfg.get("text_loss_weight", 0.05))
    ordinal_weight = float(cfg.get("ordinal_loss_weight", 0.02))
    total = primary
    if aux_weight > 0.0:
        total = total + aux_weight * aux_score
    if text_weight > 0.0:
        total = total + text_weight * direct_score
    if ordinal_weight > 0.0:
        total = total + ordinal_weight * ordinal
    cica_loss = torch.zeros((), device=labels.device)
    acc3_loss = torch.zeros((), device=labels.device)
    transition_loss = torch.zeros((), device=labels.device)
    contrastive_loss = torch.zeros((), device=labels.device)
    alignment_loss = torch.zeros((), device=labels.device)
    cot_loss = outputs.get("cot_loss", torch.zeros((), device=labels.device))
    cot_tokens = outputs.get("cot_tokens", torch.zeros((), device=labels.device))
    # V5.1 MAE-first ablation: cross-modal attention must be learned by the
    # end-to-end prediction objective.  Alignment tensors are still emitted
    # for tracing/diagnostics, but no direct alignment gradient is applied
    # when ``alignment_objective: mae_only`` is selected in the config.
    alignment_objective = str(cfg.get("alignment_objective", "enabled")).lower()
    if alignment_objective != "mae_only" and "alignment_features" in outputs and lengths is not None:
        alignment_masks = outputs.get("alignment_masks")
        if alignment_masks is not None:
            alignment_loss = _multimodal_contrastive_loss(
                outputs["alignment_features"],
                alignment_masks,
                lengths,
                cfg.get("alignment_temperature", 0.07),
            )
    if "contrastive_features" in outputs and lengths is not None:
        # The modality masks are passed through the batch in ``_loss`` via
        # ``lengths`` only for legacy compatibility; the model stores the
        # masks alongside the projected features when this objective is on.
        contrastive_masks = outputs.get("contrastive_masks")
        if contrastive_masks is not None:
            contrastive_loss = _multimodal_contrastive_loss(
                outputs["contrastive_features"],
                contrastive_masks,
                lengths,
                cfg.get("contrastive_temperature", 0.07),
            )
    if "transition_prediction" in outputs and sequence_labels is not None and lengths is not None:
        # history states represent positions [0, length-2]; first position has no predecessor.
        pred = outputs["transition_prediction"]
        target = sequence_labels[:, 1:] - sequence_labels[:, :-1]
        valid = torch.arange(pred.shape[1], device=pred.device)[None, :] >= 1
        valid &= torch.arange(pred.shape[1], device=pred.device)[None, :] < (lengths[:, None] - 1)
        if valid.any():
            transition_loss = torch.nn.functional.smooth_l1_loss(pred[valid].float(), target[valid].float())
    if "cica_logits" in outputs:
        cica_target = (labels >= 0.0).long()
        cica_weights = cfg.get("cica_class_weights")
        weight = None if cica_weights is None else torch.as_tensor(
            cica_weights, dtype=torch.float32, device=labels.device
        )
        cica_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            outputs["cica_logits"].float(), cica_target.float()
        )
        if weight is not None:
            sample_weight = weight[cica_target]
            cica_loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    outputs["cica_logits"].float(), cica_target.float(), reduction="none"
                )
                * sample_weight
            ).mean()
    if "acc3_logits" in outputs:
        acc3_target = torch.where(labels <= -0.1, 0, torch.where(labels <= 0.1, 1, 2)).long()
        acc3_weights = cfg.get("acc3_class_weights")
        weight = None if acc3_weights is None else torch.as_tensor(
            acc3_weights, dtype=torch.float32, device=labels.device
        )
        acc3_loss = torch.nn.functional.cross_entropy(
            outputs["acc3_logits"].float(), acc3_target, weight=weight
        )
    for w_key, term in (
        ("cica_loss_weight", cica_loss),
        ("acc3_loss_weight", acc3_loss),
        ("mm_loss_weight", mm_score),
        ("multimodal_contrastive_weight", contrastive_loss),
        ("alignment_loss_weight", alignment_loss),
        ("cot_loss_weight", cot_loss),
    ):
        w_val = float(cfg.get(w_key, 0.0))
        if w_val > 0.0:
            total = total + w_val * term
    lambda_transition = float(cfg.get("transition_lambda", 0.01))
    if int(epoch) == 0:
        lambda_transition = 0.0
    if lambda_transition > 0.0:
        total = total + lambda_transition * transition_loss
    graph_node_loss = torch.zeros((), device=labels.device)
    graph_delta_loss = torch.zeros((), device=labels.device)
    graph_node_weight = float(cfg.get('graph_node_weight', 0.02))
    graph_delta_weight = 0.0
    if 'graph_valence' in outputs and sequence_labels is not None:
        from .lora_model_v7 import graph_losses
        graph_node_loss, graph_delta_loss = graph_losses(outputs, sequence_labels)
        if graph_node_weight > 0.0:
            total = total + graph_node_weight * graph_node_loss
        if epoch >= int(cfg.get('graph_delta_warmup_epochs', 1)):
            graph_delta_weight = float(cfg.get('graph_delta_weight', 0.01))
            if graph_delta_weight > 0.0:
                total = total + graph_delta_weight * graph_delta_loss
    return total, {
        "loss": float(total.detach().cpu()),
        "reg_loss": float(primary.detach().cpu()),
        "aux_loss": float(aux_score.detach().cpu()),
        "ordinal_loss": float(ordinal.detach().cpu()),
        "cica_loss": float(cica_loss.detach().cpu()),
        "acc3_loss": float(acc3_loss.detach().cpu()),
        "mm_loss": float(mm_score.detach().cpu()),
        "transition_loss": float(transition_loss.detach().cpu()),
        "contrastive_loss": float(contrastive_loss.detach().cpu()),
        "alignment_loss": float(alignment_loss.detach().cpu()),
        "cot_loss": float(cot_loss.detach().cpu()),
        "cot_tokens": float(cot_tokens.detach().cpu()),
        "graph_node_loss": float(graph_node_loss.detach().cpu()),
        "graph_delta_loss": float(graph_delta_loss.detach().cpu()),
        "text_direct_loss": float(direct_score.detach().cpu()),
        "train_mae": float((prediction.detach()-target).abs().mean().cpu()),
        "train_mse": float((prediction.detach()-target).square().mean().cpu()),
        "weighted_text_expect": float((aux_weight * aux_score).detach().cpu()) if aux_weight > 0.0 else 0.0,
        "weighted_text_direct": float((text_weight * direct_score).detach().cpu()) if text_weight > 0.0 else 0.0,
        "weighted_ordinal": float((ordinal_weight * ordinal).detach().cpu()) if ordinal_weight > 0.0 else 0.0,
        "weighted_node": float((graph_node_weight * graph_node_loss).detach().cpu()) if graph_node_weight > 0.0 else 0.0,
        "weighted_delta": float((graph_delta_weight * graph_delta_loss).detach().cpu()) if graph_delta_weight > 0.0 else 0.0,
        "effective_graph_delta_weight": graph_delta_weight,
    }


def _evaluate(model, loader, rows, device, cfg, *, return_trace: bool = False):
    model.eval()
    is_af = cfg.get("model_version") == "v7_5_af"
    joint_predictions, concat_predictions = [], []
    route_records = []
    labels, predictions, text_scores, mm_predictions, llm_predictions, alphas, indices, traces = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for x, masks, lengths, y, batch_indices, encoded, _sequence_labels in loader:
            outputs = model(
                x.to(device),
                masks.to(device),
                lengths.to(device),
                **_move_encoded(encoded, device),
                return_trace=return_trace,
            )
            labels.extend(y.tolist())
            predictions.extend(outputs["prediction"].float().cpu().tolist())
            if is_af:
                joint_predictions.extend(outputs["prediction_joint"].float().cpu().tolist())
                concat_predictions.extend(outputs["prediction_concat"].float().cpu().tolist())
            text_scores.extend(outputs["text_score"].float().cpu().tolist())
            mm_predictions.extend(outputs.get("mm_prediction", outputs["prediction"]).float().cpu().tolist())
            llm_predictions.extend(outputs.get("llm_prediction", outputs["text_prediction"]).float().cpu().tolist())
            alpha_value = outputs.get("fusion_alpha")
            if alpha_value is None:
                alphas.extend([None] * len(batch_indices))
            else:
                alphas.extend([float(alpha_value.detach().cpu())] * len(batch_indices))
            indices.extend(batch_indices)
            if 'graph_route_type' in outputs:
                for row, sample_index in enumerate(batch_indices):
                    record = dict(
                        route_type=int(outputs['graph_route_type'][row]),
                        route_d1=float(outputs['graph_route_d1'][row]),
                        route_d2=float(outputs['graph_route_d2'][row]),
                        selected_history_count=int(outputs['graph_route_selected_count'][row]))
                    if "atomic_choices" in outputs:
                        from .atomic_cot_batch import prediction_evidence
                        sid = rows[sample_index]["sample_id"]
                        record.update(prediction_evidence(outputs, encoded, row,
                            loader.dataset.atomic_tokenizer, loader.dataset.atomic_records[sid]))
                    if 'graph_route_type_by_modality' in outputs:
                        modalities = ('text', 'audio', 'vision')
                        sequence = loader.dataset.history[sample_index]
                        selected = outputs['graph_route_selected_by_modality'][row, :len(sequence)].tolist()
                        record.update(
                            route_type_by_modality=dict(zip(modalities, outputs['graph_route_type_by_modality'][row].tolist())),
                            route_d1_by_modality=dict(zip(modalities, outputs['graph_route_d1_by_modality'][row].tolist())),
                            route_d2_by_modality=dict(zip(modalities, outputs['graph_route_d2_by_modality'][row].tolist())),
                            selected_history_sample_ids_by_modality={
                                name: [rows[index]['sample_id'] for index, mask in zip(sequence, selected) if mask[column]]
                                for column, name in enumerate(modalities)
                            },
                            union_selected_history_count=int(outputs['graph_route_union_selected_count'][row]),
                        )
                    route_records.append(record)
            if return_trace and "trace" in outputs:
                trace = outputs["trace"]
                for row, sample_index in enumerate(batch_indices):
                    traces.append({
                        "index": int(sample_index),
                        "step_valid_mask": trace["step_valid_mask"][row].cpu().tolist(),
                        "modality_valid_mask": trace["modality_valid_mask"][row].cpu().tolist(),
                        "qwen_representation": trace["qwen_representation"][row].cpu().tolist(),
                        "router_weights": None if trace.get("router_weights") is None else trace["router_weights"][row].cpu().tolist(),
                    })
                    for key, value in trace.items():
                        if key.startswith('graph_'):
                            traces[-1][key] = value[row].float().cpu().tolist() if value.is_floating_point() else value[row].cpu().tolist()
                    if cfg.get("model_version") in {"v7_6_dual_fusion", "v7_5_fusion_control", "v7_5_af"}:
                        for key in ("fusion_vector", "current_representation", "selected_history_representation",
                                    "history_active"):
                            if key in trace:
                                traces[-1][key] = trace[key][row].detach().cpu().tolist()
                    traces[-1]['sample_id'] = rows[sample_index]['sample_id']
                    traces[-1]['node_ids'] = [rows[j]['sample_id'] for j in loader.dataset.history[sample_index]]
    if is_af:
        from .pesh_score_fusion import fuse_scores
        alpha = float(model.af_alpha_eval.detach().cpu())
        fused = fuse_scores(concat_predictions, joint_predictions, alpha)
        if not np.allclose(fused, predictions, rtol=0, atol=1e-6):
            raise RuntimeError("V7.5_AF model output differs from its checkpointed readout weight")
        predictions = fused.tolist()
        alphas = [alpha] * len(indices)
    clip_to = 1.0 if bool(cfg.get("clip_eval", False)) else None
    score = metrics(labels, predictions, clip_to=clip_to)
    predictions_out = [
        {
            "sample_id": rows[i]["sample_id"],
            "label": float(label),
            "prediction": float(prediction),
            "text_score": float(text_score),
            "mm_prediction": float(mm_prediction),
            "llm_prediction": float(llm_prediction),
            "fusion_alpha": alpha,
        }
        for i, label, prediction, text_score, mm_prediction, llm_prediction, alpha in zip(indices, labels, predictions, text_scores, mm_predictions, llm_predictions, alphas)
    ]
    if route_records:
        if len(route_records) != len(predictions_out):
            raise RuntimeError('Routing/prediction record alignment mismatch')
        for prediction, routing in zip(predictions_out,route_records):
            prediction.update(routing)
    if is_af:
        for row, index, joint, concat in zip(predictions_out, indices, joint_predictions, concat_predictions):
            row.update(prediction_joint=joint, prediction_concat=concat, alpha_joint_weight=alpha,
                       source_id=rows[index]["source_id"], split=rows[index]["split"])
    return score, predictions_out, traces


def _generate_cot_artifacts(model, loader, rows, device, tokenizer, out: Path, cfg):
    """Generate a small auditable set of visible COT responses after fitting."""
    if not hasattr(model, "generate_cot"):
        return
    limit = max(0, int(cfg.get("cot_generation_samples", 8)))
    if limit == 0:
        return
    model.eval()
    records = []
    with torch.no_grad():
        for bx, bm, bn, by, batch_indices, encoded, _sequence_labels in loader:
            encoded_device = _move_encoded(encoded, device)
            prompt_lengths = encoded_device["cot_prompt_lengths"].long()
            width = int(prompt_lengths.max().item())
            prompt_ids = encoded_device["input_ids"][:, :width].clone()
            prompt_mask = encoded_device["attention_mask"][:, :width].clone()
            for row, prompt_length in enumerate(prompt_lengths.tolist()):
                prompt_ids[row, prompt_length:] = tokenizer.pad_token_id
                prompt_mask[row, prompt_length:] = 0
            output = model(
                bx.to(device),
                bm.to(device),
                bn.to(device),
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                evidence_positions=encoded_device["evidence_positions"],
                routed_masks=encoded_device["routed_masks"],
                route=encoded_device["route"],
                regression_positions=prompt_lengths - 1,
                cot_labels=None,
            )
            generated = model.generate_cot(
                prompt_ids,
                prompt_mask,
                encoded_device["evidence_positions"],
                output["current_representation"],
                output["history_representation"],
                output["cot_evidence_active"],
                max_new_tokens=int(cfg.get("cot_generation_max_new_tokens", 96)),
            )
            for row, sample_index in enumerate(batch_indices):
                token_ids = generated[row].detach().cpu().tolist()
                text = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
                records.append({
                    "sample_id": rows[sample_index]["sample_id"],
                    "label": float(by[row]),
                    "prediction": float(output["prediction"][row].detach().cpu()),
                    "generated_reasoning": text,
                    "token_count": len(token_ids),
                })
                if len(records) >= limit:
                    break
            if len(records) >= limit:
                break
    with (out / "cot_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_json(out / "cot_generation_summary.json", {
        "samples": len(records),
        "max_new_tokens": int(cfg.get("cot_generation_max_new_tokens", 96)),
        "prompt_mode": "explicit_step_by_step_visible_rationale",
    })


def _save_artifacts(model, tokenizer, out: Path, mean, scale, cfg, dims):
    adapter = out / "qwen_lora_adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    model.qwen.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(out / "tokenizer")
    fusion_state = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and not name.startswith("qwen.")
    }
    if hasattr(model, "af_alpha_eval"):
        fusion_state["af_alpha_eval"] = model.af_alpha_eval.detach().cpu().clone()
    torch.save(
        {
            "state_dict": fusion_state,
            "dims": list(dims),
            "mean": mean,
            "scale": scale,
            "config": cfg,
            "qwen_hidden": model.qwen_dim,
            "backbone_identity": backbone_identity(cfg),
            "training_identity": training_identity(cfg),
        },
        out / "fusion_head.pt",
    )


def _save_named_checkpoint(out: Path, name: str, state: dict[str, torch.Tensor], epoch: int,
                           valid_score: dict[str, float | None], objective: float,
                           cfg: dict[str, Any] | None = None):
    """Persist a trainable-state checkpoint with its validation provenance.

    The Qwen base weights remain in the local model directory; this file stores
    only LoRA and fusion/head parameters, matching ``_load_trainable_state``.
    """
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": state,
            "epoch": epoch,
            "valid": dict(valid_score),
            "objective": float(objective),
            "checkpoint": str(name),
            **({"alpha_joint_weight": float(state["af_alpha_eval"]),
                "framework_name": "V7.5_AF"} if "af_alpha_eval" in state else {}),
            **({"backbone_identity": backbone_identity(cfg),
                "training_identity": training_identity(cfg)} if cfg is not None else {}),
        },
        checkpoint_dir / f"{name}.pt",
    )


def fit_lora(cfg: dict[str, Any], out, limit=None):
    """Train and evaluate decoder LoRA with the existing multimodal features."""
    from .v75_multimodel_contextual import validate as validate_history_modalities
    validate_history_modalities(cfg)
    model_version = str(cfg.get("model_version", "v1_late_fusion"))
    is_cot = model_version == "v7_5_cot"
    is_atomic = model_version == "v7_5_atomic_cot"
    is_dual_fusion = model_version == "v7_6_dual_fusion"
    is_fusion_control = model_version == "v7_5_fusion_control"
    is_af = model_version == "v7_5_af"
    is_evidence_prompt = is_af or is_dual_fusion or is_fusion_control or model_version in {"v7_5_evidence_prompt", "v7_5_cot", "v7_5_atomic_cot"}
    is_tri_model_pe = model_version == "v7_4_tri_model_pe"
    tri_state_source = cfg.get("tri_state_source", "native")
    is_tri_omni = is_tri_model_pe and tri_state_source == "omni_text_vision"
    selective_graph = model_version in {
        "v7_3_text_selective", "v7_4_mae_text_selective", "v7_4_change_sequence",
        "v7_5_evidence_prompt", "v7_5_cot", "v7_5_atomic_cot", "v7_4_tri_model_pe", "v7_6_dual_fusion", "v7_5_fusion_control", "v7_5_af",
    }
    if is_af:
        if (cfg.get("cot_enabled") or cfg.get("engineering_recipe") in {"v7_5", "v7_6_w1024"}
                or bool(cfg.get("clip_eval", False)) or cfg.get("checkpoint_mode") != "mae_only"
                or cfg.get("selection_metric", "mae") != "mae" or float(cfg.get("af_train_alpha", .5)) != .5):
            raise ValueError("V7.5_AF requires ordinary full-epoch MAE training, alpha_train=0.5 and no clipping")
        cfg = dict(cfg, framework_name="V7.5_AF", af_train_alpha=0.5,
                   af_alpha_selection="full_validation_mae_after_each_epoch",
                   af_alpha_role="joint_weight", af_test_policy="restore_best_theta_and_alpha_no_refit")
    if is_dual_fusion and (cfg.get("cot_enabled") or cfg.get("engineering_recipe") in {"v7_5", "v7_6_w1024"}):
        raise ValueError("V7.6 dual fusion uses the full-history V7.5 evidence-prompt training recipe")
    if is_fusion_control:
        if cfg.get("cot_enabled") or cfg.get("engineering_recipe") in {"v7_5", "v7_6_w1024"}:
            raise ValueError("Fusion controls require the unchanged V7.5 evidence training recipe")
        if cfg.get("fusion_control_mode") not in {"joint_only", "late_concat"}:
            raise ValueError("Missing fusion control mode")
    if is_atomic:
        if cfg.get("atomic_condition") not in {"fixed", "generated"} or not cfg.get("atomic_records"):
            raise ValueError("Atomic evidence requires atomic_condition and atomic_records")
        if cfg.get("cot_enabled", False) or cfg.get("selection_metric", "mae") != "mae":
            raise ValueError("Atomic evidence uses the V7.5 backbone and valid MAE checkpoint selection")
        if cfg.get("engineering_recipe") in {"v7_5", "v7_6_w1024"}:
            raise ValueError("Atomic evidence uses the standard V7.5 fit and epoch evaluation")
    if is_tri_model_pe:
        if tri_state_source not in {"native", "omni_text_vision"}:
            raise ValueError(f"Unknown TriModel_PE state source: {tri_state_source!r}")
        for key, expected in {
            "history_selection": "tri_modal_pe", "history_scope": "same_split",
            "history_order": "original", "history_feature_mode": "full",
            "text_context_mode": "current_only",
        }.items():
            if cfg.get(key) != expected:
                raise ValueError(f"TriModel_PE requires {key}={expected!r}")
        route_keys = (
            ("tri_omni_routing_logits_cache",)
            if is_tri_omni else ("av_routing_logits_cache", "routing_logits_cache")
        )
        for key in (*route_keys, "routing_teacher_checkpoint", "init_checkpoint", "tri_parent_fit_config"):
            if not cfg.get(key):
                raise ValueError(f"TriModel_PE requires {key}")
    recent_transcripts = model_version == "v7_5_evidence_prompt" and cfg.get("text_context_mode") == "recent_transcripts"
    if recent_transcripts and int(cfg.get("history_window", 0)) < 1:
        raise ValueError("recent_transcripts requires a positive history_window")
    if is_evidence_prompt:
        from .v75_no_warmstart import fresh_initialization_allowed
        fresh_v75 = fresh_initialization_allowed(cfg)
        if (not cfg.get("routing_logits_cache") or
                (not cfg.get("init_checkpoint") and not fresh_v75 and not (is_cot and cfg.get("allow_cot_fresh_init", False)))):
            raise ValueError("V7.5 requires a routing cache and either a matching warm-start or explicit COT fresh initialization")
        for key, expected in {
            "history_selection": "text_selective",
            "text_context_mode": "recent_transcripts" if recent_transcripts else "all_earlier_transcripts",
            "text_input_mode": "normal",
            "history_feature_mode": "full",
            "history_scope": "same_split",
            "history_order": "original",
            "c2_history_budget": 2,
            "c2_preceding_steps": 0,
        }.items():
            if cfg.get(key) != expected:
                raise ValueError(f"V7.5 evidence prompt requires {key}={expected!r}")
        if is_cot and not cfg.get("cot_enabled", True):
            raise ValueError("V7.5_COT requires cot_enabled=true")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(cfg["cache"])
    rows = [json.loads(line) for line in (cache / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    expected_visual = cfg.get("visual_encoder")
    actual_visual = str(metadata.get("visual_encoder", ""))
    if (expected_visual and actual_visual != str(expected_visual)
            and Path(actual_visual).name != Path(str(expected_visual)).name):
        raise ValueError(
            f"Visual feature cache mismatch: expected {expected_visual!r}, "
            f"found {metadata.get('visual_encoder')!r}"
        )
    with np.load(cache / "features.npz") as npz:
        x = npz["features"].astype(np.float32)
        masks = npz["masks"].astype(bool)
    y = np.asarray([row["label"] for row in rows], dtype=np.float32)

    seed = int(cfg.get("seed", 42))
    _set_seed(seed)
    ids = {split: [i for i, row in enumerate(rows) if row["split"] == split] for split in ("train", "valid", "test")}
    if is_evidence_prompt or is_tri_model_pe:
        expected_dims = cfg.get("full_feature_expected_dims")
        if expected_dims is not None and list(metadata["dims"]) != expected_dims:
            raise ValueError("Feature dimensions differ from the configured cache")
        expected_counts = cfg.get("full_split_expected_counts")
        if expected_counts is not None and {split: len(values) for split, values in ids.items()} != expected_counts:
            raise ValueError("Split sizes differ from the configured dataset")
    if limit:
        ids = {split: values[: int(limit)] for split, values in ids.items()}
    if any(not values for values in ids.values()):
        raise ValueError("LoRA training requires nonempty train/valid/test splits")

    # Class weights are estimated from the participating TRAIN labels only.
    # They are used only by the optional enhanced auxiliary heads.
    if str(cfg.get("model_version", "v1_late_fusion")) == "v1_enhanced":
        train_labels = y[ids["train"]]
        cica_targets = (train_labels >= 0.0).astype(np.int64)
        acc3_targets = np.where(train_labels <= -0.1, 0, np.where(train_labels <= 0.1, 1, 2)).astype(np.int64)
        cfg = dict(cfg)
        cfg["cica_class_weights"] = _inverse_frequency_weights(cica_targets, 2)
        cfg["acc3_class_weights"] = _inverse_frequency_weights(acc3_targets, 3)

    train_ids = ids["train"]
    mean = x[train_ids].mean(0)
    scale = np.maximum(x[train_ids].std(0), 1e-5)
    x = ((x - mean) / scale).astype(np.float32)
    if is_evidence_prompt:
        from .v75_ablation import apply_modality_input_ablation
        masks, x = apply_modality_input_ablation(
            cfg.get("v75_ablation", "full"), masks, x=x, dims=metadata["dims"],
        )
    history_window = int(cfg.get("history_window", 0))
    history = history_indices(
        rows,
        len(rows) if is_evidence_prompt and not recent_transcripts else history_window,
        cfg.get("trajectory_mode", "verified"),
        cfg.get("history_scope", "same_split"),
    )
    transcript_history = None
    if is_evidence_prompt:
        # Retain the configured transcript scope before limiting the summary candidates.
        transcript_history = history
        history = [sequence[-(history_window + 1):] for sequence in transcript_history]
    history = _reorder_history(history, cfg.get("history_order", "original"), seed)
    if limit:
        allowed = set(sum(ids.values(), []))
        history = [[j for j in sequence if j in allowed] for sequence in history]
        if transcript_history is not None:
            transcript_history = [[j for j in sequence if j in allowed] for sequence in transcript_history]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if bool(cfg.get("load_in_4bit", False)) and device.type != "cuda":
        raise RuntimeError("4-bit LoRA requires a CUDA device")
    tokenizer = load_qwen_tokenizer(cfg["qwen_model"], local_files_only=bool(cfg.get("local_files_only", True)))
    text_input_mode = str(cfg.get("text_input_mode", "normal"))
    if text_input_mode not in {"normal", "disabled"}:
        raise ValueError(f"Unsupported text_input_mode={text_input_mode!r}")
    datasets = {
        split: LoRASamples(
            ids[split],
            history,
            rows,
            x,
            masks,
            y,
            tokenizer,
            text_input_mode,
            cfg.get("text_context_mode", "full"),
            cfg.get("history_feature_mode", "full"),
            build_prompts=not is_evidence_prompt,
        )
        for split in ("train", "valid", "test")
    }
    max_length = int(cfg.get("max_length", 256))
    collate = make_collate(tokenizer, max_length)
    split_collates = None
    if selective_graph and cfg.get('history_selection', 'text_selective') != 'all_past_text':
        from .text_route_cache import load_text_route_cache, routed_collate
        cfg = dict(cfg)
        if is_tri_omni:
            from .tri_model_pe_omni_cache import load_tri_model_pe_omni_cache
            route_logits, route_metadata = load_tri_model_pe_omni_cache(
                cfg['tri_omni_routing_logits_cache'], rows, cache, cfg,
            )
        else:
            required_rows = {j for split_ids in ids.values() for i in split_ids for j in history[i]}
            route_cfg = dict(cfg, max_length=int(cfg["routing_max_length"])) if is_evidence_prompt else cfg
            if is_cot and cfg.get("cot_route_cache_unverified", False):
                with np.load(cfg["routing_logits_cache"], allow_pickle=False) as saved:
                    route_logits = saved["logits"].astype(np.float32)
                    present = saved.get("present", np.ones(len(rows), dtype=bool)).astype(bool)
                    saved_ids = saved["sample_ids"].tolist()
                if saved_ids != [str(row["sample_id"]) for row in rows]:
                    raise ValueError("COT route cache sample order mismatch")
                if route_logits.shape != (len(rows), int(cfg.get("ordinal_bins", 11))):
                    raise ValueError("COT route cache shape mismatch")
                if not present[np.asarray(sorted(required_rows), dtype=int)].all():
                    raise ValueError("COT route cache is incomplete for the requested history closure")
                route_metadata = {
                    "cache_mode": "unverified_local_sidecar",
                    "route_provider": cfg.get("routing_model_name", "unknown"),
                    "cache_path": str(cfg["routing_logits_cache"]),
                }
            else:
                route_logits, route_metadata = load_text_route_cache(
                    cfg['routing_logits_cache'], rows, route_cfg, required_rows,
                )
        if (is_dual_fusion or is_fusion_control) and cfg.get("expected_routing_logits_sha256") not in (None, route_metadata["cache_sha256"]):
            raise ValueError("Dual-fusion routing cache checksum differs from the reference")
        cfg['routing_cache_provenance'] = route_metadata
        if is_tri_model_pe and not is_tri_omni:
            from .tri_model_pe_cache import load_tri_modal_history_cache
            av_logits, av_metadata = load_tri_modal_history_cache(cfg['av_routing_logits_cache'], rows, cache, cfg)
            route_logits = np.concatenate((route_logits[:, None, :], av_logits), axis=1)
            cfg['av_routing_cache_provenance'] = av_metadata
        if is_atomic:
            from .atomic_evidence_fields import load_atomic_records
            from .atomic_cot_batch import make_atomic_encoder
            atomic_records = load_atomic_records(cfg["atomic_records"])
            expected = {row["sample_id"] for row in rows}
            if set(atomic_records) != expected:
                raise ValueError(f"Atomic record coverage: missing={len(expected - set(atomic_records))}, "
                                 f"extra={len(set(atomic_records) - expected)}")
            split_collates = {}
            for split, dataset in datasets.items():
                dataset.atomic_tokenizer = tokenizer
                dataset.atomic_records = atomic_records
                encode = make_atomic_encoder(tokenizer, max_length, rows, history,
                    transcript_history, route_logits, cfg, atomic_records, training=split == "train")
                split_collates[split] = make_collate(tokenizer, max_length, encode_prompt_batch=encode)
        elif is_cot:
            from .pesh_v75_prompt import make_cot_prompt_encoder
            train_encode = make_cot_prompt_encoder(
                tokenizer, max_length, rows, history, transcript_history, route_logits, cfg,
                include_target=True,
            )
            eval_encode = make_cot_prompt_encoder(
                tokenizer, max_length, rows, history, transcript_history, route_logits, cfg,
                include_target=False,
            )
            split_collates = {
                "train": make_collate(tokenizer, max_length, encode_prompt_batch=train_encode),
                "valid": make_collate(tokenizer, max_length, encode_prompt_batch=eval_encode),
                "test": make_collate(tokenizer, max_length, encode_prompt_batch=eval_encode),
            }
        elif is_evidence_prompt:
            from .pesh_v75_prompt import make_evidence_prompt_encoder
            encode = make_evidence_prompt_encoder(
                tokenizer, max_length, rows, history, transcript_history, route_logits, cfg,
            )
            collate = make_collate(tokenizer, max_length, encode_prompt_batch=encode)
        else:
            collate = routed_collate(collate, history, route_logits)
    loaders = {
        split: DataLoader(
            datasets[split],
            batch_size=int(cfg.get("batch_size", 1)),
            shuffle=split == "train",
            num_workers=0,
            collate_fn=(split_collates[split] if split_collates is not None else collate),
        )
        for split in ("train", "valid", "test")
    }

    model_class = LoRATrajectoryRegressor
    if model_version == 'v7_4_mae_text_selective' and cfg.get('primary_loss') != 'mae':
        raise ValueError('V7.4 requires primary_loss=mae')
    if model_version == 'v7_emotion_graph':
        from .lora_model_v7 import V7GraphRegressor
        model_class = V7GraphRegressor
    elif model_version == 'v7_1_structure_only':
        from .lora_model_v7 import V71StructureRegressor
        model_class = V71StructureRegressor
    elif model_version == 'v7_2_position_only':
        from .lora_model_v72 import V72PositionRegressor
        model_class = V72PositionRegressor
    elif model_version in {'v7_3_text_selective', 'v7_4_mae_text_selective'}:
        from .lora_model_v73 import V73TextSelectiveRegressor
        model_class = V73TextSelectiveRegressor
    elif model_version == 'v7_4_change_sequence':
        from .lora_model_v74 import V74ChangeSequenceRegressor
        model_class = V74ChangeSequenceRegressor
    elif is_tri_model_pe:
        from .lora_model_v74_tri_pe import V74TriModelPERegressor
        model_class = V74TriModelPERegressor
    elif is_fusion_control:
        from .lora_model_v75_fusion_control import V75FusionControlRegressor
        model_class = V75FusionControlRegressor
    elif is_af:
        from .lora_model_v75_af import V75AdaptiveFusionRegressor
        model_class = V75AdaptiveFusionRegressor
    elif is_dual_fusion:
        from .lora_model_v76_dual_fusion import V76DualFusionRegressor
        model_class = V76DualFusionRegressor
    elif is_atomic:
        from .lora_model_v75_atomic import V75AtomicRegressor
        model_class = V75AtomicRegressor
    elif is_cot:
        from .lora_model_v75_cot import V75COTRegressor
        model_class = V75COTRegressor
    elif is_evidence_prompt:
        from .lora_model_v75_evidence import V75EvidencePromptRegressor
        model_class = V75EvidencePromptRegressor
    if model_version == "v1_enhanced":
        from .lora_model_v1_enhanced import EnhancedLoRATrajectoryRegressor

        model_class = EnhancedLoRATrajectoryRegressor
    elif model_version in {"v1_pf", "v1_pf_mean", "v1_pf_static"}:
        from .lora_model_v3_pf import PredictionFusionLoRATrajectoryRegressor

        model_class = PredictionFusionLoRATrajectoryRegressor
        cfg = dict(cfg)
        cfg["fusion_mode"] = "mean" if model_version == "v1_pf_mean" else "static"
        cfg.setdefault("mm_loss_weight", 0.10)
    elif model_version in {
        "v3_1_concat",
        "v3_2_concat_contrastive",
        "v3_3_concat_supervised",
        "v3_9_dual_audio_concat",
        "v3_10_dual_audio_classaware",
    }:
        from .lora_model_v3_pf import ConcatenationLoRATrajectoryRegressor

        model_class = ConcatenationLoRATrajectoryRegressor
        cfg = dict(cfg)
        cfg.setdefault("mm_loss_weight", 0.10)
    elif model_version == "v4_mae_dual_audio":
        from .lora_model_v3_pf import V4MAELoRATrajectoryRegressor

        model_class = V4MAELoRATrajectoryRegressor
        cfg = dict(cfg)
        cfg.setdefault("mm_loss_weight", 0.10)
    elif model_version in {
        "v5_aligned_mae_dual_audio",
        "v5_1_postattn_mae_dual_audio",
        "v6_trajectory_control",
    }:
        from .lora_model_v3_pf import V5AlignedMAELoRATrajectoryRegressor

        model_class = V5AlignedMAELoRATrajectoryRegressor
        cfg = dict(cfg)
        cfg.setdefault("mm_loss_weight", 0.10)
    elif model_version in {"v3_4_dynamic_gate", "v3_5_dynamic_gate", "v3_6_dynamic_gate_ctx512", "v3_7_ordinal_residual", "v3_8_joint_classification"}:
        from .lora_model_v3_pf import DynamicGatedLoRATrajectoryRegressor

        model_class = DynamicGatedLoRATrajectoryRegressor
        cfg = dict(cfg)
        cfg.setdefault("mm_loss_weight", 0.10)
    elif model_version in {
        "v2",
        "v2_soft_prefix",
        "qwen_multimodal_prefix",
    }:
        from .lora_model_v2 import MultimodalPrefixLoRATrajectoryRegressor

        model_class = MultimodalPrefixLoRATrajectoryRegressor
    model = model_class(metadata["dims"], cfg, device)
    is_v76 = cfg.get('engineering_recipe') == 'v7_6_w1024'
    # The COT branch uses the ordinary optimizer grouping so its fresh
    # evidence projectors remain trainable without requiring the legacy V7.5
    # recipe's inherited/history parameter groups.
    is_v75 = not is_af and cfg.get('engineering_recipe') in {'v7_5', 'v7_6_w1024'}
    if is_v75 and (model_version != 'v7_3_text_selective' and not is_evidence_prompt):
        raise ValueError('V7.5 requires the V7.3 architecture and pinned V6 initialization')
    loaded_keys = set()
    if is_v76:
        from .v76_width import load_qwen_only, load_wide_continuation
        loader = load_wide_continuation if cfg.get('wide_weight_continuation', False) else load_qwen_only
        loaded_keys, init_report = loader(model, cfg['init_checkpoint'])
        cfg['init_checkpoint_sha256'] = _sha256_file(Path(cfg['init_checkpoint']))
        write_json(out / 'initialization_report.json', init_report)
    elif cfg.get('head_initialization') == 'duplicate_preserve_function':
        if model_version != 'v7_3_text_selective' or not cfg.get('init_checkpoint'):
            raise ValueError('Head expansion requires V7.3 and an initialization checkpoint')
        from .v73_head_width import load_expanded_head
        loaded_keys, init_report = load_expanded_head(model, cfg['init_checkpoint'])
        cfg['init_checkpoint_sha256'] = _sha256_file(Path(cfg['init_checkpoint']))
        init_report['source_sha256'] = cfg['init_checkpoint_sha256']
        write_json(out / 'initialization_report.json', init_report)
    elif is_tri_model_pe:
        from .lora_model_v74_tri_pe import restore_v74_parent
        init_report = restore_v74_parent(model, cfg)
        cfg['init_checkpoint_sha256'] = init_report['parent_checkpoint_sha256']
        cfg['tri_warmstart_checkpoint_sha256'] = init_report['warmstart_checkpoint_sha256']
        write_json(out / 'initialization_report.json', init_report)
    elif cfg.get('init_checkpoint'):
        initialization = torch.load(cfg['init_checkpoint'], map_location='cpu', weights_only=False)
        validate_warmstart_identity(initialization, cfg)
        loaded = initialization['state_dict']
        fresh_prefixes = ('graph.',)
        if is_evidence_prompt:
            loaded = model.adapt_warmstart_state(loaded)
            fresh_prefixes += ('evidence_projectors.',)
        if is_atomic:
            fresh_prefixes += ('atom_',)
        loaded_keys = set(loaded)
        own = model.state_dict()
        unexpected = set(loaded) - set(own)
        shape_mismatch = [k for k in loaded if k in own and loaded[k].shape != own[k].shape]
        required = {
            n for n, p in model.named_parameters() if p.requires_grad and not n.startswith(fresh_prefixes)
        }
        if unexpected or shape_mismatch or required - set(loaded):
            raise RuntimeError('Incompatible V6 initialization checkpoint')
        model.load_state_dict(loaded, strict=False)
        warmstart_sha = _sha256_file(Path(cfg['init_checkpoint']))
        if is_fusion_control:
            if cfg.get("init_checkpoint_sha256") not in (None, warmstart_sha):
                raise ValueError("Fusion-control warm-start checksum differs from the reference")
            original_weight = initialization["state_dict"]["reg_head.0.weight"]
            weight = model.reg_head[0].weight.detach().cpu()
            if not torch.equal(weight[:, -model.hidden:], original_weight[:, -model.hidden:]):
                raise RuntimeError("Fusion control did not preserve the common language columns")
            if cfg["fusion_control_mode"] == "late_concat" and weight[:, :-model.hidden].count_nonzero():
                raise RuntimeError("Additional fusion columns must initially be zero")
            write_json(out / "initialization_report.json", dict(
                model_version=model_version, fusion_control_mode=cfg["fusion_control_mode"],
                warmstart_sha256=warmstart_sha, regression_weight_shape=list(weight.shape),
                shared_joint_columns_identical=True, extra_columns_initialization="zero",
                fresh_trainable_keys=sorted(n for n,p in model.named_parameters()
                                            if p.requires_grad and n not in loaded),
            ))
        if is_dual_fusion:
            if cfg.get("init_checkpoint_sha256") not in (None, warmstart_sha):
                raise ValueError("Dual-fusion warm-start checksum differs from the reference")
            if not torch.equal(model.reg_head[0].weight.detach().cpu(), initialization["state_dict"]["reg_head.0.weight"]):
                raise RuntimeError("Dual-fusion head failed to inherit all current/history/LLM input columns")
            write_json(out / "initialization_report.json", dict(
                model_version=model_version, warmstart_sha256=warmstart_sha,
                inherited_regression_weight_shape=list(model.reg_head[0].weight.shape),
                inherited_regression_columns=["current", "selected_history", "llm"],
                fresh_trainable_keys=sorted(n for n,p in model.named_parameters()
                                            if p.requires_grad and n not in loaded),
            ))
        cfg['init_checkpoint_sha256'] = warmstart_sha
        if is_af:
            if float(model.af_alpha_eval.detach().cpu()) != .5:
                raise RuntimeError("V7.5_AF warm-start must begin with equal readout weights")
            write_json(out / "initialization_report.json", dict(
                model_version=model_version, framework_name="V7.5_AF", warmstart_sha256=warmstart_sha,
                single_shared_backbone=True, readout_heads=["reg_head", "concat_head"],
                alpha_joint_weight=.5, alpha_train=.5,
                fresh_trainable_keys=sorted(n for n,p in model.named_parameters()
                                            if p.requires_grad and n not in loaded),
            ))
    if cfg.get('allow_v75_fresh_initialization', False):
        from .v75_no_warmstart import initialization_audit
        write_json(out / 'initialization_report.json', initialization_audit(model, cfg, loaded_keys))
    if cfg.get('freeze_fusion_llm', False):
        from .v75_fusion_wo_lora import freeze_after_loading
        write_json(out / 'fusion_freeze_report.json', freeze_after_loading(model, cfg, loaded_keys))
    _move_non_qwen_modules(model, device, bool(cfg.get("load_in_4bit", False)))
    trainable, total = model.trainable_parameter_count()
    if trainable <= 0:
        raise RuntimeError("No trainable parameters found after applying LoRA")
    lora_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" in name
    ]
    head_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    if not lora_parameters and not cfg.get('freeze_fusion_llm', False):
        raise RuntimeError("PEFT did not expose any trainable LoRA parameters")
    groups = [
        {"params": lora_parameters, "lr": float(cfg.get("lora_lr", 2e-5))},
        {"params": head_parameters, "lr": float(cfg.get("head_lr", 1e-3))},
    ]
    groups = [group for group in groups if group['params']]
    if is_v75:
        from .v75_recipe import parameter_groups, accumulation_divisor, lr_multiplier
        if is_v76:
            from .v76_width import width_parameter_groups
            groups, group_report = width_parameter_groups(model, cfg)
        else:
            groups, group_report = parameter_groups(model, loaded_keys, cfg)
        write_json(out / 'optimizer_groups.json', group_report)
    optimizer = torch.optim.AdamW(
        groups,
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )
    accumulation = max(1, int(cfg.get("gradient_accumulation_steps", 16)))
    scheduler = None
    if is_v76 and cfg.get('wide_weight_continuation', False):
        from .v76_width import continuation_multiplier
        if cfg.get('scheduler') != 'continuation_cosine':
            raise ValueError('Wide continuation requires explicit continuation_cosine schedule')
        total_updates = math.ceil(len(loaders['train']) / accumulation) * int(cfg['epochs'])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda step: continuation_multiplier(step, total_updates, float(cfg['min_lr_ratio'])))
        write_json(out / 'scheduler.json', dict(mode='continuation_cosine',
            warmup_updates=0, total_updates=total_updates, min_lr_ratio=cfg['min_lr_ratio']))
    elif is_v75 and str(cfg.get('scheduler', 'none')) == 'v75_cosine':
        updates_per_epoch = math.ceil(len(loaders['train']) / accumulation)
        decay_updates = int(cfg.get('decay_epochs', 3) * updates_per_epoch)
        warmup_updates = int(cfg.get('warmup_updates', 20))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda step: lr_multiplier(step, warmup_updates, decay_updates,
                                       float(cfg.get('min_lr_ratio', 0.1))))
        write_json(out / 'scheduler.json', dict(updates_per_epoch=updates_per_epoch,
            warmup_updates=warmup_updates, decay_updates=decay_updates,
            min_lr_ratio=float(cfg.get('min_lr_ratio', 0.1))))
    elif str(cfg.get("scheduler", "none")) == "cosine":
        updates_per_epoch = max(1, math.ceil(len(loaders["train"]) / accumulation))
        total_updates = max(1, updates_per_epoch * int(cfg.get("epochs", 5)))
        warmup_updates = int(round(total_updates * float(cfg.get("warmup_ratio", 0.05))))
        warmup_updates = min(max(warmup_updates, 1), max(total_updates - 1, 1))

        def schedule(step: int) -> float:
            if step < warmup_updates:
                return float(step + 1) / float(warmup_updates)
            progress = float(step - warmup_updates) / float(max(total_updates - warmup_updates, 1))
            minimum = float(cfg.get("min_lr_ratio", 0.1))
            return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    max_norm = float(cfg.get("max_grad_norm", 1.0))
    amp_dtype = _dtype_name(cfg.get("torch_dtype", "bfloat16"))
    amp_enabled = device.type == "cuda" and amp_dtype in {torch.bfloat16, torch.float16}
    best = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    history_log = []
    alpha_fit_per_epoch = []
    # V4 can explicitly use one MAE checkpoint.  Older versions keep the
    # historical three-checkpoint behavior for reproducibility.
    mae_only_checkpoint = str(cfg.get("checkpoint_mode", "all")) == "mae_only"
    checkpoint_best = {
        "mae_best": {"value": float("inf"), "epoch": 0, "state": None, "valid": None},
    }
    if not mae_only_checkpoint:
        checkpoint_best.update(
            {
                "ccc_best": {"value": -float("inf"), "epoch": 0, "state": None, "valid": None},
                "composite_best": {"value": float("inf"), "epoch": 0, "state": None, "valid": None},
            }
        )
    gradient_checked = False
    selective_graph_checked = False
    field_gradient_checked = False
    start = time.perf_counter()

    def v75_evaluate(progress, train_stats=None, counts=None):
        nonlocal best, best_epoch, best_state
        # Validation's DataLoader consumes torch RNG even without shuffling.
        # Preserve dropout/shuffle RNG so extra observations do not alter fitting.
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
            valid, pred, _ = _evaluate(model, loaders['valid'], rows, device, cfg)
        model.train()
        value = float(valid['mae'])
        if not math.isfinite(value):
            raise RuntimeError('Nonfinite validation MAE')
        if progress == 0 and cfg.get('wide_weight_continuation', False):
            expected = float(cfg['continuation_expected_valid_mae'])
            delta = abs(value - expected)
            write_json(out / 'continuation_parity.json', dict(expected=expected,
                actual=value, absolute_delta=delta, passed=delta <= 1e-6))
            if delta > 1e-6:
                raise RuntimeError(f'Continuation validation parity failed: {delta}')
        grouped = {}
        for kind, name in enumerate(('unavailable', 'c1', 'c2', 'tie', 'all_history')):
            subset = [p for p in pred if p.get('route_type') == kind]
            grouped[name] = dict(n=len(subset), mae=(metrics(
                [p['label'] for p in subset], [p['prediction'] for p in subset],
                clip_to=1.0 if cfg.get('clip_eval', False) else None)['mae']
                if subset else None))
        record = dict(epoch=progress, valid_mae=value, valid=valid,
            selection_value=value, route_metrics=grouped,
            train_route_counts=counts or {}, **(train_stats or {}))
        record['learning_rates'] = {g['name']: g['lr'] for g in optimizer.param_groups}
        if value < best:
            best, best_epoch = value, progress
            best_state = _trainable_state(model)
            checkpoint_best['mae_best'] = dict(value=value, epoch=progress,
                state=best_state, valid=dict(valid))
            _save_named_checkpoint(out, 'mae_best', best_state, progress, valid, value, cfg=cfg)
        history_log.append(record)
        write_json(out / 'valid_history.json', history_log)
        print('V75_VALID', record, flush=True)

    global_updates = 0
    if is_v75:
        torch.cuda.reset_peak_memory_stats(device)
        write_json(out / 'config.json', cfg)
        v75_evaluate(0.0)

    for epoch in range(int(cfg.get("epochs", 5))):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums = {"loss": 0.0, "reg_loss": 0.0, "aux_loss": 0.0, "text_direct_loss": 0.0, "ordinal_loss": 0.0, "cica_loss": 0.0, "acc3_loss": 0.0, "transition_loss": 0.0, "mm_loss": 0.0, "contrastive_loss": 0.0, "alignment_loss": 0.0}
        if is_cot or is_atomic:
            sums.update(cot_loss=0.0, cot_tokens=0.0)
        route_counts = {'unavailable': 0, 'c1': 0, 'c2': 0, 'tie': 0}
        if is_tri_model_pe:
            counts_by_modality = {name: dict(route_counts) for name in ('text', 'audio', 'vision')}
        if cfg.get('history_selection') == 'all_past_text' or cfg.get('v75_ablation') in {'no_pe_router', 'wo_tcpr'}:
            route_counts['all_history'] = 0
        if model_version == 'v7_4_mae_text_selective' or is_v75 or is_cot or is_atomic:
            sums.update({name: 0.0 for name in ('text_direct_loss','train_mae','train_mse',
                'weighted_text_expect','weighted_text_direct','weighted_ordinal','weighted_node',
                'weighted_delta','effective_graph_delta_weight')})
        if selective_graph or model_version in {'v7_emotion_graph', 'v7_1_structure_only', 'v7_2_position_only'}:
            sums.update(graph_node_loss=0.0, graph_delta_loss=0.0)
        steps = 0
        for batch_index, (bx, bm, bn, by, _, encoded, bseq_y) in enumerate(loaders["train"]):
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(
                    bx.to(device),
                    bm.to(device),
                    bn.to(device),
                    **_move_encoded(encoded, device),
                )
                loss, values = _loss(outputs, by.to(device), model, cfg, bseq_y.to(device), bn.to(device),
                                    epoch + int(cfg.get('loss_epoch_offset', 0)))
                divisor = accumulation_divisor(batch_index, len(loaders['train']), accumulation) if is_v75 else accumulation
                scaled_loss = loss / divisor
            scaled_loss.backward()
            if (is_atomic and cfg["atomic_condition"] == "generated" and not field_gradient_checked
                    and values["cot_tokens"] > 0 and float(cfg.get("cot_loss_weight", 0)) > 0):
                norms = {name: float(p.grad.detach().float().norm()) for name, p in model.named_parameters()
                         if name.startswith("atom_") and p.grad is not None}
                if not norms or not all(math.isfinite(v) for v in norms.values()) or not any(norms.values()):
                    raise RuntimeError(f"Supervised evidence-choice gradient is zero or nonfinite: {norms}")
                write_json(out / "atomic_gradient_report.json", dict(epoch=epoch+1, batch=batch_index+1,
                    supervised_fields=int(values["cot_tokens"]), parameter_gradient_norms=norms,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None))
                field_gradient_checked = True
            if selective_graph:
                for kind, name in enumerate(route_counts):
                    route_counts[name] += int((outputs['graph_route_type'] == kind).sum())
                history_active = (outputs['graph_route_type'] == 2)
                if is_tri_model_pe:
                    route_types = outputs['graph_route_type_by_modality'].tolist()
                    route_names = tuple(route_counts)
                    for types in route_types:
                        for counts, kind in zip(counts_by_modality.values(), types):
                            counts[route_names[kind]] += 1
                    history_active = outputs['graph_route_any_history']
                if cfg.get('history_selection') == 'all_past_text' or cfg.get('v75_ablation') in {'no_pe_router', 'wo_tcpr'}:
                    history_active = (outputs['graph_route_type'] == 4) & (outputs['graph_valid'].sum(1) > 1)
                if not selective_graph_checked and history_active.any():
                    gradients = {}
                    if cfg.get('v75_ablation') == 'wo_ast':
                        prefixes = ['evidence_projectors.1.', 'reg_head.']
                    elif (
                        float(cfg.get('graph_node_weight', 0.02)) == 0.0
                        and hasattr(model, 'graph')
                        and hasattr(model.graph, 'summary')
                        and float(model.graph.summary[-1].weight.detach().float().abs().sum()) == 0.0
                    ):
                        # While zero-initialized graph.summary[-1] has not yet received a non-zero update
                        # (including when earlier accumulation windows had no C2 rows),
                        # history==0 so upstream state/position/role grads==0 when graph_node_weight==0;
                        # graph.summary. itself receives positive gradient through W_proj1^T.
                        prefixes = ['graph.summary.', 'reg_head.']
                    else:
                        prefixes = ['graph.summary.', 'graph.relative_position.', 'graph.node_role.', 'reg_head.']
                    if is_af:
                        prefixes.append('concat_head.')
                    for prefix in prefixes:
                        gradients[prefix] = sum(float(p.grad.detach().float().abs().sum())
                            for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None)
                    if not all(math.isfinite(value) and value > 0 for value in gradients.values()):
                        raise RuntimeError(f'Selective history gradient audit failed: {gradients}')
                    if cfg.get('v75_ablation') == 'wo_ast':
                        assert all(p.grad is None and not p.requires_grad for p in model.graph.parameters())
                    else:
                        assert all(p.grad is None and not p.requires_grad for p in model.graph.layers.parameters())
                    gradients['message_passing_disabled'] = True
                    gradients['checked_on_c2_batch'] = not (cfg.get('history_selection') == 'all_past_text' or cfg.get('v75_ablation') in {'no_pe_router', 'wo_tcpr'})
                    gradients['history_selection'] = cfg.get('history_selection', 'text_selective')
                    write_json(out / 'graph_gradient_report.json', gradients)
                    selective_graph_checked = True
            if model_version in {'v7_emotion_graph', 'v7_1_structure_only', 'v7_2_position_only'} and not gradient_checked:
                gradients = {}
                prefixes = ['graph.valence.', 'graph.summary.', 'reg_head.']
                prefixes.append('graph.layers.' if model.graph.message_passing else 'graph.state_projection.')
                if model_version == 'v7_2_position_only':
                    prefixes.extend(['graph.relative_position.', 'graph.node_role.'])
                for prefix in prefixes:
                    gradients[prefix] = sum(float(p.grad.detach().float().abs().sum())
                        for n, p in model.named_parameters() if n.startswith(prefix) and p.grad is not None)
                if not all(math.isfinite(value) and value > 0 for value in gradients.values()):
                    raise RuntimeError(f'V7 graph gradient audit failed: {gradients}')
                if not model.graph.message_passing:
                    assert all(not p.requires_grad and p.grad is None for p in model.graph.layers.parameters())
                    gradients['message_passing_disabled'] = True
                    gradients['message_layer_gradients_absent'] = True
                write_json(out / 'graph_gradient_report.json', gradients)
            if not gradient_checked and cfg.get('freeze_fusion_llm', False):
                from .v75_fusion_wo_lora import audit_gradients
                write_json(out / 'fusion_frozen_gradient_report.json', audit_gradients(model))
                gradient_checked = True
            if not gradient_checked:
                gradient_checked = any(
                    parameter.grad is not None
                    and torch.isfinite(parameter.grad).all()
                    and float(parameter.grad.detach().abs().sum()) > 0.0
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad and "lora_" in name
                )
                if not gradient_checked:
                    raise RuntimeError("LoRA gradient path is zero; the backbone must not be wrapped in no_grad()")
            should_step = (batch_index + 1) % accumulation == 0 or (batch_index + 1) == len(loaders["train"])
            if should_step:
                update_record = None
                if is_v75:
                    update_record = dict(update=global_updates + 1,
                        epoch=epoch + (batch_index + 1) / len(loaders['train']),
                        learning_rates={g['name']: g['lr'] for g in optimizer.param_groups},
                        group_gradient_norms={g['name']: float(torch.stack([
                            p.grad.detach().float().square().sum() for p in g['params']
                            if p.grad is not None]).sum().sqrt()) for g in optimizer.param_groups},
                        accumulation_divisor=divisor)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                if (is_v75 or is_atomic or is_af) and not math.isfinite(float(grad_norm)):
                    raise RuntimeError('Nonfinite gradient before optimizer step')
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_updates += 1
                if update_record is not None:
                    update_record.update(gradient_norm=float(grad_norm),
                        clipping_applied=float(grad_norm) > max_norm)
                    with (out / 'optimizer_steps.jsonl').open('a') as stream:
                        stream.write(json.dumps(update_record) + '\n')
            for key in sums:
                sums[key] += values[key]
            steps += 1
            if cfg.get('benchmark_run') and (steps % 128 == 0 or steps == len(loaders['train'])):
                write_json(out / 'training_progress.json', dict(epoch=epoch + 1,
                    batches_completed=steps, batches_total=len(loaders['train']),
                    optimizer_updates=global_updates, elapsed_seconds=time.perf_counter()-start,
                    train_loss=sums['loss']/steps, state='training', timestamp=time.time()))
            if is_v75 and should_step and (batch_index + 1) == min(
                    math.ceil(math.ceil(len(loaders['train']) / accumulation) / 2) * accumulation,
                    len(loaders['train']) - 1):
                v75_evaluate(epoch + (batch_index + 1) / len(loaders['train']),
                    {key: value / steps for key, value in sums.items()}, dict(route_counts))
        train_loss = {key: value / max(steps, 1) for key, value in sums.items()}
        if model_version == 'v7_4_mae_text_selective' or is_v75:
            train_loss['train_rmse'] = math.sqrt(train_loss['train_mse'])
        if is_v75:
            v75_evaluate(float(epoch + 1), train_loss, dict(route_counts))
            if cfg.get('wide_weight_continuation', False):
                # Retain the latest training state BEFORE best-weight restoration.
                # This source run can support a future exact epoch-boundary resume.
                state_path = out / 'checkpoints/last_training_state.pt'
                temporary = state_path.with_suffix('.tmp')
                torch.save(dict(state_dict=_trainable_state(model),
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    completed_continuation_epochs=epoch + 1, global_updates=global_updates,
                    best_epoch=best_epoch, best_valid_mae=best,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                    numpy_rng=np.random.get_state(), python_rng=random.getstate(), config=cfg), temporary)
                temporary.replace(state_path)
            if (epoch + 1) - best_epoch >= int(cfg.get('patience', 2)):
                print('EARLY_STOP', dict(epoch=epoch + 1, best_epoch=best_epoch), flush=True)
                break
            continue
        valid_score, valid_predictions, _ = _evaluate(model, loaders["valid"], rows, device, cfg)
        if is_af:
            from .v75_af_calibration import fit_validation_alpha
            valid_score, valid_predictions, alpha_fit = fit_validation_alpha(
                valid_predictions, rows, cfg, split="valid", epoch=epoch + 1)
            model.set_eval_alpha(alpha_fit["alpha_joint_weight"])
            alpha_fit_per_epoch.append(alpha_fit)
            write_json(out / "alpha_fit_per_epoch.json", alpha_fit_per_epoch)
        mae_value = float(valid_score["mae"])
        if mae_only_checkpoint:
            record = {"epoch": epoch + 1, **train_loss, "valid_mae": mae_value}
        else:
            record = {"epoch": epoch + 1, **train_loss, "valid": valid_score}
        if is_atomic or is_dual_fusion or is_fusion_control or is_af:
            record["valid"] = valid_score
        if is_af:
            record["alpha_fit"] = alpha_fit
            record["alpha_joint_weight"] = alpha_fit["alpha_joint_weight"]
            record["alpha_train"] = .5
        if is_atomic:
            record["weakly_supervised_fields"] = int(round(sums["cot_tokens"]))
            record["weighted_field_loss"] = float(cfg.get("cot_loss_weight", 0)) * train_loss["cot_loss"]
            record["field_gradient_checked"] = field_gradient_checked
            if device.type == "cuda":
                record["peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                record["peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        selection_value = mae_value if mae_only_checkpoint else _selection_value(valid_score, cfg)
        record["selection_value"] = selection_value
        if selective_graph:
            record['train_route_counts'] = route_counts
            record['valid_route_counts'] = {name: sum(p.get('route_type') == kind for p in valid_predictions)
                for kind,name in enumerate(route_counts)}
            if is_tri_model_pe:
                record['train_route_counts_by_modality'] = counts_by_modality
                record['valid_route_counts_by_modality'] = {
                    modality: {
                        name: sum(p['route_type_by_modality'][modality] == kind for p in valid_predictions)
                        for kind, name in enumerate(route_counts)
                    }
                    for modality in counts_by_modality
                }
            if cfg.get('history_selection') == 'all_past_text' or cfg.get('v75_ablation') in {'no_pe_router', 'wo_tcpr'}:
                record['all_history_gradient_checked'] = selective_graph_checked
            else:
                record['c2_gradient_checked'] = selective_graph_checked
        history_log.append(record)
        if cfg.get('benchmark_run') or selective_graph or model_version in {'v7_emotion_graph', 'v7_1_structure_only', 'v7_2_position_only'}:
            write_json(out / 'valid_history.json', history_log)
        if mae_only_checkpoint:
            print(
                "epoch",
                epoch + 1,
                {"train_loss": train_loss["loss"], "valid_mae": mae_value, "selection_value": selection_value},
                flush=True,
            )
        else:
            print("epoch", epoch + 1, record, flush=True)

        # Snapshot the trainable parameters once per epoch and reuse that
        # snapshot for all criteria that improve at this epoch.
        epoch_state = None

        def snapshot_state():
            nonlocal epoch_state
            if epoch_state is None:
                epoch_state = _trainable_state(model)
            return epoch_state

        if mae_value < float(checkpoint_best["mae_best"]["value"]):
            checkpoint_best["mae_best"] = {
                "value": mae_value,
                "epoch": epoch + 1,
                "state": snapshot_state(),
                "valid": dict(valid_score),
            }
        if not mae_only_checkpoint:
            ccc_value = valid_score.get("ccc")
            if ccc_value is not None and float(ccc_value) > float(checkpoint_best["ccc_best"]["value"]):
                checkpoint_best["ccc_best"] = {
                    "value": float(ccc_value),
                    "epoch": epoch + 1,
                    "state": snapshot_state(),
                    "valid": dict(valid_score),
                }
            composite_value = _selection_value(valid_score, {**cfg, "selection_metric": "composite"})
            if composite_value < float(checkpoint_best["composite_best"]["value"]):
                checkpoint_best["composite_best"] = {
                    "value": composite_value,
                    "epoch": epoch + 1,
                    "state": snapshot_state(),
                    "valid": dict(valid_score),
                }

        if selection_value < best:
            best = selection_value
            best_epoch = epoch + 1
            stale = 0
            best_state = snapshot_state()
            if cfg.get('benchmark_run') or is_atomic or is_af:
                _save_named_checkpoint(out, 'mae_best', best_state, epoch + 1, valid_score, mae_value, cfg=cfg)
            if is_atomic or is_dual_fusion or is_fusion_control or is_af:
                write_json(out / "valid_predictions.json", valid_predictions)
                write_json(out / "valid_metrics.json", dict(epoch=epoch + 1, **valid_score,
                    **({"alpha_joint_weight": alpha_fit["alpha_joint_weight"]} if is_af else {})))
            if is_af:
                write_json(out / "best_alpha_fit.json", alpha_fit)
        else:
            stale += 1
        if stale >= int(cfg.get("patience", 2)):
            if cfg.get('benchmark_run'):
                print('EARLY_STOP', dict(epoch=epoch+1,best_epoch=best_epoch),flush=True)
            break

    if best_state is None:
        raise RuntimeError("No validation checkpoint was recorded")

    checkpoint_summary = {}
    for checkpoint_name, info in checkpoint_best.items():
        state = info["state"]
        if state is None:
            continue
        _save_named_checkpoint(
            out,
            checkpoint_name,
            state,
            info["epoch"],
            info["valid"],
            float(info["value"]),
            cfg=cfg,
        )
        checkpoint_summary[checkpoint_name] = {
            "epoch": info["epoch"],
            "objective": float(info["value"]),
            "valid": info["valid"],
            "path": f"checkpoints/{checkpoint_name}.pt",
            **({"alpha_joint_weight": float(state["af_alpha_eval"])} if is_af else {}),
        }
    write_json(out / "checkpoint_summary.json", checkpoint_summary)

    if is_atomic or is_af:
        restored = torch.load(out / "checkpoints/mae_best.pt", map_location="cpu", weights_only=False)
        if restored["epoch"] != best_epoch or restored["state_dict"].keys() != best_state.keys():
            raise RuntimeError("Atomic best checkpoint identity mismatch")
        best_state = restored["state_dict"]
        if is_af and not np.isclose(float(best_state["af_alpha_eval"]),
                                   float(restored["alpha_joint_weight"]), rtol=0, atol=0):
            raise RuntimeError("V7.5_AF selected model/alpha checkpoint pair differs")
        del restored
    _load_trainable_state(model, best_state)
    if is_af:
        best_alpha = json.loads((out / "best_alpha_fit.json").read_text(encoding="utf-8"))
        if (best_alpha["epoch"] != best_epoch or
                float(model.af_alpha_eval.detach().cpu()) != best_alpha["alpha_joint_weight"]):
            raise RuntimeError("V7.5_AF best validation record and restored alpha differ")
    if is_atomic and cfg.get("atomic_valid_mask_relations", False):
        model.atomic_intervention = "mask_relations"
        try:
            masked_valid, masked_predictions, _ = _evaluate(model, loaders["valid"], rows, device, cfg)
            write_json(out / "valid_mask_relations_metrics.json", dict(epoch=best_epoch, **masked_valid))
            write_json(out / "valid_mask_relations_predictions.json", masked_predictions)
        finally:
            model.atomic_intervention = "none"
    test_score, predictions, traces = _evaluate(
        model, loaders["test"], rows, device, cfg,
        return_trace=bool(cfg.get("save_trace", False)),
    )
    if is_cot and bool(cfg.get("save_cot", True)):
        _generate_cot_artifacts(model, loaders["test"], rows, device, tokenizer, out, cfg)
    trajectory_score = _trajectory_metrics(rows, history, predictions)
    _save_artifacts(model, tokenizer, out, mean, scale, cfg, metadata["dims"])
    context_counts = [max(len(sequence) - 1, 0) for sequence in history]
    trajectory_info = {
        "trajectory_mode": cfg.get("trajectory_mode", "verified"),
        "history_scope": cfg.get("history_scope", "same_split"),
        "trajectory_order_source": metadata.get("trajectory_order_source"),
        "history_window": int(cfg.get("history_window", 0)),
        "rows_with_history": int(sum(count > 0 for count in context_counts)),
        "history_fraction": float(sum(count > 0 for count in context_counts) / max(len(context_counts), 1)),
        "mean_history_context": float(sum(context_counts) / max(len(context_counts), 1)),
        "max_history_context": int(max(context_counts, default=0)),
    }
    fusion_info = {
        "fusion_mode": "inside_llama_atomic_evidence" if is_atomic else ("inside_qwen_cot" if is_cot else "inside_llama"),
        "llm_evidence_slots": ["current_multimodal", "history_change_summary"],
        "llm_prompt_max_length": max_length,
        "llm_history_transcripts": "recent_same_source_same_split" if recent_transcripts else "all_earlier_same_source_same_split",
        "max_llm_history_transcripts": max(
            len(transcript_history[i]) - 1 for split_ids in ids.values() for i in split_ids
        ),
        "history_summary_scope": "c1_c2_selected",
        "routing_max_length": int(cfg["routing_max_length"]),
        "routing_cache_provenance": cfg.get("routing_cache_provenance"),
        "frozen_cpu_offload_layers": int(cfg.get("frozen_cpu_offload_layers", 0)),
        "frozen_cpu_offload_projections": list(getattr(model.qwen, "pesh_offloaded_projections", ())),
    } if is_evidence_prompt else {}
    if is_dual_fusion:
        fusion_info.update(
            fusion_mode="llm_evidence_and_late_concat",
            regression_input_order=["current_multimodal", "selected_history_change_summary", "contextual_llm"],
            regression_input_dims=[128, 128, 128],
            regression_head_dims=[384, 128, 1],
            warm_start_regression_columns="all_384",
        )
    if is_fusion_control:
        concat = cfg["fusion_control_mode"] == "late_concat"
        fusion_info.update(
            fusion_mode=cfg["fusion_control_mode"],
            fusion_control_mode=cfg["fusion_control_mode"],
            regression_input_order=(["current_multimodal", "selected_history_change_summary", "contextual_llm"]
                                    if concat else ["contextual_llm"]),
            regression_input_dims=[128, 128, 128] if concat else [128],
            regression_head_dims=[384 if concat else 128, 128, 1],
            warm_start_regression_columns="joint_128_shared; additional_columns_zero",
        )
    if is_af:
        fusion_info.update(
            framework_name="V7.5_AF", fusion_mode="shared_llm_dual_readout_validation_alpha",
            shared_backbone=True, llm_forward_passes_per_batch=1,
            regression_head_dims={"joint": [128, 128, 1], "concat": [384, 128, 1]},
            alpha_joint_weight=float(model.af_alpha_eval.detach().cpu()), alpha_train=.5,
            alpha_formula="alpha_joint*prediction_joint + (1-alpha_joint)*prediction_concat",
            alpha_fit_file="alpha_fit_per_epoch.json", best_alpha_fit_file="best_alpha_fit.json",
            alpha_test_policy="load best model parameters and alpha together; no test fitting",
        )
    if is_tri_model_pe:
        fusion_info.update(
            history_selection="tri_modal_pe",
            history_route_modalities=["text", "audio", "vision"],
            history_route_comparison="independent_peak_end",
            tri_state_source=tri_state_source,
        )
    write_json(
        out / "metrics.json",
        {
            "dataset": cfg.get("dataset", "contextual_msa"),
            "model_version": cfg.get("model_version", "v1_late_fusion"),
            **backbone_identity(cfg),
            "split": "test",
            "primary_loss": cfg.get('primary_loss', 'smooth_l1'),
            "experiment_version": cfg.get('experiment_version', model_version),
            "primary_smooth_l1_beta": float(cfg.get('primary_smooth_l1_beta', 1.0)),
            "seed": seed,
            "limited_run": bool(limit),
            "history_window": int(cfg.get("history_window", 0)),
            **trajectory_info,
            **fusion_info,
            "feature_dims": metadata["dims"],
            "visual_encoder": metadata.get("visual_encoder"),
            "qwen_receives_soft_prefix": str(
                cfg.get("model_version", "v1_late_fusion")
            )
            in {"v2", "v2_soft_prefix", "qwen_multimodal_prefix"},
            "prefix_tokens_per_step": len(metadata["dims"])
            if str(cfg.get("model_version", "v1_late_fusion"))
            in {"v2", "v2_soft_prefix", "qwen_multimodal_prefix"}
            else 0,
            "text_input_mode": text_input_mode,
            "text_context_mode": str(cfg.get("text_context_mode", "full")),
            "history_feature_mode": str(cfg.get("history_feature_mode", "full")),
            "history_evidence_modalities": str(cfg.get("history_evidence_modalities", "text_only")),
            "history_order": str(cfg.get("history_order", "original")),
            "cot_enabled": bool(is_cot or is_atomic),
            **({"atomic_condition": cfg["atomic_condition"], "cot_count_unit": "supervised_fields"}
               if is_atomic else {}),
            "cot_loss_weight": float(cfg.get("cot_loss_weight", 0.0)),
            "cot_target_source": cfg.get("cot_target_source") if is_cot else None,
            "cot_supervision": ("constrained_field_choice_ce" if is_atomic else
                                ("response_only_teacher_forcing" if is_cot else None)),
            "classification_protocol": SIMS_CLASSIFICATION_PROTOCOL,
            "best_epoch": best_epoch,
            "checkpoint_selection": str(cfg.get("selection_metric", "mae")),
            "checkpoint_summary": "checkpoint_summary.json",
            "trainable_parameters": trainable,
            "total_parameters": total,
            "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == 'cuda' and (is_v75 or is_cot or cfg.get('llm_family') == 'llama') else None,
            "optimizer_updates": global_updates if (is_v75 or is_cot or is_atomic or is_dual_fusion or is_fusion_control or is_af) else None,
            **trajectory_score,
            **test_score,
        },
    )
    write_json(out / "valid_history.json", history_log)
    write_json(out / "predictions.json", predictions)
    write_json(out / "trajectory_metrics.json", trajectory_score)
    if traces:
        write_json(out / "trace.json", traces)
    write_json(out / "config.json", cfg)
    manifest_hash = hashlib.sha256((cache / "manifest.jsonl").read_bytes()).hexdigest()
    model_path = Path(str(cfg["qwen_model"]))
    base_config_hash = _sha256_file(model_path / "config.json") if model_path.exists() else None
    write_json(
        out / "provenance.json",
        {
            "cache": str(cache.resolve()),
            "manifest_sha256": manifest_hash,
            "label_source": metadata.get("label_source", "unknown"),
            "qwen_model": cfg["qwen_model"],
            **backbone_identity(cfg),
            "base_model_revision": cfg.get("llm_revision", cfg.get("qwen_revision")),
            "base_model_config_sha256": base_config_hash,
            "seed": seed,
            "history_window": int(cfg.get("history_window", 0)),
            "history_order": str(cfg.get("history_order", "original")),
            "text_context_mode": str(cfg.get("text_context_mode", "full")),
            "history_feature_mode": str(cfg.get("history_feature_mode", "full")),
            "history_evidence_modalities": str(cfg.get("history_evidence_modalities", "text_only")),
            **trajectory_info,
            **fusion_info,
            "feature_dims": metadata["dims"],
            "visual_encoder": metadata.get("visual_encoder"),
            "classification_protocol": SIMS_CLASSIFICATION_PROTOCOL,
            "clip_cache_sha256": metadata.get("clip_cache_sha256"),
            "max_length": int(cfg.get("max_length", 256)),
            "base_model_frozen": True,
            "lora_trainable": True,
            "load_in_4bit": bool(cfg.get("load_in_4bit", False)),
            "target_modules": cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            "lora_r": int(cfg.get("lora_r", 16)),
            "lora_alpha": int(cfg.get("lora_alpha", 32)),
            "ordinal_bins": int(cfg.get("ordinal_bins", 11)),
            "trainable_parameters": trainable,
            "total_parameters": total,
            "peft_version": _package_version("peft"),
            "transformers_version": _package_version("transformers"),
            "bitsandbytes_version": _package_version("bitsandbytes"),
            "elapsed_seconds": time.perf_counter() - start,
            "normalization": "train only",
            "gradient_path_checked": gradient_checked,
            "model": f"{backbone_identity(cfg)['llm_model_name']} LoRA trajectory regressor",
            "model_version": cfg.get("model_version", "v1_late_fusion"),
            "qwen_receives_soft_prefix": str(
                cfg.get("model_version", "v1_late_fusion")
            )
            in {"v2", "v2_soft_prefix", "qwen_multimodal_prefix"},
            "prefix_tokens_per_step": len(metadata["dims"])
            if str(cfg.get("model_version", "v1_late_fusion"))
            in {"v2", "v2_soft_prefix", "qwen_multimodal_prefix"}
            else 0,
            "text_input_mode": text_input_mode,
        },
    )
    return test_score


def _dtype_name(name: str | None) -> torch.dtype:
    value = (name or "bfloat16").lower()
    if value in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if value in {"float16", "fp16"}:
        return torch.float16
    if value in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch_dtype={name!r}")


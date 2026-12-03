"""V1 enhanced regression model.

This keeps the original V1 late-fusion path intact while improving the parts
that were limiting the baseline: Qwen representation pooling, modality
gating, history selection, and auxiliary benchmark-aligned heads.  It is
selected explicitly with ``model_version: v1_enhanced`` so old V1/V2 runs are
reproducible.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .lora_model import LoRATrajectoryRegressor


class EnhancedLoRATrajectoryRegressor(LoRATrajectoryRegressor):
    """V1 late fusion with learned pooling and causal history attention."""

    def __init__(self, dims: list[int], cfg: dict[str, Any], device: torch.device):
        super().__init__(dims, cfg, device)

        # Last-token-only pooling is brittle for a long chat template.  Use a
        # masked mean and a learned token attention pool alongside the last
        # non-padding state.
        self.qwen_pool_score = nn.Linear(self.qwen_dim, 1)
        self.qwen_proj = nn.Sequential(
            nn.LayerNorm(self.qwen_dim * 3),
            nn.Linear(self.qwen_dim * 3, self.hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("projection_dropout", 0.1))),
        )

        # Gate each modality at every turn using the observed feature and its
        # availability mask.  The explicit pairwise product gives the head a
        # low-cost cross-modal interaction signal before the GRU.
        self.modality_gate = nn.Sequential(
            nn.Linear(self.hidden * len(self.dims) + len(self.dims), self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, len(self.dims)),
        )
        self.fuse_enhanced = nn.Sequential(
            nn.Linear(self.hidden * (len(self.dims) + 1) + len(self.dims), self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
        )

        # Current-conditioned attention over causal GRU inputs lets the model
        # select a useful earlier turn instead of relying only on the final GRU
        # state.
        self.history_query = nn.Linear(self.hidden, self.hidden, bias=False)
        self.history_key = nn.Linear(self.hidden, self.hidden, bias=False)
        self.history_value = nn.Linear(self.hidden, self.hidden, bias=False)
        self.history_fuse = nn.Sequential(
            nn.Linear(self.hidden * 3, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
        )

        # Auxiliary heads align training with the CICA comparison metrics while
        # leaving the final prediction continuous.
        head_dim = self.hidden * 3
        self.cica_head = nn.Linear(head_dim, 1)
        self.acc3_head = nn.Linear(head_dim, 3)

    @staticmethod
    def _masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(dtype=hidden.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return (hidden * weights).sum(dim=1) / denom

    def _qwen_representation(self, token_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = token_hidden.float()
        mask = attention_mask.bool()
        last_index = attention_mask.long().sum(-1).clamp_min(1) - 1
        batch = torch.arange(hidden.shape[0], device=hidden.device)
        last = hidden[batch, last_index]
        mean = self._masked_mean(hidden, mask)
        scores = self.qwen_pool_score(hidden).squeeze(-1)
        scores = scores.masked_fill(~mask, -1.0e4)
        weights = torch.softmax(scores, dim=-1)
        learned = (hidden * weights.unsqueeze(-1)).sum(dim=1)
        return self.qwen_proj(torch.cat([last, mean, learned], dim=-1))

    def _numeric_representation(
        self,
        x: torch.Tensor,
        masks: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        parts = torch.split(x, self.dims, dim=-1)
        mask_float = masks.float()
        encoded = torch.stack(
            [encoder(part.float()) for encoder, part in zip(self.enc, parts)], dim=2
        )
        encoded = encoded * mask_float.unsqueeze(-1)
        gate_input = torch.cat([encoded.reshape(encoded.shape[0], encoded.shape[1], -1), mask_float], dim=-1)
        gates = torch.softmax(self.modality_gate(gate_input), dim=-1)
        gated = encoded * gates.unsqueeze(-1) * mask_float.unsqueeze(-1)
        interaction = (
            gated[:, :, 0] * gated[:, :, 1]
            + gated[:, :, 0] * gated[:, :, 2]
            + gated[:, :, 1] * gated[:, :, 2]
        )
        sequence = self.fuse_enhanced(
            torch.cat([gated.reshape(gated.shape[0], gated.shape[1], -1), interaction, mask_float], dim=-1)
        )
        batch = torch.arange(sequence.shape[0], device=sequence.device)
        current = sequence[batch, lengths - 1]
        state = torch.zeros_like(current)
        scale = math.sqrt(float(self.hidden))
        for index, length in enumerate(lengths.tolist()):
            if length <= 1:
                continue
            past = sequence[index : index + 1, : length - 1]
            _, gru_state = self.gru(past)
            gru_state = gru_state[-1, 0]
            query = self.history_query(current[index]).unsqueeze(0)
            keys = self.history_key(past[0])
            values = self.history_value(past[0])
            weights = torch.softmax((keys * query).sum(-1) / scale, dim=0)
            attended = (values * weights.unsqueeze(-1)).sum(dim=0)
            state[index] = self.history_fuse(
                torch.cat([current[index], gru_state, attended], dim=-1)
            )
        return current, state

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor,
        lengths: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        qwen_out = self.qwen(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        token_hidden = self._last_hidden(qwen_out)
        qproj = self._qwen_representation(token_hidden, attention_mask)
        current, state = self._numeric_representation(x, masks, lengths)
        head_input = torch.cat([current, state, qproj], dim=-1)
        text_prediction = self.text_head(qproj).squeeze(-1)
        ordinal_logits = self.ordinal_head(qproj)
        ordinal_probabilities = torch.softmax(ordinal_logits, dim=-1)
        text_score = (ordinal_probabilities * self.ordinal_centers.to(qproj.device)).sum(-1)
        prediction = self.reg_head(head_input).squeeze(-1)
        return {
            "prediction": prediction,
            "text_prediction": text_prediction,
            "text_score": text_score,
            "ordinal_logits": ordinal_logits,
            "ordinal_probabilities": ordinal_probabilities,
            "cica_logits": self.cica_head(head_input).squeeze(-1),
            "acc3_logits": self.acc3_head(head_input),
            "qwen_hidden": qproj,
        }


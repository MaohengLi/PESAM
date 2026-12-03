"""Qwen3 LoRA model with multimodal soft-prefix tokens.

V1 keeps the BERT/audio/CLIP branch outside Qwen and fuses it after the
Qwen text representation.  V2 retains that residual branch for stability,
but also projects every history/current modality feature into Qwen's hidden
size and prepends the resulting soft tokens to the transcript embeddings.
This gives Qwen direct access to text, audio and visual evidence while
preserving the V1 checkpoint and configuration path.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .lora_model import LoRATrajectoryRegressor


class MultimodalPrefixLoRATrajectoryRegressor(LoRATrajectoryRegressor):
    """V2 Qwen trajectory regressor with three soft modality tokens per step.

    For each available history/current step, the order is
    ``[text_feature, audio_feature, visual_feature]``.  The tokens are
    enriched with modality, turn-position and missing-modality embeddings,
    then concatenated before the tokenized transcript.  The original
    numerical projection + causal GRU branch remains in the final head as a
    residual path, so V2 is an early+late hybrid rather than a replacement
    of the V1 baseline.
    """

    def __init__(self, dims: list[int], cfg: dict[str, Any], device: torch.device):
        super().__init__(dims, cfg, device)
        if len(self.dims) != 3:
            raise ValueError("V2 expects exactly text/audio/vision feature dimensions")

        self.prefix_hidden = int(cfg.get("prefix_hidden", 256))
        if self.prefix_hidden < 8:
            raise ValueError("prefix_hidden must be at least 8")
        self.max_prefix_steps = int(
            cfg.get("max_prefix_steps", int(cfg.get("history_window", 16)) + 1)
        )
        if self.max_prefix_steps < 1:
            raise ValueError("max_prefix_steps must be positive")

        self.prefix_enc = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(int(d)),
                    nn.Linear(int(d), self.prefix_hidden),
                    nn.GELU(),
                    nn.Linear(self.prefix_hidden, self.qwen_dim),
                )
                for d in self.dims
            ]
        )
        self.modality_embedding = nn.Parameter(torch.empty(len(self.dims), self.qwen_dim))
        self.turn_embedding = nn.Embedding(self.max_prefix_steps, self.qwen_dim)
        self.current_embedding = nn.Parameter(torch.empty(self.qwen_dim))
        self.mask_projection = nn.Linear(1, self.qwen_dim, bias=False)
        self.prefix_norm = nn.LayerNorm(self.qwen_dim)
        self.prefix_dropout = nn.Dropout(float(cfg.get("prefix_dropout", 0.05)))
        initial_scale = float(cfg.get("prefix_scale", 0.02))
        if initial_scale <= 0.0:
            raise ValueError("prefix_scale must be positive")
        # Qwen input embeddings are initialized at roughly 0.02 per dimension;
        # LayerNorm outputs unit variance, so an explicit gate prevents the
        # newly introduced soft tokens from overwhelming the text stream at
        # the first optimizer step.  The positive gate remains learnable.
        self.prefix_scale_raw = nn.Parameter(
            torch.tensor(math.log(math.expm1(initial_scale)), dtype=torch.float32)
        )
        nn.init.normal_(self.modality_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.turn_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.current_embedding, mean=0.0, std=0.02)

    def _build_prefix(self, x: torch.Tensor, masks: torch.Tensor, lengths: torch.Tensor):
        """Create compact, unpadded prefix tensors for each batch element."""
        parts = torch.split(x, self.dims, dim=-1)
        mask_float = masks.float()
        encoded = [
            encoder(part.float()) for encoder, part in zip(self.prefix_enc, parts)
        ]
        # [B, S, M, H], with M ordered as text/audio/vision.
        stacked = torch.stack(encoded, dim=2)
        stacked = stacked * mask_float[..., None]
        stacked = stacked + self.modality_embedding[None, None, :, :]
        steps = stacked.shape[1]
        if steps > self.max_prefix_steps:
            raise ValueError(
                f"Observed {steps} trajectory steps but max_prefix_steps="
                f"{self.max_prefix_steps}"
            )
        turn = torch.arange(steps, device=x.device)
        stacked = stacked + self.turn_embedding(turn)[None, :, None, :]
        stacked = stacked + self.mask_projection(mask_float[..., None])
        for batch_index, length in enumerate(lengths.tolist()):
            if length > 0:
                stacked[batch_index, length - 1] = (
                    stacked[batch_index, length - 1] + self.current_embedding
                )
        prefix_scale = F.softplus(self.prefix_scale_raw).to(dtype=stacked.dtype)
        stacked = self.prefix_dropout(self.prefix_norm(stacked)) * prefix_scale
        flat = stacked.reshape(stacked.shape[0], steps * len(self.dims), self.qwen_dim)
        valid = (
            torch.arange(steps, device=x.device)[None, :] < lengths[:, None]
        )
        valid = valid.unsqueeze(-1).expand(-1, -1, len(self.dims)).reshape(
            stacked.shape[0], steps * len(self.dims)
        )
        return [flat[index][valid[index]] for index in range(flat.shape[0])]

    def _pack_qwen_inputs(
        self,
        prefix: list[torch.Tensor],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        """Concatenate valid soft tokens and text, then right-pad the batch."""
        embedding = self.qwen.get_input_embeddings()
        sequences = []
        for index, prefix_item in enumerate(prefix):
            text_length = int(attention_mask[index].long().sum().item())
            text_ids = input_ids[index, :text_length]
            text_embeds = embedding(text_ids)
            prefix_item = prefix_item.to(device=text_embeds.device, dtype=text_embeds.dtype)
            sequences.append(torch.cat([prefix_item, text_embeds], dim=0))
        inputs_embeds = pad_sequence(sequences, batch_first=True, padding_value=0.0)
        packed_mask = pad_sequence(
            [
                torch.ones(sequence.shape[0], dtype=attention_mask.dtype, device=inputs_embeds.device)
                for sequence in sequences
            ],
            batch_first=True,
            padding_value=0,
        )
        # Gradient checkpointing with frozen embeddings still needs an input
        # tensor that participates in autograd.  Prefix projectors remain in
        # the graph through the concatenation above.
        inputs_embeds.requires_grad_(True)
        return inputs_embeds, packed_mask

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor,
        lengths: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        prefix = self._build_prefix(x, masks, lengths)
        inputs_embeds, packed_mask = self._pack_qwen_inputs(
            prefix, input_ids, attention_mask
        )
        qwen_out = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=packed_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        token_hidden = self._last_hidden(qwen_out)
        last = packed_mask.long().sum(-1).clamp_min(1) - 1
        qvec = token_hidden[torch.arange(token_hidden.shape[0], device=token_hidden.device), last]
        qvec = qvec.float()
        qproj = self.qwen_proj(qvec)

        # Retain V1's numerical residual path so the new Qwen prefix cannot
        # erase the strong CLIP/audio trajectory signal during early training.
        parts = torch.split(x, self.dims, dim=-1)
        mask_float = masks.float()
        sequence = torch.cat(
            [
                encoder(part.float()) * mask_float[..., i, None]
                for i, (encoder, part) in enumerate(zip(self.enc, parts))
            ]
            + [mask_float],
            dim=-1,
        )
        sequence = torch.tanh(self.fuse(sequence))
        batch = torch.arange(sequence.shape[0], device=sequence.device)
        current = sequence[batch, lengths - 1]
        state = torch.zeros_like(current)
        for index, length in enumerate(lengths.tolist()):
            if length > 1:
                _, qstate = self.gru(sequence[index : index + 1, : length - 1])
                state[index] = qstate[-1, 0]

        text_prediction = self.text_head(qproj).squeeze(-1)
        ordinal_logits = self.ordinal_head(qproj)
        ordinal_probabilities = torch.softmax(ordinal_logits, dim=-1)
        text_score = (ordinal_probabilities * self.ordinal_centers.to(qproj.device)).sum(-1)
        fused = self.reg_head(torch.cat([current, state, qproj], dim=-1)).squeeze(-1)
        return {
            "prediction": fused,
            "text_prediction": text_prediction,
            "text_score": text_score,
            "ordinal_logits": ordinal_logits,
            "ordinal_probabilities": ordinal_probabilities,
            "qwen_hidden": qproj,
        }


"""V1-PF: prediction-level late fusion variant of the canonical V1 model."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .lora_model import LoRATrajectoryRegressor


class PredictionFusionLoRATrajectoryRegressor(LoRATrajectoryRegressor):
    """Keep V1 encoders/GRU/Qwen and fuse two scalar predictions."""

    def __init__(self, dims: list[int], cfg: dict[str, Any], device: torch.device):
        cfg = dict(cfg)
        cfg["fusion_mode"] = "static"
        super().__init__(dims, cfg, device)
        hidden = self.hidden
        self.mm_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("head_dropout", 0.1))),
            nn.Linear(hidden, 1),
        )
        # The canonical text head already predicts the same continuous target.
        self.llm_head = self.text_head
        self.fusion_mode = str(cfg.get("fusion_mode", "static"))
        if self.fusion_mode not in {"mean", "static"}:
            raise ValueError(f"Unsupported fusion_mode={self.fusion_mode!r}")
        self.fusion_logit = nn.Parameter(torch.zeros(()), requires_grad=self.fusion_mode == "static")
        # Dedicated projections keep the contrastive objective separate from
        # the prediction path.  They are enabled only when the configured
        # contrastive weight is positive, so V1/V3-PF behavior is unchanged.
        self.contrastive_weight = float(cfg.get("multimodal_contrastive_weight", 0.0))
        self.contrastive_dim = int(cfg.get("contrastive_dim", hidden))
        self.contrastive_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, self.contrastive_dim),
                    nn.LayerNorm(self.contrastive_dim),
                )
                for _ in self.dims
            ]
        )
        if self.contrastive_weight <= 0.0:
            for parameter in self.contrastive_proj.parameters():
                parameter.requires_grad = False
        # The canonical joint regression head is intentionally removed from the
        # prediction path so its parameters cannot silently affect V1-PF.
        self.reg_head = nn.Identity()

    def forward(self, x, masks, lengths, input_ids, attention_mask, return_trace=False):
        qwen_out = self.qwen(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        token_hidden = self._last_hidden(qwen_out)
        last = attention_mask.long().sum(-1).clamp_min(1) - 1
        qvec = token_hidden[torch.arange(token_hidden.shape[0], device=token_hidden.device), last].float()
        qproj = self.qwen_proj(qvec)

        parts = torch.split(x, self.dims, dim=-1)
        mask_float = masks.float()
        projected_modalities = [encoder(part.float()) for encoder, part in zip(self.enc, parts)]
        sequence = torch.cat(
            [projected * mask_float[..., i, None] for i, projected in enumerate(projected_modalities)]
            + [mask_float], dim=-1,
        )
        sequence = torch.tanh(self.fuse(sequence))
        batch = torch.arange(sequence.shape[0], device=sequence.device)
        current = sequence[batch, lengths - 1]
        history_state = torch.zeros_like(current)
        history_states = torch.zeros_like(sequence)
        for i, n in enumerate(lengths.tolist()):
            if n > 1:
                hseq, qstate = self.gru(sequence[i:i + 1, :n - 1])
                history_states[i, :n - 1] = hseq[0]
                history_state[i] = qstate[-1, 0]

        mm_prediction = self.mm_head(torch.cat([current, history_state], dim=-1)).squeeze(-1)
        llm_prediction = self.llm_head(qproj).squeeze(-1)
        alpha = torch.tensor(0.5, device=qproj.device, dtype=torch.float32) if self.fusion_mode == "mean" else torch.sigmoid(self.fusion_logit.float())
        prediction = alpha * mm_prediction.float() + (1.0 - alpha) * llm_prediction.float()
        ordinal_logits = self.ordinal_head(qproj)
        ordinal_probabilities = torch.softmax(ordinal_logits, dim=-1)
        text_score = (ordinal_probabilities * self.ordinal_centers.to(qproj.device)).sum(-1)
        outputs = {
            "prediction": prediction,
            "mm_prediction": mm_prediction,
            "llm_prediction": llm_prediction,
            "text_prediction": llm_prediction,
            "text_score": text_score,
            "ordinal_logits": ordinal_logits,
            "ordinal_probabilities": ordinal_probabilities,
            "qwen_hidden": qproj,
            "mm_representation": torch.cat([current, history_state], dim=-1),
            "qwen_representation": qproj,
            "fusion_alpha": alpha,
        }
        if self.contrastive_weight > 0.0:
            # Shape: [batch, steps, modalities, contrastive_dim].  Masks are
            # applied by the loss, preserving zero gradients for missing
            # modalities while allowing valid time steps to serve as negatives
            # when batch_size=1.
            outputs["contrastive_features"] = torch.stack(
                [projector(projected) for projector, projected in zip(self.contrastive_proj, projected_modalities)],
                dim=2,
            )
            outputs["contrastive_masks"] = masks
        if return_trace:
            outputs["trace"] = {
                "step_valid_mask": torch.arange(sequence.shape[1], device=sequence.device)[None, :] < lengths[:, None],
                "modality_valid_mask": masks,
                "qwen_representation": qproj.detach(),
                "history_states": history_states.detach(),
                "mm_prediction_raw": mm_prediction.detach(),
                "llm_prediction_raw": llm_prediction.detach(),
                "fusion_alpha": alpha.detach() if torch.is_tensor(alpha) else alpha,
            }
        return outputs


class ConcatenationLoRATrajectoryRegressor(PredictionFusionLoRATrajectoryRegressor):
    """Concatenate multimodal and Qwen representations for final prediction."""

    def __init__(self, dims: list[int], cfg: dict[str, Any], device: torch.device):
        super().__init__(dims, cfg, device)
        self.concat_head = nn.Sequential(
            nn.Linear(self.hidden * 3, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("head_dropout", 0.1))),
            nn.Linear(self.hidden, 1),
        )
        joint_dim = self.hidden * 3
        self.cica_head = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Dropout(float(cfg.get("head_dropout", 0.1))),
            nn.Linear(joint_dim, 1),
        )
        self.acc3_head = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Dropout(float(cfg.get("head_dropout", 0.1))),
            nn.Linear(joint_dim, 3),
        )

    def forward(self, *args, **kwargs):
        outputs = super().forward(*args, **kwargs)
        joint_representation = torch.cat(
            [outputs["mm_representation"], outputs["qwen_representation"]], dim=-1
        )
        outputs["prediction"] = self.concat_head(joint_representation).squeeze(-1)
        outputs["cica_logits"] = self.cica_head(joint_representation).squeeze(-1)
        outputs["acc3_logits"] = self.acc3_head(joint_representation)
        outputs["fusion_alpha"] = None
        if kwargs.get("return_trace", False) and "trace" in outputs:
            outputs["trace"]["fusion_alpha"] = None
        return outputs


class V4MAELoRATrajectoryRegressor(PredictionFusionLoRATrajectoryRegressor):
    """V4 stable multimodal concatenation head.

    V4 keeps the dual-audio feature cache and the V1 causal history path, but
    removes dynamic gates and auxiliary classification heads from the model
    used for prediction.  Checkpoint selection is handled by ``train_lora``
    with the MAE-only configuration; the model itself has one continuous
    regression output.
    """

    def __init__(self, dims: list[int], cfg: dict[str, Any], device: torch.device):
        super().__init__(dims, cfg, device)
        self.concat_head = nn.Sequential(
            nn.Linear(self.hidden * 3, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("head_dropout", 0.1))),
            nn.Linear(self.hidden, 1),
        )

    def forward(self, *args, **kwargs):
        outputs = super().forward(*args, **kwargs)
        joint_representation = torch.cat(
            [outputs["mm_representation"], outputs["qwen_representation"]], dim=-1
        )
        outputs["prediction"] = self.concat_head(joint_representation).squeeze(-1)
        outputs["fusion_alpha"] = None
        if kwargs.get("return_trace", False) and "trace" in outputs:
            outputs["trace"]["fusion_alpha"] = None
        return outputs


class V5AlignedMAELoRATrajectoryRegressor(LoRATrajectoryRegressor):
    """Feature-level cross-modal alignment with a MAE-only output.

    The cache is utterance aligned, but does not contain verified physical
    timestamps.  V5 therefore learns a masked within-step modality attention
    block and keeps a private residual for each modality; it does not claim
    causal timestamp alignment.  The audio path separates legacy 25d and
    Wav2Vec2 768d views when the dual-audio cache is used.
    """

    def __init__(self, dims: list[int], cfg: dict[str, Any], device: torch.device):
        super().__init__(dims, cfg, device)
        hidden = self.hidden
        if len(dims) != 3:
            raise ValueError(f"V5 expects [text, audio, vision] dims, got {dims}")
        self.audio_legacy_dim = int(cfg.get('audio_legacy_dim', 25))
        self.is_dual_audio = (int(dims[1]) == self.audio_legacy_dim + 768
                              if 'audio_legacy_dim' in cfg else int(dims[1]) >= 793)
        if 'audio_legacy_dim' in cfg and not self.is_dual_audio:
            raise ValueError('Benchmark audio must concatenate its native acoustic features and Wav2Vec2-768')
        if self.is_dual_audio:
            self.audio_legacy_encoder = nn.Sequential(
                nn.Linear(self.audio_legacy_dim, hidden), nn.LayerNorm(hidden), nn.GELU()
            )
            self.audio_wav_encoder = nn.Sequential(
                nn.Linear(int(dims[1]) - self.audio_legacy_dim, hidden), nn.LayerNorm(hidden), nn.GELU()
            )
            self.audio_stats_encoder = nn.Sequential(
                nn.Linear(4, hidden), nn.LayerNorm(hidden), nn.GELU()
            )
            self.audio_view_merge = nn.Sequential(
                nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.GELU()
            )
        self.shared_proj = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU()) for _ in dims]
        )
        self.private_proj = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU()) for _ in dims]
        )
        heads = int(cfg.get("alignment_heads", 4))
        if hidden % heads != 0:
            raise ValueError(f"hidden={hidden} must be divisible by alignment_heads={heads}")
        self.cross_modal = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.aligned_fuse = nn.Sequential(
            nn.Linear(hidden * len(dims) + len(dims), hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        alignment_dim = int(cfg.get("alignment_dim", 128))
        self.alignment_proj = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden, alignment_dim), nn.LayerNorm(alignment_dim)) for _ in dims]
        )

    def _project_modalities(self, parts: list[torch.Tensor]) -> list[torch.Tensor]:
        projected = [self.enc[0](parts[0].float())]
        if self.is_dual_audio:
            legacy = parts[1][..., :self.audio_legacy_dim].float()
            wav = parts[1][..., self.audio_legacy_dim:].float()
            wav_stats = torch.cat(
                [
                    wav.mean(dim=-1, keepdim=True),
                    wav.std(dim=-1, keepdim=True, unbiased=False),
                    wav.abs().mean(dim=-1, keepdim=True),
                    wav.amax(dim=-1, keepdim=True),
                ],
                dim=-1,
            )
            projected.append(
                self.audio_view_merge(
                    torch.cat(
                        [
                            self.audio_legacy_encoder(legacy),
                            self.audio_wav_encoder(wav),
                            self.audio_stats_encoder(wav_stats),
                        ],
                        dim=-1,
                    )
                )
            )
        else:
            projected.append(self.enc[1](parts[1].float()))
        projected.append(self.enc[2](parts[2].float()))
        return projected

    def forward(self, x, masks, lengths, input_ids, attention_mask, return_trace=False):
        qwen_out = self.qwen(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        token_hidden = self._last_hidden(qwen_out)
        last = attention_mask.long().sum(-1).clamp_min(1) - 1
        qvec = token_hidden[torch.arange(token_hidden.shape[0], device=token_hidden.device), last].float()
        qproj = self.qwen_proj(qvec)

        parts = list(torch.split(x, self.dims, dim=-1))
        mask_float = masks.float()
        projected = self._project_modalities(parts)
        projected_stack = torch.stack(projected, dim=2)
        shared = torch.stack(
            [module(projected[i]) for i, module in enumerate(self.shared_proj)], dim=2
        )
        private = torch.stack(
            [module(projected[i]) for i, module in enumerate(self.private_proj)], dim=2
        )
        shared = shared * mask_float[..., None]
        private = private * mask_float[..., None]

        batch_steps = shared.shape[0] * shared.shape[1]
        tokens = shared.reshape(batch_steps, len(self.dims), self.hidden)
        token_mask = masks.bool().reshape(batch_steps, len(self.dims)).clone()
        # MultiheadAttention cannot receive an all-masked row.  Such a row is
        # still kept invalid in the original mask and contributes no signal.
        empty = ~token_mask.any(dim=-1)
        if empty.any():
            token_mask[empty, 0] = True
            tokens[empty, 0] = 0.0
        attended, attention_weights = self.cross_modal(
            tokens,
            tokens,
            tokens,
            key_padding_mask=~token_mask,
            need_weights=True,
        )
        attended = attended.reshape_as(shared) * mask_float[..., None]
        aligned_shared = shared + attended
        aligned = aligned_shared + 0.5 * private
        sequence = torch.cat(
            [aligned[..., i, :] * mask_float[..., i, None] for i in range(len(self.dims))]
            + [mask_float],
            dim=-1,
        )
        sequence = self.aligned_fuse(sequence)
        batch = torch.arange(sequence.shape[0], device=sequence.device)
        current = sequence[batch, lengths - 1]
        history_state = torch.zeros_like(current)
        history_states = torch.zeros_like(sequence)
        for i, n in enumerate(lengths.tolist()):
            if n > 1:
                hseq, qstate = self.gru(sequence[i:i + 1, :n - 1])
                history_states[i, :n - 1] = hseq[0]
                history_state[i] = qstate[-1, 0]

        text_prediction = self.text_head(qproj).squeeze(-1)
        ordinal_logits = self.ordinal_head(qproj)
        ordinal_probabilities = torch.softmax(ordinal_logits, dim=-1)
        text_score = (ordinal_probabilities * self.ordinal_centers.to(qproj.device)).sum(-1)
        prediction = self.reg_head(torch.cat([current, history_state, qproj], dim=-1)).squeeze(-1)
        outputs = {
            "prediction": prediction,
            "text_prediction": text_prediction,
            "text_score": text_score,
            "ordinal_logits": ordinal_logits,
            "ordinal_probabilities": ordinal_probabilities,
            "qwen_hidden": qproj,
            "mm_representation": torch.cat([current, history_state], dim=-1),
            "qwen_representation": qproj,
            "alignment_features": torch.stack(
                [projector(aligned_shared[..., i, :]) for i, projector in enumerate(self.alignment_proj)], dim=2
            ),
            "alignment_masks": masks,
        }
        if self.transition_head is not None:
            outputs["transition_prediction"] = self.transition_head(history_states).squeeze(-1)
        if return_trace:
            outputs["trace"] = {
                "step_valid_mask": torch.arange(sequence.shape[1], device=sequence.device)[None, :] < lengths[:, None],
                "modality_valid_mask": masks,
                "projected_features": projected_stack.detach(),
                "aligned_shared_features": aligned_shared.detach(),
                "history_states": history_states.detach(),
                "qwen_representation": qproj.detach(),
                "cross_modal_attention": attention_weights.detach(),
            }
        return outputs


class DynamicGatedLoRATrajectoryRegressor(PredictionFusionLoRATrajectoryRegressor):
    """Sample-wise gate over multimodal and Qwen predictions.

    The gate is initialized to uniform weights, so the first forward pass is
    equivalent to the stable mean prediction used by the static fusion
    control.  A small representation-level residual keeps information that
    is lost by scalar prediction fusion without making the residual dominate
    the two calibrated branches.
    """

    def __init__(self, dims: list[int], cfg: dict[str, Any], device: torch.device):
        super().__init__(dims, cfg, device)
        joint_dim = self.hidden * 3
        gate_hidden = int(cfg.get("gate_hidden", self.hidden))
        self.gate_head = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Linear(joint_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 2),
        )
        # Uniform initialization gives gate=[0.5, 0.5] before training.
        final_gate = self.gate_head[-1]
        nn.init.zeros_(final_gate.weight)
        nn.init.zeros_(final_gate.bias)
        self.residual_head = nn.Sequential(
            nn.Linear(joint_dim, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("head_dropout", 0.1))),
            nn.Linear(self.hidden, 1),
        )
        self.residual_weight = float(cfg.get("gate_residual_weight", cfg.get("residual_weight", 0.10)))
        self.ordinal_residual_weight = float(cfg.get("ordinal_residual_weight", 0.0))
        self.cica_head = nn.Linear(joint_dim, 1)
        self.acc3_head = nn.Linear(joint_dim, 3)
        self.classification_residual_weight = float(cfg.get("classification_residual_weight", 0.0))

    def forward(self, *args, **kwargs):
        outputs = super().forward(*args, **kwargs)
        joint_representation = torch.cat(
            [outputs["mm_representation"], outputs["qwen_representation"]], dim=-1
        )
        gate_logits = self.gate_head(joint_representation.float())
        gate_weights = torch.softmax(gate_logits.float(), dim=-1)
        residual = self.residual_head(joint_representation).squeeze(-1)
        prediction = (
            gate_weights[:, 0] * outputs["mm_prediction"].float()
            + gate_weights[:, 1] * outputs["llm_prediction"].float()
            + self.residual_weight * residual.float()
        )
        if self.ordinal_residual_weight:
            prediction = prediction + self.ordinal_residual_weight * outputs["text_score"].float()
        cica_logits = self.cica_head(joint_representation).squeeze(-1)
        acc3_logits = self.acc3_head(joint_representation)
        if self.classification_residual_weight:
            cica_score = 2.0 * torch.sigmoid(cica_logits.float()) - 1.0
            centers = torch.tensor([-0.5, 0.0, 0.5], device=acc3_logits.device, dtype=torch.float32)
            acc3_score = (torch.softmax(acc3_logits.float(), dim=-1) * centers).sum(-1)
            prediction = prediction + self.classification_residual_weight * 0.5 * (cica_score + acc3_score)
        outputs["prediction"] = prediction
        outputs["cica_logits"] = cica_logits
        outputs["acc3_logits"] = acc3_logits
        outputs["fusion_alpha"] = gate_weights[:, 0]
        outputs["gate_weights"] = gate_weights
        if kwargs.get("return_trace", False) and "trace" in outputs:
            outputs["trace"]["fusion_alpha"] = gate_weights[:, 0].detach()
            outputs["trace"]["gate_weights"] = gate_weights.detach()
        return outputs

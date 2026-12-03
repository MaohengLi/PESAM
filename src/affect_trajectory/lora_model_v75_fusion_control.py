"""Matched-input PESH readout ablation: only the final fusion path differs."""
from __future__ import annotations

import torch
from torch import nn

from .lora_model_v75_evidence import V75EvidencePromptRegressor


class V75FusionControlRegressor(V75EvidencePromptRegressor):
    """Share V7.5 inputs/forward; compare joint-only and late concatenation.

    Both variants construct exactly the same upstream modules and consume the
    same random numbers. The extra concat columns start at zero, so a common
    warm-start yields the same initial prediction function in evaluation mode.
    All ordinary V7.5 trainable modules remain trainable in both conditions.
    """

    def __init__(self, dims, cfg, device):
        self.fusion_control_mode = cfg.get("fusion_control_mode")
        if self.fusion_control_mode not in {"joint_only", "late_concat"}:
            raise ValueError("fusion_control_mode must be joint_only or late_concat")
        if cfg.get("text_context_mode") != "all_earlier_transcripts":
            raise ValueError("Both fusion controls require all prior transcripts")
        if cfg.get("v75_ablation", "full") != "full" or cfg.get("cot_enabled", False):
            raise ValueError("Fusion controls use the full V7.5 evidence path without CoT")
        # Always build the unchanged V7.5 model first, including its narrow head.
        super().__init__(dims, cfg, device)
        if self.fusion_control_mode == "late_concat":
            narrow = self.reg_head[0]
            with torch.random.fork_rng(devices=[]):
                expanded = nn.Linear(3 * self.hidden, self.hidden,
                                     device=narrow.weight.device, dtype=narrow.weight.dtype)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:, 2 * self.hidden:].copy_(narrow.weight)
                expanded.bias.copy_(narrow.bias)
            self.reg_head[0] = expanded

    def adapt_warmstart_state(self, state):
        adapted = super().adapt_warmstart_state(state)
        if self.fusion_control_mode == "late_concat":
            joint_weight = adapted["reg_head.0.weight"]
            expanded = joint_weight.new_zeros((self.hidden, 3 * self.hidden))
            expanded[:, 2 * self.hidden:] = joint_weight
            adapted = {**adapted, "reg_head.0.weight": expanded}
        return adapted

    def _regression_readout(self, current, history, joint, active, return_trace):
        # Identical evidence masks and joint LLM forward come from V7.5.
        history = history.masked_fill(~active[:, 1, None], 0.)
        vector = (joint if self.fusion_control_mode == "joint_only"
                  else torch.cat((current, history, joint), dim=-1))
        output = {"prediction": self.reg_head(vector).squeeze(-1), "fusion_vector": vector}
        trace = {}
        if return_trace:
            trace = dict(current_representation=current.detach(),
                         selected_history_representation=history.detach(),
                         history_active=active[:, 1].detach(),
                         fusion_vector=vector.detach())
        return output, trace

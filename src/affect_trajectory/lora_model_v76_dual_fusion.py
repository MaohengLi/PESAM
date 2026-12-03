"""PESH V7.6: V7.5 evidence inside the LLM plus V7.4 late concatenation."""
from __future__ import annotations

import torch

from .lora_model_v75_evidence import V75EvidencePromptRegressor


class V76DualFusionRegressor(V75EvidencePromptRegressor):
    """One LLM pass, followed by [current, selected history, joint LLM] -> score."""

    use_v74_regression_head = True

    def adapt_warmstart_state(self, state):
        """Retain all three input blocks from the same-dataset H128 initializer."""
        weight = state.get("reg_head.0.weight")
        expected = (self.hidden, 3 * self.hidden)
        if weight is None or tuple(weight.shape) != expected:
            actual = None if weight is None else tuple(weight.shape)
            raise ValueError(f"V7.6 needs a full {expected} warm-start regression weight; got {actual}")
        return state

    def forward(self, x, masks, lengths, input_ids, attention_mask, evidence_positions,
                routed_masks, route, return_trace=False):
        # The collator builds the full chronological transcript independently.
        # Only C2 can supply earlier continuous evidence on either fusion path.
        c2 = route["graph_route_type"] == 2
        steps = torch.arange(routed_masks.size(1), device=routed_masks.device)
        current_index = lengths[:, None] - 1
        current_step = steps[None, :] == current_index
        past_step = steps[None, :] < current_index
        routed_masks = routed_masks & (current_step | (c2[:, None] & past_step))[..., None]
        return super().forward(
            x, masks, lengths, input_ids, attention_mask, evidence_positions,
            routed_masks, route, return_trace=return_trace,
        )

    def _regression_readout(self, current, history, joint, active, return_trace):
        history_active = active[:, 1]
        history = history.masked_fill(~history_active[:, None], 0.)
        fusion = torch.cat((current, history, joint), dim=-1)
        output = {"prediction": self.reg_head(fusion).squeeze(-1), "fusion_vector": fusion}
        trace = {}
        if return_trace:
            trace = {
                "current_representation": current.detach(),
                "selected_history_representation": history.detach(),
                "history_active": history_active.detach(),
                "fusion_vector": fusion.detach(),
            }
        return output, trace

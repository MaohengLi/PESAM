"""PESH V7.5_AF: one shared evidence-conditioned LLM, two scalar readouts.

Training uses an equal differentiable combination of both predictions.  At
evaluation, a stored validation-fitted scalar weights the JOINT readout:
    prediction = alpha * prediction_joint + (1 - alpha) * prediction_concat.
The two heads never invoke two LLMs or independently encoded frontends.
"""
from __future__ import annotations

import copy
import math
from numbers import Real

import torch
from torch import nn

from .lora_model_v75_evidence import V75EvidencePromptRegressor


class V75AdaptiveFusionRegressor(V75EvidencePromptRegressor):
    """A single V7.5 network with joint-only and late-concatenation heads.

The existing ``reg_head`` consumes the 128-d joint LLM representation.  The
additional ``concat_head`` consumes [current, selected history, joint] (384-d).
Its two direct-path blocks start at zero and its language columns are copied
from reg_head, so the heads initially represent the same prediction function.
"""

    def __init__(self, dims, cfg, device):
        if cfg.get("model_version") != "v7_5_af":
            raise ValueError("V75AdaptiveFusionRegressor requires model_version=v7_5_af")
        if cfg.get("text_context_mode") != "all_earlier_transcripts":
            raise ValueError("V7.5_AF requires the full V7.5 all-prior-transcript prompt")
        if cfg.get("v75_ablation", "full") != "full" or cfg.get("cot_enabled", False):
            raise ValueError("V7.5_AF keeps the full V7.5 frontend without CoT")
        if cfg.get("engineering_recipe") in {"v7_5", "v7_6_w1024"}:
            raise ValueError("V7.5_AF uses the standard evidence-prompt training recipe")
        if "af_train_alpha" in cfg:
            value = cfg["af_train_alpha"]
            if isinstance(value, bool) or not isinstance(value, Real) or float(value) != .5:
                raise ValueError("V7.5_AF training alpha is fixed at 0.5")

        # Construct exactly the original one-backbone V7.5 first. Copying the
        # terminal head cannot affect the initialization of any shared module.
        super().__init__(dims, cfg, device)
        self.concat_head = copy.deepcopy(self.reg_head)
        narrow = self.reg_head[0]
        devices = ([narrow.weight.device.index if narrow.weight.device.index is not None
                    else torch.cuda.current_device()] if narrow.weight.is_cuda else [])
        with torch.random.fork_rng(devices=devices):
            expanded = nn.Linear(3 * self.hidden, self.hidden,
                                 device=narrow.weight.device, dtype=narrow.weight.dtype)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, 2 * self.hidden:].copy_(narrow.weight)
            expanded.bias.copy_(narrow.bias)
        self.concat_head[0] = expanded
        # This is calibration state, not an optimizer parameter. It must travel
        # with the checkpoint selected using the same validation alpha.
        self.register_buffer("af_alpha_eval", torch.tensor(.5, dtype=torch.float64))

    def set_eval_alpha(self, alpha):
        """Set a validation-selected JOINT-head weight, without changing training."""
        if isinstance(alpha, bool) or not isinstance(alpha, Real):
            raise ValueError("Evaluation alpha must be a real scalar, excluding bool")
        value = float(alpha)
        if not math.isfinite(value) or not 0. <= value <= 1.:
            raise ValueError("Evaluation alpha must be finite and within [0, 1]")
        with torch.no_grad():
            self.af_alpha_eval.fill_(value)

    def adapt_warmstart_state(self, state):
        """Initialize both heads from the same dataset's 384-column warm-start."""
        adapted = super().adapt_warmstart_state(state)
        required_head_keys = {"reg_head." + name for name in self.reg_head.state_dict()}
        missing = required_head_keys - adapted.keys()
        if missing:
            raise ValueError(f"Warm-start is missing regression head state: {sorted(missing)}")
        for key in required_head_keys:
            concat_key = "concat_head." + key[len("reg_head."):]
            value = adapted[key]
            if key == "reg_head.0.weight":
                expanded = value.new_zeros((self.hidden, 3 * self.hidden))
                expanded[:, 2 * self.hidden:] = value
                adapted[concat_key] = expanded
            else:
                adapted[concat_key] = value.clone()
        adapted["af_alpha_eval"] = torch.tensor(.5, dtype=torch.float64)
        return adapted

    def _regression_readout(self, current, history, joint, active, return_trace):
        # Use the same routed history and the same joint representation already
        # computed by the inherited V7.5.forward; there is exactly one LLM pass.
        history = history.masked_fill(~active[:, 1, None], 0.)
        vector = torch.cat((current, history, joint), dim=-1)
        prediction_joint = self.reg_head(joint).squeeze(-1)
        prediction_concat = self.concat_head(vector).squeeze(-1)
        # Autocast may make head outputs BF16. Mix the scalar scores in FP32
        # for training, and in FP64 for exact application of the locked
        # validation coefficient. Casts preserve both gradient paths.
        if self.training:
            prediction_joint = prediction_joint.float()
            prediction_concat = prediction_concat.float()
            alpha = prediction_joint.new_tensor(.5)
        else:
            if self.af_alpha_eval.dtype != torch.float64:
                raise RuntimeError("V7.5_AF evaluation calibration buffer must retain float64 precision")
            prediction_joint = prediction_joint.double()
            prediction_concat = prediction_concat.double()
            alpha = self.af_alpha_eval.to(device=prediction_joint.device)
        # Neither scalar head is detached: the unchanged main regression loss
        # updates both heads and the one shared multimodal/LoRA frontend.
        prediction = alpha * prediction_joint + (1. - alpha) * prediction_concat
        output = dict(prediction=prediction, prediction_joint=prediction_joint,
                      prediction_concat=prediction_concat, fusion_vector=vector,
                      fusion_alpha_joint=alpha.expand_as(prediction))
        trace = {}
        if return_trace:
            trace = dict(current_representation=current.detach(),
                         selected_history_representation=history.detach(),
                         history_active=active[:, 1].detach(),
                         fusion_vector=vector.detach(),
                         prediction_joint=prediction_joint.detach(),
                         prediction_concat=prediction_concat.detach(),
                         fusion_alpha_joint=alpha.expand_as(prediction).detach())
        return output, trace

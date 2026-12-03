"""V7.3-A: calibrate only the history representation at final concatenation."""
from __future__ import annotations

import math
import torch
from torch import nn


class BoundedHistoryFusion(nn.Module):
    """Non-affine LayerNorm with one shared, bounded, trainable scalar gate.

    No node selection, query, state transition or auxiliary loss is changed.
    Non-affine normalization prevents a learned scale from bypassing the gate.
    The bound controls representation RMS, not the final prediction influence.
    """

    def __init__(self, hidden: int, gate_max: float = .10,
                 gate_init: float = .05, eps: float = 1e-5):
        super().__init__()
        if not (math.isfinite(gate_max) and math.isfinite(gate_init)
                and 0 < gate_init < gate_max):
            raise ValueError('Require finite 0 < history_gate_init < history_gate_max')
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError('history_norm_eps must be finite and positive')
        self.norm = nn.LayerNorm(hidden, eps=eps, elementwise_affine=False)
        self.gate_max = float(gate_max)
        ratio = gate_init / gate_max
        self.gate_logit = nn.Parameter(torch.tensor(math.log(ratio / (1 - ratio))))

    def gate_value(self):
        return self.gate_max * self.gate_logit.sigmoid()

    def forward(self, summary, has_history):
        if summary.ndim != 2 or has_history.shape != summary.shape[:1]:
            raise ValueError('Expected summary [batch,hidden], has_history [batch]')
        # FP32 normalization under mixed precision; preserve FP64 for diagnostics.
        work = summary if summary.dtype == torch.float64 else summary.float()
        active = has_history.to(device=summary.device, dtype=torch.bool)[:, None]
        work = torch.where(active, work, torch.zeros_like(work))
        calibrated = self.norm(work) * self.gate_value().to(work.dtype)
        return torch.where(active, calibrated, torch.zeros_like(calibrated)).to(summary.dtype)

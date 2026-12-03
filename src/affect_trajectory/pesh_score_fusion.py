"""Validation-calibrated scalar fusion of matched-input PESH experts.

Alpha always weights joint_only (V7.5 readout); 1-alpha weights late_concat
(V7.4-style readout after the same V7.5 input pipeline). Expert checkpoints
are frozen. Both scores must refer to the same sample and sentiment scale.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


def _alpha(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Alpha must be a real number, not a boolean')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Alpha must be a finite scalar in [0,1]') from exc
    if not math.isfinite(result) or not 0. <= result <= 1.:
        raise ValueError('Alpha must be a finite scalar in [0,1]')
    return result


def _vector(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f'{name} must be a nonempty finite one-dimensional score vector')
    return result


def fuse_scores(late, joint, alpha):
    """Return native-scale scores; never average categories or metrics."""
    late, joint = _vector(late, 'late'), _vector(joint, 'joint')
    if late.shape != joint.shape:
        raise ValueError('Expert score shapes must match exactly; broadcasting is forbidden')
    alpha = _alpha(alpha)
    result = (1. - alpha) * late + alpha * joint
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite fused scores')
    return result


def fit_mae_alpha(y, late, joint):
    """Exact global minimizer of valid MAE for one fixed convex coefficient.

    With d=joint-late, each informative term equals |d|*|alpha-(y-late)/d|.
    Hence the minimizer is a weighted median of ratios, constrained to [0,1].
    Choose the midpoint of a flat minimum. Identical expert scores imply the
    entire [0,1] interval is optimal; this case returns 0.5 deterministically.
    Caller must supply validation labels, never test labels.
    """
    y, late, joint = (_vector(v, n) for v, n in ((y, 'y'), (late, 'late'), (joint, 'joint')))
    if y.shape != late.shape or y.shape != joint.shape:
        raise ValueError('Labels and expert scores must have exactly matching shapes')
    with np.errstate(over='ignore', invalid='ignore'):
        difference = joint - late
        residual = y - late
    if not np.isfinite(difference).all() or not np.isfinite(residual).all():
        raise ValueError('Input scores exceed safe floating-point range')
    informative = difference != 0.
    count = int(informative.sum())
    if not count:
        lo, hi = 0., 1.
    else:
        with np.errstate(over='ignore', divide='ignore'):
            ratios = residual[informative] / difference[informative]
        # Ratios beyond the constraint interval can safely be clamped. This
        # also handles overflow from an extremely small nonzero difference.
        ratios = np.clip(ratios, 0., 1.)
        weights = np.abs(difference[informative])
        weights = weights / weights.max()
        order = np.argsort(ratios, kind='stable')
        ratios, weights = ratios[order], weights[order]
        cumulative = np.cumsum(weights)
        half = cumulative[-1] / 2.
        index = int(np.searchsorted(cumulative, half, side='left'))
        lo = hi = float(ratios[index])
        if index + 1 < len(ratios) and cumulative[index] == half:
            hi = float(ratios[index + 1])
    alpha = (lo + hi) / 2.
    pred = fuse_scores(late, joint, alpha)
    mae = float(np.abs(y-pred).mean())
    late_mae, joint_mae = float(np.abs(y-late).mean()), float(np.abs(y-joint).mean())
    if mae > min(late_mae, joint_mae) + 1e-10:
        raise ArithmeticError('Validation optimum is worse than an included endpoint')
    return dict(alpha=alpha, minimizer_interval=[lo, hi], informative_count=count,
                valid_mae=mae, late_mae=late_mae, joint_mae=joint_mae)


class FixedValidationScoreFusion(nn.Module):
    """Inference-only output layer with alpha stored as a nontrainable buffer.

    One scalar per sample is accepted as [B] or [B,1]. The two independently
    trained experts may be evaluated sequentially on one GPU, then this layer
    combines their ID-aligned outputs. It does not run or update either LLM.
    """

    def __init__(self, alpha):
        super().__init__()
        self.register_buffer('alpha', torch.tensor(_alpha(alpha), dtype=torch.float64))

    @torch.no_grad()
    def forward(self, late_score, joint_score):
        if self.alpha.dtype != torch.float64:
            raise ValueError('Keep alpha in float64; move the fusion layer by device, not by dtype')
        if not isinstance(late_score, torch.Tensor) or not isinstance(joint_score, torch.Tensor):
            raise ValueError('Both expert outputs must be tensors')
        if late_score.shape != joint_score.shape or late_score.numel() == 0:
            raise ValueError('Expert output shapes must match exactly')
        if late_score.ndim not in (1, 2) or (late_score.ndim == 2 and late_score.shape[1] != 1):
            raise ValueError('Expected one scalar per sample: [B] or [B,1]')
        if late_score.device != joint_score.device:
            raise ValueError('Expert outputs must be on the same device')
        if not late_score.is_floating_point() or not joint_score.is_floating_point():
            raise ValueError('Sentiment scores must be floating point')
        if not torch.isfinite(late_score).all() or not torch.isfinite(joint_score).all():
            raise ValueError('Nonfinite expert prediction')
        alpha = _alpha(self.alpha.detach().cpu().item())
        dtype = torch.float64 if torch.float64 in (late_score.dtype, joint_score.dtype) else torch.float32
        late, joint = late_score.to(dtype=dtype), joint_score.to(dtype=dtype)
        result = (1.-alpha)*late + alpha*joint
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite fused scores')
        return result

"""V7.2: position-aware nodes, graph construction without message passing."""
from __future__ import annotations

import torch
from torch import nn
from .lora_model_v7 import AffectStateGraph, V71StructureRegressor


class PositionedAffectStateGraph(AffectStateGraph):
    """Encode metadata-order distance to the current utterance, not elapsed time.

    Relative index 0 is current, 1 is immediately previous, etc. Missing
    modalities do not compress indices: an unavailable utterance retains its
    place in the sequence. Padding is excluded from both encoding and pooling.
    Position is applied only to the historical branch, never the current MM
    representation or Qwen input. No edge message passing or recurrent layer.
    """

    def __init__(self, hidden=128, layers=2, topk=2, max_history=4, position_std=0.02):
        super().__init__(hidden, layers, topk, use_gru=False, message_passing=False)
        if max_history < 0 or position_std <= 0:
            raise ValueError('max_history must be nonnegative and position_std positive')
        self.max_history = int(max_history)
        self.relative_position = nn.Embedding(self.max_history + 1, hidden)
        self.node_role = nn.Embedding(2, hidden)  # 0=history, 1=current
        nn.init.normal_(self.relative_position.weight, std=position_std)
        nn.init.normal_(self.node_role.weight, std=position_std)

    def position_states(self, states, valid, lengths):
        n = states.shape[1]
        if bool(((lengths < 1) | (lengths > n) | (lengths > self.max_history + 1)).any()):
            raise ValueError('Sequence length exceeds configured position table or has no current step')
        slot = torch.arange(n, device=states.device)[None, :]
        relative = lengths[:, None] - 1 - slot
        current = (relative == 0) & valid
        # Padding may have negative distances; clamp only for safe lookup,
        # then mask to zero. Valid distances are never clipped or conflated.
        position = self.relative_position(relative.clamp(0, self.max_history))
        role = self.node_role(current.long())
        encoded = (states + position.to(states.dtype) + role.to(states.dtype)) * valid[..., None]
        return encoded, dict(
            graph_relative_position=relative.masked_fill(~valid, -1),
            graph_current_mask=current,
            graph_position_encoding=(position + role).to(states.dtype) * valid[..., None],
        )


class V72PositionRegressor(V71StructureRegressor):
    def __init__(self, dims, cfg, device):
        super().__init__(dims, cfg, device)
        # Construct the replacement without advancing the global RNG: shared
        # model initialization and later data/dropout RNG match V7.1. The same
        # existing graph weights are copied; only the two embeddings are new.
        with torch.random.fork_rng(devices=[]):
            graph = PositionedAffectStateGraph(self.hidden,
                int(cfg.get('graph_layers', 2)), int(cfg.get('graph_topk', 2)),
                int(cfg.get('history_window', 4)), float(cfg.get('position_init_std', 0.02)))
        incompatible = graph.load_state_dict(self.graph.state_dict(), strict=False)
        if set(incompatible.missing_keys) != {'relative_position.weight', 'node_role.weight'} or incompatible.unexpected_keys:
            raise RuntimeError('Unexpected V7.1 -> V7.2 graph initialization mismatch')
        self.graph = graph

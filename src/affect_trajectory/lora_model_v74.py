"""V7.4: expose the learned nonlinear transition sequence to the main summary.

V7.3 is intentionally unchanged.  V7.4 keeps the existing per-transition
delta loss and replaces only the raw telescoping mean change used by the main
history summary with a masked mean of the 128-d transition hidden states.
"""
from __future__ import annotations

import math
import torch

from .lora_model_v7 import build_edges
from .lora_model_v72 import PositionedAffectStateGraph
from .lora_model_v73 import V73TextSelectiveRegressor


class ChangeSequenceGraph(PositionedAffectStateGraph):
    """V7.3 graph readout with a directly supervised nonlinear change path."""

    def forward(self, nodes, text, masks, lengths):
        b, n, _ = nodes.shape
        step_valid = torch.arange(n, device=nodes.device)[None] < lengths[:, None]
        valid = step_valid & masks.bool().any(-1)
        nodes = nodes * valid[..., None]
        if self.node_gru is not None:
            sequences = []
            for i in range(b):
                ids = valid[i].nonzero(as_tuple=True)[0]
                row = torch.zeros_like(nodes[i])
                if ids.numel():
                    encoded, _ = self.node_gru(nodes[i:i + 1, ids])
                    row = row.index_copy(0, ids, encoded[0])
                sequences.append(row)
            nodes = torch.stack(sequences)

        initial = torch.tanh(self.initial_valence(nodes)).squeeze(-1)
        states = self.state_projection(torch.cat([nodes, initial[..., None]], -1)) * valid[..., None]
        states, position_trace = self.position_states(states, valid, lengths)
        edges = build_edges(text * masks[..., 0, None], valid, self.topk)
        attention = []
        if self.message_passing:
            for layer in self.layers:
                states, weights_layer = layer(states, edges, valid)
                attention.append(weights_layer)

        valence = torch.tanh(self.valence(states)).squeeze(-1)
        mean = states.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        if getattr(self, "ablate_target_attn", False):
            weights = valid.float() / valid.sum(-1, keepdim=True).clamp_min(1).float()
            attended = mean
        else:
            batch = torch.arange(b, device=nodes.device)
            query = nodes[batch, lengths - 1]
            scores = (self.read_query(query)[:, None] * self.read_key(states)).sum(-1)
            if scores.dtype != torch.float64:
                scores = scores.float()
            scores = scores / math.sqrt(states.shape[-1])
            weights = torch.softmax(scores.masked_fill(~valid, -1e4), -1) * valid
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
            attended = (weights[..., None].to(states.dtype) * states).sum(1)

        # h_delta_j is the learned 128-d nonlinear representation for the
        # transition into step j.  It is pooled over valid transitions for the
        # main summary while self.change[2] retains the original delta head.
        change_hidden = torch.zeros_like(states)
        raw_difference = torch.zeros_like(states)
        change_valid = torch.zeros_like(valid)
        delta_predictions = torch.zeros_like(valence)
        previous = torch.full_like(lengths[:, None].expand(-1, n), -1)
        for i in range(b):
            ids = valid[i].nonzero(as_tuple=True)[0]
            if ids.numel() > 1:
                src, dst = ids[:-1], ids[1:]
                difference = states[i, dst] - states[i, src]
                transition_input = torch.cat([states[i, src], states[i, dst], difference], -1)
                hidden = self.change[1](self.change[0](transition_input))
                change_hidden[i, dst] = hidden
                raw_difference[i, dst] = difference
                delta_predictions[i, dst] = self.change[2](hidden).squeeze(-1)
                change_valid[i, dst] = True
                previous[i, dst] = src
        transition_count = change_valid.sum(1, keepdim=True)
        change_summary = change_hidden.sum(1) / transition_count.clamp_min(1)
        if getattr(self, "ablate_change", False):
            change_summary = torch.zeros_like(change_summary)
        raw_mean_change = raw_difference.sum(1) / transition_count.clamp_min(1)
        summary = self.summary(torch.cat([attended, mean, change_summary], -1))
        summary = summary * (valid.sum(1) > 1)[:, None]
        return summary, dict(
            graph_states=states,
            graph_edges=edges,
            graph_attention=torch.stack(attention, 1) if attention else states.new_empty((b, 0, n, n)),
            graph_message_passing=torch.full((b,), self.message_passing, dtype=torch.bool, device=states.device),
            graph_readout_weights=weights,
            graph_initial_valence=initial,
            graph_valence=valence,
            graph_valid=valid,
            graph_delta=delta_predictions,
            graph_delta_valid=change_valid,
            graph_previous=previous,
            graph_change_hidden=change_hidden,
            graph_change_summary=change_summary,
            graph_raw_mean_change=raw_mean_change,
            **position_trace,
        )


class V74ChangeSequenceRegressor(V73TextSelectiveRegressor):
    """V7.4 selective history regressor with sequence-level change pooling."""

    def __init__(self, dims, cfg, device):
        if cfg.get('change_summary_mode', 'masked_mean') != 'masked_mean':
            raise ValueError('V7.4 currently supports change_summary_mode=masked_mean only')
        if cfg.get('graph_use_gru', False) or cfg.get('graph_message_passing', False):
            raise ValueError('V7.4 keeps GRU and graph message passing disabled')
        super().__init__(dims, cfg, device)
        with torch.random.fork_rng(devices=[]):
            graph = ChangeSequenceGraph(
                self.hidden,
                int(cfg.get('graph_layers', 2)),
                int(cfg.get('graph_topk', 2)),
                int(cfg.get('history_window', 4)),
                float(cfg.get('position_init_std', 0.02)),
            )
        incompatible = graph.load_state_dict(self.graph.state_dict(), strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f'V7.3 -> V7.4 graph state mismatch: '
                f'missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}'
            )
        self.graph = graph


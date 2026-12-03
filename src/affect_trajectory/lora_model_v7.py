"""V7 utterance affect-state graph; no gold labels enter graph construction."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from .lora_model_v3_pf import V5AlignedMAELoRATrajectoryRegressor


def build_edges(text, valid, topk=2):
    """[B,target,source]: 0=self, 1=preceding valid node, 2=semantic past.

    Inputs must already be grouped by split/source and ordered by the data
    adapter. Order is metadata order unless independently verified.
    """
    b, n, _ = text.shape
    edges = torch.full((b, n, n), -1, dtype=torch.long, device=text.device)
    similarity = F.normalize(text.detach().float(), dim=-1) @ F.normalize(text.detach().float(), dim=-1).transpose(1, 2)
    for batch in range(b):
        ids = valid[batch].nonzero(as_tuple=True)[0].tolist()
        for pos, target in enumerate(ids):
            edges[batch, target, target] = 0
            if pos:
                past = ids[:pos]
                if topk > 0:
                    scores = similarity[batch, target, past]
                    values, selected = scores.topk(min(topk, len(past)))
                    for value, index in zip(values.tolist(), selected.tolist()):
                        if value > 0:
                            edges[batch, target, past[index]] = 2
                edges[batch, target, past[-1]] = 1
    return edges


class RelationGraphLayer(nn.Module):
    def __init__(self, hidden, dropout=0.1):
        super().__init__()
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.values = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(3)])
        self.relation_bias = nn.Embedding(3, 1)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, states, edges, valid):
        scores = self.query(states).float() @ self.key(states).float().transpose(1, 2)
        scores = scores / math.sqrt(states.shape[-1])
        scores = scores + self.relation_bias(edges.clamp_min(0)).squeeze(-1).float()
        allowed = edges >= 0
        # Avoid NaNs for padding/all-missing rows without creating real edges.
        scores = scores.masked_fill(~allowed, -1e4)
        weights = torch.softmax(scores, -1) * allowed
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        message = torch.zeros_like(states)
        for relation, projection in enumerate(self.values):
            a = (weights * (edges == relation)).to(states.dtype)
            message = message + a @ projection(states)
        out = self.norm(states + self.drop(F.gelu(message)))
        return out * valid[..., None], weights


class AffectStateGraph(nn.Module):
    def __init__(self, hidden=128, layers=2, topk=2, use_gru=False, message_passing=True):
        super().__init__()
        self.topk = topk
        self.node_gru = nn.GRU(hidden, hidden, batch_first=True) if use_gru else None
        self.initial_valence = nn.Linear(hidden, 1)
        self.state_projection = nn.Linear(hidden + 1, hidden)
        self.layers = nn.ModuleList([RelationGraphLayer(hidden) for _ in range(layers)])
        self.message_passing = bool(message_passing)
        if not self.message_passing:
            # Retain construction/RNG order for V7-compatible initialization,
            # but neither execute nor optimize these modules in V7.1.
            for parameter in self.layers.parameters():
                parameter.requires_grad_(False)
        self.valence = nn.Linear(hidden, 1)
        self.change = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.read_query = nn.Linear(hidden, hidden)
        self.read_key = nn.Linear(hidden, hidden)
        self.summary = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        # Adding this graph to the zero-history V6 head preserves initial outputs.
        nn.init.zeros_(self.summary[-1].weight)
        nn.init.zeros_(self.summary[-1].bias)

    def position_states(self, states, valid, lengths):
        # V7/V7.1 preserve their original, position-free node mapping.
        return states, {}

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
                    encoded, _ = self.node_gru(nodes[i:i+1, ids])
                    row = row.index_copy(0, ids, encoded[0])
                sequences.append(row)
            nodes = torch.stack(sequences)
        initial = torch.tanh(self.initial_valence(nodes)).squeeze(-1)
        states = self.state_projection(torch.cat([nodes, initial[..., None]], -1)) * valid[..., None]
        states, position_trace = self.position_states(states, valid, lengths)
        # Missing text cannot create semantic edges; ordered edges remain available.
        edges = build_edges(text * masks[..., 0, None], valid, self.topk)
        attention = []
        if self.message_passing:
            for layer in self.layers:
                states, weights = layer(states, edges, valid)
                attention.append(weights)
        valence = torch.tanh(self.valence(states)).squeeze(-1)
        query = nodes[torch.arange(b, device=nodes.device), lengths - 1]
        scores = (self.read_query(query)[:, None] * self.read_key(states)).sum(-1)
        # Stable FP32 softmax for BF16/FP16 training; retain FP64 for numerical
        # verification. FP32/BF16 production behavior is unchanged.
        if scores.dtype != torch.float64:
            scores = scores.float()
        scores = scores / math.sqrt(states.shape[-1])
        weights = torch.softmax(scores.masked_fill(~valid, -1e4), -1) * valid
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        attended = (weights[..., None].to(states.dtype) * states).sum(1)
        mean = states.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        # Adjacent valid nodes provide ordered change descriptors, not causal truth.
        changes = torch.zeros_like(states)
        change_valid = torch.zeros_like(valid)
        delta_predictions = torch.zeros_like(valence)
        previous = torch.full_like(lengths[:, None].expand(-1, n), -1)
        for i in range(b):
            ids = valid[i].nonzero(as_tuple=True)[0]
            if ids.numel() > 1:
                src, dst = ids[:-1], ids[1:]
                difference = states[i, dst] - states[i, src]
                changes[i, dst] = difference
                delta_predictions[i, dst] = self.change(torch.cat([states[i, src], states[i, dst], difference], -1)).squeeze(-1)
                change_valid[i, dst] = True
                previous[i, dst] = src
        mean_change = changes.sum(1) / change_valid.sum(1, keepdim=True).clamp_min(1)
        summary = self.summary(torch.cat([attended, mean, mean_change], -1))
        summary = summary * (valid.sum(1) > 1)[:, None]
        return summary, dict(graph_states=states, graph_edges=edges,
            graph_attention=torch.stack(attention, 1) if attention else states.new_empty((b, 0, n, n)),
            graph_message_passing=torch.full((b,), self.message_passing, dtype=torch.bool, device=states.device),
            graph_readout_weights=weights,
            graph_initial_valence=initial, graph_valence=valence, graph_valid=valid,
            graph_delta=delta_predictions, graph_delta_valid=change_valid,
            graph_previous=previous, **position_trace)


class V7GraphRegressor(V5AlignedMAELoRATrajectoryRegressor):
    def __init__(self, dims, cfg, device):
        super().__init__(dims, cfg, device)
        # Bypass the inherited history-GRU forward entirely.
        self.graph = AffectStateGraph(self.hidden, int(cfg.get('graph_layers', 2)),
            int(cfg.get('graph_topk', 2)), bool(cfg.get('graph_use_gru', False)),
            bool(cfg.get('graph_message_passing', True)))
        unused = [self.gru, self.fuse, self.alignment_proj]
        if self.is_dual_audio:
            # Dual-audio datasets (CH-SIMS, CMU-MOSEI) route audio through
            # audio_legacy_encoder/audio_wav_encoder/audio_stats_encoder/audio_view_merge,
            # leaving self.enc[1] unused. Single-audio datasets (CMU-MOSI) execute self.enc[1]
            # in _project_modalities() and must keep it trainable and checkpointed.
            unused.append(self.enc[1])
        for module in unused:
            for p in module.parameters():
                p.requires_grad_(False)

    def _prepare_history_fusion(self, summary, graph, lengths):
        # Identity for all existing variants; V7.3-A overrides this boundary.
        return summary, {}

    def _encode_multimodal_nodes(self, parts, masks):
        projected = self._project_modalities(parts)
        valid = masks.float()
        shared = torch.stack([p(z) for p, z in zip(self.shared_proj, projected)], 2) * valid[..., None]
        private = torch.stack([p(z) for p, z in zip(self.private_proj, projected)], 2) * valid[..., None]
        tokens = shared.reshape(-1, 3, self.hidden)
        token_mask = masks.bool().reshape(-1, 3).clone()
        empty = ~token_mask.any(-1)
        token_mask[empty, 0] = True
        attended, _ = self.cross_modal(tokens, tokens, tokens, key_padding_mask=~token_mask)
        aligned = shared + attended.reshape_as(shared) * valid[..., None] + 0.5 * private
        return self.aligned_fuse(torch.cat([aligned[..., i, :] * valid[..., i, None] for i in range(3)] + [valid], -1))

    def _encode_text_embedding(self, input_ids, attention_mask):
        qout = self.qwen(input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, use_cache=False, return_dict=True)
        hidden = self._last_hidden(qout)
        batch = torch.arange(input_ids.shape[0], device=input_ids.device)
        return self.qwen_proj(hidden[batch, attention_mask.sum(-1) - 1].float())

    def _forward_from_text_embedding(self, x, masks, lengths, qproj, return_trace=False):
        batch = torch.arange(x.shape[0], device=x.device)
        parts = list(torch.split(x, self.dims, -1))
        nodes = self._encode_multimodal_nodes(parts, masks)
        current = nodes[batch, lengths - 1]
        summary, graph = self.graph(nodes, parts[0], masks, lengths)
        summary, fusion_trace = self._prepare_history_fusion(summary, graph, lengths)
        logits = self.ordinal_head(qproj)
        probabilities = logits.softmax(-1)
        output = dict(prediction=self.reg_head(torch.cat([current, summary, qproj], -1)).squeeze(-1),
            text_prediction=self.text_head(qproj).squeeze(-1), text_score=(probabilities * self.ordinal_centers).sum(-1),
            ordinal_logits=logits, ordinal_probabilities=probabilities, qwen_hidden=qproj, **graph)
        if return_trace:
            output['trace'] = dict(step_valid_mask=torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None],
                modality_valid_mask=masks, qwen_representation=qproj.detach(),
                **{key: value.detach() for key, value in graph.items()},
                **fusion_trace)
        return output

    def forward(self, x, masks, lengths, input_ids, attention_mask, return_trace=False):
        qproj = self._encode_text_embedding(input_ids, attention_mask)
        return self._forward_from_text_embedding(x, masks, lengths, qproj, return_trace)


class V71StructureRegressor(V7GraphRegressor):
    """Build/export edges but do not propagate node messages or run a GRU.

    Readout and node/change supervision are retained for a single-factor
    comparison. Adjacency does not affect predictions in this variant.
    """
    def __init__(self, dims, cfg, device):
        if cfg.get('graph_use_gru', False):
            raise ValueError('V7.1 requires graph_use_gru=false')
        if cfg.get('graph_message_passing', False):
            raise ValueError('V7.1 requires graph_message_passing=false')
        super().__init__(dims, {**cfg, 'graph_message_passing': False}, device)


def graph_losses(outputs, labels):
    valid = outputs['graph_valid'] & torch.isfinite(labels)
    zero = outputs['prediction'].sum() * 0
    node = zero
    if valid.any():
        node = 0.5 * (F.smooth_l1_loss(outputs['graph_valence'][valid].float(), labels[valid].float())
            + F.smooth_l1_loss(outputs['graph_initial_valence'][valid].float(), labels[valid].float()))
    previous = outputs['graph_previous'].clamp_min(0)
    previous_labels = labels.gather(1, previous)
    mask = outputs['graph_delta_valid'] & valid & torch.isfinite(previous_labels)
    delta = zero
    if mask.any():
        target = labels - previous_labels
        delta = F.smooth_l1_loss(outputs['graph_delta'][mask].float(), target[mask].float())
    return node, delta

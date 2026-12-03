"""V7.3 text-logit judgement: C1=no history, C2=anchor/neighbour text.

This is a task-specific adaptation, not an exact Causal-ERC reproduction.
Routing logits are frozen text-only teacher outputs, never labels or BERT
embedding norms. The current utterance retains its multimodal/Qwen paths.
"""
from __future__ import annotations

import torch
from numbers import Integral
from .lora_model_v72 import V72PositionRegressor


PEAK_SCORE_MODES = {'logit_l2', 'expected_abs'}


@torch.no_grad()
def text_peak_scores(text_logits, mode='logit_l2'):
    """Frozen-teacher peak scores; expected_abs = abs(E[sentiment]), not E[abs].

    Centers match the existing fixed ordinal head: linspace(-1, 1, K).
    Softmax uses temperature 1. No labels, trainable parameters or new cache.
    """
    if mode not in PEAK_SCORE_MODES:
        raise ValueError('peak_score_mode must be logit_l2 or expected_abs')
    if text_logits.shape[-1] < 2 or not torch.isfinite(text_logits).all():
        raise ValueError('Peak scores require finite ordinal teacher logits')
    logits = text_logits.detach().float()
    if mode == 'logit_l2':
        return logits.norm(dim=-1)
    centers = torch.linspace(-1., 1., logits.shape[-1], device=logits.device, dtype=logits.dtype)
    return (logits.softmax(dim=-1) * centers).sum(dim=-1).abs()


def validate_c2_neighborhood(budget, policy, preceding_steps):
    if policy not in {'symmetric', 'preceding'}:
        raise ValueError('c2_neighbor_policy must be symmetric or preceding')
    if isinstance(preceding_steps, bool) or not isinstance(preceding_steps, Integral) or preceding_steps < 0:
        raise ValueError('c2_preceding_steps must be a nonnegative integer')
    if policy == 'preceding' and budget < 2 * (1 + preceding_steps):
        raise ValueError('c2_history_budget must cover both anchors and their preceding slots')


@torch.no_grad()
def select_text_history(text_logits, masks, lengths, tie_epsilon=1e-6, c2_history_budget=2,
                        c2_neighbor_policy='symmetric', c2_preceding_steps=2,
                        peak_score_mode='logit_l2'):
    if isinstance(c2_history_budget, bool) or not isinstance(c2_history_budget, Integral) or c2_history_budget < 2:
        raise ValueError('c2_history_budget must be an integer >=2 (peak/end anchors)')
    validate_c2_neighborhood(c2_history_budget, c2_neighbor_policy, c2_preceding_steps)
    if text_logits.ndim != 3 or text_logits.shape[:2] != masks.shape[:2]:
        raise ValueError('Expected text logits [batch,steps,classes] aligned to feature rows')
    if text_logits.shape[-1] < 2 or not torch.isfinite(text_logits).all():
        raise ValueError('Routing requires finite text classification logits, not scalar labels')
    if tie_epsilon < 0:
        raise ValueError('tie_epsilon must be nonnegative')
    b, n, _ = text_logits.shape
    if bool(((lengths < 1) | (lengths > n)).any()):
        raise ValueError('Invalid sequence lengths')
    o = text_logits.detach().float()
    if peak_score_mode not in PEAK_SCORE_MODES:
        raise ValueError('Unknown peak_score_mode')
    # Preserve the exact original row-wise norm path in legacy mode.
    intensity = text_peak_scores(o, peak_score_mode) if peak_score_mode == 'expected_abs' else None
    slots = torch.arange(n, device=masks.device)[None]
    valid = (slots < lengths[:, None]) & masks[..., 0].bool()
    selected = torch.zeros_like(valid)
    anchors = torch.zeros_like(valid)
    # 0=unavailable (no text/history), 1=C1, 2=C2, 3=tie/one-history.
    kinds = torch.zeros(b, dtype=torch.long, device=masks.device)
    peak = torch.full_like(kinds, -1)
    end = torch.full_like(kinds, -1)
    d1 = o.new_zeros(b); d2 = o.new_zeros(b)
    counts = torch.zeros_like(kinds)
    for row in range(b):
        current = int(lengths[row]) - 1
        ids = valid[row, :current].nonzero(as_tuple=True)[0]
        counts[row] = ids.numel()
        if not valid[row, current] or not ids.numel():
            continue
        historical = o[row, ids]
        scores = historical.norm(dim=-1) if intensity is None else intensity[row, ids]
        p = ids[scores.argmax()]  # earliest eligible slot wins exact ties
        e = ids[-1]
        peak[row], end[row] = p, e
        d1[row] = (historical.mean(0) - o[row, current]).norm()
        d2[row] = ((o[row, p] + o[row, e]) / 2 - o[row, current]).norm()
        if ids.numel() == 1 or (d1[row] - d2[row]).abs() <= tie_epsilon:
            kinds[row] = 3  # explicit conservative fallback, not a claimed C1 label
        elif d1[row] < d2[row]:
            kinds[row] = 1
        else:
            kinds[row] = 2
            selected[row, p] = True
            selected[row, e] = True  # boolean mask deduplicates peak=end
            anchors[row] = selected[row]
            if c2_neighbor_policy == 'preceding':
                # Exact original slots before each anchor; never fill a missing
                # slot with a farther sentence or select a later neighbour.
                eligible = set(ids.tolist())
                for anchor in (int(p), int(e)):
                    for distance in range(1, c2_preceding_steps + 1):
                        j = anchor - distance
                        if j in eligible:
                            selected[row, j] = True
            elif c2_history_budget > 2:
                # Expand around the anchors in original candidate-slot order.
                # No preference for distance to the current utterance, and no
                # label input. Alternate anchors at each distance; earlier-side
                # neighbours are visited before later-side neighbours.
                peak_id, end_id = int(p), int(e)
                eligible = set(ids.tolist()) - {peak_id, end_id}
                remaining = []
                for distance in range(1, current + 1):
                    for j in (peak_id-distance, end_id-distance, peak_id+distance, end_id+distance):
                        if j in eligible:
                            remaining.append(j)
                            eligible.remove(j)
                    if not eligible:
                        break
                room = int(c2_history_budget) - int(selected[row].sum())
                if room > 0:
                    selected[row, remaining[:room]] = True
    routed_masks = torch.zeros_like(masks)
    routed_masks[..., 0] = selected  # historical audio/video are always disabled
    batch = torch.arange(b, device=masks.device)
    routed_masks[batch, lengths - 1] = masks[batch, lengths - 1]
    route = dict(graph_route_type=kinds, graph_route_d1=d1, graph_route_d2=d2,
        graph_route_peak=peak, graph_route_end=end, graph_route_selected=selected,
        graph_route_anchor_selected=anchors, graph_route_neighbor_selected=selected & ~anchors,
        graph_route_budget=torch.full_like(kinds, int(c2_history_budget)),
        graph_route_candidate_count=counts, graph_route_selected_count=selected.sum(-1))
    if intensity is not None:
        past = valid & (slots < lengths[:, None] - 1)
        route['graph_route_candidate_peak_scores'] = intensity.masked_fill(~past, 0.)
        route['graph_route_peak_score'] = torch.where(peak >= 0,
            intensity.gather(1, peak.clamp_min(0)[:, None]).squeeze(1), torch.zeros_like(d1))
    return routed_masks, route


@torch.no_grad()
def select_all_past_text(masks, lengths):
    """Read every valid historical text slot, without teacher/C1/C2 filtering."""
    b, n, _ = masks.shape
    if bool(((lengths < 1) | (lengths > n)).any()):
        raise ValueError('Invalid sequence lengths')
    batch = torch.arange(b, device=masks.device)
    current_valid = masks[batch, lengths - 1].bool().any(-1)
    selected = (
        (torch.arange(n, device=masks.device)[None] < lengths[:, None] - 1)
        & masks[..., 0].bool()
        & current_valid[:, None]
    )
    counts = selected.sum(-1)
    kinds = torch.where(counts > 0, 4, 0)  # 4 is ALL_HISTORY, never C2.
    routed = torch.zeros_like(masks)
    routed[..., 0] = selected
    routed[batch, lengths-1] = masks[batch, lengths-1]
    empty = torch.zeros_like(selected)
    missing = torch.full_like(lengths, -1)
    return routed, dict(graph_route_type=kinds, graph_route_d1=counts.float()*0,
        graph_route_d2=counts.float()*0, graph_route_peak=missing, graph_route_end=missing,
        graph_route_selected=selected, graph_route_anchor_selected=empty,
        graph_route_neighbor_selected=empty, graph_route_budget=torch.full_like(lengths, -1),
        graph_route_candidate_count=counts, graph_route_selected_count=counts)


class V73TextSelectiveRegressor(V72PositionRegressor):
    supported_history_selections = {'text_selective', 'all_past_text'}

    def __init__(self, dims, cfg, device):
        if cfg.get('text_context_mode', 'current_only') != 'current_only':
            raise ValueError('V7.3 requires current-only Qwen prompts: no hidden history path')
        super().__init__(dims, cfg, device)
        regression_hidden = int(cfg.get('regression_hidden', cfg.get('hidden', 128)))
        if regression_hidden != int(cfg.get('hidden', 128)):
            from .v73_head_width import make_head
            # Preserve the RNG stream used for every other branch and training.
            with torch.random.fork_rng(devices=[]):
                self.reg_head = make_head(int(cfg.get('hidden', 128)) * 3,
                    regression_hidden, float(cfg.get('head_dropout', .1))).to(device)
        self.route_tie_epsilon = float(cfg.get('route_tie_epsilon', 1e-6))
        self.peak_score_mode = cfg.get('peak_score_mode', 'logit_l2')
        if self.peak_score_mode not in PEAK_SCORE_MODES:
            raise ValueError('Unknown peak_score_mode')
        self.c2_history_budget = cfg.get('c2_history_budget', 2)
        if isinstance(self.c2_history_budget, bool) or not isinstance(self.c2_history_budget, Integral) or self.c2_history_budget < 2:
            raise ValueError('c2_history_budget must be an integer >=2')
        self.c2_neighbor_policy = cfg.get('c2_neighbor_policy', 'symmetric')
        self.c2_preceding_steps = cfg.get('c2_preceding_steps', 2)
        validate_c2_neighborhood(self.c2_history_budget, self.c2_neighbor_policy, self.c2_preceding_steps)
        self.history_selection = cfg.get('history_selection', 'text_selective')
        if self.history_selection not in self.supported_history_selections:
            raise ValueError('Unknown history_selection')
        self.history_fusion_mode = cfg.get('history_fusion_mode', 'identity')
        if self.history_fusion_mode not in {'identity', 'bounded_layernorm'}:
            raise ValueError('Unknown history_fusion_mode')
        if self.history_fusion_mode == 'bounded_layernorm':
            from .history_fusion import BoundedHistoryFusion
            # graph.* is the new history branch in the existing V6 initializer.
            # Constant initialization adds no RNG draws or old-checkpoint keys
            # when this opt-in mode is disabled.
            self.graph.history_fusion = BoundedHistoryFusion(self.hidden,
                float(cfg.get('history_gate_max', .10)),
                float(cfg.get('history_gate_init', .05)),
                float(cfg.get('history_norm_eps', 1e-5)))

    def _prepare_history_fusion(self, summary, graph, lengths):
        if self.history_fusion_mode == 'identity':
            return summary, {}
        slots = torch.arange(graph['graph_valid'].shape[1], device=summary.device)[None]
        has_history = (graph['graph_valid'] & (slots < lengths[:, None] - 1)).any(-1)
        fused = self.graph.history_fusion(summary, has_history)
        return fused, dict(history_summary_raw=summary.detach(),
            history_summary_fused=fused.detach(), history_fusion_active=has_history.detach(),
            history_fusion_gate=self.graph.history_fusion.gate_value().detach().expand(summary.shape[0]),
            history_summary_raw_norm=summary.detach().float().norm(dim=-1),
            history_summary_fused_norm=fused.detach().float().norm(dim=-1))

    def _route_history(self, routing_logits, masks, lengths):
        if self.history_selection == 'all_past_text':
            return select_all_past_text(masks, lengths)
        if routing_logits is None:
            raise ValueError('V7.3 requires aligned frozen TEXT logits; no feature-norm fallback')
        return select_text_history(routing_logits, masks, lengths,
            self.route_tie_epsilon, self.c2_history_budget,
            self.c2_neighbor_policy, self.c2_preceding_steps, self.peak_score_mode)

    def _mask_routed_features(self, x, routed_masks):
        # Keep all slots: peak at distance4 remains distance4, even if middle
        # slots are masked. Zero unselected features before modality projection.
        parts = torch.split(x, self.dims, -1)
        return torch.cat([torch.where(routed_masks[...,i,None], part, torch.zeros_like(part))
                          for i,part in enumerate(parts)], -1)

    def forward(self, x, masks, lengths, input_ids, attention_mask,
                routing_logits=None, return_trace=False):
        routed_masks, route = self._route_history(routing_logits, masks, lengths)
        safe_x = self._mask_routed_features(x, routed_masks)
        output = super().forward(safe_x, routed_masks, lengths, input_ids, attention_mask, return_trace)
        output.update(route)
        if return_trace:
            output['trace']['graph_input_modality_mask'] = masks.detach()
            output['trace'].update({k:v.detach() for k,v in route.items()})
        return output

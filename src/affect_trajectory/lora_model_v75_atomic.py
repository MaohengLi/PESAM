"""Constrained evidence decoding and post-record regression for PESH V7.5.

The record alphabet is supplied per utterance (quoted spans, scoped operators,
modality relations, and routed history references). A learned decoder chooses
whole field strings. The second Llama pass reads their actual token IDs.
"""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .lora_model_v75_evidence import V75EvidencePromptRegressor


FIELD_NAMES = ("spans", "operators", "modality_relation", "history_ref")


def pack_atomic_record(options, lengths, choices):
    """Pack real tokens into matched field slots shared by fixed/generated runs.

    Slot widths depend only on available input candidates. Unused positions
    have ID -1 and are masked in attention. A rubric, label or target index
    never participates in packing or selection.
    """
    batch, fields, _, token_width = options.shape
    budgets = lengths.amax(dim=2)
    row_widths = budgets.sum(dim=1)
    width = int(row_widths.max().item())
    rows = torch.arange(batch, device=options.device)[:, None]
    field_numbers = torch.arange(fields, device=options.device)[None, :]
    chosen_ids = options[rows, field_numbers, choices]
    chosen_lengths = lengths[rows, field_numbers, choices]
    ends = budgets.cumsum(dim=1)
    positions = torch.arange(width, device=options.device)[None, :]
    owner = (positions[..., None] >= ends[:, None, :]).sum(-1).clamp_max(fields - 1)
    start = (ends - budgets).gather(1, owner)
    within = positions - start
    selected = chosen_ids[rows, owner, within.clamp(0, token_width - 1)]
    is_real = (positions < row_widths[:, None]) & (within < chosen_lengths.gather(1, owner))
    return selected.masked_fill(~is_real, -1), row_widths


class V75AtomicRegressor(V75EvidencePromptRegressor):
    """Generate on the same observable inputs during training and inference."""

    def __init__(self, dims, cfg, device):
        if cfg.get("llm_family") != "llama" or cfg.get("cot_enabled", False):
            raise ValueError("Atomic PESH uses the warm-start LlamaModel with a constrained field decoder")
        super().__init__(dims, cfg, device)
        self.atomic_condition = cfg["atomic_condition"]
        if self.atomic_condition not in {"fixed", "generated"}:
            raise ValueError("atomic_condition must be fixed or generated")
        self.atomic_intervention = "none"
        self.atomic_limit = int(cfg.get("atomic_record_budget", 96))
        self.atomic_max_length = int(cfg.get("max_length", 4096))
        if not 1 <= self.atomic_limit <= 96:
            raise ValueError("atomic_record_budget must be between 1 and 96")
        self.atomic_offload_threshold = int(cfg.get("atomic_proposal_offload_tokens", 0))
        self.atom_query_norm = nn.LayerNorm(self.qwen_dim)
        self.atom_queries = nn.Linear(self.qwen_dim, len(FIELD_NAMES) * self.hidden, bias=False)
        self.atom_key = nn.Linear(self.qwen_dim, self.hidden, bias=False)

    def _option_scores(self, prefix_state, options, lengths):
        # Position weighting differentiates reversed expressions while retaining
        # a cheap GPU-only encoder for each short candidate string.
        token_embedding = self.qwen.get_input_embeddings()
        ids = options.clamp_min(0)
        with torch.no_grad():
            words = token_embedding(ids).float()
        pos = torch.arange(options.size(-1), device=options.device)
        mask = pos < lengths[..., None]
        weight = mask * (1 + pos / lengths.clamp_min(1)[..., None])
        pooled = (words * weight[..., None]).sum(-2) / weight.sum(-1, keepdim=True).clamp_min(1)
        keys = F.normalize(self.atom_key(pooled), dim=-1)
        queries = self.atom_queries(self.atom_query_norm(prefix_state.float()))
        queries = F.normalize(queries.reshape(-1, len(FIELD_NAMES), self.hidden), dim=-1)
        return 10.0 * (queries[:, :, None] * keys).sum(-1)

    def _decode(self, raw_scores, lengths, scope_compat, targets):
        allowed = lengths > 0
        scores = raw_scores.masked_fill(~allowed, torch.finfo(raw_scores.dtype).min)
        span = scores[:, 0].argmax(-1)
        if self.atomic_condition == "fixed":
            span = torch.zeros_like(span)
        rows = torch.arange(len(span), device=span.device)
        scope_allowed = allowed[:, 1] & scope_compat[rows, span]
        if not bool(scope_allowed[:, 0].all()):
            raise ValueError("Every decoded span must support an abstaining operator")
        allowed = allowed.clone()
        allowed[:, 1] = scope_allowed
        scores = raw_scores.masked_fill(~allowed, torch.finfo(raw_scores.dtype).min)
        choices = scores.argmax(-1)
        if self.atomic_condition == "fixed":
            choices = torch.zeros_like(choices)

        if self.atomic_intervention != "none":
            if self.training or self.atomic_intervention != "mask_relations":
                raise ValueError("mask_relations is an evaluation-only intervention")
            # Remove scope and cross-modal relations; preserve quotes, references
            # and all the prefix evidence on this very same utterance.
            choices = choices.clone()
            choices[:, 1:3] = 0

        zero_loss = raw_scores.sum() * 0.0
        zero_count = choices.new_zeros(())
        if targets is None or self.atomic_condition == "fixed":
            return choices, scores, zero_loss, zero_count
        if targets.shape != choices.shape:
            raise ValueError("One optional supervision index is required per field")
        if bool(((targets != -100) & ((targets < 0) | (targets >= scores.size(-1)))).any()):
            raise ValueError("Invalid field supervision index")
        safe_targets = targets.clamp_min(0)
        present = allowed.gather(-1, safe_targets[..., None]).squeeze(-1)
        learn = (targets != -100) & present & (allowed.sum(-1) > 1)
        count = learn.sum()
        # In particular, never force the gold span to make the gold operator
        # legal. An incompatible operator target supplies no loss on this row.
        loss = F.cross_entropy(scores.flatten(0, 1), targets.masked_fill(~learn, -100).flatten(),
                               ignore_index=-100, reduction="sum") / count.clamp_min(1)
        return choices, scores, loss, count

    def forward(self, x, masks, lengths, input_ids, attention_mask, evidence_positions,
                routed_masks, route, atom_options, atom_option_lengths, atom_score_ids,
                atom_scope_compat, atom_targets=None, return_trace=False):
        batch, fields, count, token_width = atom_options.shape
        if fields != len(FIELD_NAMES) or atom_option_lengths.shape != (batch, fields, count):
            raise ValueError("Invalid field candidate dimensions")
        if atom_scope_compat.shape != (batch, count, count) or atom_scope_compat.dtype != torch.bool:
            raise ValueError("Expected a boolean span/operator compatibility matrix")
        if atom_score_ids.ndim != 2 or atom_score_ids.size(0) != batch or not atom_score_ids.size(1):
            raise ValueError("Expected a nonempty, unpadded scoring marker")
        if not bool((atom_option_lengths[:, :, 0] > 0).all()) or bool((atom_option_lengths > token_width).any()):
            raise ValueError("Invalid token lengths or missing fallback candidates")
        parts = [part.masked_fill(~routed_masks[..., i, None], 0)
                 for i, part in enumerate(torch.split(x, self.dims, -1))]
        nodes = self._encode_multimodal_nodes(parts, routed_masks)
        rows = torch.arange(batch, device=x.device)
        current = nodes[rows, lengths - 1]
        history, graph = self.graph(nodes, parts[0], routed_masks, lengths)
        history, fusion_trace = self._prepare_history_fusion(history, graph, lengths)
        active = torch.stack((routed_masks[rows, lengths - 1].any(-1), graph["graph_valid"].sum(1) > 1), 1)
        prefix = self._embed_evidence(input_ids, evidence_positions, current, history, active)
        prefix_lengths = attention_mask.long().sum(1)

        # With the fixed control this is an equally sized first Llama forward
        # without a training loss. Only C backpropagates the field loss here.
        learn_fields = torch.is_grad_enabled() and self.training and self.atomic_condition == "generated"
        offload = (learn_fields and prefix.is_cuda and self.atomic_offload_threshold > 0
                   and prefix.size(1) >= self.atomic_offload_threshold)
        memory = torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext()
        with torch.set_grad_enabled(learn_fields), memory:
            proposed = self.qwen(inputs_embeds=prefix, attention_mask=attention_mask, use_cache=False,
                                 return_dict=True)
            proposal_state = self._last_hidden(proposed)[rows, prefix_lengths - 1]
            raw_scores = self._option_scores(proposal_state, atom_options, atom_option_lengths)
            choices, scores, evidence_loss, supervised = self._decode(
                raw_scores, atom_option_lengths, atom_scope_compat, atom_targets)
        del proposed, proposal_state

        record, budgets = pack_atomic_record(atom_options, atom_option_lengths, choices)
        marker_width = atom_score_ids.size(1)
        if record.size(1) + marker_width > self.atomic_limit:
            raise ValueError("Candidate field budgets plus scoring marker exceed the configured record limit")
        if bool((prefix_lengths + budgets + marker_width > self.atomic_max_length).any()):
            raise ValueError("Complete prompt and evidence record exceed max_length")
        record_valid = record >= 0
        embedding = self.qwen.get_input_embeddings()
        suffix = embedding(torch.cat((record.clamp_min(0), atom_score_ids), dim=1))
        embeds = torch.cat((prefix, suffix), dim=1)
        mask = torch.cat((attention_mask, record_valid, torch.ones_like(atom_score_ids)), dim=1)
        # Absolute logical positions in each example are independent of other
        # rows' padding. Matched slot/marker positions also hold under masking.
        prefix_pos = attention_mask.long().cumsum(1).sub(1).clamp_min(0)
        record_pos = prefix_lengths[:, None] + torch.arange(record.size(1), device=x.device)
        marker_pos = (prefix_lengths + budgets)[:, None] + torch.arange(marker_width, device=x.device)
        positions = torch.cat((prefix_pos, record_pos.masked_fill(~record_valid, 0), marker_pos), dim=1)
        result = self.qwen(inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                           use_cache=False, return_dict=True)
        joint = self.qwen_proj(self._last_hidden(result)[:, -1].float())
        ordinal = self.ordinal_head(joint)
        prob = ordinal.softmax(-1)
        out = dict(prediction=self.reg_head(joint).squeeze(-1),
                   text_prediction=self.text_head(joint).squeeze(-1),
                   text_score=(prob * self.ordinal_centers).sum(-1),
                   ordinal_logits=ordinal, ordinal_probabilities=prob, qwen_hidden=joint,
                   cot_loss=evidence_loss, cot_tokens=supervised, atomic_choices=choices,
                   atomic_scores=scores.detach(), atomic_record_ids=record,
                   atomic_record_lengths=record_valid.sum(1), atomic_score_positions=marker_pos[:, -1],
                   **graph, **route)
        if return_trace:
            out["trace"] = dict(
                step_valid_mask=torch.arange(x.size(1), device=x.device)[None] < lengths[:, None],
                modality_valid_mask=routed_masks, qwen_representation=joint.detach(),
                graph_input_modality_mask=masks, graph_evidence_positions=evidence_positions,
                graph_evidence_active=active,
                **{k: v.detach() for k, v in {**graph, **route}.items()}, **fusion_trace)
        return out

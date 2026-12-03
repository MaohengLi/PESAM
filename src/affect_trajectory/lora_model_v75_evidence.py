"""PESH V7.5: fuse transcript and continuous evidence inside Llama."""
from __future__ import annotations

import torch
from torch import nn

from .lora_model_v74 import V74ChangeSequenceRegressor


class V75EvidencePromptRegressor(V74ChangeSequenceRegressor):
    # V7.5 predicts from the joint language representation alone.
    use_v74_regression_head = False

    def __init__(self, dims, cfg, device):
        from .v75_multimodel_contextual import validate
        validate(cfg)
        self.history_evidence_modalities = cfg.get('history_evidence_modalities', 'text_only')
        if cfg.get("llm_family") not in {"llama", "qwen"} or cfg.get("load_in_4bit", False):
            raise ValueError("The V7.5 evidence configuration requires a BF16 Llama or Qwen3 backbone")
        if cfg.get("torch_dtype") != "bfloat16" or int(cfg.get("hidden", 128)) != 128:
            raise ValueError("V7.5 requires BF16 and H128")
        if int(cfg.get("regression_hidden", 128)) != 128:
            raise ValueError("V7.5 requires a 128-dimensional regression head")
        # Reuse the V7.4 node/ChangeSequence modules. V7.5 supplies its own
        # token batch and forward, independent of the inherited prompt path.
        super().__init__(dims, {**cfg, "text_context_mode": "current_only"}, device)
        from .v75_ablation import validate_variant
        ablation_name = cfg.get("v75_ablation", "full")
        validate_variant(ablation_name)
        self.ablation_name = ablation_name
        self.ablate_ast = ablation_name == "wo_ast"
        self.ablate_tmei = ablation_name == "wo_tmei"
        if self.ablate_tmei:
            self.use_v74_regression_head = True
        self.graph.ablate_change = ablation_name == "no_change"
        if self.graph.ablate_change:
            if float(cfg.get("graph_delta_weight", 0)) != 0:
                raise ValueError("no_change requires graph_delta_weight=0")
            self.graph.change.requires_grad_(False)
        self.graph.ablate_target_attn = ablation_name == "no_target_attn"
        if self.graph.ablate_target_attn:
            self.graph.read_query.requires_grad_(False)
            self.graph.read_key.requires_grad_(False)
        if self.ablate_ast:
            if any(float(cfg.get(k, 0.0)) != 0.0 for k in ("graph_node_weight", "graph_delta_weight")):
                raise ValueError("wo_ast requires graph_node_weight=graph_delta_weight=0")
            self.graph.requires_grad_(False)
        self.ablate_bounded_residual = ablation_name == "no_bounded_residual"
        if ablation_name in {"no_aux_loss", "wo_aux_losses"}:
            if any(float(cfg.get(k, 0.0)) != 0.0 for k in ("aux_loss_weight", "text_loss_weight", "ordinal_loss_weight")):
                raise ValueError(f"{ablation_name} requires aux_loss_weight=text_loss_weight=ordinal_loss_weight=0")
            self.text_head.requires_grad_(False)
            self.ordinal_head.requires_grad_(False)
        if ablation_name in {"no_mem_loss", "wo_aux_losses"}:
            if any(float(cfg.get(k, 0.0)) != 0.0 for k in ("graph_node_weight", "graph_delta_weight")):
                raise ValueError(f"{ablation_name} requires graph_node_weight=graph_delta_weight=0")
            self.graph.valence.requires_grad_(False)
            self.graph.change[2].requires_grad_(False)
        self.evidence_projectors = nn.ModuleList(
            nn.Linear(self.hidden, self.qwen_dim, bias=False) for _ in range(2)
        )
        if self.ablate_ast:
            # Preserve the Phase-II zero-residual history start (matching zero-initialized
            # graph.summary[-1] in Full) when raw mean-pooled nodes bypass self.graph.
            nn.init.zeros_(self.evidence_projectors[1].weight)
        if self.ablate_tmei:
            self.evidence_projectors.requires_grad_(False)
        if not self.use_v74_regression_head:
            self.reg_head[0] = nn.Linear(self.hidden, self.hidden)

    def adapt_warmstart_state(self, state):
        """Initialize the narrower head from the warm-start language columns (or aligned 3*hidden for wo_tmei)."""
        weight = state.get("reg_head.0.weight")
        if weight is None or weight.shape != (self.hidden, 3 * self.hidden):
            raise ValueError("V7.5 needs the same dataset's H128 warm-start checkpoint")
        if getattr(self, "ablate_tmei", False):
            # Align the inherited language columns with Full. Readout parity holds
            # for equal joint inputs and zero history, not for the distinct LLM
            # prompts/evidence paths. Zero the current-evidence columns and keep
            # fresh non-zero history columns so zero-initialized graph.summary[-1]
            # receives non-zero gradient on step 1 without a saddle point, and inherit
            # the exact warm-start language columns [2*hidden:].
            adapted_weight = weight.new_zeros(weight.shape)
            adapted_weight[:, self.hidden:2 * self.hidden].copy_(
                self.reg_head[0].weight.detach().to(device=weight.device, dtype=weight.dtype)[:, self.hidden:2 * self.hidden]
            )
            adapted_weight[:, 2 * self.hidden:].copy_(weight[:, 2 * self.hidden:])
            return {**state, "reg_head.0.weight": adapted_weight.contiguous()}
        return {**state, "reg_head.0.weight": weight[:, 2 * self.hidden:].contiguous()}

    def _embed_evidence(self, input_ids, evidence_positions, current, history, active):
        prompt_embeddings = self.qwen.get_input_embeddings()(input_ids)
        batch = torch.arange(input_ids.shape[0], device=input_ids.device)[:, None]
        anchors = prompt_embeddings[batch, evidence_positions]
        projected = torch.stack(
            [self.evidence_projectors[0](current), self.evidence_projectors[1](history)],
            dim=1,
        )
        # Keep the slot indicator in the prompt while bounding the evidence
        # residual to the scale of a frozen Llama token embedding.
        if getattr(self, "ablate_bounded_residual", False):
            residual = projected.float()
        else:
            anchor_rms = anchors.detach().float().square().mean(-1, keepdim=True).sqrt()
            residual = 0.5 * anchor_rms * torch.tanh(projected.float())
        residual = residual * active[..., None]
        slot_embeddings = anchors + residual.to(prompt_embeddings.dtype)
        scatter_index = evidence_positions[..., None].expand_as(slot_embeddings)
        return prompt_embeddings.scatter(1, scatter_index, slot_embeddings)

    def _regression_readout(self, current, history, joint, active, return_trace):
        if getattr(self, "ablate_tmei", False):
            gated_current = current * active[:, 0, None].to(current.dtype)
            gated_history = history * active[:, 1, None].to(history.dtype)
            fusion_vector = torch.cat([gated_current.to(joint.dtype), gated_history.to(joint.dtype), joint], dim=-1)
            trace = {}
            if return_trace:
                trace = dict(
                    current_representation=gated_current.detach(),
                    selected_history_representation=gated_history.detach(),
                    current_active=active[:, 0].detach(),
                    history_active=active[:, 1].detach(),
                    fusion_vector=fusion_vector.detach(),
                )
            return {"prediction": self.reg_head(fusion_vector).squeeze(-1)}, trace
        return {"prediction": self.reg_head(joint).squeeze(-1)}, {}

    def forward(
        self, x, masks, lengths, input_ids, attention_mask, evidence_positions,
        routed_masks, route, return_trace=False,
    ):
        # The collator uses the same route for summary source names and the
        # continuous summary. Its full transcript context is assembled separately.
        if self.history_evidence_modalities == 'all_available':
            from .v75_multimodel_contextual import multimodal_history_masks
            ablation_name = getattr(self, "ablation_name", "full")
            expected = multimodal_history_masks(
                route, masks, lengths,
                allow_all_history=(ablation_name in {"no_pe_router", "wo_tcpr"}),
                drop_current_av=(ablation_name == "no_current_av"),
            )
            if not torch.equal(routed_masks, expected):
                raise ValueError('Multimodal context collator/forward masks disagree')
        parts = [
            part.masked_fill(~routed_masks[..., index, None], 0)
            for index, part in enumerate(torch.split(x, self.dims, -1))
        ]
        nodes = self._encode_multimodal_nodes(parts, routed_masks)
        batch = torch.arange(x.shape[0], device=x.device)
        current = nodes[batch, lengths - 1]
        if getattr(self, "ablate_ast", False):
            step_valid = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
            valid = step_valid & routed_masks.bool().any(-1)
            hist_valid = valid.clone()
            hist_valid[batch, lengths - 1] = False
            hist_count = hist_valid.sum(1, keepdim=True)
            history = ((nodes * hist_valid[..., None]).sum(1) / hist_count.clamp_min(1)) * (hist_count > 0)
            graph = dict(graph_valid=valid)
            fusion_trace = {}
        else:
            history, graph = self.graph(nodes, parts[0], routed_masks, lengths)
            history, fusion_trace = self._prepare_history_fusion(history, graph, lengths)
        active = torch.stack(
            [routed_masks[batch, lengths - 1].any(-1), graph["graph_valid"].sum(1) > 1],
            dim=1,
        )
        if getattr(self, "ablate_tmei", False):
            inputs_embeds = self.qwen.get_input_embeddings()(input_ids)
        else:
            inputs_embeds = self._embed_evidence(
                input_ids, evidence_positions, current, history, active,
            )
        backbone_output = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        last = attention_mask.sum(-1) - 1  # collator right-pads tokens
        joint = self.qwen_proj(self._last_hidden(backbone_output)[batch, last].float())

        ordinal_logits = self.ordinal_head(joint)
        ordinal_probabilities = ordinal_logits.softmax(-1)
        regression, readout_trace = self._regression_readout(
            current, history, joint, active, return_trace,
        )
        output = dict(
            **regression,
            text_prediction=self.text_head(joint).squeeze(-1),
            text_score=(ordinal_probabilities * self.ordinal_centers).sum(-1),
            ordinal_logits=ordinal_logits,
            ordinal_probabilities=ordinal_probabilities,
            qwen_hidden=joint,
            **graph,
            **route,
        )
        if return_trace:
            output["trace"] = dict(
                step_valid_mask=torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None],
                modality_valid_mask=routed_masks,
                qwen_representation=joint.detach(),
                graph_input_modality_mask=masks,
                graph_evidence_positions=evidence_positions,
                graph_evidence_active=active,
                **{key: value.detach() for key, value in {**graph, **route}.items()},
                **fusion_trace,
                **readout_trace,
            )
        return output

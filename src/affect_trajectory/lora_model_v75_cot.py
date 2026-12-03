"""V7.5_COT Qwen backbone with supervised rationale generation."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .lora_model_v75_evidence import V75EvidencePromptRegressor


class V75COTRegressor(V75EvidencePromptRegressor):
    """V7.5 evidence model with a response-only causal-LM objective.

    The regression representation is taken from the final prompt position, so
    appended rationale targets cannot leak into the prediction path.  The same
    Qwen causal-LM head receives teacher-forced rationale tokens and contributes
    ``cot_loss`` to the training objective.
    """

    def __init__(self, dims, cfg, device):
        cfg = {**cfg, "cot_enabled": True}
        super().__init__(dims, cfg, device)
        if not hasattr(self.qwen, "lm_head"):
            raise ValueError("V7.5_COT requires a causal language-model head")

    def adapt_warmstart_state(self, state):
        adapted = super().adapt_warmstart_state(state)
        # PEFT wraps QwenModel directly during warm-start. The causal-LM
        # wrapper adds a decoder `model` component to the same LoRA keys.
        own = self.state_dict()
        prefix = "qwen.base_model.model."
        for name in tuple(adapted):
            if not name.startswith(prefix) or name in own:
                continue
            candidate = prefix + "model." + name[len(prefix):]
            if candidate in own:
                if candidate in adapted:
                    raise ValueError(f"Duplicate warm-start entry for {candidate}")
                adapted[candidate] = adapted.pop(name)
        return adapted

    def forward(
        self,
        x,
        masks,
        lengths,
        input_ids,
        attention_mask,
        evidence_positions,
        routed_masks,
        route,
        regression_positions=None,
        cot_labels=None,
        cot_prompt_lengths=None,
        cot_token_counts=None,
        return_trace=False,
    ):
        parts = [
            part.masked_fill(~routed_masks[..., index, None], 0)
            for index, part in enumerate(torch.split(x, self.dims, -1))
        ]
        nodes = self._encode_multimodal_nodes(parts, routed_masks)
        batch = torch.arange(x.shape[0], device=x.device)
        current = nodes[batch, lengths - 1]
        history, graph = self.graph(nodes, parts[0], routed_masks, lengths)
        history, fusion_trace = self._prepare_history_fusion(history, graph, lengths)
        active = torch.stack(
            [routed_masks[batch, lengths - 1].any(-1), graph["graph_valid"].sum(1) > 1],
            dim=1,
        )
        inputs_embeds = self._embed_evidence(
            input_ids, evidence_positions, current, history, active,
        )
        causal_model = self.qwen.get_base_model()
        backbone_output = causal_model.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        hidden = backbone_output.last_hidden_state
        if regression_positions is None:
            regression_positions = attention_mask.long().sum(-1) - 1
        joint = self.qwen_proj(hidden[batch, regression_positions].float())

        ordinal_logits = self.ordinal_head(joint)
        ordinal_probabilities = ordinal_logits.softmax(-1)
        cot_loss = torch.zeros((), device=joint.device)
        cot_tokens = torch.zeros((), device=joint.device)
        if cot_labels is not None:
            targets = cot_labels[:, 1:]
            supervised = targets != -100
            if bool(supervised.any()):
                # The response-only loss needs vocabulary logits solely at
                # supervised positions, even when the prompt is long.
                lm_logits = causal_model.get_output_embeddings()(hidden[:, :-1][supervised])
                cot_loss = F.cross_entropy(lm_logits.float(), targets[supervised])
                cot_tokens = supervised.sum().float()

        output = dict(
            prediction=self.reg_head(joint).squeeze(-1),
            text_prediction=self.text_head(joint).squeeze(-1),
            text_score=(ordinal_probabilities * self.ordinal_centers).sum(-1),
            ordinal_logits=ordinal_logits,
            ordinal_probabilities=ordinal_probabilities,
            qwen_hidden=joint,
            current_representation=current,
            history_representation=history,
            cot_evidence_active=active,
            cot_loss=cot_loss,
            cot_tokens=cot_tokens,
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
                cot_prompt_lengths=(cot_prompt_lengths.detach() if cot_prompt_lengths is not None else None),
                cot_token_counts=(cot_token_counts.detach() if cot_token_counts is not None else cot_tokens.detach()),
                **{key: value.detach() for key, value in {**graph, **route}.items()},
                **fusion_trace,
            )
        return output

    @torch.no_grad()
    def generate_cot(
        self,
        input_ids,
        attention_mask,
        evidence_positions,
        current,
        history,
        active,
        max_new_tokens=96,
    ):
        """Generate visible step-by-step rationale text from prompt evidence."""
        inputs_embeds = self._embed_evidence(
            input_ids, evidence_positions, current, history, active,
        )
        pad_id = self.qwen.config.pad_token_id
        eos_id = self.qwen.config.eos_token_id
        return self.qwen.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            pad_token_id=pad_id if pad_id is not None else eos_id,
            eos_token_id=eos_id,
            use_cache=True,
        )

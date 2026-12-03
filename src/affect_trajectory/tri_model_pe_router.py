"""Apply the V7.4 peak-end decision to each modality on one clip timeline."""
from __future__ import annotations

import torch

from .lora_model_v73 import select_text_history


PE_MODALITIES = ("text", "audio", "vision")


@torch.no_grad()
def select_tri_modal_history(
    routing_logits: torch.Tensor,
    masks: torch.Tensor,
    lengths: torch.Tensor,
    tie_epsilon: float = 1e-6,
    peak_score_mode: str = "logit_l2",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Route frozen 11-bin emotion logits in text, audio, vision order.

    Inputs share the original clip positions: logits are [batch, steps, 3, 11]
    and modality masks are [batch, steps, 3]. Each decision uses that
    modality's available current and past states. Each C2 route takes its
    own peak and latest available past clip, at most two distinct clips.

    The legacy graph_route fields describe the text decision. The same
    fields suffixed with _by_modality add a trailing text/audio/vision
    dimension. Union fields count a historical clip once across modalities.
    The returned masks preserve the original current-clip modality masks.
    """
    if routing_logits.ndim != 4 or routing_logits.shape[-2:] != (len(PE_MODALITIES), 11):
        raise ValueError("Expected routing logits [batch, steps, 3, 11] in text/audio/vision order")
    if masks.shape != routing_logits.shape[:-1] or masks.dtype != torch.bool:
        raise ValueError("Expected aligned boolean modality masks [batch, steps, 3]")
    if lengths.shape != (masks.shape[0],) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one integer length per sequence")
    if not (routing_logits.device == masks.device == lengths.device):
        raise ValueError("Routing logits, masks and lengths must share a device")

    routed_modalities = []
    decisions = []
    for modality, _ in enumerate(PE_MODALITIES):
        # The single-slot mask passed to the text selector represents this
        # modality. Audio and vision retain eligibility even for text C1.
        routed, decision = select_text_history(
            routing_logits[:, :, modality, :],
            masks[:, :, modality : modality + 1],
            lengths,
            tie_epsilon=tie_epsilon,
            c2_history_budget=2,
            c2_neighbor_policy="symmetric",
            c2_preceding_steps=0,
            peak_score_mode=peak_score_mode,
        )
        routed_modalities.append(routed)
        decisions.append(decision)

    route = dict(decisions[0])
    for key in decisions[0]:
        route[f"{key}_by_modality"] = torch.stack([decision[key] for decision in decisions], dim=-1)
    union_selected = route["graph_route_selected_by_modality"].any(dim=-1)
    route["graph_route_union_selected"] = union_selected
    route["graph_route_union_selected_count"] = union_selected.sum(dim=-1)
    route["graph_route_any_history"] = union_selected.any(dim=-1)
    return torch.cat(routed_modalities, dim=-1), route

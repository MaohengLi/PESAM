"""Explicit one-component interventions for the frozen V7.5 / PESAM architecture recipe."""
from __future__ import annotations
import torch

VARIANTS = ("full", "no_transcripts", "no_summary", "no_pe_router", "no_change", "no_current_av")
WHEN_WHICH_VARIANTS = ("always_on", "recent2", "no_memory")
STANDARD_ABLATION_VARIANTS = (
    "c2_all_window",
    "no_target_attn",
    "no_bounded_residual",
    "no_aux_loss",
    "no_mem_loss",
    "modality_t_only",
    "modality_ta",
    "modality_tv",
)
FIVE_MODULE_ABLATION_VARIANTS = (
    "wo_hfi",
    "wo_tcpr",
    "wo_ast",
    "wo_tmei",
    "wo_aux_losses",
)
MODALITY_SUBSET_VARIANTS = (
    "modality_t_only",
    "modality_a_only",
    "modality_v_only",
    "modality_ta",
    "modality_tv",
    "modality_av",
)
MODALITY_ABLATION_ACTIVE_CHANNELS = {
    "modality_t_only": (0,),
    "modality_a_only": (1,),
    "modality_v_only": (2,),
    "modality_ta": (0, 1),
    "modality_tv": (0, 2),
    "modality_av": (1, 2),
}
ALL_VARIANTS = (
    *VARIANTS,
    *WHEN_WHICH_VARIANTS,
    *STANDARD_ABLATION_VARIANTS,
    *FIVE_MODULE_ABLATION_VARIANTS,
    "modality_a_only",
    "modality_v_only",
    "modality_av",
)


def validate_variant(name):
    if name not in ALL_VARIANTS:
        raise ValueError(f"Unknown V7.5 ablation: {name}")


def modality_ablation_hides_text(name):
    """Return True when a modality-subset ablation removes the text modality (T)."""
    validate_variant(name)
    return name in MODALITY_ABLATION_ACTIVE_CHANNELS and 0 not in MODALITY_ABLATION_ACTIVE_CHANNELS[name]


def apply_modality_input_ablation(name, masks, x=None, dims=None):
    """Mask dropped modalities across all utterances for any non-empty subset of {T, A, V}."""
    validate_variant(name)
    if name not in MODALITY_ABLATION_ACTIVE_CHANNELS:
        return (masks, x) if x is not None else masks
    if masks.shape[-1] != 3:
        raise ValueError(f"Expected 3-modality mask, got shape {masks.shape}")
    active = set(MODALITY_ABLATION_ACTIVE_CHANNELS[name])
    if not active or not active.issubset({0, 1, 2}):
        raise ValueError(f"Invalid active modality channels: {active}")
    out_masks = masks.clone() if torch.is_tensor(masks) else masks.copy()
    for ch in range(3):
        if ch not in active:
            out_masks[..., ch] = False
    if x is None:
        return out_masks
    if dims is None or len(dims) != 3 or sum(int(d) for d in dims) != x.shape[-1]:
        raise ValueError(f"Expected 3 modality dims summing to {x.shape[-1]}, got {dims}")
    out_x = x.clone() if torch.is_tensor(x) else x.copy()
    offset = 0
    for ch, width in enumerate(dims):
        end = offset + int(width)
        if ch not in active:
            out_x[..., offset:end] = 0
        offset = end
    return out_masks, out_x


def ablate_route(name, routed, route, masks, lengths):
    validate_variant(name)
    if name in {"no_pe_router", "wo_tcpr"}:
        from .lora_model_v73 import select_all_past_text
        return select_all_past_text(masks, lengths)
    if name in {"no_summary", "no_memory"}:
        routed = torch.zeros_like(routed)
        batch = torch.arange(len(lengths), device=lengths.device)
        routed[batch, lengths - 1] = masks[batch, lengths - 1]
        route = {k: v.clone() for k, v in route.items()}
        for key in ("graph_route_selected", "graph_route_anchor_selected", "graph_route_neighbor_selected",
                    "graph_route_selected_count", "graph_route_type"):
            route[key].zero_()
        return routed, route
    if name == "no_current_av":
        routed = routed.clone()
        batch = torch.arange(len(lengths), device=lengths.device)
        routed[batch, lengths - 1, 1:] = False
        return routed, route
    if name == "always_on":
        # When-ablation: activate memory whenever >= 2 valid text historical candidates
        # exist (same recent window M=4 and exact same peak-end anchors, deduplicated).
        route = {k: v.clone() for k, v in route.items()}
        selected = route["graph_route_selected"]
        anchors = route["graph_route_anchor_selected"]
        neighbors = route["graph_route_neighbor_selected"]
        kinds = route["graph_route_type"]
        counts = route["graph_route_candidate_count"]
        peak = route["graph_route_peak"]
        end = route["graph_route_end"]
        selected.zero_()
        anchors.zero_()
        neighbors.zero_()
        for row in range(len(lengths)):
            if int(counts[row]) >= 2 and int(peak[row]) >= 0 and int(end[row]) >= 0:
                kinds[row] = 2
                selected[row, int(peak[row])] = True
                selected[row, int(end[row])] = True
                anchors[row] = selected[row]
        route["graph_route_selected_count"] = selected.sum(-1)
        routed = torch.zeros_like(masks)
        routed[..., 0] = selected
        batch = torch.arange(len(lengths), device=lengths.device)
        routed[batch, lengths - 1] = masks[batch, lengths - 1]
        return routed, route
    if name == "recent2":
        # Which-ablation: keep exact same when-decision (kinds == 2 only), but replace
        # peak-end anchors with the two most recent valid historical utterances.
        route = {k: v.clone() for k, v in route.items()}
        selected = route["graph_route_selected"]
        anchors = route["graph_route_anchor_selected"]
        neighbors = route["graph_route_neighbor_selected"]
        kinds = route["graph_route_type"]
        peak = route["graph_route_peak"]
        end = route["graph_route_end"]
        selected.zero_()
        anchors.zero_()
        neighbors.zero_()
        for row in range(len(lengths)):
            if int(kinds[row]) == 2:
                current = int(lengths[row]) - 1
                ids = masks[row, :current, 0].bool().nonzero(as_tuple=True)[0]
                if ids.numel() < 2:
                    raise ValueError(f"Row {row} has C2 active with fewer than 2 valid historical candidates")
                selected[row, int(ids[-2])] = True
                selected[row, int(ids[-1])] = True
                anchors[row] = selected[row]
                peak[row] = -1
                end[row] = -1
        route["graph_route_selected_count"] = selected.sum(-1)
        routed = torch.zeros_like(masks)
        routed[..., 0] = selected
        batch = torch.arange(len(lengths), device=lengths.device)
        routed[batch, lengths - 1] = masks[batch, lengths - 1]
        return routed, route
    if name == "c2_all_window":
        # Which-ablation for Eq. (1): keep exact Eq. (2) C2 gate (kinds == 2),
        # but select all valid historical candidates in the M-turn window instead of {p, e}.
        route = {k: v.clone() for k, v in route.items()}
        selected = route["graph_route_selected"]
        anchors = route["graph_route_anchor_selected"]
        neighbors = route["graph_route_neighbor_selected"]
        kinds = route["graph_route_type"]
        peak = route["graph_route_peak"]
        end = route["graph_route_end"]
        selected.zero_()
        anchors.zero_()
        neighbors.zero_()
        for row in range(len(lengths)):
            if int(kinds[row]) == 2:
                current = int(lengths[row]) - 1
                ids = masks[row, :current, 0].bool().nonzero(as_tuple=True)[0]
                if ids.numel() < 2:
                    raise ValueError(f"Row {row} has C2 active with fewer than 2 valid historical candidates")
                selected[row, ids] = True
                anchors[row] = selected[row]
                peak[row] = -1
                end[row] = -1
        route["graph_route_selected_count"] = selected.sum(-1)
        routed = torch.zeros_like(masks)
        routed[..., 0] = selected
        batch = torch.arange(len(lengths), device=lengths.device)
        routed[batch, lengths - 1] = masks[batch, lengths - 1]
        return routed, route
    return routed, route

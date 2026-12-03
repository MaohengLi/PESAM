"""Unit tests for PESAM (v7.5_multimodel_contextual) when/which ablations."""
from __future__ import annotations

import copy
import numpy as np
import pytest
import torch

from affect_trajectory import pesh_v75_prompt as prompts
from affect_trajectory.lora_model_v73 import select_text_history
from affect_trajectory.lora_model_v74 import ChangeSequenceGraph
from affect_trajectory.v75_ablation import ablate_route
from affect_trajectory.v75_multimodel_contextual import (
    VERSION,
    WHEN_WHICH_VERSION,
    multimodal_history_masks,
    validate,
)


class DummyTokenizer:
    pad_token_id = 0
    all_special_ids = [0]

    def encode(self, text, **kwargs):
        return [1] if text == "evidence" else [ord(c) + 10 for c in text]

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(m["role"] + ": " + m["content"] for m in messages) + "\nassistant:"


def decoded(ids):
    return "".join(chr(i - 10) if i > 10 else "@" for i in ids)


def _base_cfg(ablation="full", version=VERSION):
    return dict(
        model_version="v7_5_evidence_prompt",
        experiment_version=version,
        history_evidence_modalities="all_available",
        history_selection="text_selective",
        history_feature_mode="full",
        text_context_mode="all_earlier_transcripts",
        history_scope="same_split",
        history_order="original",
        v75_ablation=ablation,
        c2_preceding_steps=0,
        c2_history_budget=2,
        c2_neighbor_policy="symmetric",
        peak_score_mode="logit_l2",
        route_tie_epsilon=1e-6,
        history_window=4,
        init_checkpoint="/dummy/warmstart.pt",
        routing_logits_cache="/dummy/logits.npz",
    )


def _synthetic_batch():
    """Three rows with distinct routing regimes:
    - row 0 (len 5): C2 active, peak at slot 0 (norm 10), end at slot 3 (norm 1); target close to peak-end mean (5.5) vs window mean (3.25)
    - row 1 (len 5): C1 active (window mean closer), peak at slot 0 (norm 10), end at slot 3 (norm 1); target close to window mean (3.25)
    - row 2 (len 2): only 1 valid history slot -> neither Full nor always_on activates
    """
    logits = torch.zeros(3, 5, 11)
    # Row 0: hist = [10, 1, 1, 1], mean=3.25, peak-end mean=5.5, target=6.0 -> C2
    logits[0, 0] = 10.0
    logits[0, 1] = 1.0
    logits[0, 2] = 1.0
    logits[0, 3] = 1.0
    logits[0, 4] = 6.0
    # Row 1: hist = [10, 1, 1, 1], mean=3.25, peak-end mean=5.5, target=3.2 -> C1
    logits[1, 0] = 10.0
    logits[1, 1] = 1.0
    logits[1, 2] = 1.0
    logits[1, 3] = 1.0
    logits[1, 4] = 3.2
    # Row 2: len 2 (only 1 history utterance)
    logits[2, 0] = 5.0
    logits[2, 1] = 5.0

    masks = torch.ones(3, 5, 3, dtype=torch.bool)
    masks[0, 0, 2] = False  # missing vision at slot 0 to verify available A/V preservation
    masks[0, 2, 1] = False  # missing audio at slot 2
    masks[2, 2:] = False
    lengths = torch.tensor([5, 5, 2])
    return logits, masks, lengths


def test_validate_rules():
    validate(_base_cfg("full", VERSION))
    for abl in ("always_on", "recent2", "no_memory"):
        validate(_base_cfg(abl, WHEN_WHICH_VERSION))
        with pytest.raises(ValueError):
            validate(_base_cfg(abl, VERSION))
    with pytest.raises(ValueError):
        validate(_base_cfg("full", WHEN_WHICH_VERSION))
    with pytest.raises(ValueError):
        bad = _base_cfg("always_on", WHEN_WHICH_VERSION)
        bad["history_evidence_modalities"] = "text_only"
        validate(bad)


def test_always_on_semantics_and_trimodal_masks():
    logits, masks, lengths = _synthetic_batch()
    base_routed, base_route = select_text_history(logits, masks, lengths, c2_preceding_steps=0)
    assert base_route["graph_route_type"].tolist() == [2, 1, 3]

    routed, route = ablate_route("always_on", base_routed, base_route, masks, lengths)
    mm = multimodal_history_masks(route, masks, lengths)

    # Row 0 and Row 1 both activate (>=2 candidates); Row 2 (<2 candidates) stays off
    assert route["graph_route_type"].tolist() == [2, 2, 3]
    assert route["graph_route_selected"][0].tolist() == [True, False, False, True, False]
    assert route["graph_route_selected"][1].tolist() == [True, False, False, True, False]
    assert route["graph_route_selected"][2].tolist() == [False, False, False, False, False]
    # Available T/A/V enabled at selected anchors, missing vision at (0,0,2) stays False
    assert mm[0, 0].tolist() == [True, True, False]
    assert mm[0, 3].tolist() == [True, True, True]
    assert not mm[0, 1].any() and not mm[0, 2].any()
    assert mm[1, 0].tolist() == [True, True, True]
    assert mm[1, 3].tolist() == [True, True, True]
    assert not mm[2, 0].any() and mm[2, 1].tolist() == [True, True, True]


def test_recent2_keeps_when_and_replaces_anchors_with_two_most_recent():
    logits, masks, lengths = _synthetic_batch()
    base_routed, base_route = select_text_history(logits, masks, lengths, c2_preceding_steps=0)
    routed, route = ablate_route("recent2", base_routed, base_route, masks, lengths)
    mm = multimodal_history_masks(route, masks, lengths)

    # Exact same when-decision as Full: [2, 1, 3]
    assert torch.equal(route["graph_route_type"], base_route["graph_route_type"])
    # Row 0 activated: selects slots 2 and 3 (two most recent) instead of peak=0, end=3
    assert route["graph_route_selected"][0].tolist() == [False, False, True, True, False]
    assert route["graph_route_selected_count"].tolist() == [2, 0, 0]
    # Missing audio at (0,2,1) stays False, available T/V enabled
    assert mm[0, 2].tolist() == [True, False, True]
    assert mm[0, 3].tolist() == [True, True, True]
    assert not mm[0, 0].any() and not mm[0, 1].any()
    # Row 1 and Row 2 remain completely off in history
    assert not mm[1, :4].any() and mm[1, 4].tolist() == [True, True, True]
    assert not mm[2, :1].any() and mm[2, 1].tolist() == [True, True, True]


def test_no_memory_disables_all_history_evidence_while_keeping_current():
    logits, masks, lengths = _synthetic_batch()
    base_routed, base_route = select_text_history(logits, masks, lengths, c2_preceding_steps=0)
    routed, route = ablate_route("no_memory", base_routed, base_route, masks, lengths)
    mm = multimodal_history_masks(route, masks, lengths)

    assert route["graph_route_type"].tolist() == [0, 0, 0]
    assert not route["graph_route_selected"].any()
    assert route["graph_route_selected_count"].tolist() == [0, 0, 0]
    assert not mm[0, :4].any() and mm[0, 4].tolist() == [True, True, True]
    assert not mm[1, :4].any() and mm[1, 4].tolist() == [True, True, True]
    assert not mm[2, :1].any() and mm[2, 1].tolist() == [True, True, True]


@pytest.mark.parametrize("ablation", ["always_on", "recent2", "no_memory"])
def test_prompt_encoder_end_to_end_and_full_transcripts_preserved(ablation):
    rows = [
        dict(sample_id=f"s{i}", text=f"UTT_{i}", label=0.2, source_id="v0", split="train")
        for i in range(5)
    ]
    history = [list(range(i + 1)) for i in range(5)]
    logits_arr = np.zeros((5, 11), dtype=np.float32)
    logits_arr[0] = 10.0
    logits_arr[1] = 1.0
    logits_arr[2] = 1.0
    logits_arr[3] = 1.0
    logits_arr[4] = 6.0  # triggers C2 for index=4

    masks = torch.ones(1, 5, 3, dtype=torch.bool)
    lengths = torch.tensor([5])

    cfg = _base_cfg(ablation, WHEN_WHICH_VERSION)
    enc = prompts.make_evidence_prompt_encoder(DummyTokenizer(), 10000, rows, history, history, logits_arr, cfg)
    out = enc([], masks, lengths, [4])
    text = decoded(out["input_ids"][0].tolist())
    # All three variants preserve FULL transcript history and current multimodal evidence
    for i in range(5):
        assert f"UTT_{i}" in text
    assert out["routed_masks"][0, 4].tolist() == [True, True, True]
    if ablation == "always_on":
        assert "Always-on multimodal states (available text/audio/vision) from Step -4 (peak), Step -1 (end)" in text
        assert out["routed_masks"][0, 0].tolist() == [True, True, True]
        assert out["routed_masks"][0, 3].tolist() == [True, True, True]
    elif ablation == "recent2":
        assert "Recent-2 multimodal states (available text/audio/vision) from Step -2 (recent), Step -1 (recent)" in text
        assert out["routed_masks"][0, 2].tolist() == [True, True, True]
        assert out["routed_masks"][0, 3].tolist() == [True, True, True]
        assert not out["routed_masks"][0, 0].any()
    elif ablation == "no_memory":
        assert "Unavailable (no history step selected for the summary)." in text
        assert not out["routed_masks"][0, :4].any()


@pytest.mark.parametrize("n", [0, 1, 2, 4, 16])
@pytest.mark.parametrize("ablation", ["always_on", "recent2", "no_memory"])
def test_edge_lengths_and_missing_text_safety(n, ablation):
    torch.manual_seed(7)
    masks = torch.ones(2, n + 3, 3, dtype=torch.bool)
    lengths = torch.tensor([n + 1, 1])
    masks[0, n + 1:] = False
    masks[1, 1:] = False
    if n >= 1:
        masks[0, 0, 0] = False  # missing text at earliest history slot
    logits = torch.randn(2, n + 3, 11)
    sel, route = select_text_history(logits, masks, lengths, c2_preceding_steps=0)
    routed, route = ablate_route(ablation, sel, route, masks, lengths)
    mm = multimodal_history_masks(route, masks, lengths)
    assert not (mm & ~masks).any()
    assert not mm[0, n + 1:].any() and not mm[1, 1:].any()
    assert not route["graph_route_selected"][1].any()
    assert not route["graph_route_selected"][0, n:].any()
    if n >= 1:
        # Missing text slot 0 must never be selected by text-based routing
        assert not route["graph_route_selected"][0, 0].item()
    # ChangeSequenceGraph runs cleanly with zero NaN for all variants
    graph = ChangeSequenceGraph(8, max_history=max(4, n))
    nodes = torch.randn(2, n + 3, 8)
    text_feat = torch.randn(2, n + 3, 6)
    summary, g = graph(nodes, text_feat, mm, lengths)
    assert torch.isfinite(summary).all()
    if ablation == "no_memory":
        assert (summary == 0).all()
        assert not g["graph_delta_valid"].any()


def test_full_prompt_unchanged_parity():
    rows = [
        dict(sample_id=f"s{i}", text=f"UTT_{i}", label=0.2, source_id="v0", split="train")
        for i in range(5)
    ]
    history = [list(range(i + 1)) for i in range(5)]
    logits_arr = np.zeros((5, 11), dtype=np.float32)
    logits_arr[0] = 10.0
    logits_arr[1:4] = 1.0
    logits_arr[4] = 6.0
    masks = torch.ones(1, 5, 3, dtype=torch.bool)
    lengths = torch.tensor([5])
    cfg = _base_cfg("full", VERSION)
    enc = prompts.make_evidence_prompt_encoder(DummyTokenizer(), 10000, rows, history, history, logits_arr, cfg)
    out = enc([], masks, lengths, [4])
    text = decoded(out["input_ids"][0].tolist())
    assert "C2-selected multimodal states (available text/audio/vision) from Step -4 (peak), Step -1 (end)" in text

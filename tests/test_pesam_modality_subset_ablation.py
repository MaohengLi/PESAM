"""Unit tests for all 6 non-full modality subsets ({T},{A},{V},{T,A},{T,V},{A,V})."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from affect_trajectory.lora_model_v73 import select_text_history
from affect_trajectory.pesh_v75_prompt import _encode_prompt, make_evidence_prompt_encoder
from affect_trajectory.v75_ablation import (
    MODALITY_ABLATION_ACTIVE_CHANNELS,
    MODALITY_SUBSET_VARIANTS,
    ablate_route,
    apply_modality_input_ablation,
    modality_ablation_hides_text,
)
from affect_trajectory.v75_multimodel_contextual import (
    MODALITY_SUBSET_VERSION,
    multimodal_history_masks,
    validate,
)


class DummyTokenizer:
    pad_token_id = 0
    all_special_ids = [0]

    def __init__(self):
        self._vocab = {"evidence": 1}

    def encode(self, text, add_special_tokens=False):
        ids = []
        for tok in text.split():
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab) + 1
            ids.append(self._vocab[tok])
        return ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


@pytest.mark.parametrize("variant", MODALITY_SUBSET_VARIANTS)
def test_apply_modality_input_ablation_all_six_subsets(variant):
    masks = torch.ones((2, 4, 3), dtype=torch.bool)
    x = torch.arange(2 * 4 * 9, dtype=torch.float32).reshape(2, 4, 9) + 1.0
    dims = [3, 3, 3]
    out_m, out_x = apply_modality_input_ablation(variant, masks, x=x, dims=dims)
    active = set(MODALITY_ABLATION_ACTIVE_CHANNELS[variant])
    for ch in range(3):
        sl = slice(ch * 3, (ch + 1) * 3)
        if ch in active:
            assert bool(out_m[..., ch].all())
            assert torch.equal(out_x[..., sl], x[..., sl])
        else:
            assert not bool(out_m[..., ch].any())
            assert float(out_x[..., sl].abs().max()) == 0.0


@pytest.mark.parametrize("variant", ("modality_a_only", "modality_v_only", "modality_av"))
def test_text_absent_subsets_disable_routing_and_hide_all_transcripts(variant):
    assert modality_ablation_hides_text(variant) is True
    tok = DummyTokenizer()
    rows = [
        {"sample_id": "s0", "text": "SECRET_PRIOR_WORD_ALPHA"},
        {"sample_id": "s1", "text": "SECRET_PRIOR_WORD_BETA"},
        {"sample_id": "s2", "text": "SECRET_TARGET_WORD_GAMMA"},
    ]
    history = [[0], [0, 1], [0, 1, 2]]
    logits = np.array(
        [[5.0, 0.0, 0.0], [0.1, 0.1, 0.1], [4.9, 0.0, 0.0]], dtype=np.float32
    )
    cfg = dict(
        experiment_version=MODALITY_SUBSET_VERSION,
        history_evidence_modalities="all_available",
        model_version="v7_5_evidence_prompt",
        history_selection="text_selective",
        history_feature_mode="full",
        text_context_mode="all_earlier_transcripts",
        history_scope="same_split",
        history_order="original",
        v75_ablation=variant,
        init_checkpoint="/fake/warmstart.pt",
        routing_logits_cache="/fake/logits.npz",
        aux_loss_weight=0.1,
        text_loss_weight=0.05,
        ordinal_loss_weight=0.02,
        graph_node_weight=0.02,
        graph_delta_weight=0.01,
    )
    validate(cfg)
    encoder = make_evidence_prompt_encoder(tok, 512, rows, history, history, logits, cfg)
    masks = apply_modality_input_ablation(variant, torch.ones((1, 3, 3), dtype=torch.bool))
    lengths = torch.tensor([3], dtype=torch.long)
    batch = encoder([""], masks, lengths, [2])
    # Verify text routing is cleanly disabled (C1/unavailable) and no past slots active
    assert int(batch["route"]["graph_route_type"].item()) == 0
    assert not bool(batch["route"]["graph_route_selected"].any())
    assert not bool(batch["routed_masks"][0, :-1].any())
    active = set(MODALITY_ABLATION_ACTIVE_CHANNELS[variant])
    for ch in range(3):
        assert bool(batch["routed_masks"][0, 2, ch].item()) == (ch in active)
    # Verify ZERO transcript tokens entered the tokenizer vocabulary
    for secret in ("SECRET_PRIOR_WORD_ALPHA", "SECRET_PRIOR_WORD_BETA", "SECRET_TARGET_WORD_GAMMA"):
        assert all(secret not in k for k in tok._vocab), f"Text leaked into prompt for {variant}: {secret}"


@pytest.mark.parametrize("variant", ("modality_t_only", "modality_ta", "modality_tv"))
def test_text_present_subsets_keep_exact_routing_and_transcripts(variant):
    assert modality_ablation_hides_text(variant) is False
    masks_full = torch.ones((1, 3, 3), dtype=torch.bool)
    masks_v = apply_modality_input_ablation(variant, masks_full)
    logits = torch.tensor([[[5.0, 0.0, 0.0], [0.1, 0.1, 0.1], [4.9, 0.0, 0.0]]])
    lengths = torch.tensor([3], dtype=torch.long)
    rf, route_f = select_text_history(logits, masks_full, lengths)
    rv, route_v = select_text_history(logits, masks_v, lengths)
    rv, route_v = ablate_route(variant, rv, route_v, masks_v, lengths)
    mm_v = multimodal_history_masks(route_v, masks_v, lengths)
    assert torch.equal(route_v["graph_route_type"], route_f["graph_route_type"])
    assert torch.equal(route_v["graph_route_selected"], route_f["graph_route_selected"])
    active = set(MODALITY_ABLATION_ACTIVE_CHANNELS[variant])
    for ch in range(3):
        if ch not in active:
            assert not bool(mm_v[..., ch].any())

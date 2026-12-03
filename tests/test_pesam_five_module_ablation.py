"""Unit and tensor-flow tests for the 5 subsection-aligned PESAM module ablations."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from affect_trajectory.lora_model_v73 import select_text_history
from affect_trajectory.v75_ablation import FIVE_MODULE_ABLATION_VARIANTS, ablate_route
from affect_trajectory.v75_multimodel_contextual import (
    FIVE_MODULE_ABLATION_VERSION,
    VERSION,
    multimodal_history_masks,
    validate,
)
from affect_trajectory.v75_no_warmstart import fresh_initialization_allowed
from train_pesam import VARIANT_SPECS, make_ablation_config


def _sample_full_base_cfg() -> dict:
    return dict(
        dataset="CMU-MOSI",
        seed=42,
        model_version="v7_5_evidence_prompt",
        experiment_version=VERSION,
        experiment_name=VERSION,
        v75_ablation="full",
        llm_family="llama",
        llm_model_name="Llama-3.1-8B-Instruct",
        qwen_model="/tmp/Llama-3.1-8B-Instruct",
        torch_dtype="bfloat16",
        load_in_4bit=False,
        history_window=4,
        history_selection="text_selective",
        history_feature_mode="full",
        text_context_mode="all_earlier_transcripts",
        text_input_mode="normal",
        history_scope="same_split",
        history_order="original",
        history_evidence_modalities="all_available",
        c2_history_budget=2,
        c2_preceding_steps=0,
        aux_loss_weight=0.10,
        text_loss_weight=0.05,
        ordinal_loss_weight=0.02,
        graph_node_weight=0.02,
        graph_delta_weight=0.01,
        init_checkpoint="/tmp/warmstart.pt",
        init_checkpoint_sha256="deadbeef",
        routing_logits_cache="/tmp/logits.npz",
        routing_teacher_checkpoint="/tmp/teacher.pt",
        out="/tmp/full_out",
    )


def test_five_module_configs_and_invariants(tmp_path: Path):
    base = _sample_full_base_cfg()
    assert FIVE_MODULE_ABLATION_VARIANTS == (
        "wo_hfi",
        "wo_tcpr",
        "wo_ast",
        "wo_tmei",
        "wo_aux_losses",
    )
    for variant in FIVE_MODULE_ABLATION_VARIANTS:
        cfg = make_ablation_config(base, variant, tmp_path / variant)
        assert cfg["experiment_version"] == FIVE_MODULE_ABLATION_VERSION
        assert cfg["v75_ablation"] == variant
        assert cfg["history_evidence_modalities"] == "all_available"
        validate(cfg)
        if variant == "wo_hfi":
            assert cfg["init_checkpoint"] is None
            assert "init_checkpoint_sha256" not in cfg
            assert fresh_initialization_allowed(cfg) is True
        else:
            assert cfg["init_checkpoint"] == "/tmp/warmstart.pt"
            assert fresh_initialization_allowed(cfg) is False

    # Reject invalid loss combinations
    bad_ast = make_ablation_config(base, "wo_ast", tmp_path / "bad_ast")
    bad_ast["graph_node_weight"] = 0.02
    with pytest.raises(ValueError):
        validate(bad_ast)

    bad_aux = make_ablation_config(base, "wo_aux_losses", tmp_path / "bad_aux")
    bad_aux["ordinal_loss_weight"] = 0.02
    with pytest.raises(ValueError):
        validate(bad_aux)


def test_wo_tcpr_unfiltered_window_routing_and_multimodal_masks():
    # Batch of 2:
    # Row 0: 4 historical turns + target (length=5), where C1 would normally suppress memory
    # Row 1: target only (length=1, first turn in video)
    logits = torch.zeros(2, 5, 11)
    logits[0, :4, 0] = 2.0
    logits[0, 4, 0] = 2.0  # identical window -> C1/tie in full PESAM (m_t=0)
    logits[1, 0, 5] = 1.5
    masks = torch.ones(2, 5, 3, dtype=torch.bool)
    masks[0, 1, 2] = False  # missing vision on historical turn 1
    lengths = torch.tensor([5, 1], dtype=torch.long)

    routed_f, route_f = select_text_history(
        logits, masks, lengths, tie_epsilon=1e-6, c2_history_budget=2,
        c2_neighbor_policy="symmetric", c2_preceding_steps=0,
    )
    # Full PESAM leaves Row 0 inactive (tie/C1)
    assert int(route_f["graph_route_selected_count"][0]) == 0

    # wo_tcpr selects all 4 valid historical turns in Row 0 and 0 in Row 1
    routed_t, route_t = ablate_route("wo_tcpr", routed_f, route_f, masks, lengths)
    mm_t = multimodal_history_masks(route_t, masks, lengths, allow_all_history=True)
    assert int(route_t["graph_route_type"][0]) == 4
    assert int(route_t["graph_route_selected_count"][0]) == 4
    assert bool(mm_t[0, :4, 0].all())
    assert bool(mm_t[0, 1, 2]) is False  # respects original missing modality mask
    assert int(route_t["graph_route_type"][1]) == 0
    assert int(route_t["graph_route_selected_count"][1]) == 0
    assert not bool(mm_t[1, 1:].any())


def test_wo_ast_mean_pooling_and_tmei_warmstart_adaptation():
    # Verify wo_tmei warm-start 384-column adaptation preserves step-0 parity (zero current slice),
    # fresh non-zero history slice (avoids saddle point with zero-init graph.summary[-1]),
    # and warm-start joint slice.
    from affect_trajectory.lora_model_v75_evidence import V75EvidencePromptRegressor

    dummy = object.__new__(V75EvidencePromptRegressor)
    torch.nn.Module.__init__(dummy)
    dummy.hidden = 128
    dummy.ablate_tmei = True
    dummy.reg_head = torch.nn.Sequential(torch.nn.Linear(384, 128), torch.nn.GELU(), torch.nn.Linear(128, 1))
    fresh_hist = dummy.reg_head[0].weight[:, 128:256].detach().clone()

    state_decayed_hist = {"reg_head.0.weight": torch.full((128, 384), 1e-4)}
    state_decayed_hist["reg_head.0.weight"][:, :128] = 0.25
    state_decayed_hist["reg_head.0.weight"][:, 256:] = -0.25
    adapted = dummy.adapt_warmstart_state(state_decayed_hist)
    w = adapted["reg_head.0.weight"]
    assert w.shape == (128, 384)
    assert torch.allclose(w[:, :128], torch.zeros(128, 128))
    assert torch.allclose(w[:, 128:256], fresh_hist)
    assert int(torch.count_nonzero(w[:, 128:256]).item()) > 0
    assert torch.allclose(w[:, 256:], torch.full((128, 128), -0.25))

    # Verify _regression_readout gates BOTH current by active[:, 0] and history by active[:, 1]
    current = torch.randn(3, 128)
    history = torch.randn(3, 128)
    joint = torch.randn(3, 128)
    active = torch.tensor([[False, False], [True, False], [True, True]])
    out, trace = dummy._regression_readout(current, history, joint, active, return_trace=True)
    assert out["prediction"].shape == (3,)
    assert torch.allclose(trace["current_representation"][0], torch.zeros(128))
    assert torch.allclose(trace["current_representation"][1], current[1])
    assert torch.allclose(trace["selected_history_representation"][0], torch.zeros(128))
    assert torch.allclose(trace["selected_history_representation"][1], torch.zeros(128))
    assert torch.allclose(trace["selected_history_representation"][2], history[2])

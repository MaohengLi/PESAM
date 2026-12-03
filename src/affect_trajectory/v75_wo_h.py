"""V7.5_wo_h: omit raw historical transcripts; retain selected history evidence.

The numerical model is the original V75EvidencePromptRegressor.  Its tested
no_transcripts intervention changes only the final LLM prompt.  History index
construction remains all_earlier_transcripts so that the source positions in
the selected-summary field retain their original chronological meaning.
"""
from __future__ import annotations

from copy import deepcopy


VERSION = "V7.5_wo_h"
RELOCATED_KEYS = (
    "cache", "qwen_model", "init_checkpoint", "init_checkpoint_sha256",
    "routing_teacher_checkpoint", "routing_teacher_cache", "routing_qwen_model",
    "routing_llm_model", "routing_logits_cache", "routing_cache_provenance",
    "expected_routing_logits_sha256",
)


def validate_wo_h(cfg):
    expected = dict(
        model_version="v7_5_evidence_prompt", experiment_version=VERSION,
        v75_ablation="no_transcripts", llm_family="llama",
        llm_model_name="Llama-3.1-8B-Instruct", torch_dtype="bfloat16",
        load_in_4bit=False, frozen_cpu_offload_layers=0, hidden=128,
        regression_hidden=128, fusion_mode="inside_llama", seed=42,
        history_window=4, history_scope="same_split", history_order="original",
        history_selection="text_selective", history_feature_mode="full",
        history_fusion_mode="identity", text_input_mode="normal",
        text_context_mode="all_earlier_transcripts", c2_history_budget=2,
        c2_preceding_steps=0, peak_score_mode="logit_l2",
        graph_use_gru=False, graph_message_passing=False,
        protocol_full_dataset=True, subset_training=False,
        train_fraction=1., valid_fraction=1., test_fraction=1.,
        selection_metric="mae", checkpoint_mode="mae_only", clip_eval=False,
    )
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"{VERSION}: {key} must be {value!r}, got {cfg.get(key)!r}")
    if not cfg.get("init_checkpoint") or not cfg.get("routing_logits_cache"):
        raise ValueError("Each dataset must retain its own full-data warm-start and route cache")
    for key in ("limit", "limit_train", "max_train_samples", "train_subset", "test_subset"):
        if cfg.get(key) is not None:
            raise ValueError(f"Full-data training cannot use {key}")


def configure_wo_h(original, relocated, output):
    """Copy the canonical V7.5 recipe, changing paths and the transcript switch."""
    if original.get("model_version") != "v7_5_evidence_prompt":
        raise ValueError("Initialize the recipe from canonical V7.5, not AF/V7.6")
    if original.get("dataset") != relocated.get("dataset"):
        raise ValueError("Warm-start/route assets belong to another dataset")
    cfg = deepcopy(original)
    for key in RELOCATED_KEYS:
        if key in relocated:
            cfg[key] = deepcopy(relocated[key])
    cfg.update(
        experiment_version=VERSION,
        experiment_name=f"{original['dataset']}-PESH-{VERSION}-Llama31-8B-H128-Seed42",
        v75_ablation="no_transcripts", out=str(output),
    )
    validate_wo_h(cfg)
    return cfg

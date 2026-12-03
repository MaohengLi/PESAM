"""Cross-platform routing, masking, and gradient tests for PESAM."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from affect_trajectory import lora_model
from affect_trajectory.lora_model_v73 import select_text_history
from affect_trajectory.lora_model_v75_evidence import V75EvidencePromptRegressor
from affect_trajectory.pesh_v75_prompt import make_evidence_prompt_encoder
from affect_trajectory.v75_multimodel_contextual import (
    configure,
    multimodal_history_masks,
    validate,
)

DIMS = [7, 793, 9]


class ToyTokenizer:
    pad_token_id = 0
    all_special_ids = [0]

    def __init__(self):
        self.vocabulary = {}
        self.messages = []

    def encode(self, text, add_special_tokens=False):
        return [
            self.vocabulary.setdefault(word, len(self.vocabulary) + 1)
            for word in text.split()
        ]

    def apply_chat_template(self, messages, **_kwargs):
        self.messages.append(messages[-1]["content"])
        return "\n".join(message["content"] for message in messages)


class TinyCausalBackbone(nn.Module):
    """Right-padded causal pooling exposes changes to either evidence slot."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=16)
        self.embedding = nn.Embedding(1024, 16)
        self.embedding.requires_grad_(False)
        self.adapter = nn.Linear(16, 16, bias=False)
        self.inputs = []

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, inputs_embeds, attention_mask, **_kwargs):
        self.inputs.append(inputs_embeds.detach().clone())
        state = (inputs_embeds * attention_mask[..., None]).cumsum(1)
        return SimpleNamespace(last_hidden_state=self.adapter(state))


def routed_batch(cfg):
    rows, hist, all_prior, logits, targets = [], [], [], [], []
    for group, sequence in enumerate(
        ([77, 8, 8, 0, -8, 0], [77, 8, 8, 0, -8, 2], [7, 9], [0])
    ):
        first = len(rows)
        for local, val in enumerate(sequence):
            rows.append(
                dict(sample_id=f"{group}-{local}", text=f"utterance_{group}_{local}")
            )
            all_prior.append(list(range(first, len(rows))))
            hist.append(all_prior[-1][-5:])
            logits.append([float(val)] + [0.0] * 10)
        targets.append(len(rows) - 1)
    tok = ToyTokenizer()
    encode = make_evidence_prompt_encoder(
        tok, 4096, rows, hist, all_prior, torch.tensor(logits), cfg
    )
    lengths = torch.tensor([len(hist[i]) for i in targets])
    valid = torch.arange(5)[None] < lengths[:, None]
    masks = valid[..., None].expand(-1, -1, 3).clone()
    masks[-1, 0, 2] = False
    encoded = encode(None, masks, lengths, targets)
    x = torch.randn(4, 5, sum(DIMS), requires_grad=True)
    return dict(x=x, masks=masks, lengths=lengths, **encoded), tok


def base():
    return dict(
        model_version="v7_5_evidence_prompt",
        history_selection="text_selective",
        history_feature_mode="full",
        text_context_mode="all_earlier_transcripts",
        history_scope="same_split",
        history_order="original",
        init_checkpoint="same-dataset.pt",
        routing_logits_cache="same-dataset.npz",
        qwen_model="Llama-3.1-8B-Instruct",
        llm_model_name="Llama-3.1-8B-Instruct",
        llm_family="llama",
        hidden=128,
        regression_hidden=128,
        history_window=4,
        c2_history_budget=2,
        c2_preceding_steps=0,
        graph_use_gru=False,
        graph_message_passing=False,
        torch_dtype="bfloat16",
        projection_dropout=0.0,
        head_dropout=0.0,
    )


def test_config_changes_only_history_mode_and_run_identity():
    original = base()
    before = copy.deepcopy(original)
    cfg = configure(original, "new-run")
    assert original == before
    assert {k for k in cfg if cfg[k] != original.get(k)} == {
        "history_evidence_modalities",
        "experiment_version",
        "experiment_name",
        "out",
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("freeze_fusion_llm", True),
        ("v75_ablation", "no_transcripts"),
        ("text_context_mode", "current_only"),
        ("history_evidence_modalities", "text_only"),
        ("model_version", "v7_5_cot"),
        ("init_checkpoint", None),
    ],
)
def test_invalid_combinations_fail(key, value):
    cfg = configure(base(), "new-run")
    cfg[key] = value
    with pytest.raises(ValueError):
        validate(cfg)


@pytest.mark.parametrize("n", [0, 1, 4, 16])
def test_padding_missing_modalities_and_current_preserved(n):
    torch.manual_seed(42)
    masks = torch.rand(3, n + 3, 3) > 0.3
    lengths = torch.tensor([n + 1, 1, n + 1])
    masks[0, n, 0] = True
    logits = torch.randn(3, n + 3, 11)
    _, route = select_text_history(logits, masks, lengths, c2_preceding_steps=0)
    out = multimodal_history_masks(route, masks, lengths)
    for i, L in enumerate(lengths):
        assert torch.equal(out[i, L - 1], masks[i, L - 1])
        assert not out[i, L:].any()
    assert not (out & ~masks).any()
    assert out.dtype == masks.dtype
    if n < 2:
        assert not route["graph_route_selected"].any()


def test_routing_is_unchanged_and_prompt_matches_modalities():
    torch.manual_seed(1)
    old, _ = routed_batch(base())
    torch.manual_seed(1)
    new, tok = routed_batch(configure(base(), "new-run"))
    for k in old["route"]:
        assert torch.equal(old["route"][k], new["route"][k])
    assert new["route"]["graph_route_type"].tolist() == [2, 1, 3, 0]
    sel = new["route"]["graph_route_selected"]
    assert new["routed_masks"][0, sel[0]].all()
    assert not old["routed_masks"][0, :4, 1:].any()
    assert "multimodal states (available text/audio/vision)" in tok.messages[0]
    assert '"utterance_0_0"' in tok.messages[0]
    assert "no history step selected" in tok.messages[1]
    assert not new["routed_masks"][1, :4].any()


def test_main_prediction_uses_selected_av_and_masks_everything_else(monkeypatch):
    monkeypatch.setattr(lora_model, "_load_base_qwen", lambda *_: TinyCausalBackbone())
    cfg = configure(base(), "new-run")
    torch.manual_seed(42)
    model = V75EvidencePromptRegressor(DIMS, cfg, torch.device("cpu")).eval()
    torch.nn.init.normal_(model.graph.summary[-1].weight, std=0.015)
    batch, _ = routed_batch(cfg)
    batch["masks"][0, 0, 1] = False
    batch["routed_masks"] = multimodal_history_masks(
        batch["route"], batch["masks"], batch["lengths"]
    )
    result = model(**batch)["prediction"]
    result.sum().backward()
    grad = batch["x"].grad
    for m, g in enumerate(torch.split(grad, DIMS, dim=-1)):
        hist = batch["route"]["graph_route_selected"] & batch["routed_masks"][..., m]
        assert g[hist].abs().sum() > 0
        assert g[~batch["routed_masks"][..., m]].count_nonzero() == 0
    with torch.no_grad():
        reference = model(**batch)["prediction"]
        parts = torch.split(batch["x"].detach().clone(), DIMS, dim=-1)
        for m, p in enumerate(parts):
            p[~batch["routed_masks"][..., m]] = 999.0
        changed = model(**{**batch, "x": torch.cat(parts, -1)})["prediction"]
        torch.testing.assert_close(reference, changed, rtol=0, atol=0)
    old = V75EvidencePromptRegressor(DIMS, base(), torch.device("cpu"))
    old.load_state_dict(model.state_dict(), strict=True)


def test_forward_rejects_silent_text_only_masks(monkeypatch):
    monkeypatch.setattr(lora_model, "_load_base_qwen", lambda *_: TinyCausalBackbone())
    cfg = configure(base(), "new-run")
    model = V75EvidencePromptRegressor(DIMS, cfg, torch.device("cpu"))
    batch, _ = routed_batch(base())
    with pytest.raises(ValueError, match="masks disagree"):
        model(**batch)

"""Trainable decoder LoRA text tower for continuous sentiment regression.

The base Qwen weights stay frozen, while the LoRA matrices receive gradients
from the continuous sentiment loss.  This module deliberately does not use
the cached five-class probabilities from ``qwen_cache.py``: a cached tensor
would cut the gradient path to Qwen.
"""
from __future__ import annotations

from typing import Any
import json
from pathlib import Path

import torch
from torch import nn

from .backbone_identity import backbone_family


LLAMA2_CHAT_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}"
    "{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}"
    "{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}"
    "{% for message in loop_messages %}"
    "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant') }}{% endif %}"
    "{% if loop.index0 == 0 and system_message != false %}"
    "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}"
    "{% else %}{% set content = message['content'] %}{% endif %}"
    "{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}{{ ' ' + content.strip() + ' ' + eos_token }}{% endif %}"
    "{% endfor %}"
)


class EvidenceRouter(nn.Module):
    """Small masked modality router used only by the incremental V2 path."""

    def __init__(self, hidden: int, modalities: int = 3, rho: float = 0.10):
        super().__init__()
        self.modalities = modalities
        self.rho = float(rho)
        self.score = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Tanh(), nn.Linear(hidden // 2, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        self.project = nn.Linear(hidden, hidden)
        nn.init.eye_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, z: torch.Tensor, valid: torch.Tensor):
        # z: [B,L,M,H], valid: [B,L,M]. Missing modalities get exact zero weight.
        logits = self.score(z).squeeze(-1).masked_fill(~valid, -torch.inf)
        alpha = torch.softmax(logits, dim=-1)
        alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
        evidence = (alpha.unsqueeze(-1) * z).sum(dim=2)
        return evidence, alpha


def _dtype(name: str | None) -> torch.dtype:
    name = (name or "bfloat16").lower()
    table = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in table:
        raise ValueError(f"Unsupported torch_dtype={name!r}")
    return table[name]


def load_qwen_tokenizer(model_id: str, *, local_files_only: bool = True):
    """Load a text-backbone tokenizer and make right-padding explicit.

    Right padding lets the model use the last non-padding hidden state as the
    trajectory representation.  Qwen checkpoints normally have no dedicated
    pad token, so EOS is used only for padding and is never treated as a label.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    is_llama2 = 'llama-2-' in str(model_id).lower()
    tokenizer._pesh_chat_template_source = 'tokenizer_config'
    if is_llama2 and not tokenizer.chat_template:
        tokenizer.chat_template = LLAMA2_CHAT_TEMPLATE
        tokenizer._pesh_chat_template_source = 'pesh_llama2_official_inst_fallback'
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Text-backbone tokenizer has neither pad_token nor eos_token")
        tokenizer.pad_token = tokenizer.eos_token
    # Some official Llama2 mirrors carry an added pad token outside the base
    # embedding table. Padding must not cause an out-of-range embedding lookup.
    tokenizer._pesh_pad_token_adjusted = False
    config_path = Path(model_id) / 'config.json'
    if is_llama2 and config_path.is_file():
        vocab_size = int(json.loads(config_path.read_text(encoding='utf-8'))['vocab_size'])
        if not 0 <= int(tokenizer.pad_token_id) < vocab_size:
            if tokenizer.eos_token_id is None or not 0 <= int(tokenizer.eos_token_id) < vocab_size:
                raise ValueError('Llama2 has no in-range padding or EOS token')
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer._pesh_pad_token_adjusted = True
    tokenizer.padding_side = "right"
    # A trajectory prompt must retain the current utterance when the history
    # exceeds max_length; keep the most recent context and the target suffix.
    tokenizer.truncation_side = "left"
    tokenizer._pesh_backbone_family = backbone_family(str(model_id))
    return tokenizer


def build_trajectory_prompt(rows: list[dict[str, Any]], tokenizer) -> str:
    """Serialize observable transcript history without exposing labels.

    The last row is the prediction target.  Older rows are context only.  The
    fields intentionally exclude ``label`` and every target-derived field.
    """
    if not rows:
        raise ValueError("A trajectory prompt needs at least one row")
    history = rows[:-1]
    current = rows[-1]
    history_lines = []
    for index, row in enumerate(history):
        text = str(row.get("text") or "").strip()
        if not text:
            text = "[empty transcript]"
        history_lines.append(f"{index}: {text}")
    history_text = "\n".join(history_lines) if history_lines else "[none]"
    current_text = str(current.get("text") or "").strip() or "[empty transcript]"
    system = (
        "You are an affective computing model. Estimate the expressed continuous "
        "sentiment of the current utterance on the interval [-1, 1]. "
        "Use the transcript trajectory as evidence. Do not infer or repeat a gold label."
    )
    user = f"History transcripts:\n{history_text}\n\nCurrent transcript:\n{current_text}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if getattr(tokenizer, "_pesh_backbone_family", None) == "llama":
        # Llama 3.1 uses its own header/EOT chat template. No Qwen reasoning
        # flag is needed, and no manual Qwen delimiters are introduced.
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        # Older transformers versions do not expose enable_thinking.
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def trajectory_tokenizer_kwargs(tokenizer) -> dict[str, Any]:
    """Avoid a second BOS after serializing Llama's complete chat template.

    Keep previous Qwen tokenization defaults unchanged. Every caller that
    tokenizes build_trajectory_prompt output uses this same small contract.
    """
    if getattr(tokenizer, "_pesh_backbone_family", None) == "llama":
        return {"add_special_tokens": False}
    return {}


def _load_base_qwen(cfg: dict[str, Any], device: torch.device):
    """Load a supported text backbone and attach a PEFT LoRA adapter.

    ``load_in_4bit`` is an optional memory backend.  Both paths are LoRA
    training: the base model is frozen and only adapter parameters are updated.
    """
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModel

    model_id = cfg["qwen_model"]
    family = backbone_family(str(model_id), cfg.get("llm_family"))
    local_only = bool(cfg.get("local_files_only", True))
    compute_dtype = _dtype(cfg.get("torch_dtype", "bfloat16"))
    quantized = bool(cfg.get("load_in_4bit", False))
    frozen_cpu_offload_layers = int(cfg.get("frozen_cpu_offload_layers", 0))
    if frozen_cpu_offload_layers and (
        family != "llama" or quantized or compute_dtype != torch.bfloat16 or device.type != "cuda"
    ):
        raise ValueError("Frozen CPU offload requires an unquantized BF16 Llama with CUDA compute")
    load_kwargs: dict[str, Any] = {
        "local_files_only": local_only,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    if cfg.get("llm_revision") is not None:
        load_kwargs["revision"] = cfg["llm_revision"]
    if quantized:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError(
                "load_in_4bit=true requires transformers BitsAndBytesConfig and bitsandbytes"
            ) from exc
        load_kwargs.update(
            {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=bool(cfg.get("bnb_4bit_use_double_quant", True)),
                ),
                # CUDA_VISIBLE_DEVICES makes the selected physical GPU logical 0.
                "device_map": {"": 0},
                "torch_dtype": compute_dtype,
            }
        )
    else:
        load_kwargs["torch_dtype"] = compute_dtype

    # Qwen3.5 is a composite vision-text checkpoint.  PESH only consumes
    # transcript text, so loading the causal-LM text view avoids allocating
    # the unused vision tower while preserving token-level hidden states.
    is_qwen35 = bool(cfg.get("qwen_architecture") == "qwen3_5" or "Qwen3.5" in str(model_id))
    # COT training and generation need the causal-LM head.  The ordinary
    # PESH path intentionally loads the encoder view, while V7.5_COT must
    # retain logits for teacher-forced rationale supervision and generation.
    needs_causal_lm = bool(cfg.get("cot_enabled", False) or cfg.get("model_version") == "v7_5_cot")
    is_llama = family == "llama"
    try:
        if is_qwen35 or needs_causal_lm:
            from transformers import AutoModelForCausalLM

            base = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            task_type = TaskType.CAUSAL_LM
        else:
            base = AutoModel.from_pretrained(model_id, **load_kwargs)
            task_type = TaskType.FEATURE_EXTRACTION
    except (KeyError, ValueError, AttributeError) as first_error:
        if is_llama:
            # PESH pools hidden states: loading an LM head would add unused
            # vocabulary weights and change the memory contract for this run.
            raise RuntimeError("Llama PESH requires Transformers AutoModel/LlamaModel support") from first_error
        # A fallback is useful with an older transformers build that knows the
        # Qwen3 causal-LM class but not its AutoModel feature-extractor mapping.
        from transformers import AutoModelForCausalLM

        try:
            base = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            task_type = TaskType.CAUSAL_LM
        except Exception:
            raise first_error

    if is_llama:
        if getattr(base.config, "model_type", None) != "llama" or hasattr(base, "lm_head"):
            raise ValueError("Llama PESH requires a LlamaModel text backbone without lm_head")
        if 'llama-2-' in str(model_id).lower() and int(getattr(base.config, 'pretraining_tp', 1)) > 1:
            # Tensor slicing in older Llama implementations uses F.linear on
            # raw weights and bypasses PEFT wrappers. Single-GPU training uses
            # the equivalent full projections. The downloaded config is intact.
            base.config.pesh_source_pretraining_tp = base.config.pretraining_tp
            base.config.pretraining_tp = 1

    if quantized:
        from peft import prepare_model_for_kbit_training

        base = prepare_model_for_kbit_training(
            base,
            use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        )
    elif not frozen_cpu_offload_layers:
        base.to(device)

    target_modules = cfg.get(
        "target_modules",
        ["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    if is_llama and isinstance(target_modules, (list, tuple)):
        module_names = {name.rsplit(".", 1)[-1] for name, _ in base.named_modules()}
        missing_targets = set(target_modules) - module_names
        if missing_targets:
            raise ValueError(f"Llama backbone is missing configured LoRA modules: {sorted(missing_targets)}")
    lora_config = LoraConfig(
        task_type=task_type,
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=target_modules,
        bias=str(cfg.get("lora_bias", "none")),
        inference_mode=False,
    )
    model = get_peft_model(base, lora_config)
    if frozen_cpu_offload_layers:
        from .llama_frozen_cpu_offload import deploy_llama_frozen_cpu_offload
        model.pesh_offloaded_projections = deploy_llama_frozen_cpu_offload(
            model, device, frozen_cpu_offload_layers,
        )
    if bool(cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        # With a frozen embedding table, checkpointed blocks need an input
        # gradient hook so gradients can reach the first LoRA operation.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if hasattr(model, "config"):
        model.config.use_cache = False
    return model


class LoRATrajectoryRegressor(nn.Module):
    """Qwen LoRA text trajectory + fixed BERT/audio/vision feature towers."""

    def __init__(self, dims: list[int], cfg: dict[str, Any], device: torch.device):
        super().__init__()
        if len(dims) != 3:
            raise ValueError(f"Expected [text, audio, vision] feature dims, got {dims}")
        self.dims = list(map(int, dims))
        hidden = int(cfg.get("hidden", 128))
        self.hidden = hidden
        self.qwen = _load_base_qwen(cfg, device)
        qwen_config = getattr(self.qwen, "config", None)
        if not getattr(qwen_config, "hidden_size", None):
            base_model = getattr(self.qwen, "get_base_model", lambda: None)()
            qwen_config = getattr(base_model, "config", qwen_config)
        qwen_dim = int(
            getattr(qwen_config, "hidden_size", None)
            or getattr(qwen_config, "d_model", None)
            or getattr(qwen_config, "model_dim", 0)
        )
        if qwen_dim <= 0:
            text_config = getattr(qwen_config, "text_config", None)
            qwen_dim = int(
                getattr(text_config, "hidden_size", None)
                or getattr(text_config, "d_model", None)
                or getattr(text_config, "model_dim", 0)
            )
        if qwen_dim <= 0:
            raise ValueError("Cannot determine text-backbone hidden size from model config")
        self.qwen_dim = qwen_dim
        self.qwen_proj = nn.Sequential(
            nn.LayerNorm(qwen_dim),
            nn.Linear(qwen_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("projection_dropout", 0.1))),
        )
        self.enc = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(int(d), hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                )
                for d in self.dims
            ]
        )
        self.fuse = nn.Linear(hidden * len(self.dims) + len(self.dims), hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.v2_stage = str(cfg.get("v2_stage", "v1_locked"))
        self.evidence_router = None
        if self.v2_stage in {"routed_history", "transition_probe", "transition_joint"}:
            self.evidence_router = EvidenceRouter(hidden, len(self.dims), float(cfg.get("router_rho", 0.10)))
        self.transition_head = nn.Linear(hidden, 1) if self.v2_stage in {"transition_probe", "transition_joint"} else None
        self.text_head = nn.Linear(hidden, 1)
        self.ordinal_bins = int(cfg.get("ordinal_bins", 11))
        if self.ordinal_bins < 2:
            raise ValueError("ordinal_bins must be at least 2")
        self.ordinal_head = nn.Linear(hidden, self.ordinal_bins)
        self.reg_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("head_dropout", 0.1))),
            nn.Linear(hidden, 1),
        )
        self.register_buffer(
            "ordinal_centers",
            torch.linspace(-1.0, 1.0, self.ordinal_bins, dtype=torch.float32),
            persistent=False,
        )

    def _last_hidden(self, output: Any) -> torch.Tensor:
        value = getattr(output, "last_hidden_state", None)
        if value is not None:
            return value
        states = getattr(output, "hidden_states", None)
        if states:
            return states[-1]
        if isinstance(output, (tuple, list)):
            for item in output:
                if torch.is_tensor(item) and item.ndim == 3:
                    return item
        raise RuntimeError("Text backbone did not return a token-level hidden state")

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor,
        lengths: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_trace: bool = False,
    ) -> dict[str, torch.Tensor]:
        qwen_out = self.qwen(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        token_hidden = self._last_hidden(qwen_out)
        last = attention_mask.long().sum(-1).clamp_min(1) - 1
        qvec = token_hidden[torch.arange(token_hidden.shape[0], device=token_hidden.device), last]
        qvec = qvec.float()
        qproj = self.qwen_proj(qvec)

        parts = torch.split(x, self.dims, dim=-1)
        mask_float = masks.float()
        sequence = torch.cat(
            [encoder(part.float()) * mask_float[..., i, None] for i, (encoder, part) in enumerate(zip(self.enc, parts))]
            + [mask_float],
            dim=-1,
        )
        sequence = torch.tanh(self.fuse(sequence))
        base_sequence = sequence
        router_weights = None
        if self.evidence_router is not None:
            projected = torch.stack([encoder(part.float()) for encoder, part in zip(self.enc, parts)], dim=2)
            projected = projected * mask_float[..., None]
            evidence, router_weights = self.evidence_router(projected, masks.bool())
            routed = torch.tanh(self.fuse(torch.cat([projected.reshape(*projected.shape[:2], -1), mask_float], dim=-1)))
            rho = self.evidence_router.rho
            # Only historical states are routed; the current step remains V1-identical.
            if sequence.shape[1] > 1:
                sequence = sequence.clone()
                sequence[:, :-1] = (1.0 - rho) * sequence[:, :-1] + rho * routed[:, :-1]
        batch = torch.arange(sequence.shape[0], device=sequence.device)
        current = sequence[batch, lengths - 1]
        state = torch.zeros_like(current)
        history_states = torch.zeros_like(sequence)
        for i, n in enumerate(lengths.tolist()):
            if n > 1:
                hseq, qstate = self.gru(sequence[i : i + 1, : n - 1])
                history_states[i, : n - 1] = hseq[0]
                state[i] = qstate[-1, 0]

        text_prediction = self.text_head(qproj).squeeze(-1)
        ordinal_logits = self.ordinal_head(qproj)
        ordinal_probabilities = torch.softmax(ordinal_logits, dim=-1)
        text_score = (ordinal_probabilities * self.ordinal_centers.to(qproj.device)).sum(-1)
        fused = self.reg_head(torch.cat([current, state, qproj], dim=-1)).squeeze(-1)
        outputs = {
            "prediction": fused,
            "text_prediction": text_prediction,
            "text_score": text_score,
            "ordinal_logits": ordinal_logits,
            "ordinal_probabilities": ordinal_probabilities,
            "qwen_hidden": qproj,
        }
        if self.transition_head is not None:
            outputs["transition_prediction"] = self.transition_head(history_states).squeeze(-1)
        if return_trace:
            outputs["trace"] = {
                "step_valid_mask": torch.arange(sequence.shape[1], device=sequence.device)[None, :] < lengths[:, None],
                "modality_valid_mask": masks,
                "projected_features": torch.stack([encoder(part.float()) for encoder, part in zip(self.enc, parts)], dim=2),
                "base_history_states": history_states.detach(),
                "qwen_representation": qproj.detach(),
                "router_weights": None if router_weights is None else router_weights.detach(),
                "base_sequence": base_sequence.detach(),
            }
        return outputs

    def trainable_parameter_count(self) -> tuple[int, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return int(trainable), int(total)


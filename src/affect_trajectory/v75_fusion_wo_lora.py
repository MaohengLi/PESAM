"""Freeze the inherited fusion Llama, preserving input-embedding gradients."""
from copy import deepcopy

VERSION = 'v7.5_Fusion_wo_lora'


def configure(original, output):
    cfg = deepcopy(original)
    cfg.update(experiment_version=VERSION, freeze_fusion_llm=True, out=str(output))
    validate(cfg)
    return cfg


def validate(cfg):
    if cfg.get('model_version') != 'v7_5_evidence_prompt':
        raise ValueError('Requires V7.5 Full evidence-prompt model')
    if cfg.get('v75_ablation', 'full') != 'full':
        raise ValueError('Do not combine with other ablations')
    if not cfg.get('init_checkpoint') or not cfg.get('routing_logits_cache'):
        raise ValueError('Keep the original warm-start and frozen route cache')
    if cfg.get('allow_v75_fresh_initialization') or cfg.get('engineering_recipe'):
        raise ValueError('Requires the original Full initialization and optimizer recipe')
    if cfg.get('llm_model_name') != 'Llama-3.1-8B-Instruct' or cfg.get('torch_dtype') != 'bfloat16':
        raise ValueError('Requires Llama-3.1-8B-Instruct BF16')


def freeze_after_loading(model, cfg, loaded_keys):
    validate(cfg)
    adapters = {n for n, _ in model.named_parameters() if n.startswith('qwen.') and 'lora_' in n}
    if not adapters or not adapters.issubset(loaded_keys):
        raise RuntimeError('All frozen LoRA tensors must inherit warm-start weights')
    model.qwen.requires_grad_(False)
    model.frozen_fusion_llm = True
    # Preserve Full train/eval and dropout behavior. Do NOT use no_grad/detach:
    # gradients must pass through the frozen transformer to evidence projectors.
    return dict(version=VERSION, inherited_lora_tensors=len(adapters),
                llm_trainable_parameters=0, dropout_policy='same_as_full',
                evidence_gradients_enabled=True)


def audit_gradients(model):
    import torch
    if any(p.requires_grad or p.grad is not None for p in model.qwen.parameters()):
        raise RuntimeError('Frozen fusion Llama received parameter gradients')
    parameters = list(model.evidence_projectors[0].parameters())
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise RuntimeError('Invalid current-evidence gradient through frozen Llama')
    total = sum(float(g.detach().float().abs().sum()) for g in gradients)
    if total <= 0:
        raise RuntimeError('Current evidence disconnected from the prediction loss')
    return dict(llm_gradients_absent=True, current_evidence_gradient_l1=total)

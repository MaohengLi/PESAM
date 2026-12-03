"""Initialization-only ablation; the frozen history router remains unchanged."""
from copy import deepcopy

VERSION = 'V7.5_wo_warmstart_init'
PESAM_FIVE_MODULE_VERSION = 'pesam_five_module_ablation'

def fresh_initialization_allowed(cfg):
    if not cfg.get('allow_v75_fresh_initialization', False):
        return False
    exp_ver = cfg.get('experiment_version')
    if exp_ver == PESAM_FIVE_MODULE_VERSION:
        expected = dict(model_version='v7_5_evidence_prompt', v75_ablation='wo_hfi',
                        experiment_version=PESAM_FIVE_MODULE_VERSION,
                        history_evidence_modalities='all_available',
                        llm_family='llama', llm_model_name='Llama-3.1-8B-Instruct',
                        torch_dtype='bfloat16', load_in_4bit=False, history_window=4,
                        text_context_mode='all_earlier_transcripts', history_feature_mode='full')
    else:
        expected = dict(model_version='v7_5_evidence_prompt', v75_ablation='full',
                        experiment_version=VERSION, llm_family='llama',
                        llm_model_name='Llama-3.1-8B-Instruct', torch_dtype='bfloat16',
                        load_in_4bit=False, history_window=4,
                        text_context_mode='all_earlier_transcripts', history_feature_mode='full')
    for k,v in expected.items():
        if cfg.get(k) != v:
            raise ValueError(f'Initialization-only ablation requires {k}={v}')
    if cfg.get('init_checkpoint') or cfg.get('init_checkpoint_sha256'):
        raise ValueError('No task checkpoint may initialize this ablation')
    if not cfg.get('routing_logits_cache') or not cfg.get('routing_teacher_checkpoint'):
        raise ValueError('The original frozen routing cache must remain available')
    return True

def configure_no_warmstart(original, relocated, output):
    from .v75_wo_h import RELOCATED_KEYS
    if original['model_version'] != 'v7_5_evidence_prompt' or original['dataset'] != relocated['dataset']:
        raise ValueError('Require canonical V7.5 and matching dataset assets')
    cfg=deepcopy(original)
    for k in RELOCATED_KEYS:
        if k in relocated: cfg[k]=deepcopy(relocated[k])
    cfg.update(init_checkpoint=None, experiment_version=VERSION,
               experiment_name=f"{original['dataset']}-PESH-{VERSION}-Seed42",
               v75_ablation='full', allow_v75_fresh_initialization=True, out=str(output))
    cfg.pop('init_checkpoint_sha256',None)
    fresh_initialization_allowed(cfg)
    return cfg

def initialization_audit(model, cfg, loaded_keys):
    import torch
    if not fresh_initialization_allowed(cfg) or loaded_keys:
        raise RuntimeError('Unexpected warm-start parameter loading')
    b=[p for n,p in model.named_parameters() if 'lora_B' in n]
    if not b or any(torch.count_nonzero(p.detach()).item() for p in b):
        raise RuntimeError('Expected newly initialized zero LoRA B parameters')
    return dict(version=cfg.get('experiment_version', VERSION),
                v75_ablation=cfg.get('v75_ablation', 'full'),
                history_evidence_modalities=cfg.get('history_evidence_modalities', 'text_only'),
                task_checkpoint_loaded=False, loaded_task_keys=0,
                pretrained_base=cfg['qwen_model'], fresh_lora_b_zero=True,
                frozen_route_cache=cfg['routing_logits_cache'],
                routing_teacher_checkpoint_used_only_for_cache_provenance=True)

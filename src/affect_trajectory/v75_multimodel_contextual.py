"""V7.5 / PESAM: text-logit anchor selection, available trimodal historical evidence."""
from copy import deepcopy
import torch

VERSION = 'v7.5_multimodel_contextual'
WHEN_WHICH_VERSION = 'pesam_when_which_ablation'
COMPONENT_VERSION = 'pesam_component_ablation'
STANDARD_ABLATION_VERSION = 'pesam_standard_ablation'
FIVE_MODULE_ABLATION_VERSION = 'pesam_five_module_ablation'
MODALITY_SUBSET_VERSION = 'pesam_modality_subset_ablation'
WHEN_WHICH_ABLATIONS = {'always_on', 'recent2', 'no_memory'}
COMPONENT_ABLATIONS = {'no_change', 'no_transcripts'}
STANDARD_ABLATIONS = {
    'c2_all_window',
    'no_target_attn',
    'no_bounded_residual',
    'no_aux_loss',
    'no_mem_loss',
    'modality_t_only',
    'modality_ta',
    'modality_tv',
}
FIVE_MODULE_ABLATIONS = {
    'wo_hfi',
    'wo_tcpr',
    'wo_ast',
    'wo_tmei',
    'wo_aux_losses',
}
MODALITY_SUBSET_ABLATIONS = {
    'modality_t_only',
    'modality_a_only',
    'modality_v_only',
    'modality_ta',
    'modality_tv',
    'modality_av',
}


def validate(cfg):
    mode = cfg.get('history_evidence_modalities', 'text_only')
    if mode not in {'text_only', 'all_available'}:
        raise ValueError(f'Unknown history_evidence_modalities: {mode}')
    exp_ver = cfg.get('experiment_version')
    named = exp_ver == VERSION
    is_ww = exp_ver == WHEN_WHICH_VERSION
    is_comp = exp_ver == COMPONENT_VERSION
    is_std = exp_ver == STANDARD_ABLATION_VERSION
    is_five = exp_ver == FIVE_MODULE_ABLATION_VERSION
    is_mod = exp_ver == MODALITY_SUBSET_VERSION
    if not named and not is_ww and not is_comp and not is_std and not is_five and not is_mod and mode == 'text_only':
        return
    if (not named and not is_ww and not is_comp and not is_std and not is_five and not is_mod) or mode != 'all_available':
        raise ValueError('Multimodal history requires the named experiment and all_available')
    for key, value in dict(model_version='v7_5_evidence_prompt', history_selection='text_selective',
                           history_feature_mode='full', text_context_mode='all_earlier_transcripts',
                           history_scope='same_split', history_order='original').items():
        if cfg.get(key) != value:
            raise ValueError(f'{exp_ver} requires {key}={value}')
    ablation = cfg.get('v75_ablation', 'full')
    if named and ablation != 'full':
        raise ValueError('Keep Full training, warm-start, and no COT/GRU/message passing')
    if is_ww and ablation not in WHEN_WHICH_ABLATIONS:
        raise ValueError(f'{WHEN_WHICH_VERSION} requires v75_ablation in {sorted(WHEN_WHICH_ABLATIONS)}')
    if is_comp and ablation not in COMPONENT_ABLATIONS:
        raise ValueError(f'{COMPONENT_VERSION} requires v75_ablation in {sorted(COMPONENT_ABLATIONS)}')
    if is_comp and ablation == 'no_change' and float(cfg.get('graph_delta_weight', -1.0)) != 0.0:
        raise ValueError('pesam_component_ablation no_change requires graph_delta_weight=0.0')
    aux_keys = ('aux_loss_weight', 'text_loss_weight', 'ordinal_loss_weight')
    mem_keys = ('graph_node_weight', 'graph_delta_weight')
    if is_mod:
        if ablation not in MODALITY_SUBSET_ABLATIONS:
            raise ValueError(f'{MODALITY_SUBSET_VERSION} requires v75_ablation in {sorted(MODALITY_SUBSET_ABLATIONS)}')
        if any(float(cfg.get(k, 0.0)) <= 0.0 for k in (*aux_keys, *mem_keys)):
            raise ValueError(f'{ablation} must retain positive auxiliary and memory loss weights')
    if is_std:
        if ablation not in STANDARD_ABLATIONS:
            raise ValueError(f'{STANDARD_ABLATION_VERSION} requires v75_ablation in {sorted(STANDARD_ABLATIONS)}')
        if ablation == 'no_aux_loss':
            if any(float(cfg.get(k, -1.0)) != 0.0 for k in aux_keys):
                raise ValueError('no_aux_loss requires aux_loss_weight=text_loss_weight=ordinal_loss_weight=0.0')
        elif any(float(cfg.get(k, 0.0)) <= 0.0 for k in aux_keys):
            raise ValueError(f'{ablation} must retain positive auxiliary loss weights')
        if ablation == 'no_mem_loss':
            if any(float(cfg.get(k, -1.0)) != 0.0 for k in mem_keys):
                raise ValueError('no_mem_loss requires graph_node_weight=graph_delta_weight=0.0')
        elif any(float(cfg.get(k, 0.0)) <= 0.0 for k in mem_keys):
            raise ValueError(f'{ablation} must retain positive memory supervision weights')
    if is_five:
        if ablation not in FIVE_MODULE_ABLATIONS:
            raise ValueError(f'{FIVE_MODULE_ABLATION_VERSION} requires v75_ablation in {sorted(FIVE_MODULE_ABLATIONS)}')
        if ablation == 'wo_aux_losses':
            if any(float(cfg.get(k, -1.0)) != 0.0 for k in (*aux_keys, *mem_keys)):
                raise ValueError('wo_aux_losses requires all five auxiliary/memory loss weights to be 0.0')
        else:
            if any(float(cfg.get(k, 0.0)) <= 0.0 for k in aux_keys):
                raise ValueError(f'{ablation} must retain positive auxiliary loss weights')
            if ablation == 'wo_ast':
                if any(float(cfg.get(k, -1.0)) != 0.0 for k in mem_keys):
                    raise ValueError('wo_ast removes state/transition modules and requires graph_node_weight=graph_delta_weight=0.0')
            elif any(float(cfg.get(k, 0.0)) <= 0.0 for k in mem_keys):
                raise ValueError(f'{ablation} must retain positive memory supervision weights')
    allow_fresh = bool(is_five and ablation == 'wo_hfi')
    if any(cfg.get(k, False) for k in
            ('freeze_fusion_llm', 'cot_enabled', 'graph_message_passing', 'graph_use_gru')):
        raise ValueError('Keep Full training and no COT/GRU/message passing')
    if allow_fresh:
        if not cfg.get('allow_v75_fresh_initialization', False) or cfg.get('init_checkpoint') or cfg.get('init_checkpoint_sha256'):
            raise ValueError('wo_hfi requires allow_v75_fresh_initialization=True and no init_checkpoint')
        if not cfg.get('routing_logits_cache'):
            raise ValueError('Keep frozen text route cache')
    else:
        if cfg.get('allow_v75_fresh_initialization', False):
            raise ValueError('Unexpected allow_v75_fresh_initialization outside wo_hfi')
        if not cfg.get('init_checkpoint') or not cfg.get('routing_logits_cache'):
            raise ValueError('Keep same-dataset warm-start and frozen text route cache')


def configure(original, output):
    cfg = deepcopy(original)
    cfg.update(experiment_version=VERSION, experiment_name=VERSION,
               history_evidence_modalities='all_available', out=str(output))
    validate(cfg)
    return cfg


def multimodal_history_masks(route, masks, lengths, *, allow_all_history=False, drop_current_av=False):
    """Enable original availability only at selected past slots and current."""
    if masks.ndim != 3 or masks.shape[-1] != 3 or lengths.shape != masks.shape[:1]:
        raise ValueError('Expected masks [B,S,3] and lengths [B]')
    b, n, _ = masks.shape
    if bool(((lengths < 1) | (lengths > n)).any()):
        raise ValueError('Invalid lengths')
    selected = route['graph_route_selected'].bool()
    if selected.shape != masks.shape[:2]:
        raise ValueError('Selection shape mismatch')
    past = torch.arange(n, device=masks.device)[None] < lengths[:, None] - 1
    if bool((selected & ~past).any()):
        raise ValueError('Selected current/future/padding slot')
    if bool((selected & ~masks[..., 0].bool()).any()):
        raise ValueError('Text router selected unavailable text')
    expected_kind = 4 if allow_all_history else 2
    if bool((selected.any(1) & (route['graph_route_type'] != expected_kind)).any()):
        raise ValueError(f'History can only be enabled by route_type={expected_kind}')
    result = masks.bool() & selected[..., None]
    batch = torch.arange(b, device=masks.device)
    result[batch, lengths - 1] = masks[batch, lengths - 1].bool()
    if drop_current_av:
        result[batch, lengths - 1, 1:] = False
    return result.to(masks.dtype)
